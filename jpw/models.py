"""Networks: JEPA world model (encoder, action-conditioned latent predictor, heads), actor, critic."""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


class MLP(nn.Module):
    hidden: int
    depth: int
    out: int
    ln_out: bool = False

    @nn.compact
    def __call__(self, x):
        for _ in range(self.depth):
            x = nn.Dense(self.hidden)(x)
            x = nn.LayerNorm()(x)
            x = nn.silu(x)
        x = nn.Dense(self.out)(x)
        if self.ln_out:
            x = nn.LayerNorm()(x)
        return x


class HeightmapCNN(nn.Module):
    """[..., H, W] heightmap -> [..., out] features (any number of leading dims)."""

    channels: int
    out: int

    @nn.compact
    def __call__(self, h):
        lead = h.shape[:-2]
        x = h.reshape((-1,) + h.shape[-2:] + (1,)).astype(jnp.float32)
        x = nn.silu(nn.Conv(self.channels, (3, 3), strides=(2, 2), padding="SAME")(x))
        x = nn.silu(nn.Conv(2 * self.channels, (3, 3), strides=(2, 2), padding="SAME")(x))
        x = x.reshape(x.shape[0], -1)
        x = nn.LayerNorm()(nn.Dense(self.out)(x))
        return x.reshape(lead + (self.out,))


class ObsEncoder(nn.Module):
    """Vector observation + heightmap -> layer-normed latent."""

    hidden: int
    depth: int
    latent_dim: int
    cnn_channels: int = 32

    @nn.compact
    def __call__(self, vec, hmap):
        f = HeightmapCNN(self.cnn_channels, self.hidden)(hmap)
        return MLP(self.hidden, self.depth, self.latent_dim, ln_out=True)(jnp.concatenate([vec, f], axis=-1))


class WorldModel(nn.Module):
    """Decoder-free JEPA world model with an exact-state decoder head.

    encode:   (o_t, h_t) -> z_t               (trained against an EMA target encoder)
    step:     (z_t, a_t, tf_t) -> z_{t+1}     (residual, layer-normed latent dynamics; tf_t = heightmap at the pose)
    decode:   z_t -> physical state           (exact state the goal reward and termination are computed from)
    reward / cont: (z_t, a_t) -> r_t (symlog), P(episode continues); trained as auxiliary heads
    contact:  (z_t, a_t) -> P(each foot is in contact after this step)

    o_t is the full world-model input (proprio, privileged state, goal features); h_t is the heightmap.
    """

    latent_dim: int
    hidden: int
    depth: int
    cnn_channels: int
    contact_dim: int
    phys_dim: int
    tf_dim: int
    ens_size: int = 0   # extra one-step latent predictors whose disagreement measures model uncertainty
    risk: bool = False  # risk head: P(a fall within the next k steps | z, a)
    pred_hidden: int = 0  # width / depth of the latent dynamics (and ensemble members) only; 0 = same as hidden / depth
    pred_depth: int = 0
    intent_dim: int = 0   # > 0: INTACT local-intent action head over this many action dims
    intent_hidden: int = 1024

    def setup(self):
        self.encoder = ObsEncoder(self.hidden, self.depth, self.latent_dim, self.cnn_channels)
        ph, pd = self.pred_hidden or self.hidden, self.pred_depth or self.depth
        self.dynamics = MLP(ph, pd, self.latent_dim)
        self.dyn_norm = nn.LayerNorm()
        self.reward_head = MLP(self.hidden, 2, 1)
        self.cont_head = MLP(self.hidden, 2, 1)
        self.contact_head = MLP(self.hidden, 2, self.contact_dim)
        self.phys_head = MLP(self.hidden, 2, self.phys_dim)
        self.ens = [MLP(ph, pd, self.latent_dim) for _ in range(self.ens_size)]
        if self.risk:
            self.risk_head = MLP(self.hidden, 2, 1)
        if self.intent_dim:
            self.intent_head = MLP(self.intent_hidden, 3, 2 * self.intent_dim)

    def intent(self, z, m, a_prev):
        """INTACT operator: (z_s, intent m, previous action) -> Gaussian (mean, log std clipped to [-5, 2]) over a_s."""
        out = self.intent_head(jnp.concatenate([z, m, z * m, a_prev], -1))
        mu, ls = jnp.split(out, 2, -1)
        return mu, jnp.clip(ls, -5.0, 2.0)

    def encode(self, obs, hmap):
        return self.encoder(obs, hmap)

    def step(self, z, a, tf):
        return self.dyn_norm(z + self.dynamics(jnp.concatenate([z, a, tf], -1)))

    def ens_step(self, z, a, tf):
        """[E, ..., D]: every ensemble head's prediction of z_{t+1} (same residual form as `step`, parameter-free norm)."""
        x = jnp.concatenate([z, a, tf], -1)
        out = []
        for h in self.ens:
            y = z + h(x)
            y = (y - y.mean(-1, keepdims=True)) * jax.lax.rsqrt(y.var(-1, keepdims=True) + 1e-6)
            out.append(y)
        return jnp.stack(out, 0)

    def reward_symlog(self, z, a):
        return self.reward_head(jnp.concatenate([z, a], -1))[..., 0]

    def cont_logit(self, z, a):
        return self.cont_head(jnp.concatenate([z, a], -1))[..., 0]

    def contact_logit(self, z, a):
        return self.contact_head(jnp.concatenate([z, a], -1))

    def risk_logit(self, z, a):
        return self.risk_head(jnp.concatenate([z, a], -1))[..., 0]

    def decode(self, z):
        """Latent -> physical state, in units of go1_state.SD (multiply by SD for raw units)."""
        return self.phys_head(z)

    def __call__(self, obs, a, hmap):  # only used to initialise every submodule
        z = self.encode(obs, hmap)
        self.decode(z)
        self.contact_logit(z, a)
        if self.risk:
            self.risk_logit(z, a)
        if self.intent_dim:
            self.intent(z, z, a)
        tf = jnp.zeros(z.shape[:-1] + (self.tf_dim,))
        if self.ens_size:
            self.ens_step(z, a, tf)
        return self.step(z, a, tf), self.reward_symlog(z, a), self.cont_logit(z, a)


class Actor(nn.Module):
    act_dim: int
    hidden: int
    depth: int
    min_std: float = 0.05
    max_std: float = 1.0
    fixed_std: float = 0.0   # > 0: constant action noise (SuperMimic-style) instead of a learned std

    @nn.compact
    def __call__(self, z):
        x = MLP(self.hidden, self.depth, 2 * self.act_dim)(z)
        mean, s = jnp.split(x, 2, axis=-1)
        if self.fixed_std > 0:
            return mean, jnp.full_like(mean, self.fixed_std)
        std = self.min_std + (self.max_std - self.min_std) * nn.sigmoid(s + 2.0)
        return mean, std


class Critic(nn.Module):
    hidden: int
    depth: int

    @nn.compact
    def __call__(self, z):
        return MLP(self.hidden, self.depth, 1)(z)[..., 0]


class CriticEns(nn.Module):
    """`size` independent critics (separate parameters, stacked on a leading axis): z[..., D] -> [size, ...]. TD-MPC2 uses
    5 Q-functions and bootstraps from the min of 2; here the agent bootstraps from the min over members (`Agent.value`)."""
    hidden: int
    depth: int
    size: int

    @nn.compact
    def __call__(self, z):
        vm = nn.vmap(Critic, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=None, out_axes=0,
                     axis_size=self.size)
        return vm(self.hidden, self.depth)(z)


def sample_tanh(mean, std, key):
    """Reparameterised tanh-Gaussian sample and its log-probability."""
    eps = jax.random.normal(key, mean.shape)
    u = mean + std * eps
    a = jnp.tanh(u)
    logp = jnp.sum(-0.5 * eps**2 - jnp.log(std) - 0.5 * jnp.log(2 * jnp.pi), -1)
    logp = logp - jnp.sum(jnp.log(1.0 - a**2 + 1e-6), -1)
    return a, logp
