> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> The hierarchy direction is on the back burner (user, 2026-12-10); its tracker checkpoint was lost with its sandbox.

# Puppeteer-style hierarchy for the Go1 tiles task (design, 2026-12-09) - NOT built yet

Source: Puppeteer (Hansen et al., arXiv 2405.18418). Read through its HTML and the repo README only (PDF unreadable), so the details
below marked [paper] are probably right but unverified; the control timestep, H_ref and the CoMic reward formula were not recovered.

## What Puppeteer does [paper]
- A **low-level tracker** (frozen after pretraining) maps (proprioception, command) -> joint actions. Its command is a reference
  (15-d: 5 body points x 3 coords) in [-1, 1]; trained on mocap-derived references with a tracking reward, ~10M steps.
- A **high-level planner** (TD-MPC2, MPPI horizon 3, 512 samples, 8 iterations) emits that command every step (k = 1, no temporal
  abstraction), trained from scratch with the task reward through the frozen tracker, <= 3M steps. Matches flat TD-MPC2 on most tasks,
  more natural gaits, worse on stairs. No evidence in the paper about late-training degradation.

## What our env already gives us (read from jpw/tgi_env.py, jpw/go1_state.py)
- The tiles env subclasses Playground's `go1_joystick.Joystick`. The observation already contains a 3-d velocity command
  `cmd(3) = (vx, vy, yaw rate)` in the proprioceptive block (state [0:48], the last 3), and `state.info["command"]` exists.
- `TilesJoystick.sample_command` returns zeros and `step` REPLACES the joystick reward by the goal reward (the joystick tracking
  reward is computed inside `super().step` and thrown away). So a command-tracking task is a small change on the same sim.
- The agent is hard-wired to 12-d joint actions: `go1_state.LAST_ACT = obs[33:45]`, `Spec.act_dim = 12`, the analytic reward uses
  `a` and `a_prev` (action-rate penalties), the decoder predicts joint state, the dynamics take the 12-d action.

## Quadruped analogue (my inference, not from the paper)
- Command = body velocity command (vx, vy, wz) in [-1, 1] (scaled to the joystick ranges), maybe + body height later.
- Tracking reward for the low level = Playground's joystick tracking terms (exp(-|v_cmd - v|^2 / sigma) for linear and yaw velocity)
  + its regularizers, termination as in the tiles env (tilt, belly, fell, left tile).

## Stages
1. **Low-level tracker (PPO, jpw/ppo.py exists, PPO P3 reached 0.818 on the goal task).** New env variant `TilesCommandJoystick`:
   `sample_command` draws (vx, vy, wz) uniformly in the joystick ranges, resampled every 3-5 s, joystick reward restored (call the
   parent reward instead of the goal reward), same terrains incl. stairs / boxes / gaps, with the heightmap in the observation
   (a blind tracker cannot do stairs). Train ~2-3k PPO iterations on all tiles, freeze. Success = tracked-velocity error < x and survival
   per tile type. Needs: new env class + PPO observation without the 5 goal features + checkpoint format.
2. **`HierEnv` wrapper:** action = 3-d command in [-1, 1]; per step: write it into `state.info["command"]` and the obs command slot,
   run the frozen low-level policy on (obs, heightmap) to get the 12-d joint action, call `env.step`. Reward = the existing goal reward
   with the joint-action penalty weights zeroed (so real and imagined rewards agree) plus a command-rate penalty. Replay stores the
   COMMAND as `act` (3-d) and the joint action as extra aux.
3. **JEPA agent with `act_dim = 3`:** the dynamics fold the frozen low-level policy into f(z, command) (it is part of the "environment");
   `check_layout` and the `a_prev` source must be relaxed (`LAST_ACT` stays the joint action in the observation but the reward's
   `a / a_prev` become commands). The decoder, ensemble, failure bank and critic are unchanged. The TD-MPC2-style MPPI planner is much
   cheaper over a 3-d action (many more samples at the same cost).
4. Arms on top: `hier_jepa` (PODS actor over commands), `hier_jepa_mppi` (planner over commands), each with the failure bank.

## Why it might help the late dip (hypothesis, untested)
The failure we see is the model + critic being over-optimistic about falls on contact-rich tiles. A command-space policy cannot exploit
joint-level model errors (the real low-level controller handles contacts against real physics), and the model only has to predict
body-level motion. It does not remove the need to know when a stair descent fails, so it may only shift the problem.

## Cost and risks
- Stage 1 alone is a new training run plus new env code (est. a day including debugging); nothing here can be verified without it.
- The low level can fail on tiles where the old agent succeeded (stones fail for every agent so far), capping the hierarchy.
- k = 1 (command every step) as in the paper; longer holds are a later variant.
- Do not start Stage 2-4 before Stage 1 passes: per-tile tracking success on stairs/boxes/climb comparable to PPO P3.

## Decision gate
Run the failure-bank arms first (`tools/arms_failurebank.py`). If the bank alone holds the peak past iteration 7,000 on two seeds, the
hierarchy is not needed for the dip and becomes a Part 2 (RGB-D) concern; if the bank only delays the dip, Stage 1 is the next build.
