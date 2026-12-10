#!/usr/bin/env bash
# Reproducible setup of a fresh molab/CUDA sandbox: clone from GitHub (public) and build a pinned venv.
#   bash tools/sandbox_setup.sh [/marimo]        # run inside the sandbox
# Pins follow pyproject.toml's [sim] extra: mujoco/mjx 3.3.7 + playground 0.0.5 (newer playground has no `mjx_env`).
# Do NOT run this from a marimo kernel without the `env -u` below: the kernel exports VIRTUAL_ENV/PYTHONPATH of its own venv,
# which makes `uv pip install` write into the notebook's venv instead of ours.
set -euo pipefail
ROOT="${1:-/marimo}"
REPO=https://github.com/rayaanoidPrime/jepa-parkour-wm.git
cd "$ROOT"
[ -d jpw-repo/.git ] && git -C jpw-repo pull --ff-only || git clone "$REPO" jpw-repo
[ -x ve5/bin/python ] || env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME uv venv --python 3.12 ve5
env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME uv pip install --python ve5/bin/python \
  'jax[cuda12]' flax optax numpy pytest wandb huggingface_hub \
  mujoco==3.3.7 mujoco-mjx==3.3.7 playground==0.0.5
env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME ve5/bin/python -c 'import jax, mujoco; print("jax", jax.__version__, jax.devices(), "mujoco", mujoco.__version__)'
echo "code: $ROOT/jpw-repo   python: $ROOT/ve5/bin/python   (update code with: git -C $ROOT/jpw-repo pull)"
