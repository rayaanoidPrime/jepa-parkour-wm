# Rebuilding the experiment environment on a fresh molab sandbox

1. `export SB_URL=https://sb-XXXX.sb.molab.run/ SB_TOKEN=<token>` (never commit these).
2. Build the venv in the background (~4 min). NOTE: the pip package is `playground`, the import name is `mujoco_playground`:
   `uv venv -q --python 3.12 /marimo/v && uv pip install -q --python /marimo/v/bin/python "jax[cuda12]==0.6.2" flax optax numpy "mujoco==3.3.7" "mujoco-mjx==3.3.7" "playground==0.0.5" pytest`
3. Upload every `jpw/*.py` to `/marimo/jpw_t/jpw/` with `tools/sb_up.sh` (files > ~30 KB need the chunked uploader; execute-code truncates long arguments).
4. Launch training detached with a launcher that uses `subprocess.Popen(argv, stdout=<log file>, stdin=DEVNULL, start_new_session=True)`
   (a shell `> log &` inside `subprocess.run(..., capture_output=True)` blocks the call and the stream times out).
   Baseline: `python -m jpw.train --preset tiles --set env.num_envs=2048 wm.batch=512 ac.batch=1024 wm.ens=4 ac.unc_coef=1.0
   ac.latent_noise=0.02 wm.pred_horizon=8 train.eval_every=500 train.ckpt_every=500 ...` with `XLA_PYTHON_CLIENT_MEM_FRACTION` 0.16-0.3;
   the sandbox GPU (97 GB) holds at most ~5 such runs; more fail with a cuSolver INTERNAL error. Throughput is shared: ~4.7k env steps/s in total.
5. Sandboxes last about 3 h: copy results out regularly (text summaries; checkpoints cannot be downloaded easily).
6. `tools/sb_watch.py` runs `jpw.diagnose` on every new checkpoint (append to /marimo/diag_all.log); `tools/sb_sumr.py` tabulates it.
