# Fresh molab sandbox (current procedure, 2026-12-13)

The old hand-upload procedure (sb_up.sh chunks, jax 0.6.2, `/marimo/v`) is obsolete: the repo is public, so clone it.

1. In the sandbox: `curl -sL https://raw.githubusercontent.com/rayaanoidPrime/jepa-parkour-wm/main/tools/sandbox_setup.sh -o setup.sh && env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME bash setup.sh /marimo`
   (clones to `/marimo/jpw-repo`, builds `/marimo/ve5` with unpinned `jax[cuda12]` (resolved to 0.12.1 on 2026-12-12), mujoco/mjx 3.3.7, playground 0.0.5). ~10 min. Run it detached (Popen with start_new_session=True) and poll its log.
2. Launch a run: `bash tools/run_detached.sh NAME 0.3 -- /marimo/ve5/bin/python -u -m jpw.train $(python tools/arms_ladder.py ARM) train.out_dir=/marimo/runs`
   (3 runs at memory fraction 0.3 is the maximum; stagger launches by a few minutes: concurrent first starts race on the mujoco_menagerie clone).
3. Checkpoint backup only with the user's approval of placing the HF token (`/marimo/.hf_token`, mode 600, `os.remove` afterwards): `tools/sync_to_hf.py`.
4. Sandboxes are ephemeral and unreliable (every one so far became unreachable); sync checkpoints and copy result text out regularly. Never commit the URL token.
5. `tools/sb_up.sh`, `sb_poll.sh`, `sb_watch.py`, `sb_sumr.py` are legacy helpers from the 2026-12-06 sandbox; they hard-code `/marimo/jpw_t` and `/marimo/diag_all.log`.

See `docs/archive/status_log_2026-12-16.md` section 4 (and `docs/STATUS.md` section 6) for all infrastructure traps.
