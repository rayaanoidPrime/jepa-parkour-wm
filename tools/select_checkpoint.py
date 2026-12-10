"""Pick a checkpoint on HELD-OUT terrain (a different `env.terrain_seed` than training), judged on a window, not a single eval.

  python tools/select_checkpoint.py RUN_DIR [--val-seed 1] [--episodes 512] [--every 1000] [--window 3]

Evaluates ckpt_XXXXXXX.pkl of the run (every `--every` iterations) on terrain generated from `--val-seed` with the checkpoint's own
config otherwise (jpw.eval), prints success per checkpoint, and picks the checkpoint whose window of `--window` consecutive evaluated
checkpoints has the highest mean (reports its centre). Report the final number on a THIRD terrain seed, never the one used to select.
"""
import argparse
import glob
import os
import re
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--val-seed", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--window", type=int, default=3)
    a = ap.parse_args()
    from jpw.eval import main as eval_main

    cks = []
    for p in sorted(glob.glob(os.path.join(a.run_dir, "ckpt_*.pkl"))):
        m = re.search(r"ckpt_(\d+)\.pkl$", p)
        if m and int(m.group(1)) % a.every == 0:
            cks.append((int(m.group(1)), p))
    res = []
    for it, p in cks:
        r = eval_main(["--ckpt", p, "--episodes", str(a.episodes), "--seed", "0", "--set", f"env.terrain_seed={a.val_seed}"])
        res.append((it, r["goal_success_rate"]))
        print(f"VAL it={it} terrain_seed={a.val_seed} success={r['goal_success_rate']:.3f}", flush=True)
    if len(res) >= a.window:
        wins = [(statistics.mean(s for _, s in res[i:i + a.window]), res[i + a.window // 2][0]) for i in range(len(res) - a.window + 1)]
        best, centre = max(wins)
        print(f"SELECTED window-mean {best:.3f} centred at it={centre} (window {a.window}, val terrain_seed {a.val_seed})")


if __name__ == "__main__":
    main()
