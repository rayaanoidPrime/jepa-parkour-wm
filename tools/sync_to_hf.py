"""Keep checkpoints and logs OFF the sandbox: periodically upload new files of a run to a Hugging Face model repo.

  HF_TOKEN=... python tools/sync_to_hf.py --repo USER/NAME --run-dir runs/RUN --log /marimo/logs/RUN.log [--every 600] [--keep 0]

Uploads the log, the newest `--keep` ckpt_XXXXXXX.pkl, and ckpt_best/final, under RUN_NAME/ in the repo. The token is read from the
environment only (never written to disk by this script, never printed). Skips cleanly without a token. Run with tools/run_detached.sh.
"""
import argparse
import glob
import os
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--every", type=int, default=600)
    ap.add_argument("--keep", type=int, default=0)  # numbered ckpts to keep (0 = none; use train.ckpt_overwrite=true)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN not set; nothing uploaded")
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
    name, sent = os.path.basename(os.path.normpath(a.run_dir)), {}
    while True:
        try:
            ck = sorted(glob.glob(os.path.join(a.run_dir, "ckpt_0*.pkl")))[len(glob.glob(os.path.join(a.run_dir, "ckpt_0*.pkl")))-a.keep if a.keep else 0:][:a.keep]
            ck += [p for p in (os.path.join(a.run_dir, f"ckpt_{t}.pkl") for t in ("latest", "best", "final")) if os.path.exists(p)]
            for p in ck + ([a.log] if a.log and os.path.exists(a.log) else []):
                sig = (os.path.getmtime(p), os.path.getsize(p))
                if sent.get(p) != sig:
                    api.upload_file(path_or_fileobj=p, path_in_repo=f"{name}/{os.path.basename(p)}", repo_id=a.repo, repo_type="model")
                    sent[p] = sig
                    print("uploaded", p, flush=True)
            api.super_squash_history(a.repo, repo_type="model")  # overwritten LFS versions otherwise pile up in git history and count as storage
        except Exception as e:  # concurrent runs syncing into one repo hit HTTP 500 / commit conflicts: retry next cycle, never die
            print("sync error (will retry):", repr(e)[:200], flush=True)
            if a.once:
                time.sleep(20)
                continue
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
