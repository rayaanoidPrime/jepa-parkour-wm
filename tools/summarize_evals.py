"""Windowed summary of a training log's EVAL lines (the numbers to judge a run by, not the single best eval).

  python tools/summarize_evals.py LOG [LOG ...] [--window 3] [--late-from 9000]

Per log: peak, last, mean of the last `window` evals, drop = peak - that mean, and, if `--late-from` is given, the roadmap
criterion (peak - mean of the evals at it >= late-from; the dip is fixed when this is <= 0.05 on two seeds).
Evals are 1024 episodes in our runs (+-2-3 points): single points are noise, windows are what to compare.
"""
import argparse
import re
import statistics

PAT = re.compile(r"EVAL it=(\d+) success=([0-9.]+)")


def parse(path):
    with open(path, errors="replace") as f:
        return [(int(m.group(1)), float(m.group(2))) for m in map(PAT.search, f) if m]


def summarize(path, window=3, late_from=None):
    ev = parse(path)
    if not ev:
        return f"{path}: no EVAL lines"
    peak_it, peak = max(ev, key=lambda x: x[1])
    tail = [s for _, s in ev[-window:]]
    out = (f"{path}: {len(ev)} evals, peak {peak:.3f} @it{peak_it}, last {ev[-1][1]:.3f} @it{ev[-1][0]}, "
           f"mean(last {len(tail)}) {statistics.mean(tail):.3f}, drop {peak - statistics.mean(tail):+.3f}")
    if late_from is not None:
        late = [s for i, s in ev if i >= late_from]
        out += (f"; late(it>={late_from}) mean {statistics.mean(late):.3f} over {len(late)} evals, peak-late {peak - statistics.mean(late):+.3f}"
                if late else f"; no evals at it>={late_from} yet")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--late-from", type=int, default=None)
    a = ap.parse_args()
    for p in a.logs:
        print(summarize(p, a.window, a.late_from))
