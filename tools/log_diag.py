"""Bin the key=value training log lines by iteration and print imagined vs real reward, uncertainty, model error.
Usage: python log_diag.py LOG [BIN_ITERS]"""
import re, sys
import numpy as np
path, B = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250
rows = []
for ln in open(path, errors="ignore"):
    m = re.match(r"\[step (\d+)\] (.*)", ln)
    if not m:
        continue
    d = {k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+(?:e-?\d+)?)", m.group(2))}
    d["it"] = int(m.group(1)) // 4096
    rows.append(d)
keys = ["reward_per_step", "ep_return", "imag_reward", "imag_return", "imag_unc", "ens_unc", "phys", "phys_linvel", "jepa", "reward", "env_sps"]
print("bin_it  " + " ".join(f"{k[:11]:>11}" for k in keys) + "  imag/real")
for b in range(0, max(r["it"] for r in rows) + 1, B):
    sel = [r for r in rows if b <= r["it"] < b + B]
    if not sel:
        continue
    v = {k: np.mean([r[k] for r in sel if k in r]) if any(k in r for r in sel) else float("nan") for k in keys}
    print(f"{b:6d}  " + " ".join(f"{v[k]:11.4g}" for k in keys) + f"  {v['imag_reward'] / v['reward_per_step']:8.2f}")
