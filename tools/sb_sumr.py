import re, sys
rows = {}
cur = None
for ln in open("/marimo/diag_all.log", errors="ignore"):
    m = re.match(r"##### (\S+) ckpt_(\d+)", ln)
    if m:
        cur = (m.group(1), int(m.group(2))); rows.setdefault(cur, {}); continue
    if cur is None: continue
    d = rows[cur]
    m = re.search(r"mean=([\d.]+)", ln)
    if ln.startswith("EVAL") and m: d["succ"] = float(m.group(1))
    if ln.startswith("ENDEDBY"):
        for k, v in re.findall(r"(\w+)=([\d.]+)", ln.split(" ", 2)[2]): d[k] = float(v)
    m = re.match(r"MODEL .*err@8=([\d.]+) err@32=([\d.]+)", ln)
    if m: d["e8"], d["e32"] = float(m.group(1)), float(m.group(2))
    m = re.match(r"IMAGINE .*imag_reward_sum=(-?[\d.]+) real_reward_sum=(-?[\d.]+).*imagined=([\d.]+) real=([\d.]+)", ln)
    if m: d["gap"] = float(m.group(1)) - float(m.group(2)); d["si"], d["sr"] = float(m.group(3)), float(m.group(4))
    m = re.search(r"gt32: .*median=([\d.e+-]+) .*p99.9=([\d.e+-]+).*tail\(p99.9/median\)=([\d.]+)", ln)
    if m: d["gmed"], d["gtail"] = float(m.group(1)), float(m.group(3))
    m = re.match(r"DRIFT .*32: xy=([\d.]+)m z=([\d.]+)m yaw=([\d.]+)", ln)
    if m: d["xy32"], d["z32"], d["yaw32"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r"gravity=([\d.]+)", ln)
    if m and "err@32" in ln: d["grav"] = float(m.group(1))
keys = ["succ", "tilt", "belly", "left_tile", "e8", "e32", "grav", "xy32", "yaw32", "si", "sr", "gap", "gmed", "gtail"]
print("run   it   " + " ".join(f"{k:>9}" for k in keys))
for (r, it), d in sorted(rows.items(), key=lambda x: (x[0][0], x[0][1])):
    print(f"{r:5s}{it:5d} " + " ".join(f"{d.get(k, float('nan')):9.3f}" for k in keys))
