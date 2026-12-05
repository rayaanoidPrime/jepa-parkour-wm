import glob, os, subprocess, time
NL = chr(10)
done = set()
if os.path.exists("/marimo/diag_done.txt"):
    done = set(open("/marimo/diag_done.txt").read().split())
env = dict(os.environ, PYTHONPATH="/marimo/jpw_t", XLA_PYTHON_CLIENT_MEM_FRACTION="0.12", MUJOCO_GL="disable")
while True:
    cks = sorted(p for p in glob.glob("/marimo/runs/*/ckpt_0*.pkl") if p not in done)
    for p in cks:
        if time.time() - os.path.getmtime(p) < 20:
            continue
        run = p.split("/")[-2]
        with open("/marimo/diag_all.log", "a") as f:
            f.write("##### " + run + " " + os.path.basename(p) + NL)
            f.flush()
            subprocess.run(["/marimo/v/bin/python", "-m", "jpw.diagnose", "--ckpts", p, "--episodes", "512"], cwd="/marimo/jpw_t", env=env, stdout=f, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        done.add(p)
        open("/marimo/diag_done.txt", "a").write(p + NL)
    time.sleep(45)
