"""Runs the five finite-element generations (3 at a time) and the realistic test set.  Skips files that already exist.
Run from synthetic_benchmark:   python runD4_generate.py          (about 1-1.5 hours; each job prints progress to its own .log)"""
import subprocess, sys, os, time
JOBS = [("rg_all.npz", 1600, 41, "all"), ("rg_base.npz", 1600, 42, "base"), ("rg_irreg.npz", 1600, 43, "irreg"),
        ("rg_grad.npz", 1600, 44, "grad"), ("rg_crack.npz", 1600, 45, "crack"), ("rg_test_all.npz", 80, 999, "all")]
run = []
for out, n, seed, mode in JOBS:
    if os.path.exists(out): print("skip", out); continue
    run.append((out, [sys.executable, "gen_realistic.py", str(n), out, str(seed), mode]))
active = []
while run or active:
    active = [(o, p) for o, p in active if p.poll() is None]
    while run and len(active) < 3:
        o, cmd = run.pop(0); print("start", o, flush=True); active.append((o, subprocess.Popen(cmd, stdout=open(o + ".log", "w"), stderr=subprocess.STDOUT)))
    time.sleep(10)
print("all generated")
