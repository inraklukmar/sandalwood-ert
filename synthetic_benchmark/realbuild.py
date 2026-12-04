"""Rebuild the real-log inputs for the MST experiments from the raw PiCUS files, using the data layer of the
sandalwood-ert-validation repo and the pyGIMLi geometric factor (same forward solver as the synthetic training data).
Run from synthetic_benchmark:   python realbuild.py --repo C:\\Users\\RAMACHANDRA\\Documents\\sandalwood-ert-validation\\sandalwood-ert-validation
Output: real_inputs.npz (kept private: protected-species data, do not publish)."""
import sys, os, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); a = ap.parse_args()
sys.path.insert(0, os.path.join(a.repo, "scripts"))
import config as C
from io_picus import find_surveys, read_model, read_quads, read_ground_truth
import apparent as AP
import forward_gen as fg, gen_sw as g
from pygimli.physics import ert
IDX = {tuple(q): i for i, q in enumerate(fg.CANONICAL_SCHEME)}
def k_pygimli(R_cm):
    m = dict(r_trunk=R_cm, r_hw=0.0, r_subring=0.6 * R_cm, rho_sw1=1.0, rho_sw2=1.0, rho_hw=0.0)
    mesh, rhomap, _ = g.build_mesh(m); sch = fg.build_scheme(R_cm)
    d = ert.simulate(mesh, scheme=sch, res=rhomap, noiseLevel=0.0, noiseAbs=0.0, verbose=False)
    ra = np.abs(np.array(d["rhoa"]))
    if not d.haveData("k"): raise RuntimeError("no k in simulated data; tokens: " + str(d.tokenList()))
    return np.abs(np.array(d["k"])) / ra / 100.0, ra    # mesh is in cm, so K is in cm: divide by 100 for metres
gt, corr = read_ground_truth(C.GT_XLSX, C.CORRECTIONS)
for c in corr: print("correction applied:", c)
surveys = find_surveys(C.LOG_DIR)
for dup in C.DUPLICATE_FILES: surveys.pop(dup, None)
rows = []; ratios = []
for _, r in gt[gt.usable].iterrows():
    f = surveys[r.stamp]; md = read_model(f["model"]); q = read_quads(f["xlsx"]); ne = int(q[["A", "B", "M", "N"]].values.max())
    R_m = r.girth / (2 * np.pi) / 100 if r.stamp in C.OVERSIZED_MESH else md["R_m"]; R_cm = R_m * 100
    rec = dict(stamp=r.stamp, entry=int(r.entry), status=r.status, hw=float(r.HW), girth=float(r.girth),
               d_tape=float(r.D_tape) if r.D_tape == r.D_tape else np.nan, r_cm=float(R_cm), ne=ne,
               rhoa=np.full(108, np.nan), rhoa_repo=np.full(108, np.nan), keep=np.zeros(108, bool), n_clip=0)
    if ne == 12:
        K, hom = k_pygimli(R_cm); Kr = AP.geometric_factors(R_m, 12)
        for A, B, M, N, I, V in zip(q.A, q.B, q.M, q.N, q.I, q.V):
            i = IDX[(A, B, M, N)]; raw = abs(K[i] * V / I)
            rec["n_clip"] += int(raw < C.RHOA_CLIP[0] or raw > C.RHOA_CLIP[1])
            rec["rhoa"][i] = np.clip(raw, *C.RHOA_CLIP); rec["keep"][i] = True
            rec["rhoa_repo"][i] = np.clip(abs(Kr[(A, B, M, N)] * V / I), *C.RHOA_CLIP)
        ratios.append(np.median(K / np.array([Kr[tuple(c)] for c in fg.CANONICAL_SCHEME])))
    rows.append(rec)
print(f"{len(rows)} usable logs, {sum(r['ne']==12 for r in rows)} with 12 electrodes; clipped readings (pyGIMLi K): {sum(r['n_clip'] for r in rows)}")
print(f"K(pyGIMLi)/K(repo FEM) per log: median {np.median(ratios):.3f}, range {min(ratios):.3f}-{max(ratios):.3f}")
print(f"homogeneous-model rhoa from pyGIMLi (should be ~1 if its k is the true geometric factor): {hom.min():.3f}-{hom.max():.3f}")
out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
np.savez(os.path.join(HERE, "real_inputs.npz"), **out); print("saved real_inputs.npz")
