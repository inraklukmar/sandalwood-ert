"""Builds ../real_log_analysis/{gt.xlsx, results.jsonl, out/*.npy} (the inputs of ds_analysis.py) from the rebuilt real-log inputs.
Run from synthetic_benchmark after realbuild.py:
  python make_out_for_ds.py --repo C:\\Users\\RAMACHANDRA\\Documents\\sandalwood-ert-validation\\sandalwood-ert-validation
Then:  cd ..\\real_log_analysis  &  python ds_analysis.py
PRIVATE output (protected-species data): do not publish."""
import sys, os, json, argparse, numpy as np, openpyxl
from multiprocessing import Pool
from common_mst import *

def cls_work(a):
    rt, rhoa, keep = a; rr, rad = invert_lm_sub(rt, rhoa, keep, 6); return ci.rasterize_rings(rr, rad, rt)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "scripts"))
    import config as C
    from io_picus import find_surveys, read_model, read_quads, read_ground_truth
    import extract as E
    OUTD = os.path.join(HERE, "..", "real_log_analysis"); os.makedirs(os.path.join(OUTD, "out"), exist_ok=True)
    gt, _ = read_ground_truth(C.GT_XLSX, C.CORRECTIONS)
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Sandalwood Log Data"
    ws.append(["Sandalwood log destructive validation (rebuilt)"]); ws.append(["Entry No.", "Girth", "Stamp", "D1", "H1", "D2", "H2", "D3", "H3", "Remarks"])
    nn = lambda v: None if v != v else float(v)
    for _, r in gt.iterrows(): ws.append([int(r.entry), nn(r.girth), r.stamp, nn(r.D1), nn(r.H1), nn(r.D2), nn(r.H2), nn(r.D3), nn(r.H3), r.remarks])
    wb.save(os.path.join(OUTD, "gt.xlsx"))
    surveys = find_surveys(C.LOG_DIR)
    for dup in C.DUPLICATE_FILES: surveys.pop(dup, None)
    Rl = np.load("real_inputs.npz", allow_pickle=True); pos = {s: i for i, s in enumerate(Rl["stamp"])}
    U = load_model("sw_unet.pt"); jl = open(os.path.join(OUTD, "results.jsonl"), "w"); twelve = []
    for _, g in gt[gt.usable].iterrows():
        st = g.stamp; f = surveys[st]; md = read_model(f["model"]); q = read_quads(f["xlsx"]); i = pos[st]
        np.save(os.path.join(OUTD, "out", f"{st}_native.npy"), E.raster_native(md))
        jl.write(json.dumps(dict(stamp=st, r_m=float(Rl["r_cm"][i]) / 100, r_mesh=float(md["R_m"]), n_quads=int(len(q)), n_e=int(Rl["ne"][i]), n_clipped=int(Rl["n_clip"][i]))) + "\n")
        if Rl["ne"][i] == 12:
            rh, kp, rc = Rl["rhoa"][i].astype(float), Rl["keep"][i], float(Rl["r_cm"][i])
            np.save(os.path.join(OUTD, "out", f"{st}_rhoa.npy"), rh)
            np.save(os.path.join(OUTD, "out", f"{st}_unet.npy"), predict(U, pseudo_sub(rc, rh, kp)[None])[0].astype(np.float32)); twelve.append((st, rc, rh, kp))
    done = set(g.stamp for _, g in gt[gt.usable].iterrows())
    for _, g in gt.iterrows():          # logs without a usable heartwood reading still need a native image (pooled radial trend, Fig 8)
        if g.stamp in done or g.stamp == "20260916_065133" or g.stamp not in surveys: continue
        np.save(os.path.join(OUTD, "out", f"{g.stamp}_native.npy"), E.raster_native(read_model(surveys[g.stamp]["model"])))
    jl.close(); print(len(twelve), "twelve-electrode logs; U-Net reconstructions written; running classical inversion ...", flush=True)
    with Pool(min(4, os.cpu_count() or 2)) as pool: res = pool.map(cls_work, [(rc, rh, kp) for _, rc, rh, kp in twelve], chunksize=1)
    for (st, *_), fld in zip(twelve, res): np.save(os.path.join(OUTD, "out", f"{st}_classical.npy"), fld.astype(np.float32))
    print("done. Now: cd ..\\real_log_analysis  and  python ds_analysis.py")
