"""Real-log side of Block B: U-Net, classical K=6, and direct regression (zero-shot from simulation, and trained on the real logs
with leave-one-out) on the 46 twelve-electrode logs. Needs real_inputs.npz (run realbuild.py first)."""
import json, time, numpy as np
from multiprocessing import Pool
from common_mst import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

def cls_work(a):
    rt, rhoa, keep = a; rr, rad = invert_lm_sub(rt, rhoa, keep, 6); return ci.rasterize_rings(rr, rad, rt)

if __name__ == "__main__":
    Rl = np.load("real_inputs.npz", allow_pickle=True); ok = Rl["ne"] == 12; ix = np.where(ok)[0]
    stamp, status, gt_d, r = Rl["stamp"][ix], Rl["status"][ix], Rl["hw"][ix].astype(float), Rl["r_cm"][ix].astype(float)
    rhoa, keep = Rl["rhoa"][ix].astype(float), Rl["keep"][ix]; n = len(ix)
    print(f"{n} logs ({(gt_d>0).sum()} with heartwood, {(gt_d==0).sum()} without)")
    tr = np.load("sw_train.npz"); Xtr = np.log(tr["rhoa"]); ytr = tr["r_hw"].astype(float); rt_tr = tr["r_trunk"].astype(float)
    LR = np.where(keep, np.log(np.where(keep, rhoa, 1.0)), np.nan); LR = np.where(np.isnan(LR), np.nanmean(LR, 1, keepdims=True), LR)
    print(f"domain gap: median real rhoa {np.nanmedian(rhoa):.0f} ohm.m vs training median {np.median(tr['rhoa']):.0f}; "
          f"share of real log-rhoa values outside the training min-max: {np.mean((LR < Xtr.min()) | (LR > Xtr.max())):.3f}")
    P = {}
    U = load_model("sw_unet.pt"); imgs = np.array([pseudo_sub(r[i], rhoa[i], keep[i]) for i in range(n)]); ru = predict(U, imgs)
    P["unet"] = diams(ru, r); print("U-Net done", flush=True)
    t = time.time()
    with Pool(min(4, os.cpu_count() or 2)) as pool: rc = pool.map(cls_work, [(r[i], rhoa[i], keep[i]) for i in range(n)], chunksize=1)
    P["classical_K6"] = diams(np.array(rc), r); print(f"classical done {time.time()-t:.0f}s", flush=True)
    # trunk-only line, leave-one-out, fitted on logs with heartwood (as in the paper)
    pres = gt_d > 0; tl = np.zeros(n)
    for i in range(n):
        m = pres.copy(); m[i] = False; f = LinearRegression().fit(r[m][:, None], gt_d[m]); tl[i] = max(0.0, f.predict(r[i:i+1, None])[0])
    P["trunk_only_LOO"] = tl
    MODELS = {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
              "gbm": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
              "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=800, random_state=0))}
    for nm, mk in MODELS.items():       # zero-shot: trained on simulation only
        P[f"direct_{nm}_rhoa_zeroshot"] = 2 * np.clip(mk().fit(Xtr, ytr / 1).predict(LR), 0, 0.95 * r)
        P[f"direct_{nm}_rhoa+trunk_zeroshot"] = 2 * np.clip(mk().fit(np.column_stack([Xtr, np.log(rt_tr)]), ytr).predict(np.column_stack([LR, np.log(r)])), 0, 0.95 * r)
    for nm in ["ridge", "gbm"]:         # trained on the real logs, leave-one-out
        for tag, F in [("rhoa", LR), ("rhoa+trunk", np.column_stack([LR, np.log(r)]))]:
            pr = np.zeros(n)
            for i in range(n):
                m = np.ones(n, bool); m[i] = False; pr[i] = MODELS[nm]().fit(F[m], gt_d[m] / 2).predict(F[i:i+1])[0]
            P[f"direct_{nm}_{tag}_realLOO"] = 2 * np.clip(pr, 0, 0.95 * r)
    R = {k: summarize(v, gt_d) for k, v in P.items()}
    R["_paired_unet_vs_classical"] = paired(P["unet"] - gt_d, P["classical_K6"] - gt_d)
    R["_paired_unet_vs_trunkonly"] = paired(P["unet"] - gt_d, P["trunk_only_LOO"] - gt_d)
    json.dump(R, open(os.path.join(OUT, "B_real_logs.json"), "w"), indent=1); np.savez(os.path.join(OUT, "B_real_predictions.npz"), stamp=stamp, gt=gt_d, r=r, **P)
    print(f"{'method':34s} MAE_pres  MAE_all  bias   RMSE   LoA            sens  spec")
    for k in P:
        s = R[k]; print(f"{k:34s} {s['mae_present']:.2f}     {s['mae_all']:.2f}    {s['bias_present']:+.2f}  {s['rmse_present']:.2f}  [{s['loa_lo']:+.1f},{s['loa_hi']:+.1f}]  {s['sens']:.2f}  {s['spec']:.2f}")
    print(json.dumps({k: R[k] for k in R if k.startswith('_')}, indent=1))
