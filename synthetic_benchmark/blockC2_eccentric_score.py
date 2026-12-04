"""C2b. Score the released U-Net, the classical K=6 ring inversion and the direct regressors (all trained on the CONCENTRIC simulated stems,
no retraining) on the stems from gen_eccentric.py.  Needs sw_ecc.npz (run gen_eccentric.py first) and sw_train.npz.
Reports, per group: diameter MAE and bias, detection rate, and for the two image methods the Dice overlap with the true heartwood and
the error of the heartwood centre.  Two extraction rules: 'pith' (the paper's rule: group containing the centre) and 'largest' (largest group)."""
import json, time
from multiprocessing import Pool
from features_mst import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

def extract(f, r_cm, mode):
    """Same as common_mst.equal_area_diam, but also returns the region mask and its centroid (cm, x/y as in the ground-truth raster)."""
    valid = INSIDE & np.isfinite(f) & (f > 0); none = (0.0, np.zeros((64, 64), bool), (np.nan, np.nan))
    if valid.sum() < 50: return none
    x = np.log(f); th = threshold_otsu(x[valid]); m = valid & (x > th); lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0: return none
    if mode == "pith": l = lab[31:33, 31:33].max()
    else: l = 1 + int(np.argmax(np.bincount(lab[lab > 0]).tolist()[1:]))
    if l == 0: return none
    reg = lab == l; px = 2 * r_cm / 63; lin = np.linspace(-r_cm, r_cm, 64); yy, xx = np.nonzero(reg)
    return float(2 * np.sqrt(reg.sum() * px * px / np.pi)), reg, (float(lin[xx].mean()), float(lin[yy].mean()))

def dice(a, b): return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
def cls_work(a):
    rt, rhoa = a; rr, rad = invert_lm_sub(rt, rhoa, np.ones(108, bool), 6); return ci.rasterize_rings(rr, rad, rt)

if __name__ == "__main__":
    E = np.load("sw_ecc.npz"); tr = np.load("sw_train.npz"); G = E["group"]; groups = list(dict.fromkeys(G.tolist()))
    rt = E["r_trunk"].astype(float); gt = E["gt_d"].astype(float); n = len(gt); print(n, "stems;", {g: int((G == g).sum()) for g in groups})
    U = load_model("sw_unet.pt"); ru = predict(U, E["pseudo_img"]); t = time.time()
    with Pool(min(4, os.cpu_count() or 2)) as pool: rc = np.array(pool.map(cls_work, [(rt[i], E["rhoa"][i].astype(float)) for i in range(n)], chunksize=1))
    print(f"classical done {time.time()-t:.0f}s", flush=True)
    IMG = {"unet": ru, "classical_K6": rc}; D = {}; DET = {}; DICE = {}; CERR = {}
    for nm, rec in IMG.items():
        for mode in ["pith", "largest"]:
            ex = [extract(rec[i], rt[i], mode) for i in range(n)]; k = f"{nm}|{mode}"
            D[k] = np.array([e[0] for e in ex]); DICE[k] = np.array([dice(e[1], E["hw_mask"][i]) for i, e in enumerate(ex)])
            CERR[k] = np.array([np.hypot(e[2][0] - E["cx"][i], e[2][1] - E["cy"][i]) if e[0] > 0 else np.nan for i, e in enumerate(ex)])
    ytr = tr["r_hw"].astype(float); Xtr = np.log(tr["rhoa"]); Xe = np.log(E["rhoa"]); rtt = tr["r_trunk"].astype(float)
    MODELS = {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
              "gbm": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
              "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=800, random_state=0))}
    for nm, mk in MODELS.items():
        D[f"direct_{nm}+trunk"] = 2 * np.clip(mk().fit(np.column_stack([Xtr, np.log(rtt)]), ytr).predict(np.column_stack([Xe, np.log(rt)])), 0, 0.95 * rt)
    try:
        from xgboost import XGBRegressor
        Ftr = features(tr["rhoa"], None, rtt); Fe = features(E["rhoa"], None, rt)
        m = XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0).fit(Ftr, ytr)
        D["xgb_features_all"] = 2 * np.clip(m.predict(Fe), 0, 0.95 * rt)
        m = XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0).fit(Ftr[:, cols(SHAPE)], ytr)
        D["xgb_features_shape"] = 2 * np.clip(m.predict(Fe[:, cols(SHAPE)]), 0, 0.95 * rt)
    except Exception as e: print("xgboost skipped:", e)
    R = {}
    for g in groups:
        s = G == g; R[g] = {}
        for k, v in D.items():
            e = v[s] - gt[s]; R[g][k] = dict(mae=float(np.abs(e).mean()), bias=float(e.mean()), mae_sd_err=float(np.abs(e).std(ddof=1) / np.sqrt(s.sum())), detected=float((v[s] > 1).mean()))
            if k in DICE: R[g][k].update(dice=float(DICE[k][s].mean()), centre_err_cm=float(np.nanmean(CERR[k][s])) if np.isfinite(CERR[k][s]).any() else None)
    json.dump(dict(per_group=R, n_per_group={g: int((G == g).sum()) for g in groups}), open(os.path.join(OUT, "C2_eccentric.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, "C2_predictions.npz"), group=G, gt=gt, off_cm=E["off_cm"], **{k.replace("|", "_"): v for k, v in D.items()},
             **{"dice_" + k.replace("|", "_"): v for k, v in DICE.items()})
    print(f"\nDiameter MAE (cm) [bias]; image methods also Dice. Groups: " + ", ".join(groups))
    for k in D:
        print(f"{k:26s}" + "".join(f"  {R[g][k]['mae']:5.2f} [{R[g][k]['bias']:+.2f}]" + (f" D={R[g][k]['dice']:.2f}" if 'dice' in R[g][k] else "          ") for g in groups))
    print("\nDetection rate (diameter > 1 cm; all stems have heartwood):")
    for k in D: print(f"{k:26s}" + "".join(f"  {R[g][k]['detected']:.2f}" for g in groups))
    print("\nCentre error (cm) of the extracted heartwood, image methods:")
    for k in DICE: print(f"{k:26s}" + "".join(f"  {R[g][k]['centre_err_cm']:.2f}" if R[g][k]['centre_err_cm'] is not None else "   -  " for g in groups))
