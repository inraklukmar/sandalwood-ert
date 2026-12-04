"""C1. Engineered-feature gradient boosting (XGBoost, LightGBM if installed) on features of the 108 resistivities.
Feature sets: 'all' (level + shape) and 'shape' (level-free, plus trunk radius).
Trained on the 1600 simulated stems, tested on (a) the 80 simulated test stems, (b) the 46 real logs zero-shot,
and (c) the real logs with leave-one-out training (as in B_real). Needs real_inputs.npz and the B1/B_real outputs.
Install once:  pip install xgboost lightgbm      (falls back to scikit-learn gradient boosting if missing)."""
import json, time
from features_mst import *
from sklearn.ensemble import HistGradientBoostingRegressor
MK = {}
try:
    from xgboost import XGBRegressor
    MK["xgb"] = lambda small=False: XGBRegressor(n_estimators=150 if small else 500, max_depth=2 if small else 3, learning_rate=0.05,
                                                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2, random_state=0, verbosity=0)
except Exception as e: print("xgboost not available:", e)
try:
    from lightgbm import LGBMRegressor
    MK["lgbm"] = lambda small=False: LGBMRegressor(n_estimators=150 if small else 500, max_depth=2 if small else 4, learning_rate=0.05, num_leaves=4 if small else 15,
                                                    min_child_samples=5 if small else 20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1)
except Exception as e: print("lightgbm not available:", e)
if not MK: MK["hgb"] = lambda small=False: HistGradientBoostingRegressor(max_iter=150 if small else 300, learning_rate=0.05, max_depth=2 if small else None, random_state=0)
FSETS = {"all": cols(ALL), "shape": cols(SHAPE)}

tr = np.load("sw_train.npz"); te = np.load("sw_test.npz")
Ftr = features(tr["rhoa"], None, tr["r_trunk"]); Fte = features(te["rhoa"], None, te["r_trunk"])
ytr = tr["r_hw"].astype(float); rt_te = te["r_trunk"].astype(float); gt_te = 2 * te["r_hw"].astype(float)
Rl = np.load("real_inputs.npz", allow_pickle=True); ix = np.where(Rl["ne"] == 12)[0]
r = Rl["r_cm"][ix].astype(float); hw = Rl["hw"][ix].astype(float); rhoa = Rl["rhoa"][ix].astype(float); keep = Rl["keep"][ix]
Fre = features(rhoa, keep, r); n = len(ix)
print(f"{n} real logs; features finite: train {np.isfinite(Ftr).all()}, test {np.isfinite(Fte).all()}, real {np.isfinite(Fre).all()}")
B1 = np.load(os.path.join(OUT, "B1_predictions.npz")); BR = np.load(os.path.join(OUT, "B_real_predictions.npz"), allow_pickle=True)
assert np.allclose(B1["gt"], gt_te) and np.allclose(BR["gt"], hw), "B1/B_real prediction files do not match these test sets"
dia = lambda p, rt: 2 * np.clip(p, 0, 0.95 * rt)
P_sim, P_zs, P_loo, imp = {}, {}, {}, {}
for mk, ctor in MK.items():
    for fs, c in FSETS.items():
        t = time.time(); m = ctor().fit(Ftr[:, c], ytr); tag = f"{mk}_{fs}"
        P_sim[tag] = dia(m.predict(Fte[:, c]), rt_te); P_zs[tag] = dia(m.predict(Fre[:, c]), r)
        if hasattr(m, "feature_importances_"): imp[tag] = {ALL[j]: float(v) for j, v in zip(c, m.feature_importances_)}
        pl = np.zeros(n)
        for i in range(n):
            k = np.ones(n, bool); k[i] = False
            pl[i] = ctor(small=True).fit(Fre[k][:, c], hw[k] / 2).predict(Fre[i:i + 1][:, c])[0]
        P_loo[tag] = dia(pl, r); print(f"{tag}: done {time.time()-t:.0f}s", flush=True)
R = {"sim": {k: summarize(v, gt_te) for k, v in P_sim.items()}, "real_zeroshot": {k: summarize(v, hw) for k, v in P_zs.items()},
     "real_LOO": {k: summarize(v, hw) for k, v in P_loo.items()}, "importance": imp, "paired": {}}
R["sim"]["unet"] = summarize(B1["unet"], gt_te); R["real_zeroshot"]["unet"] = summarize(BR["unet"], hw)
R["real_LOO"]["trunk_only"] = summarize(BR["trunk_only_LOO"], hw)
for k in P_sim:
    R["paired"][f"sim_{k}_vs_unet"] = paired(P_sim[k] - gt_te, B1["unet"] - gt_te)
    R["paired"][f"real_zeroshot_{k}_vs_unet"] = paired(P_zs[k] - hw, BR["unet"] - hw)
    R["paired"][f"real_LOO_{k}_vs_trunkonly"] = paired(P_loo[k] - hw, BR["trunk_only_LOO"] - hw)
json.dump(R, open(os.path.join(OUT, "C1_features_xgb.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "C1_predictions.npz"), gt_sim=gt_te, gt_real=hw, **{f"sim_{k}": v for k, v in P_sim.items()},
         **{f"zs_{k}": v for k, v in P_zs.items()}, **{f"loo_{k}": v for k, v in P_loo.items()})
print(f"\n{'':18s}{'SIM all-stem MAE':>18s}{'REAL zero-shot all':>20s}{'REAL LOO all':>14s}   (cm; lower is better)")
for k in P_sim: print(f"{k:18s}{R['sim'][k]['mae_all']:18.2f}{R['real_zeroshot'][k]['mae_all']:20.2f}{R['real_LOO'][k]['mae_all']:14.2f}")
print(f"{'U-Net':18s}{R['sim']['unet']['mae_all']:18.2f}{R['real_zeroshot']['unet']['mae_all']:20.2f}")
print(f"{'trunk-only LOO':18s}{'':18s}{'':20s}{R['real_LOO']['trunk_only']['mae_all']:14.2f}")
print("\npaired (mean abs-error difference, method minus comparator; negative = method better):")
for k, v in R["paired"].items(): print(f"  {k:48s} {v['mean_diff']:+.2f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] p={v['wilcoxon_p']:.3g}")
for tag, d in imp.items(): print(tag, "top features:", sorted(d.items(), key=lambda kv: -kv[1])[:4])
