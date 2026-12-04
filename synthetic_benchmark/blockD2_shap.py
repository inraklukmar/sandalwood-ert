"""D2. What do the boosting models use?  SHAP and feature-importance analysis of XGBoost (and LightGBM if installed) trained on the 17 engineered features
of the 1600 simulated stems.  Answers: how much of the prediction comes from trunk size (log_rt) and how much from ERT-derived features, in simulation and on the
real logs, and whether ERT features carry information beyond trunk size.
Needs:  pip install shap     Needs real_inputs.npz and sw_train.npz / sw_test.npz.   Outputs: blockB_results/D2_shap.json, D2_shap_bar.png, D2_shap_beeswarm.png
Run from synthetic_benchmark:   python blockD2_shap.py        (about 3-5 minutes)"""
import json
import shap, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from features_mst import *
from blockD_common import make_xgb
tr = np.load("sw_train.npz"); te = np.load("sw_test.npz"); Rl = np.load("real_inputs.npz", allow_pickle=True); ix = np.where(Rl["ne"] == 12)[0]
hw = Rl["hw"][ix].astype(float); r = Rl["r_cm"][ix].astype(float); rhoa_r = Rl["rhoa"][ix].astype(float); keep_r = Rl["keep"][ix]
rt_tr, rt_te = tr["r_trunk"].astype(float), te["r_trunk"].astype(float); ytr = tr["r_hw"].astype(float); gt_te = 2 * te["r_hw"].astype(float)
Ftr, Fte, Fre = features(tr["rhoa"], None, rt_tr), features(te["rhoa"], None, rt_te), features(rhoa_r, keep_r, r)
NOTRUNK = [k for k in ALL if k != "log_rt"]; GROUP = {k: ("trunk size" if k == "log_rt" else "overall level" if k in LEVEL else "shape of pattern") for k in ALL}
R = {}
def mae(p, g): return float(np.abs(p - g).mean())
models = {"xgb": lambda: make_xgb()}
try:
    from lightgbm import LGBMRegressor
    models["lgbm"] = lambda: LGBMRegressor(n_estimators=500, max_depth=4, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1)
except Exception as e: print("lightgbm not installed, skipped:", e)
for nm, mk in models.items():
    m = mk().fit(Ftr, ytr); out = {}
    P_te = 2 * np.clip(m.predict(Fte), 0, 0.95 * rt_te); P_re = 2 * np.clip(m.predict(Fre), 0, 0.95 * r)
    out["mae_sim_test"], out["mae_real_all"] = mae(P_te, gt_te), mae(P_re, hw)
    ex = shap.TreeExplainer(m); sv = {"sim_test": ex.shap_values(Fte), "real": ex.shap_values(Fre)}
    out["mean_abs_shap_cm_radius"] = {}
    for tag, S in sv.items():
        a = np.abs(S).mean(0); tot = a.sum(); out["mean_abs_shap_cm_radius"][tag] = {k: float(a[j]) for j, k in enumerate(ALL)}
        grp = {}
        for j, k in enumerate(ALL): grp[GROUP[k]] = grp.get(GROUP[k], 0.0) + float(a[j] / tot)
        out[f"share_by_group_{tag}"] = grp
        print(f"[{nm}] {tag:9s} share of total |SHAP|: " + ", ".join(f"{g} {s:.0%}" for g, s in grp.items()))
    top = sorted(out["mean_abs_shap_cm_radius"]["sim_test"].items(), key=lambda kv: -kv[1])[:6]; print(f"[{nm}] top features (simulated test, mean |SHAP| in cm of radius):", ", ".join(f"{k} {v:.2f}" for k, v in top))
    # model without trunk size: does the ERT signal alone carry the information?
    m2 = mk().fit(Ftr[:, cols(NOTRUNK)], ytr); c = cols(NOTRUNK)
    out["no_trunk_feature"] = dict(mae_sim_test=mae(2 * np.clip(m2.predict(Fte[:, c]), 0, 11), gt_te), mae_real_all=mae(2 * np.clip(m2.predict(Fre[:, c]), 0, 11), hw))
    # information beyond trunk size: predict the residual of the trunk-only line from ERT features alone
    A = np.column_stack([np.ones(len(rt_tr)), rt_tr]); coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
    res_tr = ytr - A @ coef; res_te = te["r_hw"].astype(float) - (coef[0] + coef[1] * rt_te)
    m3 = mk().fit(Ftr[:, c], res_tr); pr = m3.predict(Fte[:, c]); r2 = 1 - ((res_te - pr) ** 2).sum() / ((res_te - res_te.mean()) ** 2).sum()
    out["residual_beyond_trunk_line"] = dict(R2_sim_test=float(r2), corr_sim_test=float(np.corrcoef(res_te, pr)[0, 1]), n_test=int(len(res_te)))
    print(f"[{nm}] MAE sim/real  all features {out['mae_sim_test']:.2f}/{out['mae_real_all']:.2f} cm;  without log_rt {out['no_trunk_feature']['mae_sim_test']:.2f}/{out['no_trunk_feature']['mae_real_all']:.2f} cm")
    print(f"[{nm}] ERT features predict the residual of the trunk-only line in simulation: R2 = {r2:.2f}, r = {out['residual_beyond_trunk_line']['corr_sim_test']:.2f}")
    R[nm] = out
    if nm == "xgb":
        fig, ax = plt.subplots(figsize=(6.4, 4.6)); order = np.argsort([out["mean_abs_shap_cm_radius"]["sim_test"][k] for k in ALL]); y = np.arange(len(ALL))
        ax.barh(y - 0.2, [out["mean_abs_shap_cm_radius"]["sim_test"][ALL[j]] for j in order], 0.4, label="simulated test (80 stems)", color="#4C72B0")
        ax.barh(y + 0.2, [out["mean_abs_shap_cm_radius"]["real"][ALL[j]] for j in order], 0.4, label=f"real logs ({len(hw)})", color="#DD8452")
        ax.set_yticks(y); ax.set_yticklabels([ALL[j] for j in order]); ax.set_xlabel("mean |SHAP value| (cm of heartwood radius)"); ax.legend(frameon=False); fig.tight_layout()
        fig.savefig(os.path.join(OUT, "D2_shap_bar.png"), dpi=200); plt.close(fig)
        plt.figure(); shap.summary_plot(sv["sim_test"], Fte, feature_names=ALL, show=False, max_display=12); plt.gcf().set_size_inches(6.4, 4.6); plt.tight_layout()
        plt.savefig(os.path.join(OUT, "D2_shap_beeswarm.png"), dpi=200); plt.close()
json.dump(R, open(os.path.join(OUT, "D2_shap.json"), "w"), indent=1); print("saved D2_shap.json and two PNGs")
