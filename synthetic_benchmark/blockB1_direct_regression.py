"""B1. Is the image needed? Direct regression from the 108 apparent resistivities (no image) vs U-Net and classical.
Trained on the 1600 synthetic stems, tested on the same 80 test stems. Diameter = 2 x heartwood radius (cm)."""
import json, numpy as np
from common_mst import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
tr = np.load("sw_train.npz"); te = np.load("sw_test.npz")
check_pseudo(te)
Xtr, Xte = np.log(tr["rhoa"]), np.log(te["rhoa"]); ytr = tr["r_hw"].astype(float)
rt_tr, rt_te = tr["r_trunk"].astype(float), te["r_trunk"].astype(float); gt_d = 2 * te["r_hw"].astype(float)
def with_rt(X, rt): return np.column_stack([X, np.log(rt)])
MODELS = {
 "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
 "gbm": lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
 "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=800, random_state=0)),
}
P = {}   # name -> predicted diameter (cm)
P["constant_mean"] = np.full(len(gt_d), 2 * ytr.mean())
lr = LinearRegression().fit(rt_tr[:, None], ytr); P["trunk_radius_only"] = 2 * np.clip(lr.predict(rt_te[:, None]), 0, 0.95 * rt_te)
for nm, mk in MODELS.items():
    m = mk().fit(Xtr, ytr); P[f"direct_{nm}_rhoa"] = 2 * np.clip(m.predict(Xte), 0, 11)
    m = mk().fit(with_rt(Xtr, rt_tr), ytr); P[f"direct_{nm}_rhoa+trunk"] = 2 * np.clip(m.predict(with_rt(Xte, rt_te)), 0, 0.95 * rt_te)
U = load_model("sw_unet.pt"); P["unet"] = diams(predict(U, te["pseudo_img"]), rt_te)
P["classical_K6"] = diams(np.load("cls_sw_r6.npy"), rt_te)
R = {k: summarize(v, gt_d) for k, v in P.items()}
best = min([k for k in P if k.startswith("direct_")], key=lambda k: R[k]["mae_present"])
R["_best_direct"] = best
R["_paired_unet_minus_bestdirect"] = paired(P["unet"] - gt_d, P[best] - gt_d)
R["_paired_unet_minus_classical"] = paired(P["unet"] - gt_d, P["classical_K6"] - gt_d)
R["_paired_unet_minus_trunkonly"] = paired(P["unet"] - gt_d, P["trunk_radius_only"] - gt_d)
json.dump(R, open(os.path.join(OUT, "B1_direct_regression.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "B1_predictions.npz"), gt=gt_d, **P)
print(f"{'method':32s} MAE_present  bias   RMSE   sens  spec")
for k, v in P.items():
    s = R[k]; print(f"{k:32s} {s['mae_present']:.2f} {s['mae_present_ci']}  {s['bias_present']:+.2f}  {s['rmse_present']:.2f}  {s['sens']:.2f}  {s['spec']:.2f}")
print("best direct:", best); print(json.dumps({k: R[k] for k in R if k.startswith('_paired')}, indent=1))
