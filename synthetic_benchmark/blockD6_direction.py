"""D6. Can the images do something a diameter-only or feature model cannot?  Uses the U-Nets already trained by blockD4_realism.py (V0_base, V6_all_rand; 3 seeds) - no training.
 (a) Direction: for stems whose heartwood is >= 1 cm off-centre, the angle between the U-Net's estimated centre direction and the true one.
     Chance (random direction) is a median error of 90 deg and 50 % of stems within 45 deg; a permutation test gives the null.  A diameter or feature model has no direction at all.
 (b) Size-controlled off-centre detection: AUC for 'offset >= 1 cm' inside tertiles of the TRUE diameter (small heartwood leaves more room to be off-centre,
     so diameter alone separates the groups), and their pair-weighted average, for the U-Net offset and the XGBoost offset regressor.
Run from synthetic_benchmark after blockD4_realism.py:   python blockD6_direction.py        (about 3 minutes)"""
import json
from sklearn.metrics import roc_auc_score
from blockD_common import *
SEEDS = [0, 1, 2]; OFF_THR = 1.0
E = np.load("sw_ecc.npz"); G = E["group"]; rt_e = E["r_trunk"].astype(float); gt_e = E["gt_d"].astype(float); off = E["off_cm"].astype(float); n = len(gt_e)
tx, ty = E["cx"].astype(float), E["cy"].astype(float); pos = off >= OFF_THR; rng = np.random.default_rng(0)
def est_centres(v):
    ms = [load_model(os.path.join(MD, f"D4_{v}_seed{s}.pt")) for s in SEEDS]
    ens = np.exp(np.mean([np.log(np.clip(predict(m, E["pseudo_img"]), 1e-6, None)) for m in ms], 0)); ex = [extract(ens[i], rt_e[i], "largest") for i in range(n)]
    return np.array([e[0] for e in ex]), np.array([e[2][0] for e in ex]), np.array([e[2][1] for e in ex])
def wrap_deg(a): return np.abs((a + 180) % 360 - 180)
R = {"n_offcentre": int(pos.sum())}; OFFS = {}
for v in ["V0_base", "V6_all_rand"]:
    d, cx, cy = est_centres(v); ok = pos & (d > 0) & np.isfinite(cx) & (np.hypot(cx, cy) > 1e-6); OFFS[v] = np.where(d > 0, np.hypot(cx, cy), 0.0)
    ang = wrap_deg(np.degrees(np.arctan2(cy, cx) - np.arctan2(ty, tx)))[ok]; true_ang = np.degrees(np.arctan2(ty, tx))[ok]; est_ang = np.degrees(np.arctan2(cy, cx))[ok]
    med = float(np.median(ang)); bs = [np.median(ang[rng.integers(0, len(ang), len(ang))]) for _ in range(2000)]
    null = [np.median(wrap_deg(est_ang - rng.permutation(true_ang))) for _ in range(2000)]
    by = {g: dict(n=int(((G == g) & ok).sum()), median_err_deg=float(np.median(wrap_deg(np.degrees(np.arctan2(cy, cx) - np.arctan2(ty, tx)))[(G == g) & ok]))) for g in dict.fromkeys(G.tolist()) if ((G == g) & ok).sum() > 0}
    R[f"direction_{v}"] = dict(n=int(ok.sum()), median_err_deg=med, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], mean_err_deg=float(ang.mean()), frac_within_45=float((ang <= 45).mean()),
                               frac_within_90=float((ang <= 90).mean()), null_median_err_deg=float(np.mean(null)), p_perm=float((np.sum(np.array(null) <= med) + 1) / (len(null) + 1)), by_group=by)
    r = R[f"direction_{v}"]; print(f"[{v}] direction error over {r['n']} off-centre stems: median {med:.0f} deg (95% CI {r['ci95'][0]:.0f}-{r['ci95'][1]:.0f}); within 45 deg: {r['frac_within_45']:.0%} (chance 50%); permutation null median {r['null_median_err_deg']:.0f} deg, p = {r['p_perm']:.3f}")
    print("   by group:", {g: f"{x['median_err_deg']:.0f} deg (n={x['n']})" for g, x in by.items()})
# ---- XGBoost offset regressor (same recipe as D5)
d6 = load_gen("rg_all.npz"); rt6 = d6["r_trunk"].astype(float); Xr, _ = augment(d6["rhoa_clean"].astype(float), np.random.default_rng(77), contact=True, level=True, wide=True)
F6 = features(Xr, None, rt6); Fe = features(E["rhoa"], None, rt_e); OFFS["xgb_offset"] = np.clip(make_xgb().fit(F6, d6["off_cm"].astype(float)).predict(Fe), 0, None)
# ---- (b) size-controlled AUC
edges = np.quantile(gt_e, [1 / 3, 2 / 3]); band = np.digitize(gt_e, edges); names = ["small heartwood", "medium", "large heartwood"]
def strat_auc(score, idx=None):
    idx = np.arange(n) if idx is None else idx; num = den = 0.0; per = []
    for b in range(3):
        s = idx[band[idx] == b]; npz_, nng = int(pos[s].sum()), int((~pos[s]).sum())
        if npz_ >= 3 and nng >= 3: a = roc_auc_score(pos[s], score[s]); w = npz_ * nng; num += a * w; den += w; per.append(a)
        else: per.append(None)
    return (num / den if den else np.nan), per
R["size_controlled_auc"] = {"band_edges_true_diameter_cm": [float(x) for x in edges], "bands": {}}
for b in range(3): R["size_controlled_auc"]["bands"][names[b]] = dict(n=int((band == b).sum()), n_offcentre=int(pos[band == b].sum()))
print(f"\nOff-centre stems per diameter band (true diameter edges {edges[0]:.1f}, {edges[1]:.1f} cm):", {k: f"{v['n_offcentre']}/{v['n']}" for k, v in R["size_controlled_auc"]["bands"].items()})
print(f"{'score':26s}{'overall AUC':>12s}{'size-controlled AUC (95% CI)':>34s}   per band (small / medium / large)")
for k, sc in OFFS.items():
    ov = roc_auc_score(pos, sc); w, per = strat_auc(sc); bs = []
    for _ in range(1000):
        i = rng.integers(0, n, n)
        if pos[i].any() and (~pos[i]).any(): bs.append(strat_auc(sc, i)[0])
    bs = [x for x in bs if np.isfinite(x)]; ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    R["size_controlled_auc"][k] = dict(overall=float(ov), weighted=float(w), ci95=ci, per_band=per)
    print(f"{k:26s}{ov:12.2f}{w:19.2f}  [{ci[0]:.2f}, {ci[1]:.2f}]   " + " / ".join("n/a" if p is None else f"{p:.2f}" for p in per))
json.dump(R, open(os.path.join(OUT, "D6_direction.json"), "w"), indent=1); print("\nsaved D6_direction.json")
