"""D5. Do images add something that diameter-only models cannot?  Uses the U-Nets trained in blockD4_realism.py (V0_base, V6_all_rand; 3 seeds each) and XGBoost.
 (a) Off-centre heartwood: score each stem for 'heartwood centre is far from the trunk centre' (true offset >= 1 cm).  Scores: offset of the U-Net's extracted region,
     an XGBoost regressor trained to predict the offset from the features, and the predicted diameter itself (a diameter-only model carries no position).  AUC with bootstrap CI.
 (b) Centre error (cm) of the U-Net region against the true heartwood centre.
 (c) Same diameter, different image: pairs of stems (centred vs 60 % off-centre) with nearly equal true and XGBoost-predicted diameters - figure D5_pairs.png.
 (d) Uncertainty: per-pixel spread of the log field over the 3 seeds; does the mean spread track the diameter error (Spearman, AUC for errors > 1.5 cm)?  figure D5_uncertainty.png
Run from synthetic_benchmark after blockD4_realism.py:   python blockD5_localisation.py        (about 10 minutes)"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from blockD_common import *
SEEDS = [0, 1, 2]; OFF_THR = 1.0
E = np.load("sw_ecc.npz"); G = E["group"]; rt_e = E["r_trunk"].astype(float); gt_e = E["gt_d"].astype(float); off = E["off_cm"].astype(float); n = len(gt_e)
Rr = load_real(); hw = Rr["hw"]
def models_of(v): return [load_model(os.path.join(MD, f"D4_{v}_seed{s}.pt")) for s in SEEDS]
M = {"V0_base": models_of("V0_base"), "V6_all_rand": models_of("V6_all_rand")}
def fields(ms, imgs): return np.array([np.log(np.clip(predict(m, imgs), 1e-6, None)) for m in ms])      # (seeds, n, 64, 64) log fields
FL = {v: fields(ms, E["pseudo_img"]) for v, ms in M.items()}
def region_stats(logf):
    ens = np.exp(logf.mean(0)); ex = [extract(ens[i], rt_e[i], "largest") for i in range(n)]
    d = np.array([e[0] for e in ex]); cx = np.array([e[2][0] for e in ex]); cy = np.array([e[2][1] for e in ex]); return d, cx, cy, ens
R = {}; SC = {}
for v in M:
    d, cx, cy, ens = region_stats(FL[v]); ok = d > 0
    cerr = np.where(ok, np.hypot(cx - E["cx"], cy - E["cy"]), np.nan); SC[f"unet_{v}_offset"] = np.where(ok, np.hypot(cx, cy), 0.0)
    R[f"unet_{v}"] = dict(centre_err_cm_by_group={g: float(np.nanmean(cerr[G == g])) for g in dict.fromkeys(G.tolist())}, spearman_offset=float(stats.spearmanr(SC[f"unet_{v}_offset"], off)[0]),
                          diam_mae_by_group={g: float(np.abs(d[G == g] - gt_e[G == g]).mean()) for g in dict.fromkeys(G.tolist())})
# ---- XGBoost on features: diameter model and offset regressor, trained on the realistic randomised pool (no new FEM)
d6 = load_gen("rg_all.npz"); rt6 = d6["r_trunk"].astype(float); rng = np.random.default_rng(77); Xr, _ = augment(d6["rhoa_clean"].astype(float), rng, contact=True, level=True, wide=True)
F6 = features(Xr, None, rt6); Fe = features(E["rhoa"], None, rt_e)
xd = make_xgb().fit(F6, d6["r_hw"].astype(float)); xo = make_xgb().fit(F6, d6["off_cm"].astype(float))
D_x = 2 * np.clip(xd.predict(Fe), 0, 0.95 * rt_e); SC["xgb_offset"] = np.clip(xo.predict(Fe), 0, None); SC["xgb_diameter_only"] = D_x
R["xgb"] = dict(diam_mae_by_group={g: float(np.abs(D_x[G == g] - gt_e[G == g]).mean()) for g in dict.fromkeys(G.tolist())}, spearman_offset=float(stats.spearmanr(SC["xgb_offset"], off)[0]))
# ---- (a) AUC for off-centre detection
pos = off >= OFF_THR; print(f"off-centre stems (offset >= {OFF_THR} cm): {int(pos.sum())} of {n}")
def auc_ci(s):
    a = roc_auc_score(pos, s); rng = np.random.default_rng(0); b = []
    for _ in range(1000):
        i = rng.integers(0, n, n)
        if pos[i].any() and (~pos[i]).any(): b.append(roc_auc_score(pos[i], s[i]))
    return float(a), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
R["auc_offcentre"] = {k: dict(zip(["auc", "ci95"], auc_ci(v))) for k, v in SC.items()}
print("\nAUC for detecting off-centre heartwood (offset >= 1 cm), 0.5 = no information:")
for k, v in R["auc_offcentre"].items(): print(f"  {k:28s} {v['auc']:.2f}  [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
print("\nCentre error of the U-Net region (cm), by group:"); [print(f"  {k:12s}", {g: round(x, 2) for g, x in v["centre_err_cm_by_group"].items()}) for k, v in R.items() if k.startswith("unet_")]
# ---- (c) same diameter, different image
d6u, cx6, cy6, ens6 = region_stats(FL["V6_all_rand"]); ia, ib = np.where(G == "centred")[0], np.where(G == "offset60")[0]
cost = np.abs(gt_e[ia][:, None] - gt_e[ib][None]) + np.abs(D_x[ia][:, None] - D_x[ib][None]) + 0.5 * np.abs(rt_e[ia][:, None] - rt_e[ib][None]); used_a, used_b, pairs = set(), set(), []
for flat in np.argsort(cost, axis=None):
    a, b = np.unravel_index(flat, cost.shape)
    if a in used_a or b in used_b: continue
    pairs.append((ia[a], ib[b])); used_a.add(a); used_b.add(b)
    if len(pairs) == 3: break
R["pairs"] = [dict(centred=int(a), offset60=int(b), true_d=[float(gt_e[a]), float(gt_e[b])], xgb_d=[float(D_x[a]), float(D_x[b])], unet_d=[float(d6u[a]), float(d6u[b])], true_offset_cm=[float(off[a]), float(off[b])],
              unet_offset_cm=[float(np.hypot(cx6[a], cy6[a])), float(np.hypot(cx6[b], cy6[b]))]) for a, b in pairs]
fig, ax = plt.subplots(len(pairs), 4, figsize=(9.2, 2.4 * len(pairs)))
for r, (a, b) in enumerate(pairs):
    for c, (i, kind) in enumerate([(a, "truth"), (a, "U-Net"), (b, "truth"), (b, "U-Net")]):
        f = E["gt_field"][i] if kind == "truth" else np.where(E["gt_mask"][i], ens6[i], np.nan); im = ax[r, c].imshow(np.log10(f), origin="lower", cmap="viridis", vmin=1.4, vmax=3.4)
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); grp = "centred" if i == a else "off-centre 60%"
        ax[r, c].set_title(f"{grp}: {kind}\n" + (f"true d {gt_e[i]:.1f} cm, XGB {D_x[i]:.1f}" if kind == "truth" else f"U-Net d {d6u[i]:.1f} cm"), fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.6, label="log10 resistivity"); fig.savefig(os.path.join(OUT, "D5_pairs.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
# ---- (d) uncertainty
sd = FL["V6_all_rand"].std(0); u = np.array([sd[i][E["gt_mask"][i]].mean() for i in range(n)]); err = np.abs(d6u - gt_e)
R["uncertainty_ecc"] = dict(spearman_u_vs_abs_err=float(stats.spearmanr(u, err)[0]), auc_err_gt_1p5=float(roc_auc_score(err > 1.5, u)) if (err > 1.5).any() and (err <= 1.5).any() else None, n_err_gt_1p5=int((err > 1.5).sum()))
FR = fields(M["V6_all_rand"], Rr["imgs"]); sdr = FR.std(0); inside = INSIDE; ur = np.array([sdr[i][inside].mean() for i in range(len(hw))]); dr = np.mean([diams(np.exp(f), Rr["r"]) for f in FR], 0); er = np.abs(dr - hw)
R["uncertainty_real"] = dict(spearman_u_vs_abs_err=float(stats.spearmanr(ur, er)[0]), n=int(len(hw)), real_mae_all=float(er.mean()))
print(f"\nUncertainty (mean seed spread of the log field): simulated off-centre set Spearman {R['uncertainty_ecc']['spearman_u_vs_abs_err']:.2f}; real logs Spearman {R['uncertainty_real']['spearman_u_vs_abs_err']:.2f}")
pick = [np.where(G == g)[0][0] for g in ["centred", "offset60", "ellipse15"] if g in G]
fig, ax = plt.subplots(len(pick), 3, figsize=(7.0, 2.3 * len(pick)))
for r, i in enumerate(pick):
    for c, (arr, ttl, kw) in enumerate([(np.where(E["gt_mask"][i], E["gt_field"][i], np.nan), "truth (log10 ohm m)", dict(cmap="viridis", vmin=1.4, vmax=3.4)),
                                         (np.where(E["gt_mask"][i], FL["V6_all_rand"].mean(0)[i], np.nan) / np.log(10), "U-Net mean (log10)", dict(cmap="viridis", vmin=1.4, vmax=3.4)),
                                         (np.where(E["gt_mask"][i], sd[i], np.nan), "seed spread (SD of ln rho)", dict(cmap="magma"))]):
        a = np.log10(arr) if c == 0 else arr; im = ax[r, c].imshow(a, origin="lower", **kw); ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].set_title(f"{G[i]}: {ttl}", fontsize=7); plt.colorbar(im, ax=ax[r, c], shrink=0.7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "D5_uncertainty.png"), dpi=200); plt.close(fig)
json.dump(R, open(os.path.join(OUT, "D5_localisation.json"), "w"), indent=1); print("saved D5_localisation.json, D5_pairs.png, D5_uncertainty.png")
