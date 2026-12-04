"""D4b. Simulator-realism ablation and domain-randomisation study.  Trains the paper's U-Net (3 seeds) and XGBoost on seven training sets and scores them on
  sim   : the 80 standard concentric simulated test stems (sw_test.npz)
  rtest : 80 new stems from the fully realistic simulator (rg_test_all.npz)
  ecc   : the 120 off-centre / elliptical stems (sw_ecc.npz)   - diameter error, Dice and centre error of the heartwood
  real  : the real 12-electrode logs, zero-shot
Variants (each U-Net sees 5 random input copies per stem per epoch):
  V0_base      concentric simulator rebuilt with the new mesh settings (control; 3 % noise)
  V1_irreg     + irregular, off-centre heartwood
  V2_grad      + radial moisture gradients
  V3_crack     + radial cracks (resistive wedges)
  V4_contact   control + electrode-contact errors on the readings
  V5_all       irregular + gradient + cracks + contact errors
  V6_all_rand  V5 + random resistivity level (x0.67-9) and random noise 2-30 %   (domain randomisation)
Needs the files from runD4_generate.py (rg_*.npz).   Run from synthetic_benchmark:   python blockD4_realism.py        (about 3-4 hours; restartable)
Optional: python blockD4_realism.py V5_all V6_all_rand   (only these variants)"""
import json, sys
from blockD_common import *
VARS = [("V0_base", "rg_base.npz", dict()), ("V1_irreg", "rg_irreg.npz", dict()), ("V2_grad", "rg_grad.npz", dict()), ("V3_crack", "rg_crack.npz", dict()),
        ("V4_contact", "rg_base.npz", dict(contact=True)), ("V5_all", "rg_all.npz", dict(contact=True)), ("V6_all_rand", "rg_all.npz", dict(contact=True, level=True, wide=True))]
SEEDS = [0, 1, 2]; K = 5
te = np.load("sw_test.npz"); rt_te = te["r_trunk"].astype(float); gt_te = 2 * te["r_hw"].astype(float)
RTd = load_gen("rg_test_all.npz"); rt_rt = RTd["r_trunk"].astype(float); gt_rt = RTd["gt_d"].astype(float)
rhoa_rt = np.clip(RTd["rhoa_clean"] * (1 + np.random.default_rng(7).normal(0, 0.03, RTd["rhoa_clean"].shape)), 10, 5000)
img_rt = np.array([pseudo_sub(rt_rt[i], rhoa_rt[i]) for i in range(len(rt_rt))])
E = np.load("sw_ecc.npz"); G = E["group"]; groups = list(dict.fromkeys(G.tolist())); rt_e = E["r_trunk"].astype(float); gt_e = E["gt_d"].astype(float)
Rr = load_real(); hw = Rr["hw"]; BR = np.load(os.path.join(OUT, "B_real_predictions.npz"), allow_pickle=True); assert np.allclose(BR["gt"], hw)
F = dict(sim=features(te["rhoa"], None, rt_te), rtest=features(rhoa_rt, None, rt_rt), ecc=features(E["rhoa"], None, rt_e), real=features(Rr["rhoa"], Rr["keep"], Rr["r"]))
IM = dict(sim=te["pseudo_img"], rtest=img_rt, ecc=E["pseudo_img"], real=Rr["imgs"]); RT = dict(sim=rt_te, rtest=rt_rt, ecc=rt_e, real=Rr["r"]); GT = dict(sim=gt_te, rtest=gt_rt, ecc=gt_e, real=hw)

def unet_pred(models, key):
    fields = [predict(m, IM[key]) for m in models]; ens = np.exp(np.mean([np.log(np.clip(f, 1e-6, None)) for f in fields], 0))
    ds = [diams(f, RT[key]) for f in fields]; return dict(d_seeds=ds, d=np.mean(ds, 0), field=ens)
def basic(d, gt): e = d - gt; p = gt > 0; return dict(mae_all=float(np.abs(e).mean()), mae_present=float(np.abs(e[p]).mean()), bias_present=float(e[p].mean()))
def ecc_stats(d, field=None):
    out = {g: float(np.abs(d[G == g] - gt_e[G == g]).mean()) for g in groups}; out["mean_over_groups"] = float(np.mean(list(out.values())))
    if field is not None:
        ex = [extract(field[i], rt_e[i], "largest") for i in range(len(d))]
        out["dice"] = {g: float(np.mean([dice(ex[i][1], E["hw_mask"][i]) for i in np.where(G == g)[0]])) for g in groups}
        out["centre_err_cm"] = {g: float(np.nanmean([np.hypot(ex[i][2][0] - E["cx"][i], ex[i][2][1] - E["cy"][i]) if ex[i][0] > 0 else np.nan for i in np.where(G == g)[0]])) for g in groups}
    return out
def real_stats(d):
    s = summarize(d, hw, n_boot=500); s["paired_vs_trunkonly"] = paired(d - hw, BR["trunk_only_LOO"] - hw); return s

want = sys.argv[1:]; RES = json.load(open(os.path.join(OUT, "D4_realism.json"))) if os.path.exists(os.path.join(OUT, "D4_realism.json")) else {}; PRED = {}
for name, f, flags in VARS:
    if want and name not in want: continue
    print(f"\n=== {name}  ({f}, {flags}) ===", flush=True); d = load_gen(f); rt = d["r_trunk"].astype(float); ytr = d["r_hw"].astype(float)
    RH, S, PS = build_pool(d["rhoa_clean"].astype(float), rt, K, 6000 + len(name), **flags); R = {}
    models = [train_unet(os.path.join(MD, f"D4_{name}_seed{s}.pt"), SmallUNet, PS, S, d["gt_field"], d["gt_mask"], s) for s in SEEDS]
    U = {k: unet_pred(models, k) for k in IM}
    R["unet"] = dict(sim=basic(U["sim"]["d"], gt_te), rtest=basic(U["rtest"]["d"], gt_rt), ecc=ecc_stats(U["ecc"]["d"], U["ecc"]["field"]), real=real_stats(U["real"]["d"]),
                     real_mae_all_per_seed=[float(np.abs(x - hw).mean()) for x in U["real"]["d_seeds"]])
    for k in IM: PRED[f"{name}_unet_{k}"] = U[k]["d"]
    Fa = features(RH.reshape(-1, 108), None, np.repeat(rt, K)); ya = np.repeat(ytr, K)
    for tag, nm in [("all", ALL), ("shape", SHAPE)]:
        c = cols(nm); m = make_xgb().fit(Fa[:, c], ya); D = {k: 2 * np.clip(m.predict(F[k][:, c]), 0, 0.95 * RT[k]) for k in F}
        R[f"xgb_{tag}"] = dict(sim=basic(D["sim"], gt_te), rtest=basic(D["rtest"], gt_rt), ecc=ecc_stats(D["ecc"]), real=real_stats(D["real"]))
        for k in D: PRED[f"{name}_xgb{tag}_{k}"] = D[k]
    RES[name] = R; json.dump(RES, open(os.path.join(OUT, "D4_realism.json"), "w"), indent=1)
    old = np.load(os.path.join(OUT, "D4_predictions.npz")) if os.path.exists(os.path.join(OUT, "D4_predictions.npz")) else {}
    np.savez(os.path.join(OUT, "D4_predictions.npz"), **{**{k: old[k] for k in getattr(old, "files", [])}, **PRED, "gt_sim": gt_te, "gt_rtest": gt_rt, "gt_ecc": gt_e, "gt_real": hw, "group": G})
    s = R["unet"]; print(f"U-Net  sim {s['sim']['mae_all']:.2f} | rtest {s['rtest']['mae_all']:.2f} | ecc {s['ecc']['mean_over_groups']:.2f} | real {s['real']['mae_all']:.2f} bias {s['real']['bias_present']:+.2f} sens {s['real']['sens']:.2f} spec {s['real']['spec']:.2f} vs trunk-only {s['real']['paired_vs_trunkonly']['mean_diff']:+.2f}")
    for t in ("all", "shape"):
        s = R[f"xgb_{t}"]; print(f"XGB {t:5s} sim {s['sim']['mae_all']:.2f} | rtest {s['rtest']['mae_all']:.2f} | ecc {s['ecc']['mean_over_groups']:.2f} | real {s['real']['mae_all']:.2f}")
print("\n==== SUMMARY: diameter MAE over all stems (cm); real = zero-shot on real logs ====")
print(f"{'variant':14s}{'model':10s}{'sim':>7s}{'rtest':>7s}{'ecc':>7s}{'real':>7s}{'real bias':>10s}{'sens':>6s}{'spec':>6s}{'Dice(off60)':>12s}")
for v, R in RES.items():
    for mdl in ("unet", "xgb_all", "xgb_shape"):
        s = R[mdl]; dc = s["ecc"].get("dice", {}).get("offset60", float("nan")); print(f"{v:14s}{mdl:10s}{s['sim']['mae_all']:7.2f}{s['rtest']['mae_all']:7.2f}{s['ecc']['mean_over_groups']:7.2f}{s['real']['mae_all']:7.2f}{s['real']['bias_present']:+10.2f}{s['real']['sens']:6.2f}{s['real']['spec']:6.2f}{dc:12.2f}")
print("reference: trunk-only line (LOO) real MAE %.2f; released U-Net real MAE %.2f" % (np.abs(BR["trunk_only_LOO"] - hw).mean(), np.abs(BR["unet"] - hw).mean()))
