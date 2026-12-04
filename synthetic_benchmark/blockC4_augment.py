"""C4. Does domain-randomised training close the simulation-to-field gap?  (no new finite-element runs)
Re-uses the 1600 clean simulated stems (rhoa_clean) and randomises the INPUT side only:
  level : every reading multiplied by a random factor (log-uniform 0.67 - 9, covers the real level of ~3x). Because scaling all resistivities
          scales the apparent resistivities exactly, the target field is scaled by the same factor and the heartwood diameter is unchanged.
  full  : level + noise of random size (2-30 %) + random electrode-contact errors (each electrode gets a random multiplicative error,
          up to sd 0.35, entering every quadrupole that uses it).  Readings are clipped to 10-5000 ohm.m as the real data were.
Trains: XGBoost on engineered features, and 3 U-Nets per setting (seeds 0-2). Tests on (a) the 80 standard simulated test stems,
(b) the 46 real logs zero-shot, (c) the 120 eccentric/elliptical stems.  Also reports how far the real logs are from the augmented training set.
Needs: sw_train_clean.npz, sw_test.npz, sw_ecc.npz, real_inputs.npz, blockB_results/B_real_predictions.npz, B1_predictions.npz.
Run from synthetic_benchmark:   python blockC4_augment.py        (about 30-40 minutes; restartable: trained U-Nets are cached in blockB_results/C4_models)"""
import json, time
from features_mst import *
K = 5; MD = os.path.join(OUT, "C4_models"); os.makedirs(MD, exist_ok=True)
tr = np.load("sw_train_clean.npz"); te = np.load("sw_test.npz"); E = np.load("sw_ecc.npz")
Rl = np.load("real_inputs.npz", allow_pickle=True); ix = np.where(Rl["ne"] == 12)[0]
hw = Rl["hw"][ix].astype(float); r = Rl["r_cm"][ix].astype(float); rhoa_r = Rl["rhoa"][ix].astype(float); keep_r = Rl["keep"][ix]
imgs_real = np.array([pseudo_sub(r[i], rhoa_r[i], keep_r[i]) for i in range(len(ix))])
BR = np.load(os.path.join(OUT, "B_real_predictions.npz"), allow_pickle=True); assert np.allclose(BR["gt"], hw)
B1 = np.load(os.path.join(OUT, "B1_predictions.npz")); gt_te = 2 * te["r_hw"].astype(float); rt_te = te["r_trunk"].astype(float)
rt_tr = tr["r_trunk"].astype(float); ytr = tr["r_hw"].astype(float); N = len(rt_tr)
rhoa_c = tr["rhoa_clean"].astype(float); gt_field = tr["gt_field"]; gt_mask = tr["gt_mask"]
logY = np.zeros_like(gt_field, dtype=np.float32); logY[gt_mask] = np.log(gt_field[gt_mask])

def augment(x, rng, mode):
    n = len(x); s = np.exp(rng.uniform(-0.4, 2.2, n)); x = x * s[:, None]
    if mode == "full":
        sdn = np.exp(rng.uniform(np.log(0.02), np.log(0.30), n)); x = x * (1 + rng.normal(0, 1, x.shape) * sdn[:, None])
        e = rng.normal(0, 1, (n, 12)) * rng.uniform(0, 0.35, n)[:, None]; x = x * np.exp(0.5 * e[:, Q].sum(2))
    else: x = x * (1 + rng.normal(0, 0.03, x.shape))
    return np.clip(x, 10, 5000), s

def build_pool(mode, seed):
    rng = np.random.default_rng(seed); RH = np.zeros((N, K, 108)); S = np.zeros((N, K)); PS = np.zeros((N, K, 32, 32), np.float32)
    for c in range(K):
        RH[:, c], S[:, c] = augment(rhoa_c, rng, mode)
        for i in range(N): PS[i, c] = pseudo_sub(rt_tr[i], RH[i, c])
    return RH, S, PS

def mse(p, t, m): return (((p - t) ** 2) * m).sum() / m.sum().clamp_min(1.0)
def train_unet(mode, seed, PS, S):
    path = os.path.join(MD, f"{mode}_seed{seed}.pt")
    if os.path.exists(path): return load_model(path)
    rng = np.random.default_rng(3000 + seed); idx = rng.permutation(N); va, trn = idx[:320], idx[320:]; torch.manual_seed(seed)
    pm, ps = PS[trn].mean(), PS[trn].std(); Mk = torch.tensor(gt_mask[:, None].astype(np.float32))
    Xall = torch.tensor(((PS - pm) / ps)[:, :, None].astype(np.float32)); LY = torch.tensor(logY[:, None]); LS = torch.tensor(np.log(S).astype(np.float32))
    def batch(b, c): return Xall[b, c], LY[b] + Mk[b] * LS[b, c][:, None, None, None], Mk[b]
    model = SmallUNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3); best, bs, noimp, t0 = 1e9, None, 0, time.time()
    for ep in range(150):
        model.train(); perm = torch.tensor(trn)[torch.randperm(len(trn))]
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]; c = torch.randint(0, K, (len(b),)); x, y, m = batch(b, c); opt.zero_grad(); mse(model(x), y, m).backward(); opt.step()
        model.eval()
        with torch.no_grad(): x, y, m = batch(torch.tensor(va), torch.zeros(len(va), dtype=torch.long)); v = mse(model(x), y, m).item()
        if v < best: best, bs, noimp = v, {k: z.clone() for k, z in model.state_dict().items()}, 0
        else: noimp += 1
        if noimp >= 20: break
    torch.save({"state_dict": bs, "pmean": float(pm), "pstd": float(ps), "model_name": "main"}, path)
    print(f"trained {mode} seed {seed}: {ep+1} epochs, {time.time()-t0:.0f}s", flush=True); return load_model(path)

def maha(Ftrain, F, c):
    X = Ftrain[:, c]; mu = X.mean(0); Ci = np.linalg.inv(np.cov(X.T) + 1e-6 * np.eye(len(c))); d = F[:, c] - mu; return np.einsum("ij,jk,ik->i", d, Ci, d)

RES, DIA = {}, {}
def score(name, d_sim, d_real, d_ecc):
    DIA[name + "|real"] = d_real; DIA[name + "|sim"] = d_sim; DIA[name + "|ecc"] = d_ecc
    g = E["group"]; RES[name] = dict(sim=summarize(d_sim, gt_te, n_boot=500), real=summarize(d_real, hw, n_boot=500),
        ecc={gg: float(np.abs(d_ecc[g == gg] - E["gt_d"][g == gg]).mean()) for gg in dict.fromkeys(g.tolist())},
        paired_vs_trunkonly=paired(d_real - hw, BR["trunk_only_LOO"] - hw), paired_vs_released_unet=paired(d_real - hw, BR["unet"] - hw))
    s = RES[name]; print(f"{name:26s} sim {s['sim']['mae_all']:.2f} | real {s['real']['mae_all']:.2f} bias {s['real']['bias_present']:+.2f} sens {s['real']['sens']:.2f} spec {s['real']['spec']:.2f} | "
                         f"ecc {np.mean(list(s['ecc'].values())):.2f} | vs trunk-only {s['paired_vs_trunkonly']['mean_diff']:+.2f} [{s['paired_vs_trunkonly']['ci'][0]:+.2f},{s['paired_vs_trunkonly']['ci'][1]:+.2f}]", flush=True)

try: from xgboost import XGBRegressor
except Exception as e: XGBRegressor = None; print("xgboost missing:", e)
Fte = features(te["rhoa"], None, rt_te); Fre = features(rhoa_r, keep_r, r); Fe = features(E["rhoa"], None, E["r_trunk"].astype(float))
Fbase = features(np.clip(rhoa_c * (1 + np.random.default_rng(0).normal(0, 0.03, rhoa_c.shape)), 1e-3, None), None, rt_tr)
COV = {}
for mode in ["level", "full"]:
    print(f"\n=== setting: {mode} ===", flush=True); RH, S, PS = build_pool(mode, 5000 + (mode == "full"))
    Fa = features(RH.reshape(-1, 108), None, np.repeat(rt_tr, K)); ya = np.repeat(ytr, K)
    thr = {}
    for tag, nm in [("all", ALL), ("shape", SHAPE)]:
        c = cols(nm); ma = maha(Fa, Fa, c); thr[tag] = np.percentile(ma, 99)
        COV[f"{mode}_{tag}"] = dict(median_aug_train=float(np.median(ma)), median_real=float(np.median(maha(Fa, Fre, c))), frac_real_above_aug_p99=float(np.mean(maha(Fa, Fre, c) > thr[tag])))
        mb = maha(Fbase, Fre, c); COV[f"baseline_{tag}"] = dict(median_real=float(np.median(mb)), frac_real_above_p99=float(np.mean(mb > np.percentile(maha(Fbase, Fbase, c), 99))))
    print("coverage of the real logs by the training distribution:", json.dumps(COV, indent=1), flush=True)
    if XGBRegressor is not None:
        for tag, nm in [("all", ALL), ("shape", SHAPE)]:
            if mode == "level" and tag == "shape": continue          # shape features are unchanged by level scaling, so this equals the C1 baseline
            c = cols(nm); m = XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0).fit(Fa[:, c], ya)
            f = lambda F, rt: 2 * np.clip(m.predict(F[:, c]), 0, 0.95 * rt)
            score(f"xgb_{tag}_{mode}", f(Fte, rt_te), f(Fre, r), f(Fe, E["r_trunk"].astype(float)))
    D = {"sim": [], "real": [], "ecc": []}
    for seed in range(3):
        mdl = train_unet(mode, seed, PS, S)
        d_s = diams(predict(mdl, te["pseudo_img"]), rt_te); d_r = diams(predict(mdl, imgs_real), r); d_e = diams(predict(mdl, E["pseudo_img"]), E["r_trunk"].astype(float))
        score(f"unet_{mode}_seed{seed}", d_s, d_r, d_e)
        for k, v in zip(["sim", "real", "ecc"], [d_s, d_r, d_e]): D[k].append(v)
    score(f"unet_{mode}_ens3", *[np.mean(D[k], axis=0) for k in ["sim", "real", "ecc"]])
    real_all = [RES[f"unet_{mode}_seed{s}"]["real"]["mae_all"] for s in range(3)]; RES[f"unet_{mode}_seeds"] = dict(real_mae_all_mean=float(np.mean(real_all)), real_mae_all_sd=float(np.std(real_all)))
    print(f"U-Net {mode}: real all-log MAE over 3 seeds {np.mean(real_all):.2f} +/- {np.std(real_all):.2f}", flush=True)
RES["_reference"] = dict(released_unet_real_mae_all=float(np.abs(BR["unet"] - hw).mean()), trunk_only_LOO_real_mae_all=float(np.abs(BR["trunk_only_LOO"] - hw).mean()), coverage=COV)
json.dump(RES, open(os.path.join(OUT, "C4_augment.json"), "w"), indent=1); np.savez(os.path.join(OUT, "C4_predictions.npz"), gt_real=hw, gt_sim=gt_te, gt_ecc=E["gt_d"], group=E["group"], **{k.replace("|", "_"): v for k, v in DIA.items()})
print("\nreference: released U-Net real MAE (all logs) %.2f; trunk-only LOO %.2f; 5-seed ensemble 1.85; xgb all/shape zero-shot (C1) 2.33 / 2.19" % (RES["_reference"]["released_unet_real_mae_all"], RES["_reference"]["trunk_only_LOO_real_mae_all"]))
