"""B4. Seed stability of the U-Net headline numbers. Trains 5 U-Nets (1600 stems, 80/20 split, seeds 0-4), scores every model on the
80 synthetic test stems and the 46 real logs; also scores the shipped weights and the pipeline-retrained weights, and runs paired tests
for the shipped U-Net against the zero-shot GBM and the trunk-only line (from B_real_predictions.npz). Needs real_inputs.npz and blockB_real.py output."""
import json, time, numpy as np
from common_mst import *
tr = np.load("sw_train.npz"); te = np.load("sw_test.npz"); Rl = np.load("real_inputs.npz", allow_pickle=True)
ix = np.where(Rl["ne"] == 12)[0]; hw = Rl["hw"][ix].astype(float); r = Rl["r_cm"][ix].astype(float)
rhoa = Rl["rhoa"][ix].astype(float); keep = Rl["keep"][ix]
imgs_real = np.array([pseudo_sub(r[i], rhoa[i], keep[i]) for i in range(len(ix))])
gt_te = 2 * te["r_hw"].astype(float); rt_te = te["r_trunk"].astype(float)
pseudo, gt, mask = tr["pseudo_img"], tr["gt_field"], tr["gt_mask"]; N = len(pseudo)
logY = np.zeros_like(gt, dtype=np.float32); logY[mask] = np.log(gt[mask]); logY = logY[:, None]; M = mask[:, None].astype(np.float32)
MD = os.path.join(OUT, "B4_models"); os.makedirs(MD, exist_ok=True)
def mse(p, t, m): return (((p - t) ** 2) * m).sum() / m.sum().clamp_min(1.0)
def train(seed):
    path = os.path.join(MD, f"seed{seed}.pt")
    if os.path.exists(path): return load_model(path)
    rng = np.random.default_rng(2000 + seed); idx = rng.permutation(N); va, trn = idx[:320], idx[320:]; torch.manual_seed(seed)
    pm, ps = pseudo[trn].mean(), pseudo[trn].std()
    X = torch.tensor(((pseudo - pm) / ps)[:, None].astype(np.float32)); Y = torch.tensor(logY); Mk = torch.tensor(M)
    model = SmallUNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3); best, bs, noimp = 1e9, None, 0
    for ep in range(150):
        model.train(); perm = torch.randperm(len(trn))
        for i in range(0, len(trn), 32):
            b = torch.tensor(trn)[perm[i:i + 32]]; opt.zero_grad(); mse(model(X[b]), Y[b], Mk[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): v = mse(model(X[va]), Y[va], Mk[va]).item()
        if v < best: best, bs, noimp = v, {k: x.clone() for k, x in model.state_dict().items()}, 0
        else: noimp += 1
        if noimp >= 20: break
    torch.save({"state_dict": bs, "pmean": float(pm), "pstd": float(ps), "model_name": "main"}, path); print(f"trained seed {seed}, {ep+1} epochs", flush=True)
    return load_model(path)
def score(mdl):
    ds = diams(predict(mdl, te["pseudo_img"]), rt_te); dr = diams(predict(mdl, imgs_real), r)
    a = summarize(ds, gt_te, n_boot=200); b = summarize(dr, hw, n_boot=200)
    return ds, dr, dict(syn_mae_present=a["mae_present"], syn_bias=a["bias_present"], real_mae_present=b["mae_present"], real_mae_all=b["mae_all"],
                        real_bias=b["bias_present"], real_sens=b["sens"], real_spec=b["spec"])
rows, DR = {}, {}
cands = {"shipped": "sw_unet.pt", "pipeline_retrained": "sw_unet_retrained.pt"}
for nm, p in cands.items():
    if os.path.exists(p): _, DR[nm], rows[nm] = score(load_model(p)); print(nm, rows[nm], flush=True)
for s in range(5):
    t = time.time(); _, DR[f"seed{s}"], rows[f"seed{s}"] = score(train(s)); print(f"seed{s}", rows[f"seed{s}"], f"{time.time()-t:.0f}s", flush=True)
seeds = [rows[f"seed{s}"] for s in range(5)]
rows["seeds_mean_sd"] = {k: [float(np.mean([x[k] for x in seeds])), float(np.std([x[k] for x in seeds]))] for k in seeds[0]}
ens = np.mean([DR[f"seed{s}"] for s in range(5)], axis=0); rows["seed_ensemble_real"] = summarize(ens, hw, n_boot=1000)
B = np.load(os.path.join(OUT, "B_real_predictions.npz"), allow_pickle=True); g = B["gt"]
rows["paired_shippedUNet_vs_gbm_zeroshot"] = paired(B["unet"] - g, B["direct_gbm_rhoa+trunk_zeroshot"] - g)
rows["paired_shippedUNet_vs_trunkonly"] = paired(B["unet"] - g, B["trunk_only_LOO"] - g)
rows["paired_seedEnsemble_vs_trunkonly"] = paired(ens - hw, B["trunk_only_LOO"] - g)
json.dump(rows, open(os.path.join(OUT, "B4_seeds.json"), "w"), indent=1); np.savez(os.path.join(OUT, "B4_real_diameters.npz"), gt=hw, **DR)
print(json.dumps({k: rows[k] for k in ["seeds_mean_sd", "paired_shippedUNet_vs_gbm_zeroshot", "paired_shippedUNet_vs_trunkonly", "paired_seedEnsemble_vs_trunkonly"]}, indent=1))
