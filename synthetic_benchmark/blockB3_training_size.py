"""B3. Training-set size ablation: 100/200/400/800/1600 stems (80/20 train/val split, as in the main model), 3 seeds.
Tested on the same 80 test stems. Restartable: one JSON per run in blockB_results/B3_runs/."""
import json, time, glob, numpy as np
from common_mst import *
SIZES = [100, 200, 400, 800, 1600]; SEEDS = [0, 1, 2]
RUNS = os.path.join(OUT, "B3_runs"); os.makedirs(RUNS, exist_ok=True)
tr = np.load("sw_train.npz"); te = np.load("sw_test.npz")
pseudo, gt, mask = tr["pseudo_img"], tr["gt_field"], tr["gt_mask"]; N = len(pseudo)
logY = np.zeros_like(gt, dtype=np.float32); logY[mask] = np.log(gt[mask]); logY = logY[:, None]; M = mask[:, None].astype(np.float32)
def mse(p, t, m): return (((p - t) ** 2) * m).sum() / m.sum().clamp_min(1.0)
def run(n_total, seed):
    out = os.path.join(RUNS, f"size{n_total}_seed{seed}.json")
    if os.path.exists(out): return
    rng = np.random.default_rng(1000 + seed); idx = rng.permutation(N)[:n_total]; nv = max(20, int(round(0.2 * n_total)))
    va, trn = idx[:nv], idx[nv:]; torch.manual_seed(seed)
    pm, ps = pseudo[trn].mean(), pseudo[trn].std()
    X = torch.tensor(((pseudo - pm) / ps)[:, None].astype(np.float32)); Y = torch.tensor(logY); Mk = torch.tensor(M)
    model = SmallUNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3); best, bs, noimp, t0 = 1e9, None, 0, time.time()
    for ep in range(150):
        model.train(); perm = torch.randperm(len(trn))
        for i in range(0, len(trn), 32):
            b = torch.tensor(trn)[perm[i:i + 32]]; opt.zero_grad(); mse(model(X[b]), Y[b], Mk[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): v = mse(model(X[va]), Y[va], Mk[va]).item()
        if v < best: best, bs, noimp = v, {k: x.clone() for k, x in model.state_dict().items()}, 0
        else: noimp += 1
        if noimp >= 20: break
    model.load_state_dict(bs); model.eval(); pu = predict((model, float(pm), float(ps)), te["pseudo_img"])
    dp = diams(pu, te["r_trunk"].astype(float)); gt_d = 2 * te["r_hw"].astype(float); s = summarize(dp, gt_d, n_boot=500)
    r = dict(n_total=n_total, n_train=int(len(trn)), seed=seed, epochs=ep + 1, best_val=best, pixel_mae=pixel_mae(pu, te),
             diam_mae_present=s["mae_present"], diam_bias_present=s["bias_present"], sens=s["sens"], spec=s["spec"], secs=time.time() - t0)
    json.dump(r, open(out, "w"), indent=1); print(r, flush=True)
if __name__ == "__main__":
    for n in SIZES:
        for s in SEEDS: run(n, s)
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RUNS, "*.json")))]; agg = {}
    for n in SIZES:
        r = [x for x in rows if x["n_total"] == n]
        if r: agg[n] = {k: [float(np.mean([x[k] for x in r])), float(np.std([x[k] for x in r]))] for k in ["pixel_mae", "diam_mae_present", "diam_bias_present", "sens", "spec"]}
    json.dump(agg, open(os.path.join(OUT, "B3_training_size_summary.json"), "w"), indent=1); print(json.dumps(agg, indent=1))
