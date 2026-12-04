"""Shared helpers for Block D (EAAI revision).  Lives in synthetic_benchmark/ next to features_mst.py and blockC2_eccentric_score.py."""
import json, time, functools
from features_mst import *
from blockC2_eccentric_score import extract, dice          # extraction rule returning region mask and centroid
MD = os.path.join(OUT, "D_models"); os.makedirs(MD, exist_ok=True)

def load_real():
    Rl = np.load("real_inputs.npz", allow_pickle=True); ix = np.where(Rl["ne"] == 12)[0]
    R = dict(hw=Rl["hw"][ix].astype(float), r=Rl["r_cm"][ix].astype(float), rhoa=Rl["rhoa"][ix].astype(float), keep=Rl["keep"][ix])
    R["imgs"] = np.array([pseudo_sub(R["r"][i], R["rhoa"][i], R["keep"][i]) for i in range(len(ix))]); return R

def augment(x, rng, contact=False, level=False, wide=False):
    """Input-side randomisation of clean apparent resistivities x (n,108).  Returns (readings, level factor s)."""
    n = len(x); s = np.ones(n)
    if level: s = np.exp(rng.uniform(-0.4, 2.2, n)); x = x * s[:, None]
    if wide: sdn = np.exp(rng.uniform(np.log(0.02), np.log(0.30), n)); x = x * (1 + rng.normal(0, 1, x.shape) * sdn[:, None])
    else: x = x * (1 + rng.normal(0, 0.03, x.shape))
    if contact:
        e = rng.normal(0, 1, (n, 12)) * rng.uniform(0, 0.35, n)[:, None]; x = x * np.exp(0.5 * e[:, Q].sum(2))
    return np.clip(x, 10, 5000), s

def build_pool(rhoa_c, rt, K, seed, **flags):
    rng = np.random.default_rng(seed); N = len(rt); RH = np.zeros((N, K, 108)); S = np.zeros((N, K)); PS = np.zeros((N, K, 32, 32), np.float32)
    for c in range(K):
        RH[:, c], S[:, c] = augment(rhoa_c, rng, **flags)
        for i in range(N): PS[i, c] = pseudo_sub(rt[i], RH[i, c])
    return RH, S, PS

def mse(p, t, m): return (((p - t) ** 2) * m).sum() / m.sum().clamp_min(1.0)

def train_unet(path, ctor, PS, S, gt_field, gt_mask, seed, n_val=320, max_ep=150, patience=20):
    """Masked-MSE training on log resistivity (target shifted by log s when readings were level-scaled). Cached at `path`."""
    if os.path.exists(path): return load_model(path, cls=ctor)
    if os.environ.get('D_QUICK'): n_val, max_ep = 10, 1          # smoke test only
    N = len(PS); rng = np.random.default_rng(3000 + seed); idx = rng.permutation(N); va, trn = idx[:n_val], idx[n_val:]; torch.manual_seed(seed)
    logY = np.zeros_like(gt_field, dtype=np.float32); logY[gt_mask] = np.log(gt_field[gt_mask])
    pm, ps = PS[trn].mean(), PS[trn].std(); Mk = torch.tensor(gt_mask[:, None].astype(np.float32))
    Xall = torch.tensor(((PS - pm) / ps)[:, :, None].astype(np.float32)); LY = torch.tensor(logY[:, None]); LS = torch.tensor(np.log(S).astype(np.float32))
    def batch(b, c): return Xall[b, c], LY[b] + Mk[b] * LS[b, c][:, None, None, None], Mk[b]
    model = ctor(); opt = torch.optim.Adam(model.parameters(), lr=1e-3); best, bs, noimp, t0 = 1e9, None, 0, time.time()
    K = PS.shape[1]
    for ep in range(max_ep):
        model.train(); perm = torch.tensor(trn)[torch.randperm(len(trn))]
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]; c = torch.randint(0, K, (len(b),)); x, y, m = batch(b, c); opt.zero_grad(); mse(model(x), y, m).backward(); opt.step()
        model.eval()
        with torch.no_grad(): x, y, m = batch(torch.tensor(va), torch.zeros(len(va), dtype=torch.long)); v = mse(model(x), y, m).item()
        if v < best: best, bs, noimp = v, {k: z.clone() for k, z in model.state_dict().items()}, 0
        else: noimp += 1
        if noimp >= patience: break
    torch.save({"state_dict": bs, "pmean": float(pm), "pstd": float(ps), "model_name": "D"}, path)
    print(f"  trained {os.path.basename(path)}: {ep+1} epochs, val {best:.4f}, {time.time()-t0:.0f}s", flush=True); return load_model(path, cls=ctor)

def make_xgb(small=False):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=150 if small else 500, max_depth=2 if small else 3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0)

def load_gen(path):
    d = np.load(path); return {k: d[k] for k in d.files}
