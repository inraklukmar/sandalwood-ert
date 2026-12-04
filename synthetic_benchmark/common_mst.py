"""Shared helpers for the MST revision experiments (Block B). Lives in synthetic_benchmark/."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, torch
from scipy import ndimage, stats
from scipy.interpolate import griddata
from skimage.filters import threshold_otsu
import pygimli as pg
import forward_gen as fg
import classical_inversion as ci
from unet_model import SmallUNet
from ablation_model import SmallUNetNoSkip

YY, XX = np.mgrid[0:64, 0:64]
INSIDE = np.hypot(YY - 31.5, XX - 31.5) / 31.5 <= 1.0
Q = np.array(fg.CANONICAL_SCHEME) - 1            # (108,4) zero-based A,B,M,N
OUT = os.path.join(HERE, "..", "blockB_results"); os.makedirs(OUT, exist_ok=True)

def load_model(path, cls=SmallUNet):
    c = torch.load(path, weights_only=False); m = cls(); m.load_state_dict(c["state_dict"]); m.eval()
    return m, float(c["pmean"]), float(c["pstd"])

def predict(mdl, pseudo_img, bs=40):
    m, pm, ps = mdl; out = []
    with torch.no_grad():
        for i in range(0, len(pseudo_img), bs):
            X = torch.tensor(((pseudo_img[i:i+bs] - pm) / ps)[:, None].astype(np.float32))
            out.append(np.exp(m(X).numpy()[:, 0].astype(np.float64)))   # float64: no overflow for out-of-range inputs, and no change to any finite value
    return np.concatenate(out)

def equal_area_diam(f, r_cm):
    """Same rule as the real-log analysis: Otsu on log resistivity inside the trunk, 8-connected region
    containing the centre, equal-area-circle diameter (cm). 0 if nothing."""
    valid = INSIDE & np.isfinite(f) & (f > 0)
    if valid.sum() < 50: return 0.0
    x = np.log(f); th = threshold_otsu(x[valid])
    m = valid & (x > th); lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0: return 0.0
    l = lab[31:33, 31:33].max()
    if l == 0: return 0.0
    px = 2 * r_cm / 63; a = (lab == l).sum() * px * px
    return float(2 * np.sqrt(a / np.pi))

def diams(recon, r_trunk):
    return np.array([equal_area_diam(recon[i], float(r_trunk[i])) for i in range(len(recon))])

def pixel_mae(recon, d):
    ae = []
    for i in range(len(recon)):
        m = d["gt_mask"][i] & ~np.isnan(recon[i]); ae.append(np.abs(recon[i][m] - d["gt_field"][i][m]))
    return float(np.concatenate(ae).mean())

# ---- pseudosection with optional missing quadrupoles (same geometry as forward_gen.pseudosection_image)
def _quad_xz(rt):
    P = fg.electrode_positions(rt)[Q]
    xs = P[:, :, 0].mean(1); zs = -np.linalg.norm((P[:, 0] + P[:, 1]) / 2 - (P[:, 2] + P[:, 3]) / 2, axis=1) / 2
    return xs, zs

def pseudo_sub(rt, rhoa, keep=None, grid=32):
    xs, zs = _quad_xz(rt)
    xi = np.linspace(xs.min(), xs.max(), grid); zi = np.linspace(zs.min(), zs.max(), grid)
    XI, ZI = np.meshgrid(xi, zi)
    keep = np.ones(len(rhoa), bool) if keep is None else keep
    img = griddata((xs[keep], zs[keep]), rhoa[keep], (XI, ZI), method="linear")
    img = np.where(np.isnan(img), np.nanmean(rhoa[keep]), img)
    return img.astype(np.float32)

def check_pseudo(d):
    """Self-test: pseudo_sub with all quads must equal the stored pseudosection images."""
    rt = float(d["r_trunk"][0]); rhoa = np.clip(d["rhoa"][0], 1e-3, None)
    a = pseudo_sub(rt, rhoa); b, _ = fg.pseudosection_image(fg.build_scheme(rt), rhoa, fg.electrode_positions(rt))
    assert np.allclose(a, b, rtol=1e-4), "pseudo_sub differs from forward_gen.pseudosection_image"

# ---- classical ring inversion with missing quadrupoles
def build_scheme_sub(rt, keep):
    sch = pg.DataContainerERT()
    for x, y in fg.electrode_positions(rt): sch.createSensor([x, y])
    q = Q[keep]; sch.resize(len(q))
    for k, nm in enumerate(["a", "b", "m", "n"]): sch.set(nm, q[:, k].astype(int).tolist())
    sch.set("valid", np.ones(len(q))); return sch

def invert_lm_sub(rt, rhoa, keep, n_rings=6, n_iter=4, lam0=5.0):
    mesh, radii = ci.build_ring_mesh(rt, n_rings); scheme = build_scheme_sub(rt, keep)
    y = rhoa[keep]; logy = np.log(y); theta = np.full(n_rings, np.log(np.median(y)))
    Wm = np.zeros((n_rings - 1, n_rings))
    for i in range(n_rings - 1): Wm[i, i] = -1; Wm[i, i + 1] = 1
    lam = lam0
    for it in range(n_iter):
        base = ci.forward_response(theta, mesh, scheme); logbase = np.log(np.clip(base, 1e-6, None))
        J = np.zeros((len(y), n_rings)); eps = 0.02
        for k in range(n_rings):
            th2 = theta.copy(); th2[k] += eps
            J[:, k] = (np.log(np.clip(ci.forward_response(th2, mesh, scheme), 1e-6, None)) - logbase) / eps
        resid = logy - logbase
        step = np.linalg.solve(J.T @ J + lam * np.eye(n_rings) + 0.5 * (Wm.T @ Wm), J.T @ resid)
        th_new = theta + step
        rn = np.sqrt(np.mean((logy - np.log(np.clip(ci.forward_response(th_new, mesh, scheme), 1e-6, None))) ** 2))
        ro = np.sqrt(np.mean(resid ** 2))
        if rn < ro: theta = th_new; lam = max(lam * 0.5, 1e-3)
        else: lam *= 3.0
    return np.exp(theta), radii

# ---- statistics
def summarize(pred, gt, seed=0, n_boot=2000, thr=1.0):
    pred = np.asarray(pred, float); gt = np.asarray(gt, float); rng = np.random.default_rng(seed)
    pres = gt > 0; err = pred - gt
    def stat(ix):
        e, p = err[ix], pres[ix]; ep = e[p]
        sd = ep.std(ddof=1) if len(ep) > 2 else np.nan
        return dict(mae_present=np.abs(ep).mean(), bias_present=ep.mean(), rmse_present=np.sqrt((ep ** 2).mean()),
                    loa_lo=ep.mean() - 1.96 * sd, loa_hi=ep.mean() + 1.96 * sd, mae_all=np.abs(e).mean(),
                    sens=(pred[ix][p] > thr).mean() if p.any() else np.nan,
                    spec=(pred[ix][~p] <= thr).mean() if (~p).any() else np.nan)
    pt = stat(np.arange(len(gt))); B = {k: [] for k in pt}
    for _ in range(n_boot):
        s = stat(rng.integers(0, len(gt), len(gt)))
        for k in B: B[k].append(s[k])
    res = {}
    for k in pt: res[k] = float(pt[k]); res[k + "_ci"] = [float(np.nanpercentile(B[k], 2.5)), float(np.nanpercentile(B[k], 97.5))]
    res["n"] = int(len(gt)); res["n_present"] = int(pres.sum()); return res

def paired(errA, errB, seed=0, n_boot=5000):
    a, b = np.abs(np.asarray(errA, float)), np.abs(np.asarray(errB, float)); d = a - b; rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    try: p = float(stats.wilcoxon(a, b).pvalue)
    except ValueError: p = float("nan")
    return dict(mean_diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], wilcoxon_p=p, n=int(len(d)))
