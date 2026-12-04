"""Engineered features computed from the 108 apparent resistivities of one survey (works with missing quadrupoles).
Lives in synthetic_benchmark/. LEVEL features carry the overall resistivity level; SHAPE features are unchanged if every reading
is multiplied by a constant (they use log-differences), so they show whether the pattern across the array transfers even if the level does not."""
from common_mst import *
from common_mst import _quad_xz      # underscore names are not covered by import *

_, _z = _quad_xz(1.0)                       # geometry is scale-free: same for every stem
DEPTH = -_z; DEPTH = DEPTH / DEPTH.max()    # 0 = shallow (adjacent dipoles), 1 = deepest (opposite dipoles)
GRP = np.digitize(DEPTH, np.quantile(DEPTH, [1 / 3, 2 / 3]))   # 0 shallow, 1 mid, 2 deep third of the quadrupoles

LEVEL = ["mean", "q05", "q25", "q50", "q75", "q95", "g_shallow", "g_mid", "g_deep"]
SHAPE = ["deep_minus_shallow", "mid_minus_shallow", "slope_vs_depth", "sd", "skew", "iqr", "q95_minus_q05", "log_rt"]
ALL = LEVEL + SHAPE

def features(rhoa, keep, rt):
    """rhoa (N,108) ohm.m; keep (N,108) bool or None; rt (N,) trunk radius cm. Returns (N, len(ALL)) in the order of ALL."""
    rhoa = np.asarray(rhoa, float); r = np.clip(np.where(np.isfinite(rhoa), rhoa, np.nan), 1e-3, None)
    x = np.log(r if keep is None else np.where(keep, r, np.nan))
    F = {}; m = np.nanmean(x, 1); F["mean"] = m
    q = np.nanquantile(x, [.05, .25, .5, .75, .95], axis=1)
    for nm, v in zip(["q05", "q25", "q50", "q75", "q95"], q): F[nm] = v
    sd = np.nanstd(x, 1); F["sd"] = sd; F["skew"] = np.nanmean((x - m[:, None]) ** 3, 1) / np.maximum(sd, 1e-9) ** 3
    F["iqr"] = q[3] - q[1]; F["q95_minus_q05"] = q[4] - q[0]
    g = [np.nanmean(x[:, GRP == k], 1) for k in range(3)]
    F["g_shallow"], F["g_mid"], F["g_deep"] = g
    F["deep_minus_shallow"] = g[2] - g[0]; F["mid_minus_shallow"] = g[1] - g[0]
    valid = np.isfinite(x); n = valid.sum(1); dm = (DEPTH[None, :] * valid).sum(1) / n
    xm = np.where(valid, x, 0).sum(1) / n
    cov = np.nansum(np.where(valid, (DEPTH[None, :] - dm[:, None]) * (x - xm[:, None]), np.nan), 1)
    var = np.nansum(np.where(valid, (DEPTH[None, :] - dm[:, None]) ** 2, np.nan), 1)
    F["slope_vs_depth"] = cov / var; F["log_rt"] = np.log(np.asarray(rt, float))
    return np.column_stack([F[k] for k in ALL])

def cols(names): return [ALL.index(k) for k in names]
