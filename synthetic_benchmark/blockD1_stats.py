"""D1. Specificity uncertainty with few heartwood-free logs: Wilson, Clopper-Pearson and Beta-Binomial (Bayesian) intervals for every real-log
method already scored, plus a simulated power analysis (how many heartwood-free logs are needed to separate specificities 0.1, 0.3, 0.5).
Needs real_inputs.npz and the prediction files in blockB_results (B_real_predictions.npz, C1_predictions.npz, C4_predictions.npz, whichever exist).
Run from synthetic_benchmark:   python blockD1_stats.py        (about 1-2 minutes)"""
import json, glob
from common_mst import *
Rl = np.load("real_inputs.npz", allow_pickle=True); ix = np.where(Rl["ne"] == 12)[0]; hw = Rl["hw"][ix].astype(float)
free, pres = hw <= 0, hw > 0; nf, npr = int(free.sum()), int(pres.sum()); print(f"{len(hw)} real logs with 12 electrodes: {npr} with heartwood, {nf} heartwood-free")
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (float(c - h), float(c + h))
def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k); return (float(lo), float(hi))
def bayes(k, n, a0):
    a, b = a0 + k, a0 + n - k; return dict(mean=float(a / (a + b)), crI95=[float(stats.beta.ppf(.025, a, b)), float(stats.beta.ppf(.975, a, b))], P_gt_0p5=float(1 - stats.beta.cdf(0.5, a, b)), P_lt_0p3=float(stats.beta.cdf(0.3, a, b)))
def rate(k, n): return dict(k=int(k), n=int(n), rate=float(k / n) if n else None, wilson=wilson(k, n), clopper_pearson=cp(k, n) if n else None, beta_uniform=bayes(k, n, 1.0) if n else None, beta_jeffreys=bayes(k, n, 0.5) if n else None)

preds = {}
for f in ["B_real_predictions.npz", "C1_predictions.npz", "C4_predictions.npz"]:
    p = os.path.join(OUT, f)
    if not os.path.exists(p): print("missing", f); continue
    d = np.load(p, allow_pickle=True)
    for k in d.files:
        v = d[k]
        if v.dtype.kind == "f" and v.shape == (len(hw),) and k not in ("gt", "gt_real") and not k.startswith("gt"):
            if k.endswith("_real"): k = k[:-5]
            preds[f"{f[:2]}:{k}"] = v.astype(float)
print(len(preds), "prediction vectors found")
R = {"n_heartwood": npr, "n_free": nf, "methods": {}}
print(f"\n{'method':38s}{'spec k/n':>9s}{'Wilson 95%':>16s}{'CP 95%':>16s}{'Beta(1,1) CrI':>18s}{'P(spec>0.5)':>12s}  sens k/n  Wilson")
for k, v in preds.items():
    sp = rate(int((v[free] <= 1).sum()), nf); se = rate(int((v[pres] > 1).sum()), npr); R["methods"][k] = dict(specificity=sp, sensitivity=se)
    print(f"{k:38s}{sp['k']:>5d}/{nf:<3d}{sp['wilson'][0]:7.2f}-{sp['wilson'][1]:.2f}{sp['clopper_pearson'][0]:9.2f}-{sp['clopper_pearson'][1]:.2f}"
          f"{sp['beta_uniform']['crI95'][0]:10.2f}-{sp['beta_uniform']['crI95'][1]:.2f}{sp['beta_uniform']['P_gt_0p5']:10.2f}   {se['k']}/{npr}  {se['wilson'][0]:.2f}-{se['wilson'][1]:.2f}")

# ---- power: two independent groups of n heartwood-free logs, Fisher exact test, alpha 0.05
rng = np.random.default_rng(0); cache = {}
def fisher(x1, x2, n):
    key = (x1, x2, n)
    if key not in cache: cache[key] = stats.fisher_exact([[x1, n - x1], [x2, n - x2]])[1]
    return cache[key]
def power(p1, p2, n, reps=3000):
    x1, x2 = rng.binomial(n, p1, reps), rng.binomial(n, p2, reps); return float(np.mean([fisher(a, b, n) < 0.05 for a, b in zip(x1, x2)]))
NS = [5, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300]; PAIRS = [(0.1, 0.3), (0.3, 0.5), (0.1, 0.5)]
R["power"] = {"alpha": 0.05, "test": "two-sided Fisher exact, two independent methods or groups, n heartwood-free logs each", "curves": {}, "n_for_80pct": {}}
print("\nPower to separate two specificities (rows: n heartwood-free logs per group)")
print(f"{'n':>5s}" + "".join(f"  {a:.1f} vs {b:.1f}" for a, b in PAIRS))
tab = {p: [power(p[0], p[1], n) for n in NS] for p in PAIRS}
for j, n in enumerate(NS): print(f"{n:5d}" + "".join(f"  {tab[p][j]:9.2f}" for p in PAIRS))
for p in PAIRS:
    key = f"{p[0]}_vs_{p[1]}"; R["power"]["curves"][key] = dict(zip(map(str, NS), tab[p]))
    R["power"]["n_for_80pct"][key] = next((n for n, w in zip(NS, tab[p]) if w >= 0.8), f">{NS[-1]}")
print("smallest n on the grid with power >= 0.80:", R["power"]["n_for_80pct"])
R["power"]["power_at_current_n"] = {f"{a}_vs_{b}": power(a, b, max(nf, 1)) for a, b in PAIRS}; print(f"power at the current n = {nf} per group:", R["power"]["power_at_current_n"])
# ---- precision: n needed for a Wilson 95% half-width <= 0.15 / 0.10 at specificity 0.3
for hwid in (0.15, 0.10):
    n = next(n for n in range(5, 2000) if (lambda lo_hi: (lo_hi[1] - lo_hi[0]) / 2 <= hwid)(wilson(round(0.3 * n), n)))
    R["power"][f"n_for_wilson_halfwidth_{hwid}"] = n; print(f"heartwood-free logs needed for a Wilson half-width <= {hwid} at specificity ~0.3: {n}")
json.dump(R, open(os.path.join(OUT, "D1_stats.json"), "w"), indent=1); print("saved D1_stats.json")
