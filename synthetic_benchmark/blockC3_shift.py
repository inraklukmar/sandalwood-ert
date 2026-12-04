"""C3. How far are the real logs from the simulated training inputs?  (feature-space shift statistics)
Compares the 1600 training stems, the 80 simulated test stems and the 46 real logs. No model is trained here.
Reports: per-feature standardised shift, share of real logs outside the training 1-99 percentile range, Mahalanobis distance
(all features, and level-free shape features), and PCA reconstruction error of the 108 log-resistivities."""
import json
from features_mst import *
tr = np.load("sw_train.npz"); te = np.load("sw_test.npz"); Rl = np.load("real_inputs.npz", allow_pickle=True)
ix = np.where(Rl["ne"] == 12)[0]; r = Rl["r_cm"][ix].astype(float); rhoa = Rl["rhoa"][ix].astype(float); keep = Rl["keep"][ix]
Ftr = features(tr["rhoa"], None, tr["r_trunk"]); Fte = features(te["rhoa"], None, te["r_trunk"]); Fre = features(rhoa, keep, r)
R = {"per_feature": {}}
print(f"{'feature':20s}{'train mean':>11s}{'train SD':>9s}{'real mean':>10s}{'shift (SD)':>11s}{'% real outside train 1-99%':>28s}")
for j, nm in enumerate(ALL):
    mu, sd = Ftr[:, j].mean(), Ftr[:, j].std(); lo, hi = np.percentile(Ftr[:, j], [1, 99]); out = float(np.mean((Fre[:, j] < lo) | (Fre[:, j] > hi)))
    R["per_feature"][nm] = dict(train_mean=float(mu), train_sd=float(sd), real_mean=float(Fre[:, j].mean()), shift_sd=float((Fre[:, j].mean() - mu) / sd), frac_real_outside_1_99=out)
    print(f"{nm:20s}{mu:11.2f}{sd:9.2f}{Fre[:, j].mean():10.2f}{(Fre[:, j].mean()-mu)/sd:11.2f}{100*out:27.0f}%")

def mahal(Ftrain, F, names):
    c = cols(names); X = Ftrain[:, c]; mu = X.mean(0); C = np.cov(X.T) + 1e-6 * np.eye(len(c)); Ci = np.linalg.inv(C)
    d = F[:, c] - mu; return np.einsum("ij,jk,ik->i", d, Ci, d)
for tag, names in [("all", ALL), ("shape", SHAPE)]:
    mt_, mr_ = mahal(Ftr, Fte, names), mahal(Ftr, Fre, names); thr = np.percentile(mt_, 99)
    R[f"mahalanobis_{tag}"] = dict(n_features=len(names), median_test=float(np.median(mt_)), median_real=float(np.median(mr_)),
                                   thr_test_p99=float(thr), frac_real_above_test_p99=float(np.mean(mr_ > thr)), n_real=int(len(mr_)))
    print(f"Mahalanobis^2 [{tag}, {len(names)} features]: median test {np.median(mt_):.1f}, median real {np.median(mr_):.1f}, "
          f"real logs above the 99th percentile of test stems: {np.mean(mr_ > thr):.0%}")

# PCA of the log-resistivity vector (108 values): how well do the training directions describe a real log?
Xtr = np.log(tr["rhoa"]); mu = Xtr.mean(0); U, S, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
k = int(np.searchsorted(np.cumsum(S ** 2) / (S ** 2).sum(), 0.99) + 1); V = Vt[:k]
LR = np.where(keep, np.log(np.where(keep, rhoa, 1.0)), np.nan)
def resid(X, kp=None):
    out = []
    for i in range(len(X)):
        v = X[i]; m = np.isfinite(v) if kp is None else kp[i]
        A = V[:, m].T; coef, *_ = np.linalg.lstsq(A, v[m] - mu[m], rcond=None); out.append(np.sqrt(np.mean((v[m] - mu[m] - A @ coef) ** 2)))
    return np.array(out)
rt_, rr_ = resid(np.log(te["rhoa"])), resid(LR)
R["pca"] = dict(components_99pct=k, median_resid_test=float(np.median(rt_)), median_resid_real=float(np.median(rr_)),
                frac_real_above_test_p99=float(np.mean(rr_ > np.percentile(rt_, 99))))
print(f"PCA ({k} components hold 99% of training variance): median reconstruction RMS test {np.median(rt_):.3f}, real {np.median(rr_):.3f}; "
      f"real logs above test 99th pct: {np.mean(rr_ > np.percentile(rt_, 99)):.0%}")
R["level"] = dict(train_median_rhoa=float(np.median(tr["rhoa"])), real_median_rhoa=float(np.nanmedian(rhoa)),
                  frac_real_values_outside_train_minmax=float(np.nanmean((LR < Xtr.min()) | (LR > Xtr.max()))),
                  frac_real_logs_median_outside_train_1_99=float(np.mean((Fre[:, 0] < np.percentile(Ftr[:, 0], 1)) | (Fre[:, 0] > np.percentile(Ftr[:, 0], 99)))))
print("level:", json.dumps(R["level"]))
json.dump(R, open(os.path.join(OUT, "C3_shift.json"), "w"), indent=1)
