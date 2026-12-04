"""Clean destructive-validation analysis. One pre-specified extraction rule applied to every reconstruction.
Inputs : out/<stamp>_{native,unet,classical}.npy (64x64 grids on [-r,r]^2), out/<stamp>_rhoa.npy, results.jsonl (per-survey radius), gt.xlsx
Outputs: results.json, per_log.csv
Rule   : valid = pixels inside the trunk circle (normalised radius <= 1); Otsu threshold of log resistivity over valid pixels;
         heartwood = 8-connected region above threshold that contains the pith; diameter = equal-area circle; detected if > 1 cm."""
import json, glob, os, numpy as np, pandas as pd, openpyxl
from scipy import stats, ndimage
from skimage.filters import threshold_otsu
rng = np.random.default_rng(20261007)
YY, XX = np.mgrid[0:64, 0:64]; RN = np.hypot(YY - 31.5, XX - 31.5) / 31.5; INSIDE = RN <= 1.0
EIGHT = {'20260917_103227', '20260917_110119'}
# ---------------- ground truth
ws = openpyxl.load_workbook('gt.xlsx', data_only=True)['Sandalwood Log Data']
GT = []
for r in list(ws.iter_rows(values_only=True))[2:]:
    if r[0] is None: continue
    no, girth, st, d1, h1, d2, h2, d3, h3, rem = r[:10]; rem = rem or ''
    hw = [h for h in (h1, h2, h3) if h is not None]; dd = [d for d in (d1, d2, d3) if d is not None]
    rec = dict(entry=no, stamp=st, girth=girth, caliper_diam=float(np.mean(dd)) if dd else np.nan, status='present', real_hw=np.nan)
    if st == '20260916_065133': rec['status'] = 'excluded_no_reading'
    elif hw: rec['real_hw'] = float(np.mean(hw)); rec['status'] = 'present' if rec['real_hw'] > 0 else 'absent'
    elif 'pit dimension logged as' in rem: rec['status'] = 'pit_only'
    elif 'no' in rem.lower(): rec['real_hw'] = 0.0; rec['status'] = 'absent'
    else: rec['status'] = 'no_reading'
    GT.append(rec)
G = pd.DataFrame(GT)
SURV = {}
for l in open('results.jsonl'):
    j = json.loads(l); SURV[j['stamp']] = j
G['r_cm'] = [SURV[s]['r_m'] * 100 if s in SURV else np.nan for s in G.stamp]
G['n_quads'] = [SURV[s]['n_quads'] if s in SURV else np.nan for s in G.stamp]
G['n_e'] = [SURV[s]['n_e'] if s in SURV else np.nan for s in G.stamp]
U = G[G.status.isin(['present', 'absent'])].reset_index(drop=True)      # 48 usable logs
# ---------------- extraction
def extract(f, r_cm, thr='log', centre='strict', T=None):
    valid = INSIDE & ~np.isnan(f) & (f > 0)
    if valid.sum() < 50: return 0.0, 0.0
    x = np.log(f) if thr == 'log' else f
    th = np.log(T) if (T is not None and thr == 'log') else (T if T is not None else threshold_otsu(x[valid]))
    m = valid & (x > th); lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0: return 0.0, 0.0
    l = lab[31:33, 31:33].max()
    if l == 0:
        if centre == 'strict': return 0.0, 0.0
        yy, xx = np.nonzero(lab); d = np.hypot(yy - 31.5, xx - 31.5); j = d.argmin(); l = lab[yy[j], xx[j]]
    px = 2 * r_cm / 63; a = (lab == l).sum() * px * px
    return float(2 * np.sqrt(a / np.pi)), float(a)
def field(st, k):
    f = np.load(f'out/{st}_{"unet" if k == "unetc" else k}.npy').astype(float)
    if k == 'unetc': f = np.clip(f, 41.2, 1600.0)
    return f
METHODS = ['native', 'unet', 'classical', 'unetc']
def has(st, k): return not (k != 'native' and st in EIGHT)
def run_rule(thr, centre):
    D = {}
    for k in METHODS:
        d, a = [], []
        for st, r in zip(U.stamp, U.r_cm):
            if has(st, k): x_ = extract(field(st, k), r, thr, centre); d.append(x_[0]); a.append(x_[1])
            else: d.append(np.nan); a.append(np.nan)
        D[k] = (np.array(d), np.array(a))
    return D
# ---------------- statistics helpers
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return (float(c - h), float(c + h))
def ccc(x, y): return float(2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))
def boot_ci(fn, *arrs, B=3000):
    n = len(arrs[0]); v = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        try: v.append(fn(*[a[i] for a in arrs]))
        except Exception: pass
    v = np.array([q for q in v if np.isfinite(q)]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]
def auc(score, pos):
    s1, s0 = score[pos], score[~pos]; u = stats.mannwhitneyu(s1, s0, alternative='two-sided').statistic; return float(u / (len(s1) * len(s0)))
def agree(x, y):
    r = stats.pearsonr(x, y); e = y - x; sl = stats.linregress(x, y)
    return dict(n=int(len(x)), r=float(r[0]), p=float(r[1]), r_ci=boot_ci(lambda a, b: np.corrcoef(a, b)[0, 1], x, y), R2=float(r[0] ** 2), CCC=ccc(x, y),
                bias=float(e.mean()), sd_diff=float(e.std(ddof=1)), loa=[float(e.mean() - 1.96 * e.std(ddof=1)), float(e.mean() + 1.96 * e.std(ddof=1))],
                RMSE=float(np.sqrt((e ** 2).mean())), MAE=float(np.abs(e).mean()), slope=float(sl.slope), intercept=float(sl.intercept))
def method_summary(d, a, mask=None):
    real = U.real_hw.values; r_cm = U.r_cm.values; pos = real > 0
    ok = ~np.isnan(d) if mask is None else (~np.isnan(d) & mask)
    p, n_ = pos[ok], ~pos[ok]; dd = d[ok]; rr = real[ok]; aa = a[ok]; rc = r_cm[ok]; det = dd > 1.0
    TP = int((det & p).sum()); FN = int((~det & p).sum()); FP = int((det & n_).sum()); TN = int((~det & n_).sum())
    mcc_den = np.sqrt(float((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))); mcc = float((TP * TN - FP * FN) / mcc_den) if mcc_den > 0 else float('nan')
    out = dict(n=int(ok.sum()), n_present=int(p.sum()), n_absent=int(n_.sum()), TP=TP, FN=FN, FP=FP, TN=TN,
               sens=TP / max(TP + FN, 1), sens_ci=wilson(TP, TP + FN), spec=TN / max(TN + FP, 1), spec_ci=wilson(TN, TN + FP), MCC=mcc,
               AUC=auc(dd, p), AUC_ci=boot_ci(lambda s, q: auc(s, q.astype(bool)), dd, p.astype(float)) if True else None,
               MAE_all=float(np.abs(dd - rr).mean()), RMSE_all=float(np.sqrt(((dd - rr) ** 2).mean())), bias_all=float((dd - rr).mean()))
    both = p & det; out['diam'] = agree(rr[both], dd[both]) if both.sum() > 3 else None
    k_ls = float((rr[both] * dd[both]).sum() / (dd[both] ** 2).sum()) if both.sum() > 3 else np.nan
    out['calib'] = dict(k_ls=k_ls, rmse_before=float(np.sqrt(((dd[both] - rr[both]) ** 2).mean())), rmse_after=float(np.sqrt(((k_ls * dd[both] - rr[both]) ** 2).mean())),
                        ratio_mean=float((rr[both] / dd[both]).mean()), ratio_sd=float((rr[both] / dd[both]).std(ddof=1)), ratio_min=float((rr[both] / dd[both]).min()), ratio_max=float((rr[both] / dd[both]).max()))
    tot = np.pi * rc ** 2; real_area = np.pi * (rr / 2) ** 2
    out['area'] = agree(real_area, aa); out['pct'] = agree(100 * real_area / tot, 100 * aa / tot)
    out['pct_present_only'] = agree((100 * real_area / tot)[p], (100 * aa / tot)[p])
    return out
# ================= main rule
R = {}; MAIN = run_rule('log', 'strict')
for k in METHODS: U[f'd_{k}'] = MAIN[k][0]; U[f'a_{k}'] = MAIN[k][1]
R['main'] = {k: method_summary(*MAIN[k]) for k in METHODS}
# ---------------- paired comparisons on the common set
common = ~np.isnan(MAIN['unet'][0]); real = U.real_hw.values
err = {k: np.abs(MAIN[k][0] - real) for k in METHODS}
R['paired'] = {}
for a_, b_ in [('unet', 'classical'), ('unet', 'native'), ('classical', 'native')]:
    x, y = err[a_][common], err[b_][common]; d = x - y
    R['paired'][f'{a_}_vs_{b_}'] = dict(n=int(common.sum()), mae_a=float(x.mean()), mae_b=float(y.mean()), diff=float(d.mean()), diff_ci=boot_ci(lambda q: q.mean(), d), wilcoxon_p=float(stats.wilcoxon(x, y).pvalue))
# ---------------- sensitivity to the extraction rule
R['rules'] = {}
for thr in ['log', 'lin']:
    for centre in ['strict', 'nearest']:
        D = MAIN if (thr, centre) == ('log', 'strict') else run_rule(thr, centre)
        R['rules'][f'{thr}_{centre}'] = {k: {x_: method_summary(*D[k])[x_] if x_ in ('sens', 'spec', 'MAE_all') else None for x_ in ('sens', 'spec', 'MAE_all')} | dict(r_both=(method_summary(*D[k])['diam'] or {}).get('r')) for k in ['native', 'unet', 'classical']}
# excluding entries 28 and 49
mask = ~U.entry.isin([28, 49]).values
R['excl_28_49'] = {k: {x_: method_summary(*MAIN[k], mask=mask)[x_] for x_ in ('n', 'sens', 'spec', 'MAE_all')} | dict(r_both=(method_summary(*MAIN[k], mask=mask)['diam'] or {}).get('r')) for k in ['native', 'unet', 'classical']}
# ---------------- threshold sweeps (native)
sw = []; pos = real > 0
for T in range(150, 1201, 50):
    det = np.array([extract(field(st, 'native'), r, 'log', 'strict', T=float(T))[0] > 1.0 for st, r in zip(U.stamp, U.r_cm)])
    sw.append(dict(T=T, sens=float(det[pos].mean()), spec=float((~det[~pos]).mean()), TN=int((~det[~pos]).sum())))
R['sweep_resistivity'] = sw
det0 = MAIN['native'][0] > 1.0; frac = 100 * MAIN['native'][1] / (np.pi * U.r_cm.values ** 2); sa = []
for A in [0, 5, 10, 15, 20, 25, 30]:
    dd = det0 & (frac >= A); sa.append(dict(A=A, sens=float(dd[pos].mean()), spec=float((~dd[~pos]).mean()), TN=int((~dd[~pos]).sum())))
R['sweep_area'] = sa
# ---------------- central resolution and radial trend
def cres(f):
    v = INSIDE & ~np.isnan(f) & (f > 0); inner = f[v & (RN <= 0.3)]; outer = f[v & (RN >= 0.7)]
    return float(np.median(inner) / np.median(outer))
def radial(f):
    v = INSIDE & ~np.isnan(f) & (f > 0); s = stats.linregress(RN[v], np.log(f[v])); return float(s.slope), float(s.pvalue), int(v.sum())
R['central'] = {}; R['radial'] = {}
rows_c = []
for k in METHODS:
    ratios, slopes, ps, st_list = [], [], [], []
    for st, stat in zip(U.stamp, U.status):
        if not has(st, k): continue
        f = field(st, k); ratios.append(cres(f)); s_, p_, n_ = radial(f); slopes.append(s_); ps.append(p_); st_list.append(stat)
    ratios = np.array(ratios); slopes = np.array(slopes); ps = np.array(ps); st_list = np.array(st_list); P = st_list == 'present'
    R['central'][k] = dict(n_present=int(P.sum()), n_absent=int((~P).sum()), ratio_present_med=float(np.median(ratios[P])), ratio_present_iqr=[float(x) for x in np.percentile(ratios[P], [25, 75])],
                           ratio_absent_med=float(np.median(ratios[~P])), ratio_absent_iqr=[float(x) for x in np.percentile(ratios[~P], [25, 75])], ratio_min=float(ratios.min()), ratio_max=float(ratios.max()),
                           n_gt1=int((ratios > 1).sum()), n=int(len(ratios)), mwu_p=float(stats.mannwhitneyu(ratios[P], ratios[~P]).pvalue))
    R['radial'][k] = dict(n_present=int(P.sum()), n_absent=int((~P).sum()), present_mean=float(slopes[P].mean()), present_sig=int(((ps < .05) & (slopes < 0))[P].sum()),
                          absent_mean=float(slopes[~P].mean()), absent_sig=int(((ps < .05) & (slopes < 0))[~P].sum()), all_mean=float(slopes.mean()), all_sig=int(((ps < .05) & (slopes < 0)).sum()), n=int(len(slopes)),
                          mwu_p=float(stats.mannwhitneyu(slopes[P], slopes[~P]).pvalue))
    rows_c.append((k, ratios, slopes))
# pooled native slope over all 50 surveys incl. excluded/pit logs
pl = []
for st in G.stamp[~G.status.isin(['excluded_no_reading'])]:
    f = field(st, 'native'); v = INSIDE & ~np.isnan(f) & (f > 0); pl.append((RN[v], np.log(f[v])))
xs = np.concatenate([a for a, b in pl]); ys = np.concatenate([b for a, b in pl]); s = stats.linregress(xs, ys)
R['radial_pooled_native'] = dict(slope=float(s.slope), p=float(s.pvalue), n_px=int(len(xs)), n_logs=len(pl))
# ---------------- U-Net range diagnostic
import torch
ck = torch.load('../synthetic_benchmark/sw_unet.pt', weights_only=False); tg = np.load('../synthetic_benchmark/sw_train.npz')['gt_field']
rho_med = {st: float(np.nanmedian(np.load(f'out/{st}_rhoa.npy'))) for st in U.stamp if has(st, 'unet')}
um = {st: float(np.median(field(st, 'unet')[INSIDE])) for st in rho_med}
big = np.array([um[s] > 1e4 for s in U.stamp if s in um]); s_in = [s for s in U.stamp if s in um]
e_u = np.array([abs(MAIN['unet'][0][list(U.stamp).index(s)] - real[list(U.stamp).index(s)]) for s in s_in]); e_c = np.array([abs(MAIN['classical'][0][list(U.stamp).index(s)] - real[list(U.stamp).index(s)]) for s in s_in])
R['unet_range'] = dict(train_input_mean=float(ck['pmean']), train_input_sd=float(ck['pstd']), train_target_min=float(np.nanmin(tg)), train_target_max=float(np.nanmax(tg)),
                       real_rhoa_median_of_medians=float(np.median(list(rho_med.values()))), real_rhoa_median_range=[float(min(rho_med.values())), float(max(rho_med.values()))],
                       n_logs=len(s_in), n_out_gt1e4=int(big.sum()), mae_unet_out=float(e_u[big].mean()), mae_unet_rest=float(e_u[~big].mean()), mae_class_out=float(e_c[big].mean()), mae_class_rest=float(e_c[~big].mean()))
# ---------------- descriptive
n_clip = sum(SURV[s].get('n_clipped', 0) for s in U.stamp if s in SURV)
R['descr'] = dict(n_entries=int(len(G)), n_usable=int(len(U)), n_present=int((U.status == 'present').sum()), n_absent=int((U.status == 'absent').sum()),
                  girth_min=float(G.girth.min()), girth_med=float(G.girth.median()), girth_max=float(G.girth.max()),
                  hw_present_min=float(U.real_hw[U.status == 'present'].min()), hw_present_med=float(U.real_hw[U.status == 'present'].median()), hw_present_max=float(U.real_hw[U.status == 'present'].max()),
                  r_cm_min=float(U.r_cm.min()), r_cm_max=float(U.r_cm.max()), n_8el=int(sum(s in EIGHT for s in U.stamp)),
                  n_missing_quads=int(sum((SURV[s]['n_quads'] < 108) and SURV[s]['n_e'] == 12 for s in U.stamp)), n_clipped_quads=int(n_clip))
ok = (~U.caliper_diam.isna()) & (U.entry != 49)
R['descr']['radius_check'] = dict(n=int(ok.sum()), median_ratio=float(np.median(2 * U.r_cm[ok] / U.caliper_diam[ok])), max_abs_dev=float(np.max(np.abs(2 * U.r_cm[ok] / U.caliper_diam[ok] - 1))))
g49 = G[G.entry == 49].iloc[0]; R['descr']['entry49'] = dict(mesh_radius_cm=float(SURV[g49.stamp]['r_mesh'] * 100), used_radius_cm=float(g49.r_cm), caliper_diam=float(g49.caliper_diam))
R['descr']['hw_diam_all_present_corr_with_caliper_trunk'] = float(stats.pearsonr(U.caliper_diam[U.status == 'present'].fillna(U.caliper_diam.mean()), U.real_hw[U.status == 'present'])[0])
# ---------------- save
U.to_csv('per_log.csv', index=False)
json.dump(R, open('results.json', 'w'), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
print(json.dumps({k: R['main'][k] | {} for k in ['native']}, indent=0, default=float)[:1500])
