import json, time, numpy as np, torch
from scipy import stats
from unet_model import SmallUNet
from ablation_model import SmallUNetNoSkip
def load(path, cls):
    c = torch.load(path, weights_only=False); m = cls(); m.load_state_dict(c["state_dict"]); m.eval(); return m, c["pmean"], c["pstd"]
def predict(mdl, d):
    m, pm, ps = mdl; X = torch.tensor(((d["pseudo_img"] - pm) / ps)[:, None].astype(np.float32))
    with torch.no_grad(): return np.exp(m(X).numpy()[:, 0])
def metrics(recon, d, idx=None):
    gt, mask, hw, rh = d["gt_field"], d["gt_mask"], d["hw_mask"], d["r_hw"]
    idx = range(len(recon)) if idx is None else idx
    ae, num, den, dice, iou, hf, psm = [], [], [], [], [], [], []
    for i in idx:
        m = mask[i] & ~np.isnan(recon[i]); err = recon[i][m] - gt[i][m]
        ae.extend(np.abs(err)); num.extend(err**2); den.extend((gt[i][m]-gt[i][m].mean())**2); psm.append(np.abs(err).mean())
        if rh[i] > 0:
            v = recon[i][m]; th = np.sqrt(v.min()*v.max()) if v.min() > 0 else v.mean()
            ph = np.zeros_like(m); ph[m] = recon[i][m] > th; th_ = hw[i] & m
            inter = (ph & th_).sum(); un = (ph | th_).sum()
            dice.append(2*inter/(ph.sum()+th_.sum()+1e-9)); iou.append(inter/(un+1e-9)); hf.append(ph.sum()/m.sum()-th_.sum()/m.sum())
    return dict(mae=float(np.mean(ae)), r2=float(1-np.sum(num)/np.sum(den)), dice=float(np.mean(dice)), iou=float(np.mean(iou)),
                hw_frac_mae=float(np.mean(np.abs(hf))), hw_frac_bias=float(np.mean(hf)), n_hw=len(dice), per_sample_mae=psm)
def paired(a, b):
    a, b = np.array(a), np.array(b)
    return dict(n=len(a), a_wins=int((a < b).sum()), wilcoxon_p=float(stats.wilcoxon(a, b).pvalue), ttest_p=float(stats.ttest_rel(a, b).pvalue))
d = np.load("sw_test.npz")
U = load("sw_unet.pt", SmallUNet); NS = load("sw_unet_noskip.pt", SmallUNetNoSkip)
c6 = np.load("cls_sw_r6.npy"); c12 = np.load("cls_sw_r12.npy")
pu = predict(U, d); pn = predict(NS, d)
R = {}
R["unet"] = metrics(pu, d); R["noskip"] = metrics(pn, d); R["classical6"] = metrics(c6, d)
R["paired_unet_vs_classical6"] = paired(R["unet"]["per_sample_mae"], R["classical6"]["per_sample_mae"])
R["paired_skip"] = paired(R["unet"]["per_sample_mae"], R["noskip"]["per_sample_mae"])
idx = range(30)
R["sub30"] = dict(classical6=metrics(c6[:30], d, idx), classical12=metrics(c12, d, idx), unet=metrics(pu[:30], d, idx))
R["sub30"]["paired_c6_vs_c12"] = paired(R["sub30"]["classical6"]["per_sample_mae"], R["sub30"]["classical12"]["per_sample_mae"])
R["sub30"]["paired_unet_vs_c12"] = paired(R["sub30"]["unet"]["per_sample_mae"], R["sub30"]["classical12"]["per_sample_mae"])
R["sub30"]["paired_unet_vs_c6"] = paired(R["sub30"]["unet"]["per_sample_mae"], R["sub30"]["classical6"]["per_sample_mae"])
# timing
m = U[0]; X = torch.tensor(((d["pseudo_img"] - U[1]) / U[2])[:, None].astype(np.float32)); 
with torch.no_grad():
    m(X[:1]); t = time.time()
    for i in range(80): m(X[i:i+1])
    t1 = (time.time() - t) / 80
    t = time.time(); m(X); tb = (time.time() - t) / 80
t6 = np.load("cls_sw_r6_time.npy"); t12 = np.load("cls_sw_r12_time.npy")
R["timing"] = dict(unet_single_ms=t1*1e3, unet_batch_ms_per_sample=tb*1e3, classical6_s_mean=float(t6.mean()), classical6_s_median=float(np.median(t6)),
                   classical12_s_mean=float(t12.mean()), classical12_s_median=float(np.median(t12)), ratio_12_over_6=float(t12.mean()/t6[:30].mean()))
R["test_set"] = dict(n=len(d["r_hw"]), n_no_hw=int((d["r_hw"] == 0).sum()), frac_rhw_gt_06=float(np.mean(d["r_hw"]/d["r_trunk"] > 0.6)),
                     trivial_dice_note="n/a")
# trivial benchmark: predict uniform mean-of-training? (R2 of mean field per sample = 0 by definition); log-mean-resistivity-only baseline
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k != "per_sample_mae"}
    return o
json.dump(strip(R), open("eval_sw.json", "w"), indent=1)
np.savez("eval_sw_arrays.npz", pu=pu, pn=pn, c6=c6, c12=c12, psm_u=R["unet"]["per_sample_mae"], psm_c=R["classical6"]["per_sample_mae"], psm_n=R["noskip"]["per_sample_mae"],
         psm_u30=R["sub30"]["unet"]["per_sample_mae"], psm_c6_30=R["sub30"]["classical6"]["per_sample_mae"], psm_c12_30=R["sub30"]["classical12"]["per_sample_mae"])
print(json.dumps(strip(R), indent=1))
