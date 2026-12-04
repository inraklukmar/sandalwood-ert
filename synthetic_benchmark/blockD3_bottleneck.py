"""D3. Is the pseudosection information low-dimensional?  (a) PCA of the 108 log readings, the 32x32 pseudosection and the 64x64 log target field:
how many components hold 90/99/99.9 % of the variance.  (b) Bottleneck-width test: no-skip U-Nets whose bottleneck has w = 2,4,8,16,32,64 channels
(everything else identical to the paper's no-skip network), trained on the same 1600 stems.  If accuracy is flat in w, the information the network can use is
already captured by a very small latent code.   Real logs are scored zero-shot.
Run from synthetic_benchmark:   python blockD3_bottleneck.py        (about 60-80 minutes: 6 widths x 2 seeds; restartable, models cached in blockB_results/D_models)"""
import json
import torch.nn as nn
from blockD_common import *
WIDTHS = [2, 4, 8, 16, 32, 64]; SEEDS = [0, 1]

class NoSkipW(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()); self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()); self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(nn.Conv2d(32, w, 3, padding=1), nn.ReLU(), nn.Conv2d(w, w, 3, padding=1), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(w, 32, 2, stride=2); self.dec1 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2); self.dec2 = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.up3 = nn.ConvTranspose2d(16, 8, 2, stride=2); self.dec3 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU()); self.head = nn.Conv2d(8, 1, 1)
    def forward(self, x):
        b = self.bottleneck(self.pool2(self.enc2(self.pool1(self.enc1(x)))))
        return self.head(self.dec3(self.up3(self.dec2(self.up2(self.dec1(self.up1(b)))))))
    def count_params(self): return sum(p.numel() for p in self.parameters())

tr = np.load("sw_train.npz"); te = np.load("sw_test.npz"); R = {"pca": {}, "bottleneck": {}}
# ---- (a) PCA
def pca_counts(X):
    X = X - X.mean(0); s = np.linalg.svd(X, compute_uv=False) ** 2; c = np.cumsum(s) / s.sum()
    return dict(k90=int(np.searchsorted(c, 0.90) + 1), k99=int(np.searchsorted(c, 0.99) + 1), k999=int(np.searchsorted(c, 0.999) + 1), var_pc1=float(c[0]), var_first2=float(c[1]), var_first5=float(c[4]))
tgt = np.log(np.where(tr["gt_mask"], tr["gt_field"], np.nan)); tgt = np.where(np.isnan(tgt), np.nanmean(tgt), tgt).reshape(len(tgt), -1)
R["pca"]["log_readings_108"] = pca_counts(np.log(tr["rhoa"])); R["pca"]["pseudosection_32x32"] = pca_counts(np.log(tr["pseudo_img"]).reshape(len(tr["pseudo_img"]), -1))
R["pca"]["target_log_field_64x64"] = pca_counts(tgt)
for k, v in R["pca"].items(): print(f"PCA {k:26s} components for 90% / 99% / 99.9% variance: {v['k90']} / {v['k99']} / {v['k999']};  PC1 {v['var_pc1']:.1%}, first 2 {v['var_first2']:.1%}, first 5 {v['var_first5']:.1%}")
# ---- (b) bottleneck widths
rt_te = te["r_trunk"].astype(float); gt_te = 2 * te["r_hw"].astype(float); Rr = load_real()
PS = tr["pseudo_img"][:, None].astype(np.float32); S1 = np.ones((len(PS), 1))
def pixmae(rec): m = te["gt_mask"] & np.isfinite(rec); return float(np.concatenate([np.abs(np.log(rec[i][m[i]]) - np.log(te["gt_field"][i][m[i]])) for i in range(len(rec))]).mean())
ref = load_model("sw_unet.pt"); rec = predict(ref, te["pseudo_img"]); dref = diams(rec, rt_te)
R["bottleneck"]["with_skips_w64_released"] = dict(params=SmallUNet().count_params(), sim_mae_all=float(np.abs(dref - gt_te).mean()), sim_log_pixel_mae=pixmae(rec), real_mae_all=float(np.abs(diams(predict(ref, Rr["imgs"]), Rr["r"]) - Rr["hw"]).mean()))
print(f"{'model':28s}{'params':>9s}  sim diam MAE (cm)  sim log-pixel MAE  real MAE (cm)")
r0 = R["bottleneck"]["with_skips_w64_released"]; print(f"{'with skips, w=64 (paper)':28s}{r0['params']:9d}  {r0['sim_mae_all']:17.2f}  {r0['sim_log_pixel_mae']:17.3f}  {r0['real_mae_all']:13.2f}")
for w in WIDTHS:
    ctor = functools.partial(NoSkipW, w); ds, dr, pm_ = [], [], []
    for s in SEEDS:
        mdl = train_unet(os.path.join(MD, f"bottleneck_w{w}_seed{s}.pt"), ctor, PS, S1, tr["gt_field"], tr["gt_mask"], s)
        rec = predict(mdl, te["pseudo_img"]); ds.append(np.abs(diams(rec, rt_te) - gt_te).mean()); pm_.append(pixmae(rec)); dr.append(np.abs(diams(predict(mdl, Rr["imgs"]), Rr["r"]) - Rr["hw"]).mean())
    R["bottleneck"][f"noskip_w{w}"] = dict(params=ctor().count_params(), sim_mae_all=[float(x) for x in ds], sim_log_pixel_mae=[float(x) for x in pm_], real_mae_all=[float(x) for x in dr])
    print(f"{'no skips, w=' + str(w):28s}{ctor().count_params():9d}  {np.mean(ds):6.2f} ({', '.join(f'{x:.2f}' for x in ds)})  {np.mean(pm_):17.3f}  {np.mean(dr):13.2f}", flush=True)
json.dump(R, open(os.path.join(OUT, "D3_bottleneck.json"), "w"), indent=1); print("saved D3_bottleneck.json")
