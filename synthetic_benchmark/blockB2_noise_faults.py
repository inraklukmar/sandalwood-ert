"""B2. Robustness of the trained U-Net (trained at 3 % noise) to measurement noise, dead electrodes and bad contact.
U-Net on all 80 test stems; classical K=6 on the first 20 stems for 4 conditions (slow)."""
import json, time, numpy as np
from multiprocessing import Pool
from common_mst import *

def perturb(d, i, cond, rng):
    rt = float(d["r_trunk"][i]); clean = d["rhoa_clean"][i].astype(float); keep = np.ones(108, bool)
    rhoa = clean * (1 + rng.normal(0, cond["noise"], 108))
    if cond.get("dead", 0):
        k = int(rng.integers(0, 12)); dead = [k]
        if cond["dead"] == 2: dead.append(int((k + rng.integers(2, 11)) % 12))
        keep = ~np.isin(Q, dead).any(1)
    if cond.get("contact", 0):
        k = int(rng.integers(0, 12)); touch = (Q == k).any(1)
        rhoa = np.where(touch, rhoa * (1 + rng.normal(0, 0.25, 108)), rhoa)
    return rt, np.clip(rhoa, 1e-3, None), keep

CONDS = {"noise0": dict(noise=0.0), "noise1": dict(noise=0.01), "noise3": dict(noise=0.03), "noise5": dict(noise=0.05),
         "noise10": dict(noise=0.10), "dead1": dict(noise=0.03, dead=1), "dead2": dict(noise=0.03, dead=2),
         "contact1": dict(noise=0.03, contact=1)}
CLS_CONDS = ["noise3", "noise5", "dead1", "contact1"]; N_CLS = 20

def cls_work(a):
    rt, rhoa, keep = a; rr, rad = invert_lm_sub(rt, rhoa, keep, 6); return ci.rasterize_rings(rr, rad, rt)

if __name__ == "__main__":
    d = np.load("sw_test_clean.npz"); te = np.load("sw_test.npz"); check_pseudo(te)
    rt_all = d["r_trunk"].astype(float); gt_d = 2 * d["r_hw"].astype(float); U = load_model("sw_unet.pt"); R = {}; store = {}
    for ci_, (name, cond) in enumerate(CONDS.items()):
        rng = np.random.default_rng(5000 + ci_); items = [perturb(d, i, cond, rng) for i in range(len(rt_all))]
        imgs = np.array([pseudo_sub(rt, rh, kp) for rt, rh, kp in items]); pu = predict(U, imgs)
        dp = diams(pu, rt_all); R[name] = dict(unet=summarize(dp, gt_d), unet_pixel_mae=pixel_mae(pu, te), cond=cond); store[name] = items
        s = R[name]["unet"]; print(f"[U-Net] {name:9s} MAE_present={s['mae_present']:.2f} bias={s['bias_present']:+.2f} sens={s['sens']:.2f} spec={s['spec']:.2f}", flush=True)
    json.dump(R, open(os.path.join(OUT, "B2_noise_faults.json"), "w"), indent=1)
    with Pool(min(4, os.cpu_count() or 2)) as pool:
        for name in CLS_CONDS:
            t = time.time(); rec = pool.map(cls_work, store[name][:N_CLS], chunksize=1)
            dc = diams(np.array(rec), rt_all[:N_CLS]); du = diams(predict(U, np.array([pseudo_sub(*it) for it in store[name][:N_CLS]])), rt_all[:N_CLS])
            R[name]["classical_K6_first20"] = summarize(dc, gt_d[:N_CLS]); R[name]["unet_first20"] = summarize(du, gt_d[:N_CLS])
            print(f"[classical] {name:9s} first{N_CLS}: MAE_present={R[name]['classical_K6_first20']['mae_present']:.2f} "
                  f"(U-Net same stems {R[name]['unet_first20']['mae_present']:.2f})  {time.time()-t:.0f}s", flush=True)
            json.dump(R, open(os.path.join(OUT, "B2_noise_faults.json"), "w"), indent=1)
    print("B2 done")
