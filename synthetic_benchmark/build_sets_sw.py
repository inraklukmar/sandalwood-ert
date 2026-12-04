import numpy as np, gen_sw as g, forward_gen as fg
def merge(files, out):
    ds=[np.load(f) for f in files]; np.savez_compressed(out, **{k: np.concatenate([d[k] for d in ds]) for k in ds[0].files})
def make(src, out, noise, seed):
    d=np.load(src); rng=np.random.default_rng(seed); N=len(d["r_trunk"]); P=[]; R=[]
    for i in range(N):
        rt=float(d["r_trunk"][i]); rhoa,_=g.build_inputs(d["rhoa_clean"][i], rt, noise, rng); rhoa=np.clip(rhoa,1e-3,None)
        img,_=fg.pseudosection_image(fg.build_scheme(rt), rhoa, fg.electrode_positions(rt)); P.append(img); R.append(rhoa)
    np.savez_compressed(out, pseudo_img=np.array(P,np.float32), rhoa=np.array(R,np.float32), gt_field=d["gt_field"].astype(np.float32),
        gt_mask=d["gt_mask"], hw_mask=d["hw_mask"], r_trunk=d["r_trunk"].astype(np.float32), r_hw=d["r_hw"].astype(np.float32),
        rho_sw1=d["rho_sw1"], rho_hw=d["rho_hw"], area_ratio=d["area_ratio"])
if __name__=="__main__":
    merge(["sw_tr1.npz","sw_tr2.npz"],"sw_train_clean.npz")
    make("sw_train_clean.npz","sw_train.npz",0.03,11)
    make("sw_test_clean.npz","sw_test.npz",0.03,21)
    print("built")
