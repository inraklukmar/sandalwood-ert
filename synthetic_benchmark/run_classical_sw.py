import numpy as np, time, os
from multiprocessing import Pool
from classical_inversion import invert_lm, rasterize_rings
def work(a):
    f,i,nr=a; d=np.load(f); t=time.time()
    rr,rad=invert_lm(float(d["r_trunk"][i]), d["rhoa"][i], n_rings=nr)
    return rasterize_rings(rr,rad,float(d["r_trunk"][i])), time.time()-t
if __name__=="__main__":
    jobs=[("sw_test.npz",80,6),("sw_test.npz",30,12)]
    with Pool(2) as p:
        for f,n,nr in jobs:
            o=f"cls_sw_r{nr}.npy"
            if os.path.exists(o): continue
            t=time.time(); res=p.map(work,[(f,i,nr) for i in range(n)],chunksize=1)
            np.save(o,np.array([r[0] for r in res],np.float32)); np.save(f"cls_sw_r{nr}_time.npy",np.array([r[1] for r in res]))
            print("done",f,n,nr,time.time()-t,flush=True)
