"""Corrected generator: cell markers assigned from cell-centre radius (fixes nested-circle region-marker bug
that produced a sapwood core inside a heartwood annulus when r_hw > r_subring)."""
import sys, time, numpy as np, pygimli as pg, pygimli.meshtools as mt
from pygimli.physics import ert
import forward_gen as fg

def sample_model(rng, prior="matched"):
    r_trunk = max(2.0, rng.normal(5.74, 0.99))
    if prior == "matched":
        no_hw = rng.random() < 0.14
        if no_hw: r_hw = 0.0
        else:
            r_hw = min(max(0.0, rng.normal(2.42, 1.23)), 0.95 * r_trunk)
    else:  # rosewood-like: heartwood area fraction 52-93%
        while True:
            f = rng.normal(0.83, 0.12)
            if 0.52 <= f <= 0.93: break
        r_hw = r_trunk * np.sqrt(f)
    rho_sw1 = rng.uniform(10, 100)
    rho_sw2 = rho_sw1 * (1 + rng.uniform(-0.2, 0.2))
    rho_hw = rng.uniform(150, 520) if r_hw > 0 else 0.0
    return dict(r_trunk=r_trunk, r_hw=r_hw, r_subring=0.6 * r_trunk, rho_sw1=rho_sw1, rho_sw2=rho_sw2, rho_hw=rho_hw)

def build_mesh(m):
    n_seg = 72
    geom = mt.createCircle(pos=(0,0), radius=m["r_trunk"], nSegments=n_seg, marker=1, area=0.15)
    geom = geom + mt.createCircle(pos=(0,0), radius=m["r_subring"], nSegments=n_seg, marker=2, area=0.1)
    if m["r_hw"] > 0:
        geom = geom + mt.createCircle(pos=(0,0), radius=m["r_hw"], nSegments=n_seg, marker=3, area=0.05)
    mesh = mt.createMesh(geom, quality=32)
    cc = np.array([[c.center().x(), c.center().y()] for c in mesh.cells()])
    r = np.hypot(cc[:,0], cc[:,1])
    mk = np.where(r <= m["r_hw"], 3, np.where(r <= m["r_subring"], 2, 1)) if m["r_hw"] > 0 else np.where(r <= m["r_subring"], 2, 1)
    mesh.setCellMarkers(mk.astype(int))
    rhomap = [[1, m["rho_sw1"]], [2, m["rho_sw2"]]] + ([[3, m["rho_hw"]]] if m["r_hw"] > 0 else [])
    return mesh, rhomap

def simulate_clean(m):
    mesh, rhomap = build_mesh(m)
    sch = fg.build_scheme(m["r_trunk"])
    d = ert.simulate(mesh, scheme=sch, res=rhomap, noiseLevel=0.0, noiseAbs=0.0, verbose=False)
    return np.array(d["rhoa"])

def build_inputs(rhoa_clean, r_trunk, noise, rng):
    rhoa = rhoa_clean * (1 + rng.normal(0, noise, size=rhoa_clean.shape)) if noise > 0 else rhoa_clean.copy()
    pos = fg.electrode_positions(r_trunk); sch = fg.build_scheme(r_trunk)
    img, _ = fg.pseudosection_image(sch, rhoa, pos)
    return rhoa, img

if __name__ == "__main__":
    prior, N, out, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    rng = np.random.default_rng(seed); t0 = time.time()
    L = {k: [] for k in ["rhoa_clean","r_trunk","r_hw","rho_sw1","rho_sw2","rho_hw","gt_field","gt_mask","hw_mask"]}
    for i in range(N):
        m = sample_model(rng, prior)
        rc = simulate_clean(m)
        f, mk, hw = fg.rasterize_ground_truth(dict(m, rho_hw=m["rho_hw"] if m["r_hw"] > 0 else None))
        L["rhoa_clean"].append(rc); L["gt_field"].append(f); L["gt_mask"].append(mk); L["hw_mask"].append(hw)
        for k in ["r_trunk","r_hw","rho_sw1","rho_sw2","rho_hw"]: L[k].append(m[k])
        if (i+1) % 50 == 0: print(f"[{out}] {i+1}/{N} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out, **{k: np.array(v) for k, v in L.items()})
    print("DONE", out, time.time()-t0)
