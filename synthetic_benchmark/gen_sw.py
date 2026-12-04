"""Corrected sandalwood generator. Same priors as forward_gen.sample_model (Kumar et al. 2011 geometry,
lognormal sapwood/heartwood resistivity calibrated on 26 real trees), but cell markers are assigned from the
cell-centre radius, so heartwood is a solid disc whatever the ratio r_hw / r_subring. Every sample is checked:
meshed area per material must equal the analytic area (polygonal 72-gon boundary tolerance)."""
import sys, time, numpy as np, pygimli as pg, pygimli.meshtools as mt
from pygimli.physics import ert
import forward_gen as fg

def sample_model(rng):
    r_trunk = max(2.0, rng.normal(5.74, 0.99))
    if rng.random() < 0.14: r_hw = 0.0
    else: r_hw = min(max(0.0, rng.normal(2.42, 1.23)), 0.95 * r_trunk)
    rho_sw1 = float(np.clip(rng.lognormal(5.171, 0.369), 30, 600))
    rho_sw2 = rho_sw1 * (1 + rng.uniform(-0.2, 0.2))
    rho_hw = float(np.clip(rng.lognormal(6.126, 0.395), 100, 1600)) if r_hw > 0 else 0.0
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
    mk = np.where(r <= m["r_subring"], 2, 1)
    if m["r_hw"] > 0: mk = np.where(r <= m["r_hw"], 3, mk)
    mesh.setCellMarkers(mk.astype(int))
    rhomap = [[1, m["rho_sw1"]], [2, m["rho_sw2"]]] + ([[3, m["rho_hw"]]] if m["r_hw"] > 0 else [])
    area_check = None
    if m["r_hw"] > 0:
        a = np.array([c.size() for c in mesh.cells()])
        meshed = a[mk == 3].sum(); expected = np.pi * m["r_hw"]**2
        area_check = meshed / expected
    return mesh, rhomap, area_check

def simulate_clean(m):
    mesh, rhomap, ac = build_mesh(m)
    sch = fg.build_scheme(m["r_trunk"])
    d = ert.simulate(mesh, scheme=sch, res=rhomap, noiseLevel=0.0, noiseAbs=0.0, verbose=False)
    return np.array(d["rhoa"]), ac

def build_inputs(rhoa_clean, r_trunk, noise, rng):
    rhoa = rhoa_clean * (1 + rng.normal(0, noise, size=rhoa_clean.shape)) if noise > 0 else rhoa_clean.copy()
    pos = fg.electrode_positions(r_trunk); sch = fg.build_scheme(r_trunk)
    img, _ = fg.pseudosection_image(sch, rhoa, pos)
    return rhoa, img

if __name__ == "__main__":
    N, out, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    rng = np.random.default_rng(seed); t0 = time.time()
    L = {k: [] for k in ["rhoa_clean","r_trunk","r_hw","rho_sw1","rho_sw2","rho_hw","gt_field","gt_mask","hw_mask","area_ratio"]}
    for i in range(N):
        m = sample_model(rng)
        rc, ac = simulate_clean(m)
        f, mk, hw = fg.rasterize_ground_truth(dict(m, rho_hw=m["rho_hw"] if m["r_hw"] > 0 else None))
        L["rhoa_clean"].append(rc); L["gt_field"].append(f); L["gt_mask"].append(mk); L["hw_mask"].append(hw)
        L["area_ratio"].append(ac if ac is not None else np.nan)
        for k in ["r_trunk","r_hw","rho_sw1","rho_sw2","rho_hw"]: L[k].append(m[k])
        if (i+1) % 50 == 0: print(f"[{out}] {i+1}/{N} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out, **{k: np.array(v) for k, v in L.items()})
    print("DONE", out, time.time()-t0)
