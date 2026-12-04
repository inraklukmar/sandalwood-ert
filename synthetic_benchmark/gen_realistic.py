"""D4a. Realistic-stem generator (finite-element).  Same priors as gen_sw.py, plus switchable realism features:
  irreg : heartwood is an irregular, possibly off-centre region: boundary r(t)=r0*(1+sum_k a_k cos(k t+p_k)), k=2,3,4, centre moved by up to
          60 % of the free distance to the bark.  The equal-area radius is kept at the sampled value (unless the shape must shrink to fit).
  grad  : smooth radial moisture gradient: sapwood log-resistivity changes linearly with radius (total change exp(g), g~U(-0.8,0.8) from centre to bark),
          heartwood by exp(hg*r/R), hg~U(-0.3,0.3).
  crack : with probability 0.5, 1-2 radial cracks (wedge 4-15 deg wide, from 0.5-0.85 R to the bark), resistivity multiplied by 5-50.
          The training target field does NOT contain the cracks (the network must ignore them); the finite-element data do.
Modes: base | irreg | grad | crack | all.   Electrode-contact errors are applied later, on the readings (blockD4_realism.py).
Run from synthetic_benchmark:   python gen_realistic.py 1600 rg_all.npz 41 all
Every stem: heartwood area in the mesh is compared with the analytic area (area_ratio)."""
import sys, time, numpy as np, pygimli as pg, pygimli.meshtools as mt
from pygimli.physics import ert
import forward_gen as fg

def flags_of(mode): return dict(irreg=mode in ("irreg", "all"), grad=mode in ("grad", "all"), crack=mode in ("crack", "all"))

def boundary_r(th, m):
    s = np.ones_like(th)
    for k, a, p in zip(m["ks"], m["amps"], m["phs"]): s = s + a * np.cos(k * th + p)
    return m["r0"] * s

def hw_inside(x, y, m):
    dx, dy = x - m["cx"], y - m["cy"]; return np.hypot(dx, dy) <= boundary_r(np.arctan2(dy, dx), m)

def sample(rng, mode):
    f = flags_of(mode); rt = max(2.0, rng.normal(5.74, 0.99)); present = rng.random() >= 0.14
    r_eq = min(max(0.0, rng.normal(2.42, 1.23)), 0.95 * rt) if present else 0.0
    rho_sw1 = float(np.clip(rng.lognormal(5.171, 0.369), 30, 600)); sub = 1 + rng.uniform(-0.2, 0.2)
    rho_hw = float(np.clip(rng.lognormal(6.126, 0.395), 100, 1600)) if r_eq > 0 else 0.0
    g = rng.uniform(-0.8, 0.8) if f["grad"] else 0.0; hg = rng.uniform(-0.3, 0.3) if f["grad"] else 0.0
    ks, amps, phs = [2, 3, 4], [0.0, 0.0, 0.0], list(rng.uniform(0, 2 * np.pi, 3)); r0 = r_eq; cx = cy = 0.0
    if r_eq > 0 and f["irreg"]:
        amps = [float(rng.normal(0, 0.12 / (k - 1))) for k in ks]
        if sum(abs(a) for a in amps) > 0.6: amps = [a * 0.6 / sum(abs(b) for b in amps) for a in amps]
        th = np.linspace(0, 2 * np.pi, 720, endpoint=False); s = np.ones_like(th)
        for k, a, p in zip(ks, amps, phs): s = s + a * np.cos(k * th + p)
        r0 = r_eq / np.sqrt(np.mean(s ** 2)); rmax = r0 * s.max()
        if rmax > 0.88 * rt: r0 *= 0.88 * rt / rmax; rmax = 0.88 * rt
        r_eq = float(r0 * np.sqrt(np.mean(s ** 2))); free = 0.92 * rt - rmax
        off = rng.uniform(0, 0.6) * max(free, 0.0); ph = rng.uniform(0, 2 * np.pi); cx, cy = off * np.cos(ph), off * np.sin(ph)
    cracks = []
    if f["crack"] and rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 3))):
            cracks.append((float(rng.uniform(0, 2 * np.pi)), float(np.deg2rad(rng.uniform(4, 15))), float(rng.uniform(0.5, 0.85) * rt), float(np.exp(rng.uniform(np.log(5), np.log(50))))))
    return dict(r_trunk=rt, r_eq=r_eq, r0=r0, ks=ks, amps=amps, phs=phs, cx=cx, cy=cy, rho_sw1=rho_sw1, sub=sub, rho_hw=rho_hw, g=g, hg=hg, cracks=cracks)

def rho_at(x, y, m, crack=True):
    x = np.asarray(x, float); y = np.asarray(y, float); r = np.hypot(x, y); rt = m["r_trunk"]
    sw = m["rho_sw1"] * np.where(r <= 0.6 * rt, m["sub"], 1.0) * np.exp(m["g"] * (r / rt - 0.5))
    hw = hw_inside(x, y, m) if m["r_eq"] > 0 else np.zeros(r.shape, bool)
    rho = np.where(hw, m["rho_hw"] * np.exp(m["hg"] * r / rt), sw)
    if crack:
        for a, w, rs, fac in m["cracks"]:
            d = np.abs((np.arctan2(y, x) - a + np.pi) % (2 * np.pi) - np.pi); rho = np.where((d <= w / 2) & (r >= rs), rho * fac, rho)
    return rho, hw

def simulate(m):
    geom = mt.createCircle(pos=(0, 0), radius=m["r_trunk"], nSegments=72, marker=1, area=0.06)
    if m["r_eq"] > 0:
        t = np.linspace(0, 2 * np.pi, 120, endpoint=False); rr = boundary_r(t, m)
        verts = np.column_stack([m["cx"] + rr * np.cos(t), m["cy"] + rr * np.sin(t)])
        geom = geom + mt.createPolygon(verts.tolist(), isClosed=True, marker=3, area=0.04)
    mesh = mt.createMesh(geom, quality=32)
    cc = np.array([[c.center().x(), c.center().y()] for c in mesh.cells()]); vals, hw = rho_at(cc[:, 0], cc[:, 1], m, crack=True)
    ac = np.nan
    if m["r_eq"] > 0: ac = float(np.array([c.size() for c in mesh.cells()])[hw].sum() / (np.pi * m["r_eq"] ** 2))
    d = ert.simulate(mesh, scheme=fg.build_scheme(m["r_trunk"]), res=np.asarray(vals, float), noiseLevel=0.0, noiseAbs=0.0, verbose=False)
    return np.array(d["rhoa"]), ac

def raster(m, grid=64):
    lin = np.linspace(-m["r_trunk"], m["r_trunk"], grid); X, Y = np.meshgrid(lin, lin); inside = np.hypot(X, Y) <= m["r_trunk"]
    rho, hw = rho_at(X, Y, m, crack=False); f = np.full((grid, grid), np.nan); f[inside] = rho[inside]; return f, inside, hw & inside

if __name__ == "__main__":
    N, out, seed, mode = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng(seed); t0 = time.time()
    K = ["rhoa_clean", "r_trunk", "r_hw", "gt_d", "cx", "cy", "off_cm", "rho_sw1", "rho_hw", "g", "hg", "n_cracks", "area_ratio", "gt_field", "gt_mask", "hw_mask"]; L = {k: [] for k in K}
    for i in range(N):
        m = sample(rng, mode); rc, ac = simulate(m); f, mask, hw = raster(m)
        if m["r_eq"] > 0 and not (0.9 < ac < 1.1): print(f"  warning: stem {i} meshed/analytic heartwood area = {ac:.2f}", flush=True)
        for k, v in [("rhoa_clean", rc), ("r_trunk", m["r_trunk"]), ("r_hw", m["r_eq"]), ("gt_d", 2 * m["r_eq"]), ("cx", m["cx"]), ("cy", m["cy"]), ("off_cm", np.hypot(m["cx"], m["cy"])),
                     ("rho_sw1", m["rho_sw1"]), ("rho_hw", m["rho_hw"]), ("g", m["g"]), ("hg", m["hg"]), ("n_cracks", len(m["cracks"])), ("area_ratio", ac),
                     ("gt_field", f), ("gt_mask", mask), ("hw_mask", hw)]: L[k].append(v)
        if (i + 1) % 50 == 0: print(f"[{out}] {i+1}/{N} {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out, **{k: np.array(v) for k, v in L.items()}); print("DONE", out, f"{time.time()-t0:.0f}s")
