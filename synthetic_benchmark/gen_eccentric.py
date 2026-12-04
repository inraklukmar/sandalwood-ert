"""C2a. Simulate stems with off-centre and elliptical heartwood (no training; test data only).
Four groups of N stems each, same priors as gen_sw.py except: heartwood present in every stem (equal-area radius >= 0.8 cm),
no sub-ring perturbation (rho_sw2 = rho_sw1) so the ONLY change between groups is the heartwood position/shape.
  centred   : circular heartwood at the centre (control for this generator)
  offset30  : circular, centre moved 30 % of the free distance towards the bark
  offset60  : circular, centre moved 60 % of the free distance
  ellipse15 : centred ellipse, axis ratio 1.5, same area as the circle, random orientation
Ground-truth diameter = equal-area diameter = 2 x equal-area radius.
Run from synthetic_benchmark:   python gen_eccentric.py 30 sw_ecc.npz 7"""
import sys, time, numpy as np, pygimli as pg, pygimli.meshtools as mt
from pygimli.physics import ert
import forward_gen as fg, gen_sw as g

GROUPS = [("centred", 0.0, 1.0), ("offset30", 0.3, 1.0), ("offset60", 0.6, 1.0), ("ellipse15", 0.0, 1.5)]

def sample(rng, off, ar):
    rt = max(2.0, rng.normal(5.74, 0.99))
    for _ in range(1000):
        r_eq = rng.normal(2.42, 1.23)
        if r_eq >= 0.8: break
    r_eq = min(r_eq, 0.8 * rt / np.sqrt(ar)); a, b = r_eq * np.sqrt(ar), r_eq / np.sqrt(ar)
    off_cm = off * (0.9 * rt - a); phi_c = rng.uniform(0, 2 * np.pi); phi_e = rng.uniform(0, np.pi)
    rho_sw = float(np.clip(rng.lognormal(5.171, 0.369), 30, 600)); rho_hw = float(np.clip(rng.lognormal(6.126, 0.395), 100, 1600))
    return dict(r_trunk=rt, r_eq=r_eq, a=a, b=b, cx=off_cm * np.cos(phi_c), cy=off_cm * np.sin(phi_c), phi=phi_e, off_cm=off_cm,
                rho_sw=rho_sw, rho_hw=rho_hw)

def inside_hw(x, y, m):
    dx, dy = x - m["cx"], y - m["cy"]; c, s = np.cos(m["phi"]), np.sin(m["phi"])
    u, v = dx * c + dy * s, -dx * s + dy * c
    return (u / m["a"]) ** 2 + (v / m["b"]) ** 2 <= 1.0

def simulate(m):
    geom = mt.createCircle(pos=(0, 0), radius=m["r_trunk"], nSegments=72, marker=1, area=0.15)
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False); c, s = np.cos(m["phi"]), np.sin(m["phi"])
    xe, ye = m["a"] * np.cos(t), m["b"] * np.sin(t)
    verts = np.column_stack([m["cx"] + xe * c - ye * s, m["cy"] + xe * s + ye * c])
    geom = geom + mt.createPolygon(verts.tolist(), isClosed=True, marker=3, area=0.05)
    mesh = mt.createMesh(geom, quality=32)
    cc = np.array([[q.center().x(), q.center().y()] for q in mesh.cells()])
    mk = np.where(inside_hw(cc[:, 0], cc[:, 1], m), 3, 1); mesh.setCellMarkers(mk.astype(int))
    area = np.array([q.size() for q in mesh.cells()])[mk == 3].sum() / (np.pi * m["a"] * m["b"])
    d = ert.simulate(mesh, scheme=fg.build_scheme(m["r_trunk"]), res=[[1, m["rho_sw"]], [3, m["rho_hw"]]], noiseLevel=0.0, noiseAbs=0.0, verbose=False)
    return np.array(d["rhoa"]), float(area)

def raster(m, grid=64):
    lin = np.linspace(-m["r_trunk"], m["r_trunk"], grid); X, Y = np.meshgrid(lin, lin); inside = np.hypot(X, Y) <= m["r_trunk"]
    hw = inside & inside_hw(X, Y, m); f = np.full((grid, grid), np.nan); f[inside] = m["rho_sw"]; f[hw] = m["rho_hw"]
    return f, inside, hw

if __name__ == "__main__":
    N, out, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); rng = np.random.default_rng(seed); t0 = time.time()
    K = ["rhoa", "pseudo_img", "r_trunk", "r_eq", "gt_d", "off_cm", "cx", "cy", "ar", "phi", "gt_field", "gt_mask", "hw_mask", "area_ratio", "rho_sw", "rho_hw", "group"]
    L = {k: [] for k in K}
    for gname, off, ar in GROUPS:
        for i in range(N):
            m = sample(rng, off, ar); rc, ac = simulate(m)
            if not (0.9 < ac < 1.1): print(f"  warning: {gname} {i} meshed/analytic heartwood area = {ac:.2f}", flush=True)
            rhoa = np.clip(rc * (1 + rng.normal(0, 0.03, rc.shape)), 1e-3, None)     # 3 % noise, as in training
            img, _ = fg.pseudosection_image(fg.build_scheme(m["r_trunk"]), rhoa, fg.electrode_positions(m["r_trunk"]))
            f, mask, hw = raster(m)
            for k, v in [("rhoa", rhoa), ("pseudo_img", img), ("r_trunk", m["r_trunk"]), ("r_eq", m["r_eq"]), ("gt_d", 2 * m["r_eq"]), ("off_cm", m["off_cm"]),
                         ("cx", m["cx"]), ("cy", m["cy"]), ("ar", ar), ("phi", m["phi"]), ("gt_field", f), ("gt_mask", mask), ("hw_mask", hw),
                         ("area_ratio", ac), ("rho_sw", m["rho_sw"]), ("rho_hw", m["rho_hw"]), ("group", gname)]: L[k].append(v)
            if (i + 1) % 10 == 0: print(f"{gname} {i+1}/{N}  {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out, **{k: np.array(v) for k, v in L.items()}); print("DONE", out, f"{time.time()-t0:.0f}s")
