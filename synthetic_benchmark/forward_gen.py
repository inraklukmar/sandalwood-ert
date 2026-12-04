"""
Synthetic ERT forward-data generator — sandalwood (Santalum album) fork of
the rosewood pilot's forward_gen.py.

Forked per claude/sandalwood-unet-plan-sep20-2026.md. Exactly one scientific
change from the rosewood version: resistivity calibration in sample_model()
is swapped from the old literature-proxied ranges (borrowed from non-
sandalwood hardwoods) to a lognormal fit against REAL sandalwood tissue
resistivity, extracted from 26 real sandalwood .model files (n=24 sapwood
trees, n=18 heartwood trees) — see claude/paper2-harvest-validation-scope.md,
"eleventh pass", and claude/sandalwood-unet-plan-sep20-2026.md for the
derivation. Geometry priors (r_trunk, r_hw truncated-normal parameters, 14%
no-heartwood rate) are UNCHANGED — they were already fit to sandalwood
(Kumar et al. 2011) and used as-is in the rosewood pilot too (a known,
disclosed domain mismatch for that pilot, not an error here).

Electrode scheme: canonical_scheme.json here is generated ALGORITHMICALLY
(ert_common.py::standard_dd_scheme(12), the wrap-around dipole-dipole
protocol used by the field instrument), not extracted from a real log --
verified before use, not assumed: standard_dd_scheme(12) was diffed against
the rosewood pilot's real-log-extracted canonical_scheme.json and produces
the EXACT SAME SET of 108 (A,B,M,N) quadrupoles (row order differs in the
MN-wraparound start point for some AB pairs, which does not matter --
real_data_pipeline.py's reorder_to_canonical() matches by value, not
position). This confirms the algorithmic scheme matches the real field
protocol for this instrument family, so it should be safe to use directly
for sandalwood real-field validation too, once those files are available --
but re-verify against an actual real sandalwood .xlsx log the first chance
you get, as the original plan recommended, rather than treating this as
beyond doubt.
"""
import json
import os
import numpy as np
import pygimli as pg
import pygimli.meshtools as mt
from pygimli.physics import ert

N_ELECTRODES = 12
GRID_SIZE = 64          # canonical square raster grid for ground-truth field
PSEUDO_GRID = 32         # pseudosection image size (matches existing CNN pipeline)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "canonical_scheme.json")) as f:
    CANONICAL_SCHEME = [tuple(q) for q in json.load(f)]  # 108 x (A,B,M,N), 1-indexed


def sample_model(rng):
    """Dimension sampling: Kumar et al. (2011) truncated-normal priors, UNCHANGED
    from the rosewood pilot (already sandalwood-calibrated).
    Resistivity sampling: CHANGED -- lognormal, calibrated against real
    sandalwood tissue resistivity (see module docstring)."""
    r_trunk = max(2.0, rng.normal(5.74, 0.99))
    no_hw = rng.random() < 0.14
    if no_hw:
        r_hw = 0.0
    else:
        r_hw = max(0.0, rng.normal(2.42, 1.23))
        r_hw = min(r_hw, 0.95 * r_trunk)
    # Real sandalwood calibration (method-of-moments lognormal fit, per-tree medians,
    # n=24 sapwood / n=18 heartwood real trees): sapwood mu=5.171 sigma=0.369,
    # heartwood mu=6.126 sigma=0.395, clipped to keep FEM inputs away from pathological
    # tails (sapwood [30,600], heartwood [100,1600] ohm-m).
    rho_sw1 = float(np.clip(rng.lognormal(mean=5.171, sigma=0.369), 30, 600))
    rho_sw2 = rho_sw1 * (1 + rng.uniform(-0.2, 0.2))   # sub-ring homogeneity perturbation, unchanged
    rho_hw = float(np.clip(rng.lognormal(mean=6.126, sigma=0.395), 100, 1600)) if r_hw > 0 else None
    r_subring = 0.6 * r_trunk   # sub-ring boundary (implementation choice, not in orig doc)
    return dict(r_trunk=r_trunk, r_hw=r_hw, r_subring=r_subring,
                rho_sw1=rho_sw1, rho_sw2=rho_sw2, rho_hw=rho_hw)


def electrode_positions(r_trunk, n_e=N_ELECTRODES):
    theta = 2 * np.pi * np.arange(n_e) / n_e
    return np.stack([r_trunk * np.cos(theta), r_trunk * np.sin(theta)], axis=1)


def build_mesh_and_rhomap(m):
    r_trunk, r_hw, r_sub = m["r_trunk"], m["r_hw"], m["r_subring"]
    n_seg = int(np.ceil(64 / N_ELECTRODES) * N_ELECTRODES)

    outer = mt.createCircle(pos=(0, 0), radius=r_trunk, nSegments=n_seg, marker=1, area=0.15)
    sub = mt.createCircle(pos=(0, 0), radius=r_sub, nSegments=n_seg, marker=2, area=0.1)
    geom = outer + sub
    rhomap = [[1, m["rho_sw1"]], [2, m["rho_sw2"]]]

    if r_hw > 0:
        hw = mt.createCircle(pos=(0, 0), radius=r_hw, nSegments=n_seg, marker=3, area=0.05)
        geom = geom + hw
        rhomap.append([3, m["rho_hw"]])

    mesh = mt.createMesh(geom, quality=32)
    return mesh, rhomap


def build_scheme(r_trunk):
    """Attach the canonical 108-quad scheme to electrodes on this sample's circle."""
    pos = electrode_positions(r_trunk)
    scheme = pg.DataContainerERT()
    for x, y in pos:
        scheme.createSensor([x, y])
    a, b, m, n = [], [], [], []
    for A, B, M, N in CANONICAL_SCHEME:
        a.append(A - 1); b.append(B - 1); m.append(M - 1); n.append(N - 1)  # 0-index
    scheme.resize(len(CANONICAL_SCHEME))
    scheme.set("a", a); scheme.set("b", b); scheme.set("m", m); scheme.set("n", n)
    scheme.set("valid", np.ones(len(CANONICAL_SCHEME)))
    return scheme


def rasterize_ground_truth(m, grid=GRID_SIZE):
    """Dense ground-truth rho(x,y) on a canonical grid, normalized radius [-1,1]."""
    r_trunk, r_hw, r_sub = m["r_trunk"], m["r_hw"], m["r_subring"]
    lin = np.linspace(-r_trunk, r_trunk, grid)
    X, Y = np.meshgrid(lin, lin)
    R = np.sqrt(X**2 + Y**2)
    field = np.full((grid, grid), np.nan)
    inside = R <= r_trunk
    field[inside] = m["rho_sw1"]
    field[R <= r_sub] = m["rho_sw2"]
    if r_hw > 0:
        field[R <= r_hw] = m["rho_hw"]
    mask = inside
    hw_mask = (R <= r_hw) if r_hw > 0 else np.zeros_like(inside, dtype=bool)
    return field, mask, hw_mask


def pseudosection_image(scheme, rhoa, electrode_pos, grid=PSEUDO_GRID):
    """Dipole-dipole pseudosection gridding."""
    from scipy.interpolate import griddata
    a = scheme.id("a"); b = scheme.id("b"); mI = scheme.id("m"); n = scheme.id("n")
    xs = []
    zs = []
    for i in range(len(rhoa)):
        pA, pB, pM, pN = electrode_pos[a[i]], electrode_pos[b[i]], electrode_pos[mI[i]], electrode_pos[n[i]]
        x_pseudo = (pA[0] + pB[0] + pM[0] + pN[0]) / 4
        mid_ab = (pA + pB) / 2
        mid_mn = (pM + pN) / 2
        z_pseudo = -np.linalg.norm(mid_ab - mid_mn) / 2
        xs.append(x_pseudo); zs.append(z_pseudo)
    xs = np.array(xs); zs = np.array(zs)
    xi = np.linspace(xs.min(), xs.max(), grid)
    zi = np.linspace(zs.min(), zs.max(), grid)
    XI, ZI = np.meshgrid(xi, zi)
    img = griddata((xs, zs), rhoa, (XI, ZI), method="linear")
    mask_real = ~np.isnan(img)
    fill = np.nanmean(rhoa)
    img = np.where(np.isnan(img), fill, img)
    return img.astype(np.float32), mask_real


def generate_one(rng, verbose=False):
    m = sample_model(rng)
    mesh, rhomap = build_mesh_and_rhomap(m)
    scheme = build_scheme(m["r_trunk"])
    data = ert.simulate(mesh, scheme=scheme, res=rhomap, noiseLevel=0.03,
                         noiseAbs=0.0, seed=int(rng.integers(0, 1e9)), verbose=False)
    rhoa = np.array(data["rhoa"])
    pos = electrode_positions(m["r_trunk"])
    img, pmask = pseudosection_image(scheme, rhoa, pos)
    field, mask, hw_mask = rasterize_ground_truth(m)
    if verbose:
        print("r_trunk", m["r_trunk"], "r_hw", m["r_hw"], "rhoa range", rhoa.min(), rhoa.max())
    return dict(model=m, rhoa=rhoa, pseudo_img=img, pseudo_mask=pmask,
                gt_field=field, gt_mask=mask, hw_mask=hw_mask)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for i in range(3):
        out = generate_one(rng, verbose=True)
        print(f"sample {i}: pseudo_img shape {out['pseudo_img'].shape}, "
              f"gt_field shape {out['gt_field'].shape}, "
              f"nan in rhoa: {np.isnan(out['rhoa']).sum()}")
