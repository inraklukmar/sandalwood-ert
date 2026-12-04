"""
Classical inversion baseline.

Note: pyGIMLi's high-level ert.ERTManager assumes a surface-array / half-space
survey (it auto-detects our fully-closed, all-electrodes-on-a-ring geometry as
a "topography" case and its sensitivity/Jacobian matrix comes out identically
zero for this configuration -- verified: the GN solver never moves off the
homogeneous starting model, chi^2 stays flat across iterations). Rather than
fight that mismatch, this implements a direct radially-binned Levenberg-
Marquardt inversion using the SAME validated forward solver as forward_gen.py
(guarantees no boundary-condition inconsistency between forward/inverse).

This is a real simplification worth stating plainly: the parameterization is
K concentric annular rings (piecewise-constant per ring), not a free per-cell
mesh. That is a legitimate classical approach for a problem whose own ground
truth is radially structured, and it does NOT know the true ring boundaries
(only that rings exist) -- but it is a coarser inversion than a full
Occam/Res2DInv-style per-cell reconstruction would be, and any accuracy
comparison should note that.
"""
import numpy as np
import pygimli as pg
import pygimli.meshtools as mt
from pygimli.physics import ert
from forward_gen import electrode_positions, N_ELECTRODES, CANONICAL_SCHEME, build_scheme

N_RINGS = 6


def build_ring_mesh(r_trunk, n_rings=N_RINGS):
    n_seg = int(np.ceil(64 / N_ELECTRODES) * N_ELECTRODES)
    radii = np.linspace(r_trunk / n_rings, r_trunk, n_rings)
    circles = [mt.createCircle(pos=(0, 0), radius=r, nSegments=n_seg,
                                marker=i + 1, area=0.15) for i, r in enumerate(radii)]
    geom = circles[0]
    for c in circles[1:]:
        geom = geom + c
    mesh = mt.createMesh(geom, quality=32)
    return mesh, radii


def forward_response(theta, mesh, scheme):
    """theta: log-resistivity per ring (n_rings,) -> simulated rhoa (n_quads,)"""
    rho = np.exp(theta)
    rhomap = [[i + 1, rho[i]] for i in range(len(rho))]
    data = ert.simulate(mesh, scheme=scheme, res=rhomap, noiseLevel=0.0,
                         noiseAbs=0.0, verbose=False)
    return np.array(data["rhoa"])


def invert_lm(r_trunk, rhoa_obs, n_rings=N_RINGS, n_iter=4, lam0=5.0, verbose=False):
    mesh, radii = build_ring_mesh(r_trunk, n_rings)
    scheme = build_scheme(r_trunk)
    theta = np.full(n_rings, np.log(np.median(rhoa_obs)))  # homogeneous start
    y = rhoa_obs
    logy = np.log(y)

    # first-order roughness (adjacent-ring smoothness) regularization matrix
    Wm = np.zeros((n_rings - 1, n_rings))
    for i in range(n_rings - 1):
        Wm[i, i] = -1; Wm[i, i + 1] = 1
    lam = lam0

    for it in range(n_iter):
        base = forward_response(theta, mesh, scheme)
        logbase = np.log(np.clip(base, 1e-6, None))
        # finite-difference Jacobian d(log rhoa)/d(log rho_ring)
        J = np.zeros((len(y), n_rings))
        eps = 0.02
        for k in range(n_rings):
            th2 = theta.copy(); th2[k] += eps
            resp2 = forward_response(th2, mesh, scheme)
            J[:, k] = (np.log(np.clip(resp2, 1e-6, None)) - logbase) / eps
        resid = logy - logbase
        # damped, regularized Gauss-Newton step in log-space
        JTJ = J.T @ J
        A = JTJ + lam * np.eye(n_rings) + 0.5 * (Wm.T @ Wm)
        b = J.T @ resid
        step = np.linalg.solve(A, b)
        theta_new = theta + step
        resp_new = forward_response(theta_new, mesh, scheme)
        rms_old = np.sqrt(np.mean((logy - logbase) ** 2))
        rms_new = np.sqrt(np.mean((logy - np.log(np.clip(resp_new, 1e-6, None))) ** 2))
        if verbose:
            print(f"iter {it}: rms {rms_old:.4f} -> {rms_new:.4f}, lam={lam:.3g}")
        if rms_new < rms_old:
            theta = theta_new
            lam = max(lam * 0.5, 1e-3)
        else:
            lam = lam * 3.0
    return np.exp(theta), radii


def rasterize_rings(rho_rings, radii, r_trunk, grid=64):
    lin = np.linspace(-r_trunk, r_trunk, grid)
    X, Y = np.meshgrid(lin, lin)
    R = np.sqrt(X**2 + Y**2)
    field = np.full((grid, grid), np.nan)
    inner = 0.0
    for rho, r_outer in zip(rho_rings, radii):
        field[(R <= r_outer) & (R > inner - 1e-9) if inner > 0 else (R <= r_outer)] = rho
        inner = r_outer
    field[R > r_trunk] = np.nan
    return field


if __name__ == "__main__":
    import time
    from forward_gen import generate_one
    rng = np.random.default_rng(7)
    out = generate_one(rng, verbose=True)
    t0 = time.time()
    rho_rings, radii = invert_lm(out["model"]["r_trunk"], out["rhoa"], verbose=True)
    dt = time.time() - t0
    print(f"ring inversion took {dt:.2f}s")
    print("recovered ring resistivities:", np.round(rho_rings, 1))
    print("ring outer radii:", np.round(radii, 2))
    field = rasterize_rings(rho_rings, radii, out["model"]["r_trunk"])
    gt = out["gt_field"]
    valid = ~np.isnan(field) & ~np.isnan(gt)
    err = field[valid] - gt[valid]
    print("MAE vs ground truth:", np.abs(err).mean(), "ground truth range:",
          np.nanmin(gt), np.nanmax(gt))
