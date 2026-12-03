"""Node-wise hybrid models for static 2D plane-stress problems: TC:S in a boundary layer, BB or OSB in the bulk.

Every node i has one energy, chosen per node (sharp switch), written in the linearised bond stretches s_b:
  BB   W_i = 1/4 sum_b k_b V_j s_b^2                                   (k = c r, constant profile)
  TC:S W_i = 1/4 sum_b k_b V_j s_b^2 + 1/2 S_i^T Q_i S_i,  S_i = sum_b k_b V_j phi_b s_b,
       Q_i = M_i^{-1} (C - M_i/2) M_i^{-1},  M_i = sum_b k_b V_j phi_b phi_b^T          (exact nodal energy)
  OSB  W_i = (K/2 - G) theta_i^2 + (4G/m_i) sum_b V_j e_b^2,  theta_i = (2/m_i) sum_b r_b e_b V_j,  e = r s,
       m_i = sum_b r_b^2 V_j (own family; LPS with omega = 1, as dyn_tcbbpd.OSBModel)
Total energy E = sum_i V_i W_i = 1/2 s^T Ks s.  A BB node and a TC:S node share the pair term, so BB bulk + TC:S
layer with the same c is BB with Q_i = 0 in the bulk.  c is lattice-calibrated (TC 'L': the interior node has
the exact C11 and C12 with the TC coupling; at nu = 1/3 this is BB with the exact lattice C11).

Problems
  strip  periodic in x, free surfaces y = 0, H; tension / bending imposed through the periodic jump of the exact
         field (as surface_strip.py); outputs stiffness ratio, Poisson contraction, residual-force profile.
  hole   square plate [-W, W]^2 with a circular hole of radius a, remote tension sigma0 = 1 along x; the exact
         Kirsch displacement is prescribed on a 2 delta thick outer layer, so the hole is the only free surface
         and Kirsch is the exact solution of the finite domain.  Outputs: relative L2 displacement error of the
         free nodes, hoop stress at the hole edge (theta = 90 deg) and along the ligament, from the nodal
         least-squares strain eps_i = M_i^{-1} S_i (same post-processing for every model).
Models: 'BB', 'BB:L' (lattice c), 'OSB', 'TC:S' (everywhere), 'TC|BB' and 'TC|OSB' (TC:S on nodes within
        ell = delta of a free surface, BB or OSB elsewhere), 'nodal' / 'bond' (perifit v3 on BB, nu = 1/3 only).
Usage:  python hybrid.py strip | hole | patch | kirsch_check        (PERIFIT_SRC for the perifit models)
"""
import math
import os
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

sys.path.insert(0, os.environ.get("PERIFIT_SRC", ""))
SQ2 = math.sqrt(2.0)


def C_ps(nu, E=1.0):
    lam, mu = E * nu / (1 - nu ** 2), E / (2 * (1 + nu))
    C = np.zeros((3, 3)); C[:2, :2] = lam; C += 2 * mu * np.eye(3)
    return C


def phi_of(n):
    return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, SQ2 * n[:, 0] * n[:, 1]])


# ------------------------------------------------------------------------------------------------ calibration
def pv_beta(r, dx, m, pv):
    """Partial-volume factor (dyn3d.family_offsets): 1 inside (m - 1/2) dx, linear to 0 at (m + 1/2) dx."""
    if not pv:
        return np.ones_like(r)
    q = r / dx
    return np.where(q <= m - 0.5, 1.0, m + 0.5 - q)


def bond_radius(m, dx, pv):
    return (m + 0.5) * dx if pv else m * (1 + dx / 100) * dx


def lattice_c(nu, m, dx, E=1.0, pv=False):
    """TC 'L' constants on the regular lattice (constant profile): c, zeta such that the interior node has the
    exact plane-stress C11, C12.  At nu = 1/3, zeta = 0 and c gives BB the exact C11."""
    k = int(math.ceil(m)) + 1
    off = np.array([(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1)
                    if 0 < (a * a + b * b) * dx * dx <= bond_radius(m, dx, pv) ** 2 * (1 + 1e-10)], float) * dx
    r = np.linalg.norm(off, axis=1); ph = phi_of(off / r[:, None]); w = r * dx * dx * pv_beta(r, dx, m, pv)   # c = 1
    M = ph.T @ (w[:, None] * ph); N = 0.5 * w.sum()
    QT = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]]) / (2 * N)
    Bm, T = 0.5 * M, M @ QT @ M
    zeta = (nu * Bm[0, 0] - Bm[0, 1]) / (T[0, 1] - nu * T[0, 0])
    C11 = E / (1 - nu ** 2)
    return C11 / (Bm[0, 0] + zeta * T[0, 0]), zeta


# ------------------------------------------------------------------------------------------------ geometry
class Grid:
    """Nodes X, volumes V, bonds (i < j), bond vectors xi (periodic-aware), horizon delta."""
    def __init__(self, X, V, bonds, xi, delta, dx, m, pv):
        self.X, self.V, self.bonds, self.xi, self.delta, self.dx, self.m, self.pv = X, V, bonds, xi, delta, dx, m, pv
        r = np.linalg.norm(xi, axis=1)
        self.beta = pv_beta(r, dx, m, pv)
        cnt = np.bincount(bonds[:, 0], minlength=len(X)) + np.bincount(bonds[:, 1], minlength=len(X))
        self.truncated = cnt < cnt.max()                                 # reference family cut by a surface


def strip_grid(H, dx, m, pv=False):
    delta = m * dx if pv else m * (1 + dx / 100) * dx
    R = bond_radius(m, dx, pv)
    nx = int(math.ceil(2 * R / dx)) + 2; L = nx * dx
    ny = int(round(H / dx))
    Xg, Yg = np.meshgrid(np.arange(nx) * dx, (np.arange(ny) + 0.5) * dx, indexing="ij")
    X = np.column_stack([Xg.ravel(), Yg.ravel()])
    pairs = cKDTree(X, boxsize=[L, 1e6]).query_pairs(R * (1 + 1e-10), output_type="ndarray")
    pairs = np.sort(pairs, axis=1); bonds = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    xi = X[bonds[:, 1]] - X[bonds[:, 0]]; xi[:, 0] -= L * np.round(xi[:, 0] / L)
    g = Grid(X, np.full(len(X), dx * dx), bonds, xi, delta, dx, m, pv)
    g.L, g.H = L, H
    g.surf_dist = np.minimum(X[:, 1], H - X[:, 1])                    # distance to the free surfaces
    return g


def hole_grid(a, W, dx, m, pv=False):
    delta = m * dx if pv else m * (1 + dx / 100) * dx
    R = bond_radius(m, dx, pv)
    n = int(round(2 * W / dx))
    c = (np.arange(n) + 0.5) * dx - W
    Xg, Yg = np.meshgrid(c, c, indexing="ij")
    X = np.column_stack([Xg.ravel(), Yg.ravel()])
    X = X[np.hypot(X[:, 0], X[:, 1]) > a]
    pairs = cKDTree(X).query_pairs(R * (1 + 1e-10), output_type="ndarray")
    pairs = np.sort(pairs, axis=1); bonds = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    g = Grid(X, np.full(len(X), dx * dx), bonds, X[bonds[:, 1]] - X[bonds[:, 0]], delta, dx, m, pv)
    g.a, g.W = a, W
    g.surf_dist = np.hypot(X[:, 0], X[:, 1]) - a                      # distance to the hole (the free surface)
    g.fixed = np.max(np.abs(X), axis=1) > W - 2 * R                  # 2 delta outer layer: Kirsch prescribed
    # the outer edge is not a free surface: its truncated nodes are prescribed and 2 delta away from free nodes
    g.truncated &= g.surf_dist < 2 * R
    return g


# ------------------------------------------------------------------------------------------------ assembly
def assemble(g, model, nu, c, factor=None, ell=None, Ct=None):
    """B (s = B u) and Ks (E = 1/2 s^T Ks s) for a model name (see module docstring).  Ct: target C of the TC:S
    nodes (Mandel, default the isotropic plane-stress C of nu)."""
    X, V, (I, J), xi = g.X, g.V, g.bonds.T, g.xi
    n, nb = len(X), len(I)
    r = np.linalg.norm(xi, axis=1); e = xi / r[:, None]; ph = phi_of(e)
    rows = np.repeat(np.arange(nb), 4)
    cols = np.column_stack([2 * I, 2 * I + 1, 2 * J, 2 * J + 1]).ravel()
    B = csr_matrix(((np.column_stack([-e, e]) / r[:, None]).ravel(), (rows, cols)), shape=(nb, 2 * n))
    ell = g.delta if ell is None else ell
    # node labels: 0 BB, 1 TC:S, 2 OSB
    lab = np.zeros(n, int)
    if model == "TC:S":
        lab[:] = 1
    elif model == "OSB":
        lab[:] = 2
    elif model.startswith("TC|"):
        lab[:] = 2 if model.endswith("OSB") else 0
        lab[g.truncated if ell is None else g.surf_dist < ell] = 1     # layer: truncated reference families
    k = c * r * (np.ones(nb) if factor is None else factor)
    K2, G = 1 / (2 * (1 - nu)), 1 / (2 * (1 + nu))                  # E = 1, plane stress
    VJ, VI = V[J] * g.beta, V[I] * g.beta                           # partial volumes
    m_i = np.bincount(I, r * r * VJ, n) + np.bincount(J, r * r * VI, n)
    ends = ((I, VJ), (J, VI))
    # per half-bond (end node p, other volume Vo): diagonal weight a_pb in W_p
    diag = np.zeros(nb)
    for p, Vo in ends:
        a = np.where(lab[p] == 2, 4 * G * Vo * r * r / m_i[p], 0.25 * k * Vo)
        diag += 2 * V[p] * a
    Ks = diags(diag)
    # node terms: TC (3 rows) and OSB (1 row)
    Arow, Acol, Aval, blocks = [], [], [], []
    tc = np.flatnonzero(lab == 1); osb = np.flatnonzero(lab == 2)
    row_tc = -np.ones(n, int); row_tc[tc] = 3 * np.arange(len(tc))
    row_os = -np.ones(n, int); row_os[osb] = 3 * len(tc) + np.arange(len(osb))
    nrow = 3 * len(tc) + len(osb)
    if len(tc):
        M = np.zeros((n, 3, 3))
        for p, Vo in ends:
            for a_ in range(3):
                for b_ in range(3):
                    M[:, a_, b_] += np.bincount(p, k * Vo * ph[:, a_] * ph[:, b_], n)
        Mt = M[tc]; Mi = np.linalg.inv(Mt)
        Q = Mi @ ((C_ps(nu) if Ct is None else Ct)[None] - 0.5 * Mt) @ Mi
        for p, Vo in ends:
            sel = lab[p] == 1
            for a_ in range(3):
                Arow.append(row_tc[p[sel]] + a_); Acol.append(np.flatnonzero(sel)); Aval.append(k[sel] * Vo[sel] * ph[sel, a_])
        qi = row_tc[tc][:, None, None] + np.arange(3)[None, :, None] + 0 * np.arange(3)[None, None, :]
        qj = row_tc[tc][:, None, None] + 0 * np.arange(3)[None, :, None] + np.arange(3)[None, None, :]
        blocks.append((qi.ravel(), qj.ravel(), (V[tc][:, None, None] * Q).ravel()))
    if len(osb):
        for p, Vo in ends:
            sel = lab[p] == 2
            Arow.append(row_os[p[sel]]); Acol.append(np.flatnonzero(sel)); Aval.append(r[sel] ** 2 * Vo[sel])
        q = (4 * K2 - 8 * G) / m_i[osb] ** 2                         # (K/2 - G) theta^2 = 1/2 q (g.s)^2
        blocks.append((row_os[osb], row_os[osb], V[osb] * q))
    if nrow:
        A = csr_matrix((np.concatenate(Aval), (np.concatenate(Arow), np.concatenate(Acol))), shape=(nrow, nb))
        Qb = csr_matrix((np.concatenate([b[2] for b in blocks]), (np.concatenate([b[0] for b in blocks]),
                         np.concatenate([b[1] for b in blocks]))), shape=(nrow, nrow))
        Ks = Ks + A.T @ Qb @ A
    return B, Ks.tocsr(), lab


def nodal_strain(g, s):
    """Least-squares strain eps_i = M_i^{-1} S_i (weights r V, constant profile), Mandel components."""
    X, V, (I, J), xi = g.X, g.V, g.bonds.T, g.xi
    n = len(X); r = np.linalg.norm(xi, axis=1); ph = phi_of(xi / r[:, None])
    M = np.zeros((n, 3, 3)); S = np.zeros((n, 3))
    for p, Vo in ((I, V[J] * g.beta), (J, V[I] * g.beta)):
        w = r * Vo
        for a_ in range(3):
            S[:, a_] += np.bincount(p, w * ph[:, a_] * s, n)
            for b_ in range(3):
                M[:, a_, b_] += np.bincount(p, w * ph[:, a_] * ph[:, b_], n)
    return np.linalg.solve(M, S[..., None])[..., 0]


def perifit_factor(g, method):
    import perifit
    cr = perifit.surface_correction(g.X, g.V, g.delta, method=method, bonds=g.bonds)
    assert np.array_equal(cr.bonds, g.bonds)
    return cr.factor


# ------------------------------------------------------------------------------------------------ strip
def strip_exact(case, P, H, nu):
    x, y = P.T
    if case == "tension":
        return np.column_stack([x, -nu * y])
    cc = H / 2
    return np.column_stack([x * (y - cc), -0.5 * (x ** 2 + nu * (y - cc) ** 2)])


def solve_strip(g, case, model, nu, c, factor=None):
    B, Ks, lab = assemble(g, model, nu, c, factor)
    I = g.bonds[:, 0]; r = np.linalg.norm(g.xi, axis=1)
    ue_i = strip_exact(case, g.X[I], g.H, nu); ue_j = strip_exact(case, g.X[I] + g.xi, g.H, nu)
    se = np.einsum("ij,ij->i", g.xi / r[:, None], ue_j - ue_i) / r
    K = (B.T @ Ks @ B).tocsr(); f0 = B.T @ (Ks @ se)                 # residual force of the exact field
    free = np.arange(2, 2 * len(g.X))
    w = np.zeros(2 * len(g.X)); w[free] = spsolve(K[free][:, free].tocsc(), -f0[free])
    s = B @ w + se
    E = 0.5 * s @ (Ks @ s)
    Eex = 0.5 * g.L * (g.H if case == "tension" else g.H ** 3 / 12)
    u = w.reshape(-1, 2) + strip_exact(case, g.X, g.H, nu)
    y = g.X[:, 1]; top, bot = y > y.max() - 1e-9, y < y.min() + 1e-9
    contr = (u[top, 1].mean() - u[bot, 1].mean()) / (-nu * (y.max() - y.min())) if case == "tension" else np.nan
    return E / Eex - 1, contr - 1, f0.reshape(-1, 2), lab


PERIFIT_CONV = ("BB", "nodal", "bond")       # perifit's convention: no partial volumes, c = 9/(pi delta^3)
MODELS_13 = ["BB", "nodal", "bond", "BB:L", "TC|BB", "OSB", "TC|OSB", "TC:S"]
MODELS_03 = ["OSB", "TC|OSB", "TC:S"]


def setup(mod, gp, gq, nu, m):
    """Grid, c, base model and perifit factor for a model name.  gp: perifit-convention grid, gq: partial volumes."""
    if mod in PERIFIT_CONV:
        fac = None if mod == "BB" else (perifit_factor_strip(gp, mod) if hasattr(gp, "L") else perifit_factor(gp, mod))
        return gp, 9 / (math.pi * gp.delta ** 3), "BB", fac
    cL, _ = lattice_c(nu, m, gq.dx, pv=True)
    return gq, cL, ("BB" if mod == "BB:L" else mod), None


def strip_study(m=4.0, H=1.0):
    os.makedirs("results/hybrid", exist_ok=True)
    out = open(f"results/hybrid/strip_m{m:g}.csv", "w")
    out.write("nu,case,n,model,stiff_err,contr_err,tc_fraction\n")
    for nu, models in ((1 / 3, MODELS_13), (0.3, MODELS_03)):
        for n in (25, 50, 100, 200):
            dx = H / n; gp = strip_grid(H, dx, m, pv=False); gq = strip_grid(H, dx, m, pv=True)
            for case in ("tension", "bending"):
                for mod in models:
                    g, c, base, fac = setup(mod, gp, gq, nu, m)
                    ke, ce, _, lab = solve_strip(g, case, base, nu, c, fac)
                    out.write(f"{nu:.4f},{case},{n},{mod},{ke:.6e},{ce:.6e},{np.mean(lab == 1):.4f}\n"); out.flush()
                    print(f"nu={nu:.3f} {case:8s} n={n:4d} {mod:7s} stiffness {ke * 100:+8.4f}%"
                          + (f"  contraction {ce * 100:+7.3f}%" if case == "tension" else "")
                          + f"  TC nodes {np.mean(lab == 1) * 100:5.1f}%", flush=True)


_PF = {}


def perifit_factor_strip(g, method):
    """perifit weights on the periodic strip, via surface_strip.py's periodic wrappers (verified there)."""
    import surface_strip as SS
    key = (method, len(g.X), g.dx)
    if key not in _PF:
        st = SS.Strip(g.H, g.dx, g.m, "cell")
        assert np.array_equal(st.bonds, g.bonds)
        _PF[key] = SS.factors(st, method, {})
    return _PF[key]


def patch(m=4.0, n=50, H=1.0):
    """Residual force of the exact tension field across the thickness (spurious forces), per model."""
    os.makedirs("results/hybrid", exist_ok=True)
    g = strip_grid(H, H / n, m, pv=True); col = g.X[:, 0] < 1e-12
    rows = {}
    for nu, models in ((1 / 3, ["BB:L", "TC:S", "TC|BB"]), (0.3, ["OSB", "TC:S", "TC|OSB"])):
        cL, _ = lattice_c(nu, m, g.dx, pv=True)
        for mod in models:
            base = "BB" if mod == "BB:L" else mod
            _, _, f0, _ = solve_strip(g, "tension", base, nu, cL)
            rows[f"{mod}@{nu:.2f}"] = np.linalg.norm(f0[col], axis=1) / (g.dx * g.dx)   # force density / (E eps)
    with open(f"results/hybrid/patch_m{m:g}_n{n}.csv", "w") as out:
        out.write("y_over_delta," + ",".join(rows) + "\n")
        for k, yy in enumerate(g.X[col, 1]):
            out.write(f"{min(yy, H - yy) / g.delta:.4f}," + ",".join(f"{v[k]:.6e}" for v in rows.values()) + "\n")
    for key, v in rows.items():
        mid = v[(g.X[col, 1] > 3 * g.delta) & (g.X[col, 1] < H - 3 * g.delta)]
        print(f"{key:12s} max residual force density {v.max():.3e}   beyond 3 delta {mid.max():.1e}")


# ------------------------------------------------------------------------------------------------ hole
def kirsch(P, a, nu, s0=1.0):
    """Plane-stress Kirsch solution, remote sigma_xx = s0: displacement and hoop stress."""
    x, y = P.T; r = np.hypot(x, y); t = np.arctan2(y, x)
    G = 1 / (2 * (1 + nu)); kap = (3 - nu) / (1 + nu)
    ur = s0 / (4 * G) * (r * ((kap - 1) / 2 + np.cos(2 * t)) + a * a / r * (1 + (1 + kap) * np.cos(2 * t))
                         - a ** 4 / r ** 3 * np.cos(2 * t))
    ut = s0 / (4 * G) * ((1 - kap) * a * a / r - r - a ** 4 / r ** 3) * np.sin(2 * t)
    u = np.column_stack([ur * np.cos(t) - ut * np.sin(t), ur * np.sin(t) + ut * np.cos(t)])
    stt = s0 / 2 * (1 + a * a / r ** 2) - s0 / 2 * (1 + 3 * a ** 4 / r ** 4) * np.cos(2 * t)
    return u, stt


def kirsch_check():
    """Kirsch displacement -> strain (finite differences) -> Hooke stress vs closed-form hoop stress."""
    a, nu, h = 1.0, 0.3, 1e-6
    P = np.array([[0.0, 1.3], [1.7, 0.4], [-0.9, -1.6]])
    _, stt = kirsch(P, a, nu)
    for p, s in zip(P, stt):
        dux = (kirsch(p[None] + [h, 0], a, nu)[0] - kirsch(p[None] - [h, 0], a, nu)[0])[0] / (2 * h)
        duy = (kirsch(p[None] + [0, h], a, nu)[0] - kirsch(p[None] - [0, h], a, nu)[0])[0] / (2 * h)
        e = np.array([dux[0], duy[1], (dux[1] + duy[0]) / SQ2])
        sig = C_ps(nu) @ e; t = math.atan2(p[1], p[0])
        sxx, syy, sxy = sig[0], sig[1], sig[2] / SQ2
        st = sxx * math.sin(t) ** 2 + syy * math.cos(t) ** 2 - 2 * sxy * math.sin(t) * math.cos(t)
        print(f"point {p}: hoop from Hooke {st:.8f}, closed form {s:.8f}")
    # traction-free hole edge
    t = np.linspace(0.1, 3.0, 5); P = 1.0000001 * np.column_stack([np.cos(t), np.sin(t)])
    print("hoop at r = a:", np.round(kirsch(P, a, nu)[1], 6), " expected 1 - 2 cos 2t:", np.round(1 - 2 * np.cos(2 * t), 6))


def hoop(g, s, nu):
    """Hoop stress from the nodal least-squares strain (the same post-processing for every model)."""
    sig = nodal_strain(g, s) @ C_ps(nu).T
    t = np.arctan2(g.X[:, 1], g.X[:, 0])
    return sig[:, 0] * np.sin(t) ** 2 + sig[:, 1] * np.cos(t) ** 2 - SQ2 * sig[:, 2] * np.sin(t) * np.cos(t)


def amg_solve(A, b):
    """SPD solve: direct for small systems, smoothed-aggregation AMG + CG (rtol 1e-11) otherwise."""
    if A.shape[0] < 30000:
        return spsolve(A.tocsc(), b)
    import pyamg
    from scipy.sparse.linalg import cg
    ml = pyamg.smoothed_aggregation_solver(A.tocsr(), symmetry="symmetric", max_coarse=500)
    x, info = cg(A, b, rtol=1e-11, maxiter=5000, M=ml.aspreconditioner())
    if info:
        print("  CG did not converge:", info, flush=True)
    return x


def solve_hole(g, model, nu, c, factor=None):
    B, Ks, lab = assemble(g, model, nu, c, factor)
    K = (B.T @ Ks @ B).tocsr()
    ue, _ = kirsch(g.X, g.a, nu)
    fixed = np.repeat(g.fixed, 2); free = ~fixed
    u = ue.ravel().copy()
    t0 = time.perf_counter()
    u[free] = amg_solve(K[free][:, free], -(K[free][:, fixed] @ u[fixed]))
    t_solve = time.perf_counter() - t0
    U = u.reshape(-1, 2); fr = ~g.fixed
    err = np.linalg.norm(U[fr] - ue[fr]) / np.linalg.norm(ue[fr])
    return err, hoop(g, B @ u, nu), hoop(g, B @ ue.ravel(), nu), lab, t_solve


def hole_study(m=4.0, a=1.0, W=4.0):
    """Hoop stress columns: model (LS strain of the PD solution), exact-pp (the same LS strain of the exact Kirsch
    displacement: the post-processing bias), and Kirsch's closed form at the node."""
    os.makedirs("results/hybrid", exist_ok=True)
    out = open(f"results/hybrid/hole_m{m:g}.csv", "w")
    out.write("nu,n,model,u_err,hoop_edge,hoop_edge_exact_pp,hoop_edge_kirsch,tc_fraction,solve_s\n")
    prof = open(f"results/hybrid/hole_profile_m{m:g}.csv", "w")
    prof.write("nu,n,model,y,hoop,hoop_exact_pp,hoop_kirsch\n")
    for nu, models in ((1 / 3, MODELS_13), (0.3, MODELS_03)):
        for n in (10, 20, 30):
            dx = a / n; gp = hole_grid(a, W, dx, m, pv=False); gq = hole_grid(a, W, dx, m, pv=True)
            assert np.array_equal(gp.X, gq.X)
            lig = (np.abs(gq.X[:, 0]) < dx) & (gq.X[:, 0] > 0) & (gq.X[:, 1] > 0) & ~gq.fixed   # column next to x = 0
            edge = np.flatnonzero(lig)[np.argmin(gq.X[lig, 1])]
            _, sk = kirsch(gq.X, a, nu)
            for mod in models:
                g, c, base, fac = setup(mod, gp, gq, nu, m)
                err, st, spp, lab, ts = solve_hole(g, base, nu, c, fac)
                out.write(f"{nu:.4f},{n},{mod},{err:.6e},{st[edge]:.6f},{spp[edge]:.6f},{sk[edge]:.6f},"
                          f"{np.mean(lab == 1):.4f},{ts:.2f}\n"); out.flush()
                for k in np.flatnonzero(lig):
                    prof.write(f"{nu:.4f},{n},{mod},{g.X[k, 1]:.6f},{st[k]:.6f},{spp[k]:.6f},{sk[k]:.6f}\n")
                prof.flush()
                print(f"nu={nu:.3f} n={n:3d} N={len(g.X):6d} {mod:7s} u err {err * 100:7.3f}%  hoop at edge node "
                      f"{st[edge]:.4f} (exact pp {spp[edge]:.4f}, Kirsch {sk[edge]:.4f})  "
                      f"TC nodes {np.mean(lab == 1) * 100:5.1f}%  solve {ts:.1f}s", flush=True)


if __name__ == "__main__":
    {"strip": strip_study, "hole": hole_study, "patch": patch, "kirsch_check": kirsch_check}[sys.argv[1]]()
