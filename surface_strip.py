"""A clean surface-effect example: an infinite strip with two free surfaces (periodic in x).

Why this example
----------------
The cantilever benchmark mixes the surface effect with three other errors: the end shear applied as point forces on
one node column, the clamp, and (for perifit's bond weights) interior spurious forces.  Here none of them exists:

* the strip 0 <= y <= H is periodic in x (period L > 2 delta), so there are no ends, no clamp and no applied load;
* the macroscopic deformation is imposed through the periodic jump of the exact field, u = u_exact + w with w
  periodic, and the discrete fluctuation w is solved for (energy minimum);
* the only boundaries are the free surfaces y = 0 and y = H.

Two load cases, plane stress, E = 1 (exact elasticity, traction-free faces):
    tension  u = (eps x, -nu eps y)                                 stiffness  E H
    bending  u = (kap x (y-c), -kap/2 (x^2 + nu (y-c)^2)), c = H/2   stiffness  E H^3/12
Measures: the effective stiffness (energy per period / exact energy), the Poisson contraction of the thickness, and
the nodal energy density across the thickness.

Grids: 'cell'   node rows at (k + 1/2) dx, volume dx^2 (the volumes are exact; no boundary-volume ambiguity)
       'vertex' node rows at k dx (y = 0 and y = H carry nodes) with volume dx^2 (perifit's grid)
       'trap'   the vertex grid with consistent volumes dx^2/2 on the two surface rows

Methods: 'BB' standard bond-based PD; 'nodal' and 'bond' perifit v3 surface corrections, computed with perifit's own
routines (local systems, targets, global weight solve; the bond-weight moment system and active-set LSMR are copied
verbatim) on periodic bond vectors; 'TC:S' and 'TC:PS' TC-BBPD with the nodal S correction (constant / parabolic
profile).  At nu = 1/3 in plane stress TC's bulk coupling vanishes, so only the surface treatment differs.

Usage:  python surface_strip.py check | conv | thick | profile | nu      (PERIFIT_SRC = folder of the perifit package)
"""
import math
import os
import sys
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix, diags
from scipy.sparse.linalg import spsolve, LinearOperator, lsmr
from scipy.spatial import cKDTree

sys.path.insert(0, os.environ.get("PERIFIT_SRC", ""))
from perifit.core.bond_weights import MOMENTS, sphere_moment          # noqa: E402
from perifit.core._assembly import solve_weight_system                 # noqa: E402
from perifit.core.local_system_2d import build_local_system_bb_2d       # noqa: E402
from perifit.core.targets_2d import build_targets_bb_2d                 # noqa: E402
from perifit.core.families import families_from_bonds                  # noqa: E402

SQ2 = math.sqrt(2.0)
METHODS = ("BB", "nodal", "bond", "TC:S", "TC:PS")


def C_ps(nu, E=1.0):
    lam, mu = E * nu / (1 - nu ** 2), E / (2 * (1 + nu))
    C = np.zeros((3, 3)); C[:2, :2] = lam; C += 2 * mu * np.eye(3)
    return C


# ------------------------------------------------------------------------------------------------ geometry
class Strip:
    def __init__(self, H, dx, m=4.0, grid="cell", L=None):
        self.H, self.dx, self.grid = H, dx, grid
        self.delta = m * (1 + dx / 100) * dx                       # perifit's convention
        nx = int(math.ceil(2 * self.delta / dx)) + 2 if L is None else int(round(L / dx))
        self.L = nx * dx
        ny = int(round(H / dx))
        ys = (np.arange(ny) + 0.5) * dx if grid == "cell" else np.arange(ny + 1) * dx
        X, Y = np.meshgrid(np.arange(nx) * dx, ys, indexing="ij")
        self.X = np.column_stack([X.ravel(), Y.ravel()])
        V = np.full(len(self.X), dx * dx)
        if grid == "trap":
            V[(Y.ravel() < dx / 100) | (Y.ravel() > H - dx / 100)] *= 0.5
        self.V = V
        pairs = cKDTree(self.X, boxsize=[self.L, 1e6]).query_pairs(self.delta * (1 + 1e-10), output_type="ndarray")
        pairs = np.sort(pairs, axis=1)
        self.bonds = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        I, J = self.bonds.T
        xi = self.X[J] - self.X[I]
        xi[:, 0] -= self.L * np.round(xi[:, 0] / self.L)           # minimum image
        self.xi = xi

    def xi_of(self, i, nbrs):
        d = self.X[nbrs] - self.X[i]
        d[:, 0] -= self.L * np.round(d[:, 0] / self.L)
        return d


# ------------------------------------------------------------------------------------------------ perifit
def bond_weights(xi, bonds, vol, horizon, nonneg=True, rtol=1e-10):
    """perifit.core.bond_weights.compute_bond_weights with the bond vectors given (periodic images)."""
    n = len(vol); bi, bj = bonds.T
    r = np.linalg.norm(xi, axis=1); e = xi / r[:, None]; d = xi.shape[1]
    moments = MOMENTS[d]; nc = len(moments); nb = len(bonds)
    G = np.empty((nb, nc)); t = np.empty(nc)
    for k, (p, a) in enumerate(moments):
        G[:, k] = (r / horizon) ** p * np.prod(e ** np.asarray(a), axis=1) / horizon ** d
        t[k] = sphere_moment(a) / (p + d)
    lo, hi = np.minimum(bi, bj), np.maximum(bi, bj)
    k = np.arange(nc)
    indices = np.concatenate([lo[:, None] * nc + k, hi[:, None] * nc + k], axis=1).ravel()
    data = np.concatenate([G * vol[hi][:, None], G * vol[lo][:, None]], axis=1).ravel()
    indptr = np.arange(0, 2 * nc * nb + 1, 2 * nc)
    row_norm = np.sqrt(np.bincount(indices, data ** 2, minlength=n * nc))
    live = row_norm > 0.0
    D = np.zeros(n * nc); D[live] = 1.0 / row_norm[live]
    data *= D[indices]
    A = csc_matrix((data, indices, indptr), shape=(n * nc, nb)); At = A.T
    target = D * np.tile(t, n)

    def solve(active):
        op = LinearOperator((n * nc, nb), dtype=np.float64, matvec=lambda x: A @ (active * x),
                            rmatvec=lambda y: active * (At @ y))
        sol = lsmr(op, target - A @ active, atol=rtol, btol=rtol, maxiter=10 * n * nc)
        return active * (1.0 + sol[0])

    active = np.ones(nb); beta = solve(active); passes = 1
    while nonneg and passes < 50:
        neg = (beta < 0.0) & (active > 0.0)
        if not neg.any():
            break
        active[neg] = 0.0; beta = solve(active); passes += 1
    beta = np.maximum(beta, 0.0) if nonneg else beta
    res = float(np.linalg.norm(A @ beta - target) / np.linalg.norm(target))
    return beta, res


def nodal_weights(strip):
    """perifit 2-D nodal weights (its local systems, targets and global solve) on periodic neighbourhoods."""
    targets = build_targets_bb_2d(strip.delta)
    fam = families_from_bonds(len(strip.X), strip.bonds)

    def local(i, nbrs):
        return build_local_system_bb_2d(strip.xi_of(i, nbrs), strip.V[nbrs], strip.delta, *targets, 1e-8, 1e-12)
    return solve_weight_system(len(strip.X), fam, local, tol=1e-10, max_iter=5000)


# ------------------------------------------------------------------------------------------------ stiffness in bond space
def bond_space(X, V, bonds, xi, delta, method, nu=1 / 3, factor=None):
    """B (s = B u), and the bond-space stiffness Ks: E = 1/2 s^T Ks s."""
    n = len(X); I, J = bonds.T
    r = np.linalg.norm(xi, axis=1); nb = xi / r[:, None]
    prof = method == "TC:PS"
    g = 1 - (r / delta) ** 2 if prof else np.ones(len(r))
    c = 9 / (math.pi * delta ** 3) * ((1 / 3) / (2 / 15) if prof else 1.0)
    k = c * g * r
    rows = np.repeat(np.arange(len(r)), 4)
    cols = np.column_stack([2 * I, 2 * I + 1, 2 * J, 2 * J + 1]).ravel()
    B = csr_matrix(((np.column_stack([-nb, nb]) / r[:, None]).ravel(), (rows, cols)), shape=(len(r), 2 * n))
    f = np.ones(len(r)) if factor is None else factor
    Ks = diags(f * k * V[I] * V[J])
    if method.startswith("TC"):
        phi = np.column_stack([nb[:, 0] ** 2, nb[:, 1] ** 2, SQ2 * nb[:, 0] * nb[:, 1]])
        M = np.zeros((n, 3, 3))
        for a in range(3):
            for b in range(3):
                v = k * phi[:, a] * phi[:, b]
                M[:, a, b] = np.bincount(I, v * V[J], n) + np.bincount(J, v * V[I], n)
        Mi = np.linalg.inv(M)
        Q = Mi @ (C_ps(nu)[None] - 0.5 * M) @ Mi
        Ar = np.concatenate([3 * I[:, None] + np.arange(3), 3 * J[:, None] + np.arange(3)]).ravel()
        Ac = np.concatenate([np.repeat(np.arange(len(r)), 3)] * 2)
        Av = np.concatenate([((k * V[J])[:, None] * phi).ravel(), ((k * V[I])[:, None] * phi).ravel()])
        A = csr_matrix((Av, (Ar, Ac)), shape=(3 * n, len(r)))
        qr = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, :, None]) * np.ones((1, 1, 3), int)
        qc = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, None, :]) * np.ones((1, 3, 1), int)
        Qb = csr_matrix(((V[:, None, None] * Q).ravel(), (qr.ravel(), qc.ravel())), shape=(3 * n, 3 * n))
        return B, (Ks + A.T @ Qb @ A).tocsr(), (A, Qb, k)
    return B, Ks.tocsr(), (None, None, f * k)


# ------------------------------------------------------------------------------------------------ exact fields
def exact(case, P, H, nu):
    x, y = P.T
    if case == "tension":
        return np.column_stack([x, -nu * y])
    c = H / 2
    return np.column_stack([x * (y - c), -0.5 * (x ** 2 + nu * (y - c) ** 2)])


def exact_energy(case, strip):
    return 0.5 * strip.L * (strip.H if case == "tension" else strip.H ** 3 / 12)


def factors(strip, method, cache):
    if method == "nodal":
        if "w" not in cache:
            cache["w"] = nodal_weights(strip)
        w = cache["w"]; return 0.5 * (w[strip.bonds[:, 0]] + w[strip.bonds[:, 1]])
    if method == "bond":
        if "beta" not in cache:
            cache["beta"], cache["res"] = bond_weights(strip.xi, strip.bonds, strip.V, strip.delta)
        return cache["beta"]
    return None


def solve_strip(strip, case, method, nu=1 / 3, cache=None):
    """Energy-minimising periodic fluctuation; returns stiffness ratio, contraction ratio, nodal energy density."""
    cache = {} if cache is None else cache
    X, V, bonds, xi = strip.X, strip.V, strip.bonds, strip.xi
    B, Ks, (A, Qb, kV) = bond_space(X, V, bonds, xi, strip.delta, method, nu, factors(strip, method, cache))
    I = bonds[:, 0]
    ue_i = exact(case, X[I], strip.H, nu); ue_j = exact(case, X[I] + xi, strip.H, nu)
    r = np.linalg.norm(xi, axis=1)
    se = np.einsum("ij,ij->i", xi / r[:, None], ue_j - ue_i) / r
    K = (B.T @ Ks @ B).tocsr(); rhs = -(B.T @ (Ks @ se))
    free = np.arange(2, 2 * len(X))                                   # pin w at node 0 (translations)
    w = np.zeros(2 * len(X)); w[free] = spsolve(K[free][:, free].tocsc(), rhs[free])
    s = B @ w + se
    E = 0.5 * s @ (Ks @ s)
    u = w.reshape(-1, 2) + exact(case, X, strip.H, nu)
    y = X[:, 1]; top, bot = y > y.max() - 1e-9, y < y.min() + 1e-9
    contr = None
    if case == "tension":
        contr = (u[top, 1].mean() - u[bot, 1].mean()) / (-nu * (y.max() - y.min()))
    # nodal energy density: each pair energy split half/half, plus the node's S term
    pair = 0.5 * kV * V[bonds[:, 0]] * V[bonds[:, 1]] * s ** 2
    Wn = 0.5 * (np.bincount(bonds[:, 0], pair, len(X)) + np.bincount(bonds[:, 1], pair, len(X)))
    if A is not None:
        S = A @ s
        Wn += 0.5 * np.einsum("i,i->i", S, Qb @ S).reshape(-1, 3).sum(1)
    Wn /= V
    return E / exact_energy(case, strip), contr, Wn


# ------------------------------------------------------------------------------------------------ studies
def check():
    """perifit's own routines vs our periodic wrappers on a non-periodic grid: identical weights."""
    import perifit
    from perifit.benchmarks import cantilever
    p = cantilever(1 / 25, 4.0); b = p.bonds
    xi = p.nodes[b[:, 1]] - p.nodes[b[:, 0]]
    beta, res = bond_weights(xi, b, p.volumes, p.horizon)
    ref = perifit.surface_correction(p.nodes, p.volumes, p.horizon, method="bond", bonds=b)
    print(f"bond weights : max |ours - perifit| = {np.abs(beta - ref.factor).max():.2e}  (residual {res:.1e})")

    class P:                                                      # a non-periodic 'strip' for the nodal routine
        X, V, bonds, delta = p.nodes, p.volumes, b, p.horizon
        L = 1e9
        def xi_of(self, i, nbrs): return p.nodes[nbrs] - p.nodes[i]
    w = nodal_weights(P())
    ref = perifit.surface_correction(p.nodes, p.volumes, p.horizon, method="nodal", bonds=b)
    print(f"nodal weights: max |ours - perifit| = {np.abs(w - ref.node_weights).max():.2e}")


def conv(m=4.0, H=1.0):
    os.makedirs("results/surface", exist_ok=True)
    out = open(f"results/surface/strip_conv_m{m:g}.csv", "w")
    out.write("grid,case,dx," + ",".join(METHODS) + ",contr_" + ",contr_".join(METHODS) + "\n")
    for grid in ("cell", "vertex", "trap"):
        for n in (25, 50, 100, 200, 400):
            st = Strip(H, 1 / n, m, grid); cache = {}
            for case in ("tension", "bending"):
                res = {mt: solve_strip(st, case, mt, cache=cache) for mt in METHODS}
                k = [res[mt][0] - 1 for mt in METHODS]
                cs = [(res[mt][1] - 1) if res[mt][1] is not None else float("nan") for mt in METHODS]
                out.write(f"{grid},{case},{1 / n}," + ",".join(f"{v:.6e}" for v in k + cs) + "\n"); out.flush()
                print(f"{grid:6s} {case:8s} dx=1/{n:<4d} " + "  ".join(f"{mt} {v * 100:+7.3f}%" for mt, v in zip(METHODS, k))
                      + (("   contraction " + " ".join(f"{v * 100:+6.2f}%" for v in cs)) if case == "tension" else "")
                      + (f"   [bond res {cache.get('res', 0):.0e}]" if case == "bending" else ""), flush=True)


def thick(m=4.0, n=50):
    """Thin strips: stiffness error against H / delta at fixed dx = 1/n (cell grid and vertex grid)."""
    out = open(f"results/surface/strip_thick_m{m:g}.csv", "w")
    out.write("grid,case,H_over_delta,H," + ",".join(METHODS) + "\n")
    dx = 1 / n; delta = m * (1 + dx / 100) * dx
    for grid in ("cell", "vertex", "trap"):
        for rows in (6, 8, 10, 12, 16, 24, 32, 48, 64, 96):
            st = Strip(rows * dx, dx, m, grid); cache = {}
            for case in ("tension", "bending"):
                k = [solve_strip(st, case, mt, cache=cache)[0] - 1 for mt in METHODS]
                out.write(f"{grid},{case},{rows * dx / delta},{rows * dx}," + ",".join(f"{v:.6e}" for v in k) + "\n")
                print(f"{grid:6s} {case:8s} H/delta={rows * dx / delta:5.2f} " + "  ".join(f"{mt} {v * 100:+7.3f}%" for mt, v in zip(METHODS, k)), flush=True)
            out.flush()


def profile(m=4.0, n=50):
    """Nodal energy density across the thickness (tension), H = 1, cell and vertex grids."""
    out = open(f"results/surface/strip_profile_m{m:g}.csv", "w")
    out.write("grid,y," + ",".join(METHODS) + "\n")
    for grid in ("cell", "vertex", "trap"):
        st = Strip(1.0, 1 / n, m, grid); cache = {}
        W = {mt: solve_strip(st, "tension", mt, cache=cache)[2] for mt in METHODS}
        col = st.X[:, 0] < 1e-12
        for yy, *vals in zip(st.X[col, 1], *[W[mt][col] / 0.5 for mt in METHODS]):
            out.write(f"{grid},{yy}," + ",".join(f"{v:.6e}" for v in vals) + "\n")
    print("profile written")


def nu_study(m=4.0):
    """TC:S and TC:PS beyond nu = 1/3 (perifit's corrections are bond-based: nu = 1/3 only)."""
    out = open(f"results/surface/strip_nu_m{m:g}.csv", "w")
    out.write("nu,case,dx,TC:S,TC:PS,contrS,contrPS\n")
    for nu in (0.0, 0.2, 0.3, 0.4, 0.45):
        for n in (25, 50, 100, 200):
            st = Strip(1.0, 1 / n, m, "cell")
            for case in ("tension", "bending"):
                a = solve_strip(st, case, "TC:S", nu); b = solve_strip(st, case, "TC:PS", nu)
                ca = a[1] - 1 if a[1] is not None else float("nan"); cb = b[1] - 1 if b[1] is not None else float("nan")
                out.write(f"{nu},{case},{1 / n},{a[0] - 1:.6e},{b[0] - 1:.6e},{ca:.6e},{cb:.6e}\n"); out.flush()
                print(f"nu={nu:4.2f} {case:8s} dx=1/{n:<4d} TC:S {(a[0] - 1) * 100:+7.3f}%  TC:PS {(b[0] - 1) * 100:+7.3f}%"
                      + (f"   contraction {ca * 100:+6.2f}% {cb * 100:+6.2f}%" if case == "tension" else ""), flush=True)


if __name__ == "__main__":
    {"check": check, "conv": conv, "thick": thick, "profile": profile, "nu": nu_study}[sys.argv[1]]()
