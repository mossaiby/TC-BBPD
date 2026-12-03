"""Finite-deformation form of the tensor correction, with a general strain-energy function, and checks.

Model (node i, bonds b = ij, weights w_b = c g(r_b) beta_b xi_b V_j, phi_b = phi(n_b) in Mandel form):
  Green bond strain   s_b = (|xi_b + eta_b|^2 - xi_b^2) / (2 xi_b^2)      (= n.E n exactly under a homogeneous F)
  S_i = sum_b w_b s_b phi_b,   E~_i = M_i^{-1} S_i                           (least-squares Green-Lagrange strain)
  W_i = 1/4 sum_b w_b s_b^2 - 1/4 S_i . M_i^{-1} S_i + Psi(E~_i)
      = 1/4 sum_b w_b gamma_b^2 + Psi(E~_i),   gamma_b = s_b - phi_b . E~_i
With Psi = 1/2 E.C E this is the paper's energy (eq. W with Q_i = M^-1 (C - M/2) M^-1) written in the Green strain:
an exact St Venant-Kirchhoff energy at every node for every homogeneous F.  Any Psi(E) works the same way.
Bond force: dW_i/ds_b = 1/2 w_b (s_b + 2 phi_b . q_i),  q_i = M_i^{-1} Sigma(E~_i) - E~_i / 2,  Sigma = dPsi/dE
(second Piola-Kirchhoff stress, Mandel).  ds_b/du_j = (xi_b + eta_b) / xi_b^2: along the deformed bond.

Checks (python finite_strain.py checks):
  1 exact nodal energy under random finite F (2D and 3D free plates, surface and corner nodes), SVK and neo-Hooke
  2 objectivity under a finite rotation of a random deformation
  3 analytic forces against central differences of the total energy (neo-Hooke)
  4 damage: W_i >= 0 for random and rank-deficient patterns of broken bonds; zero-energy modes = those of BB on the
    same intact bonds (dimension of the stiffness null space)
Finite-strain strip (python finite_strain.py strip): periodic strip of Example 2 under finite uniaxial stretch,
  Newton solve for the periodic fluctuation, energy against the exact SVK solution, for the Green strain, the exact
  stretch lambda - 1 (Example 6) and the linearised stretch.
"""
import math
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

SQ2 = math.sqrt(2.0)
rng = np.random.default_rng(12345)


# ------------------------------------------------------------------------------------------------ Mandel algebra
def phi_of(n):
    if n.shape[1] == 2:
        return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, SQ2 * n[:, 0] * n[:, 1]])
    return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2,
                            SQ2 * n[:, 1] * n[:, 2], SQ2 * n[:, 0] * n[:, 2], SQ2 * n[:, 0] * n[:, 1]])


def to_tensor(v):
    """Mandel vectors (..., Ns) -> symmetric tensors (..., d, d)."""
    if v.shape[-1] == 3:
        a, b, c = v[..., 0], v[..., 1], v[..., 2] / SQ2
        return np.stack([np.stack([a, c], -1), np.stack([c, b], -1)], -2)
    a, b, c = v[..., 0], v[..., 1], v[..., 2]
    yz, xz, xy = v[..., 3] / SQ2, v[..., 4] / SQ2, v[..., 5] / SQ2
    return np.stack([np.stack([a, xy, xz], -1), np.stack([xy, b, yz], -1), np.stack([xz, yz, c], -1)], -2)


def to_mandel(T):
    if T.shape[-1] == 2:
        return np.stack([T[..., 0, 0], T[..., 1, 1], SQ2 * T[..., 0, 1]], -1)
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], SQ2 * T[..., 1, 2], SQ2 * T[..., 0, 2], SQ2 * T[..., 0, 1]], -1)


def C_iso(d, lam, mu):
    Ns = 3 if d == 2 else 6
    C = np.zeros((Ns, Ns)); C[:d, :d] = lam; C += 2 * mu * np.eye(Ns)
    return C


class SVK:
    """Psi = 1/2 E.C E (Mandel)."""
    def __init__(self, C):
        self.C = C

    def psi(self, E):
        return 0.5 * np.einsum("...a,ab,...b->...", E, self.C, E)

    def sigma(self, E):
        return E @ self.C.T


class NeoHooke:
    """Compressible neo-Hooke in the Green strain: C = I + 2E, J = sqrt(det C),
    Psi = mu/2 (tr C - d) - mu ln J + lam/2 (ln J)^2,  S = mu (I - C^-1) + lam ln J C^-1."""
    def __init__(self, d, lam, mu):
        self.d, self.lam, self.mu = d, lam, mu

    def _C(self, E):
        return np.eye(self.d) + 2 * to_tensor(E)

    def psi(self, E):
        Cm = self._C(E); lnJ = 0.5 * np.log(np.linalg.det(Cm))
        return 0.5 * self.mu * (np.trace(Cm, axis1=-2, axis2=-1) - self.d) - self.mu * lnJ + 0.5 * self.lam * lnJ ** 2

    def sigma(self, E):
        Cm = self._C(E); Ci = np.linalg.inv(Cm); lnJ = 0.5 * np.log(np.linalg.det(Cm))
        S = self.mu * (np.eye(self.d) - Ci) + self.lam * lnJ[..., None, None] * Ci
        return to_mandel(S)


# ------------------------------------------------------------------------------------------------ grid and model
class Body:
    """Free box of nodes at cell centres (spacing 1), horizon m, linear partial volumes, constant profile."""
    def __init__(self, shape, m=3.0, keep=None):
        d = len(shape)
        axes = [np.arange(n) + 0.5 for n in shape]
        X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
        if keep is not None:
            X = X[keep(X)]
        self.X, self.d, self.m = X, d, m
        self.V = np.ones(len(X))
        R = m + 0.5
        pairs = cKDTree(X).query_pairs(R * (1 + 1e-12), output_type="ndarray")
        self.bonds = np.sort(pairs, axis=1)
        I, J = self.bonds.T
        self.xi = X[J] - X[I]
        self.r = np.linalg.norm(self.xi, axis=1)
        self.n = self.xi / self.r[:, None]
        self.phi = phi_of(self.n)
        self.beta = np.clip(m + 0.5 - self.r, 0.0, 1.0)
        self.k = self.r * self.beta                                     # c = 1, g = 1
        self.alive = np.ones(len(I), bool)
        nb = np.bincount(I, minlength=len(X)) + np.bincount(J, minlength=len(X))
        self.surface = nb < nb.max()
        self.Ns = self.phi.shape[1]
        self.M = self.moment(np.ones(len(I), bool))
        self.Mi = np.linalg.inv(self.M)

    def moment(self, alive):
        I, J = self.bonds.T; n = len(self.X); M = np.zeros((n, self.Ns, self.Ns))
        for p, Vo in ((I, self.V[J]), (J, self.V[I])):
            w = self.k * Vo * alive
            for a in range(self.Ns):
                for b in range(self.Ns):
                    M[:, a, b] += np.bincount(p, w * self.phi[:, a] * self.phi[:, b], n)
        return M

    # strain measures of the bonds
    def strains(self, u, kind="green"):
        I, J = self.bonds.T
        y = self.xi + u[J] - u[I]
        if kind == "green":
            return (np.einsum("ij,ij->i", y, y) - self.r ** 2) / (2 * self.r ** 2), y / self.r[:, None] ** 2
        if kind == "exact":
            l = np.linalg.norm(y, axis=1)
            return l / self.r - 1, y / (l * self.r)[:, None]
        return np.einsum("ij,ij->i", self.n, u[J] - u[I]) / self.r, self.n / self.r[:, None]

    def nodal(self, u, law, kind="green"):
        """Nodal energies W_i and the dW/ds_b sums for the total-energy gradient."""
        I, J = self.bonds.T; n = len(self.X)
        s, ds = self.strains(u, kind)
        s = s * self.alive
        S = np.zeros((n, self.Ns)); pen = np.zeros(n)
        for p, Vo in ((I, self.V[J]), (J, self.V[I])):
            w = self.k * Vo * self.alive
            for a in range(self.Ns):
                S[:, a] += np.bincount(p, w * s * self.phi[:, a], n)
            pen += np.bincount(p, 0.25 * w * s * s, n)
        Et = np.einsum("nab,nb->na", self.Mi, S)
        W = pen - 0.25 * np.einsum("na,na->n", S, Et) + law.psi(Et)
        q = np.einsum("nab,nb->na", self.Mi, law.sigma(Et)) - 0.5 * Et
        return W, s, ds, q

    def energy_grad(self, u, law, kind="green"):
        I, J = self.bonds.T
        W, s, ds, q = self.nodal(u, law, kind)
        E = float(self.V @ W)
        dE = np.zeros(len(self.bonds))
        for p, Vo in ((I, self.V[J]), (J, self.V[I])):
            w = self.k * Vo * self.alive
            dE += self.V[p] * 0.5 * w * (s + 2 * np.einsum("ba,ba->b", self.phi, q[p]))
        f = dE[:, None] * ds
        g = np.zeros_like(u)
        np.add.at(g, J, f); np.add.at(g, I, -f)
        return E, g


def random_F(d, amp):
    while True:
        F = np.eye(d) + amp * rng.uniform(-1, 1, (d, d))
        if np.linalg.det(F) > 0.3:
            return F


def rotation(d, angle):
    if d == 2:
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s], [s, c]])
    a = rng.normal(size=3); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


# ------------------------------------------------------------------------------------------------ checks
def checks():
    for shape in ((14, 10), (9, 8, 7)):
        d = len(shape); B = Body(shape, 3.0)
        lam, mu = 1.0, 0.6
        C = C_iso(d, lam, mu)
        print(f"--- {d}D free box {shape}, m = 3: {len(B.X)} nodes, {B.surface.sum()} with truncated families")
        # 1 exact nodal energy under finite homogeneous F
        for amp in (0.05, 0.3):
            for name, law in (("SVK", SVK(C)), ("neo-Hooke", NeoHooke(d, lam, mu))):
                errs = {"green": 0.0, "exact": 0.0}
                for _ in range(5):
                    F = random_F(d, amp)
                    u = B.X @ (F - np.eye(d)).T
                    Eg = to_mandel(0.5 * (F.T @ F - np.eye(d)))[None]
                    Wex = law.psi(Eg)[0]
                    for kind in errs:
                        W = B.nodal(u, law, kind)[0]
                        errs[kind] = max(errs[kind], np.abs(W / Wex - 1).max())
                print(f"  1 |F - I| ~ {amp:4.2f} {name:9s}: max |W_i/Psi(E) - 1| over all nodes: Green {errs['green']:.1e}"
                      f",  exact stretch (Example 6) {errs['exact']:.1e}")
        # 2 objectivity
        law = NeoHooke(d, lam, mu)
        u = 0.05 * rng.normal(size=B.X.shape)
        Rm = rotation(d, 0.9)
        y = B.X + u; u2 = y @ Rm.T - B.X
        W1 = B.nodal(u, law)[0]; W2 = B.nodal(u2, law)[0]
        print(f"  2 objectivity, rotation 0.9 rad: max |W(Ry) - W(y)| / max W = {np.abs(W2 - W1).max() / W1.max():.1e}")
        # 3 forces against central differences
        E0, g = B.energy_grad(u, law)
        h = 1e-6; worst = 0.0
        for k in rng.choice(B.X.size, 12, replace=False):
            e = np.zeros(B.X.size); e[k] = h; e = e.reshape(B.X.shape)
            fd = (B.energy_grad(u + e, law)[0] - B.energy_grad(u - e, law)[0]) / (2 * h)
            worst = max(worst, abs(fd - g.ravel()[k]) / np.abs(g).max())
        print(f"  3 forces vs central differences: max relative difference {worst:.1e}")
        # 4 damage: non-negativity and zero-energy modes (linearised, quadratic Psi)
        lawq = SVK(C)
        worst = np.inf
        for frac in (0.3, 0.6, 0.9):
            B.alive = rng.random(len(B.bonds)) > frac
            for _ in range(20):
                u = rng.normal(size=B.X.shape)
                W = B.nodal(u, lawq, "lin")[0]
                worst = min(worst, (W / B.nodal(u, lawq, "lin")[1].std() ** 2).min())
        # rank-deficient families: keep only bonds along x at the left half of the box
        B.alive = np.ones(len(B.bonds), bool)
        left = B.X[B.bonds[:, 0], 0] < shape[0] / 2
        B.alive[left & (np.abs(B.n[:, 0]) < 0.999)] = False
        for _ in range(20):
            u = rng.normal(size=B.X.shape)
            W = B.nodal(u, lawq, "lin")[0]
            worst = min(worst, W.min())
        Ma = B.moment(B.alive)
        rk = np.linalg.matrix_rank(Ma[B.X[:, 0] < 1], tol=1e-9).min()
        print(f"  4 damage (30-90% random, and x-bonds only on half the box; rank of M^a there {rk} of {B.Ns}):"
              f" min W_i = {worst:.1e}")
        nz = null_dims(B, lawq)
        print(f"    stiffness null space, damaged box: corrected model {nz[0]}, BB on the same intact bonds {nz[1]}")
        B.alive = np.ones(len(B.bonds), bool)
        nz = null_dims(B, lawq)
        print(f"    stiffness null space, intact box: corrected model {nz[0]}, BB {nz[1]} (rigid motions: {d * (d + 1) // 2})")


def null_dims(B, law, tol=1e-9):
    """Null-space dimension of the linearised stiffness of the corrected model and of BB (same intact bonds)."""
    from scipy.sparse import diags, block_diag
    n = B.X.size; I, J = B.bonds.T; nb = len(I)
    rows = np.repeat(np.arange(nb), 2 * B.d)
    cols = np.column_stack([B.d * I[:, None] + np.arange(B.d), B.d * J[:, None] + np.arange(B.d)]).ravel()
    vals = (np.column_stack([-B.n, B.n]) / B.r[:, None] * B.alive[:, None]).ravel()
    Bm = csr_matrix((vals, (rows, cols)), shape=(nb, n))
    dg = np.zeros(nb); Ar, Ac, Av = [], [], []
    for p, Vo in ((I, B.V[J]), (J, B.V[I])):
        w = B.k * Vo * B.alive
        dg += 0.5 * B.V[p] * w
        for a in range(B.Ns):
            Ar.append(p * B.Ns + a); Ac.append(np.arange(nb)); Av.append(w * B.phi[:, a])
    A = csr_matrix((np.concatenate(Av), (np.concatenate(Ar), np.concatenate(Ac))), shape=(len(B.X) * B.Ns, nb))
    Q = np.einsum("nab,bc,ncd->nad", B.Mi, law.C, B.Mi) - 0.5 * B.Mi
    Qb = block_diag([B.V[i] * Q[i] for i in range(len(B.X))], format="csr")
    Ks_bb = diags(dg)
    out = []
    for Ks in (Ks_bb + A.T @ Qb @ A, Ks_bb):
        ev = np.linalg.eigvalsh((Bm.T @ Ks @ Bm).toarray())
        out.append(int((ev < tol * ev.max()).sum()))
    return out


# ------------------------------------------------------------------------------------------------ finite-strain strip
def strip(nu=0.3, m=4.0):
    import hybrid as HY
    print(f"Finite uniaxial stretch of the periodic strip, plane stress, nu = {nu}, m = {m:g}; error of the energy per"
          f" period against the exact St Venant-Kirchhoff solution (Psi = E11^2/2) [%]")
    print(f"{'H/dx':>5s} {'lambda':>7s} " + " ".join(f"{k:>14s}" for k in ("TC:S Green", "TC:S lambda-1", "TC:S linear", "BB:L Green")))
    out = open("results/surface/strip_finite.csv", "w")
    out.write("n,lambda,model,kind,energy_err,newton_iters\n")
    for n in (25, 50, 100):
        g = HY.strip_grid(1.0, 1.0 / n, m, pv=True)
        cL, _ = HY.lattice_c(nu, m, g.dx, pv=True)
        row = []
        for lam1 in (1.001, 1.05, 1.1, 1.2, 1.3):
            res = []
            for model, kind in (("TC:S", "green"), ("TC:S", "exact"), ("TC:S", "lin"), ("BB", "green")):
                err, it = strip_solve(g, model, kind, nu, cL, lam1)
                res.append(err)
                out.write(f"{n},{lam1},{model},{kind},{err:.6e},{it}\n"); out.flush()
            print(f"{n:5d} {lam1:7.3f} " + " ".join(f"{e * 100:+14.4f}" for e in res), flush=True)


def strip_solve(g, model, kind, nu, c, lam1, tol=1e-12):
    """Energy-minimising periodic fluctuation for the exact SVK uniaxial-stress field F = diag(lam1, lam2)."""
    import hybrid as HY
    _, Ks, _ = HY.assemble(g, model, nu, c)                    # W = 1/2 s^T Ks s, s = bond strain of 'kind'
    E11 = 0.5 * (lam1 ** 2 - 1); lam2 = math.sqrt(1 - 2 * nu * E11)
    F = np.diag([lam1, lam2])
    I, J = g.bonds.T; nb = len(I); n = len(g.X)
    r = np.linalg.norm(g.xi, axis=1)
    y0 = g.xi @ F.T                                              # exact deformed bond vectors (periodic jump included)
    w = np.zeros((n, 2))
    rows = np.repeat(np.arange(nb), 4)
    cols = np.column_stack([2 * I, 2 * I + 1, 2 * J, 2 * J + 1]).ravel()
    free = np.arange(2, 2 * n)
    for it in range(30):
        y = y0 + w[J] - w[I]
        if kind == "green":
            s = (np.einsum("ij,ij->i", y, y) - r ** 2) / (2 * r ** 2); D = y / r[:, None] ** 2
            hess = lambda f: (f / r ** 2)[:, None, None] * np.eye(2)
        elif kind == "exact":
            l = np.linalg.norm(y, axis=1); s = l / r - 1; e = y / l[:, None]; D = e / r[:, None]
            hess = lambda f: (f / (r * l))[:, None, None] * (np.eye(2) - e[:, :, None] * e[:, None, :])
        else:
            e0 = g.xi / r[:, None]; s = np.einsum("ij,ij->i", e0, y - g.xi) / r; D = e0 / r[:, None]
            hess = lambda f: np.zeros((nb, 2, 2))
        Bm = csr_matrix((np.column_stack([-D, D]).ravel(), (rows, cols)), shape=(nb, 2 * n))
        fb = Ks @ s
        grad = Bm.T @ fb
        Hb = hess(fb)                                            # geometric stiffness of each bond
        gi = np.column_stack([2 * I, 2 * I + 1, 2 * J, 2 * J + 1])
        sign = np.array([[1, 1, -1, -1], [1, 1, -1, -1], [-1, -1, 1, 1], [-1, -1, 1, 1]])
        Hfull = np.tile(Hb, (1, 2, 2)) * sign[None]
        Kg = csr_matrix((Hfull.ravel(), (np.repeat(gi, 4, axis=1).ravel(), np.tile(gi, (1, 4)).ravel())), shape=(2 * n, 2 * n))
        K = (Bm.T @ Ks @ Bm + Kg).tocsr()
        dw = np.zeros(2 * n); dw[free] = spsolve(K[free][:, free].tocsc(), -grad[free])
        w += dw.reshape(-1, 2)
        if np.abs(dw).max() < tol * max(1.0, np.abs(w).max()):
            break
    y = y0 + w[J] - w[I]
    if kind == "green":
        s = (np.einsum("ij,ij->i", y, y) - r ** 2) / (2 * r ** 2)
    elif kind == "exact":
        s = np.linalg.norm(y, axis=1) / r - 1
    else:
        s = np.einsum("ij,ij->i", g.xi / r[:, None], y - g.xi) / r
    Etot = 0.5 * s @ (Ks @ s)
    Eex = 0.5 * E11 ** 2 * g.L * g.H                             # E = 1: Psi = E11^2 / 2 per unit area
    return Etot / Eex - 1, it + 1


if __name__ == "__main__":
    {"checks": checks, "strip": strip}[sys.argv[1]]()
