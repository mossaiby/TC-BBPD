"""
Numerical checks for the transverse-coupled bond-based peridynamic model (TC-BBPD).

Energy density at node i (reference bonds xi_ij, stretch s_ij, unit vector n_ij):
    W_i = 1/4 sum_j c r_ij s_ij^2 V_j
        + zeta/(4 N_i) sum_j sum_k c r_ij c r_ik sin^2(theta_jk) s_ij s_ik V_j V_k
    N_i = <sin^2> * sum_k c r_ik V_k     (<sin^2> = 2/3 in 3D, 1/2 in 2D)

Pairwise force:  f_ij = c [ s_ij + zeta/2 (sT_i(n_ij) + sT_j(n_ji)) ] e_ij
    sT_i(n) = (S0_i - n . S2_i . n) / N_i ,  S0 = sum w s,  S2 = sum w s n(x)n,  w = c r V

Checks:
  1. Continuum constants (near-isotropic sphere quadrature) vs closed forms, 3D and 2D.
  2. O(n) moment evaluation == direct O(n^2) double sum.
  3. Pairwise force == -dE/du (finite differences) on a lattice patch.
  4. Rigid rotation -> zero force.
  5. Stability: generalized eigenvalues of bond-stretch quadratic form lie in {1, 1+zeta, 1-zeta/5}.
"""
import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- quadratures
def sphere_quadrature(n_dir=6000, n_rad=12, delta=1.0):
    """Fibonacci directions x Gauss-Legendre radii on a ball of radius delta."""
    k = np.arange(n_dir) + 0.5
    phi = np.arccos(1 - 2 * k / n_dir)
    th = np.pi * (1 + 5 ** 0.5) * k
    dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    g, gw = np.polynomial.legendre.leggauss(n_rad)
    r = 0.5 * delta * (g + 1)
    rw = 0.5 * delta * gw
    xi = (r[:, None, None] * dirs[None]).reshape(-1, 3)
    V = (rw[:, None] * r[:, None] ** 2 * (4 * np.pi / n_dir) * np.ones(n_dir)).reshape(-1)
    return xi, V


def circle_quadrature(n_dir=720, n_rad=12, delta=1.0):
    t = 2 * np.pi * (np.arange(n_dir) + 0.5) / n_dir
    dirs = np.stack([np.cos(t), np.sin(t)], 1)
    g, gw = np.polynomial.legendre.leggauss(n_rad)
    r = 0.5 * delta * (g + 1)
    rw = 0.5 * delta * gw
    xi = (r[:, None, None] * dirs[None]).reshape(-1, 2)
    V = (rw[:, None] * r[:, None] * (2 * np.pi / n_dir) * np.ones(n_dir)).reshape(-1)
    return xi, V


# ---------------------------------------------------------------- energy at a node
def node_energy(xi, V, eta, c, zeta, dim):
    r = np.linalg.norm(xi, axis=1)
    n = xi / r[:, None]
    s = (np.linalg.norm(xi + eta, axis=1) - r) / r
    w = c * r * V
    sin2_mean = 2 / 3 if dim == 3 else 1 / 2
    N = sin2_mean * w.sum()
    S0 = (w * s).sum()
    S2 = np.einsum("k,ka,kb->ab", w * s, n, n)
    sT = (S0 - np.einsum("ka,ab,kb->k", n, S2, n)) / N
    return 0.25 * (w * s * s).sum() + 0.25 * zeta * (w * s * sT).sum(), s, sT, w, N, n


def fit_lame(xi, V, c, zeta, dim, eps0=1e-7):
    """Linearised lambda, mu from small homogeneous strains."""
    I = np.eye(dim)
    E1 = np.zeros((dim, dim)); E1[0, 1] = E1[1, 0] = 1.0     # pure shear: W = 2 mu e^2
    W_shear = node_energy(xi, V, xi @ (eps0 * E1).T, c, zeta, dim)[0]
    W_hyd = node_energy(xi, V, xi @ (eps0 * I).T, c, zeta, dim)[0]  # W = (d^2 lam/2 + d mu) e^2
    mu = W_shear / (2 * eps0 ** 2)
    lam = (W_hyd / eps0 ** 2 - dim * mu) * 2 / dim ** 2
    return lam, mu


# ---------------------------------------------------------------- 1. constants
print("=== 1. Elastic constants: quadrature vs closed form ===")
delta, c = 1.0, 1.0
xi3, V3 = sphere_quadrature(delta=delta)
m3 = c * delta ** 4 / 4
print(" 3D  zeta   lam(num)   lam(th)    mu(num)    mu(th)     nu(num)  nu(th)")
for zeta in [-0.9, -5 / 9, 0.0, 5 / 11, 2.0, 4.5]:
    lam, mu = fit_lame(xi3, V3, c, zeta, 3)
    lam_t = 2 * np.pi * m3 / 15 * (1 + 9 * zeta / 5)
    mu_t = 2 * np.pi * m3 / 15 * (1 - zeta / 5)
    nu_n = lam / (2 * (lam + mu))
    nu_t = (5 + 9 * zeta) / (20 + 16 * zeta)
    print(f"   {zeta:6.3f} {lam:10.6f} {lam_t:10.6f} {mu:10.6f} {mu_t:10.6f}  {nu_n:7.4f} {nu_t:7.4f}")

xi2, V2 = circle_quadrature(delta=delta)
m2 = c * delta ** 3 / 3
print(" 2D  zeta   lam(num)   lam(th)    mu(num)    mu(th)     nu(num)  nu(th)")
for zeta in [-0.9, -0.5, 0.0, 0.5, 1.0, 1.8]:
    lam, mu = fit_lame(xi2, V2, c, zeta, 2)
    lam_t = np.pi * m2 / 8 * (1 + 5 * zeta / 2)
    mu_t = np.pi * m2 / 8 * (1 - zeta / 2)
    nu_n = lam / (lam + 2 * mu)
    nu_t = (2 + 5 * zeta) / (6 + 3 * zeta)
    print(f"   {zeta:6.3f} {lam:10.6f} {lam_t:10.6f} {mu:10.6f} {mu_t:10.6f}  {nu_n:7.4f} {nu_t:7.4f}")

# calibration formula check: c from (E, nu)
E, nu = 200e3, 0.3
zeta = (5 - 20 * nu) / (16 * nu - 9)
c_cal = 3 * E * (9 - 16 * nu) / (2 * np.pi * delta ** 4 * (1 - 2 * nu) * (1 + nu))
lam, mu = fit_lame(xi3, V3, c_cal, zeta, 3)
print(f" 3D calibration E={E}, nu={nu}: zeta={zeta:.4f}, "
      f"E(num)={mu*(3*lam+2*mu)/(lam+mu):.1f}, nu(num)={lam/(2*(lam+mu)):.4f}")
nu2 = 0.3  # plane stress
zeta2 = 2 * (3 * nu2 - 1) / (5 - 3 * nu2)
c_cal2 = 2 * E * (5 - 3 * nu2) / (np.pi * delta ** 3 * (1 - nu2 ** 2))
lam, mu = fit_lame(xi2, V2, c_cal2, zeta2, 2)
print(f" 2D plane-stress calibration E={E}, nu={nu2}: zeta={zeta2:.4f}, "
      f"E(num)={4*mu*(lam+mu)/(lam+2*mu):.1f}, nu(num)={lam/(lam+2*mu):.4f}")

# ---------------------------------------------------------------- 2. O(n) vs O(n^2)
print("\n=== 2. Moment trick vs direct double sum ===")
idx = rng.choice(len(xi3), 400, replace=False)
xs, Vs = xi3[idx], V3[idx]
eta = 0.01 * rng.standard_normal(xs.shape)
_, s, sT, w, N, n = node_energy(xs, Vs, eta, c, 0.7, 3)
K = 1 - (n @ n.T) ** 2
sT_direct = (K * (w * s)[None, :]).sum(1) / N
print(f" max |sT_moment - sT_direct| = {np.abs(sT - sT_direct).max():.2e}")


# ---------------------------------------------------------------- 3/4. lattice patch
def lattice_patch(L=7, h=1.0, m=2.5, dim=3):
    g = np.arange(L) * h
    X = np.stack(np.meshgrid(*([g] * dim), indexing="ij"), -1).reshape(-1, dim)
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    A = (d > 0) & (d <= m * h + 1e-9)
    return X, A, h ** dim


def total_energy_and_forces(X, A, Vn, u, c, zeta, dim):
    Y = X + u
    nN = len(X)
    xi = X[None] - X[:, None]          # xi[i,j] = X_j - X_i
    yy = Y[None] - Y[:, None]
    r = np.linalg.norm(xi, axis=2); r[~A] = 1.0
    l = np.linalg.norm(yy, axis=2); l[~A] = 1.0
    s = np.where(A, (l - r) / r, 0.0)
    e = yy / l[..., None]
    nref = xi / r[..., None]
    w = np.where(A, c * r * Vn, 0.0)
    sin2 = 2 / 3 if dim == 3 else 1 / 2
    N = sin2 * w.sum(1)
    S0 = (w * s).sum(1)
    S2 = np.einsum("ij,ija,ijb->iab", w * s, nref, nref)
    sT = (S0[:, None] - np.einsum("ija,iab,ijb->ij", nref, S2, nref)) / N[:, None]
    sT = np.where(A, sT, 0.0)
    Wi = 0.25 * (w * s * s).sum(1) + 0.25 * zeta * (w * s * sT).sum(1)
    Etot = (Wi * Vn).sum()
    fmag = c * (s + 0.5 * zeta * (sT + sT.T))          # f_ij along e_ij (tension pulls i toward j)
    F = (np.where(A, fmag, 0.0)[..., None] * e * Vn).sum(1) * Vn   # nodal force (force density * V_i)
    return Etot, F


print("\n=== 3. Pairwise force vs -dE/du (finite differences) ===")
for dim in (3, 2):
    X, A, Vn = lattice_patch(L=7 if dim == 3 else 11, dim=dim)
    u = 0.02 * rng.standard_normal(X.shape)
    zeta = 2.0 if dim == 3 else 1.2
    _, F = total_energy_and_forces(X, A, Vn, u, c, zeta, dim)
    errs = []
    for node in rng.choice(len(X), 5, replace=False):
        for a in range(dim):
            hfd = 1e-6
            up, um = u.copy(), u.copy()
            up[node, a] += hfd; um[node, a] -= hfd
            Ep = total_energy_and_forces(X, A, Vn, up, c, zeta, dim)[0]
            Em = total_energy_and_forces(X, A, Vn, um, c, zeta, dim)[0]
            # nodal force must equal -dE/du
            errs.append(abs(-(Ep - Em) / (2 * hfd) - F[node, a]) / (abs(F[node, a]) + 1e-12))
    print(f" {dim}D  max relative error = {max(errs):.2e}")

print("\n=== 4. Rigid rotation (finite, 40 deg) -> zero force ===")
for dim in (3, 2):
    X, A, Vn = lattice_patch(L=6 if dim == 3 else 9, dim=dim)
    t = np.deg2rad(40)
    if dim == 3:
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    else:
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    u = X @ R.T - X + 3.0
    Etot, F = total_energy_and_forces(X, A, Vn, u, c, 3.0, dim)
    print(f" {dim}D  energy = {Etot:.2e}, max |F| = {np.abs(F).max():.2e}")

# ---------------------------------------------------------------- 5. stability spectrum
print("\n=== 5. Generalised eigenvalues of bond-stretch quadratic form (3D) ===")
xs, Vs = sphere_quadrature(n_dir=500, n_rad=4)
r = np.linalg.norm(xs, axis=1); n = xs / r[:, None]; w = c * r * Vs
N = 2 / 3 * w.sum()
for zeta in [-0.9, 2.0, 4.5]:
    # W = 1/4 s^T D s + zeta/(4N) s^T (w w^T * K) s ;  relative to D = diag(w)
    K = 1 - (n @ n.T) ** 2
    M = np.diag(w) + zeta / N * (np.outer(w, w) * K)
    Dm12 = 1 / np.sqrt(w)
    ev = np.linalg.eigvalsh(Dm12[:, None] * M * Dm12[None, :])
    uniq = np.unique(np.round(ev, 4))
    print(f" zeta={zeta:5.2f}: distinct eigenvalues {uniq}   expected {{1, {1+zeta:.4f}, {1-zeta/5:.4f}}}")
