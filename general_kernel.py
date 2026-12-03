"""Tensor correction for a general (non-quadratic) bond kernel, and checks.

Bond-based model with a general pair potential, written in the Green bond strain s_b:
  W_i^BB = 1/2 sum_b pi_b(s_b),   pi_b(s) = w_b p(s)          (linear kernel: p(s) = s^2/2)
Any potential of the deformed bond length is a function of s_b, since |xi + eta| = xi sqrt(1 + 2 s).

Corrected nodal energy (A = intact bonds, B = broken bonds of node i, H = A u B the reference family):
  S_i = sum_A w_b s_b phi_b,  E~_i = M_i^{-1} S_i,  a_b = phi_b . E~_i,  gamma_b = s_b - a_b
  W_i = 1/2 sum_A D_b(s_b, a_b) + 1/2 sum_B pi_b(a_b) + Psi(E~_i),
  D_b(s, a) = pi_b(s) - pi_b(a) - pi_b'(a) (s - a)                 (Bregman divergence of the kernel)
Properties checked here:
  1 homogeneous finite F, intact family: gamma = 0, E~ = E, so W_i = Psi(E) at every node, corners included
  2 linear kernel: W_i equals the paper's 1/4 sum_A w s^2 + 1/2 S.Q S, intact and damaged
  3 analytic forces against central differences
  4 convex kernel, Psi >= 0: W_i >= 0 for any deformation and any broken bonds
Bond force: dW_i/ds_b = 1/2 [pi_b'(s_b) - pi_b'(a_b)] + w_b phi_b . q_i,
  q_i = M_i^{-1} [ Sigma(E~_i) - 1/2 sum_A pi_b''(a_b) gamma_b phi_b + 1/2 sum_B pi_b'(a_b) phi_b ].
"""
import math
import numpy as np

SQ2 = math.sqrt(2.0)
rng = np.random.default_rng(7)


def phi_of(n):
    return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, SQ2 * n[:, 0] * n[:, 1]])


def to_mandel(T):
    return np.array([T[0, 0], T[1, 1], SQ2 * T[0, 1]])


lam_, mu_ = 1.3, 0.8                      # target Lame constants (nu = 0.31 in plane strain)
C = np.zeros((3, 3)); C[:2, :2] = lam_; C += 2 * mu_ * np.eye(3)


def psi_svk(E):
    return 0.5 * E @ C @ E, C @ E


def psi_nh(E):
    Et = np.array([[E[0], E[2] / SQ2], [E[2] / SQ2, E[1]]])
    Cg = np.eye(2) + 2 * Et
    J = math.sqrt(np.linalg.det(Cg)); Ci = np.linalg.inv(Cg)
    W = 0.5 * mu_ * (np.trace(Cg) - 2) - mu_ * math.log(J) + 0.5 * lam_ * math.log(J) ** 2
    Sg = mu_ * (np.eye(2) - Ci) + lam_ * math.log(J) * Ci
    return W, to_mandel(Sg)


# PMB with the exact stretch, pi = w/2 (sqrt(1 + 2s) - 1)^2, has pi'(s) -> -inf as s -> -1/2, so it has no finite
# convex extension below s = -1/2.  Below s_c = -3/8 (deformed length xi/2) it is replaced by its second-order Taylor
# polynomial at s_c: convex, C^2, defined for all s, and unchanged for bonds longer than half their reference length.
S_C = -0.375


def _pmb(s, k):
    r = np.sqrt(1 + 2 * s)
    return (0.5 * (r - 1) ** 2, 1 - 1 / r, r ** -3.0)[k]


def _reg(s, k):
    s = np.asarray(s, float); t = s - S_C; q = np.maximum(s, S_C)
    p0, p1, p2 = (_pmb(S_C, j) for j in range(3))
    ext = (p0 + p1 * t + 0.5 * p2 * t * t, p1 + p2 * t, p2 * np.ones_like(t))[k]
    return np.where(s >= S_C, _pmb(q, k), ext)


# kernels p(s), p'(s), p''(s): pi_b = w_b p
KERNELS = {
    "linear": (lambda s: 0.5 * s * s, lambda s: s, lambda s: np.ones_like(s)),
    "PMB, regularized": (lambda s: _reg(s, 0), lambda s: _reg(s, 1), lambda s: _reg(s, 2)),
    "quartic": (lambda s: 0.5 * s * s + 2.0 * s ** 4, lambda s: s + 8.0 * s ** 3, lambda s: 1 + 24.0 * s * s),
}

# ------------------------------------------------------------------------- free 2D plate, m = 3, quartic g(r)
nx, ny, dx, m = 12, 9, 1.0, 3
X = np.array([[i * dx, j * dx] for j in range(ny) for i in range(nx)], float)
delta = m * dx + 1e-9
I, J = [], []
for i in range(len(X)):
    r = np.linalg.norm(X - X[i], axis=1)
    for j in np.nonzero((r > 0) & (r <= delta))[0]:
        I.append(i); J.append(j)
I, J = np.array(I), np.array(J)
xi = X[J] - X[I]; xl = np.linalg.norm(xi, axis=1); n = xi / xl[:, None]
w = (1 - (xl / delta) ** 2) ** 2 * dx * dx      # c g(r) V_j, c = 1
PH = phi_of(n)
nn = len(X)
M = np.zeros((nn, 3, 3))
np.add.at(M, I, w[:, None, None] * PH[:, :, None] * PH[:, None, :])
Minv = np.linalg.inv(M)
Q = Minv @ (C - 0.5 * M) @ Minv


def green(u):
    y = xi + u[J] - u[I]
    return (np.einsum("bk,bk->b", y, y) - xl ** 2) / (2 * xl ** 2), y


def nodal(u, kern, psi, alive):
    p, dp, ddp = KERNELS[kern]
    s, y = green(u)
    S = np.zeros((nn, 3)); np.add.at(S, I, (alive * w * s)[:, None] * PH)
    Et = np.einsum("nab,nb->na", Minv, S)
    a = np.einsum("bk,bk->b", PH, Et[I]); g = s - a
    D = w * (p(s) - p(a) - dp(a) * g)
    Wb = np.where(alive, 0.5 * D, 0.5 * w * p(a))
    W = np.zeros(nn); np.add.at(W, I, Wb)
    Sig = np.zeros((nn, 3))
    for i in range(nn):
        Wi, Si = psi(Et[i]); W[i] += Wi; Sig[i] = Si
    # forces
    G = Sig.copy()
    np.add.at(G, I, (np.where(alive, -0.5 * w * ddp(a) * g, 0.5 * w * dp(a)))[:, None] * PH)
    q = np.einsum("nab,nb->na", Minv, G)
    dWds = alive * (0.5 * w * (dp(s) - dp(a)) + w * np.einsum("bk,bk->b", PH, q[I]))
    fb = dWds[:, None] * y / xl[:, None] ** 2        # dW_i/du_j through bond b = (i, j)
    F = np.zeros((nn, 2)); np.add.at(F, J, fb); np.add.at(F, I, -fb)
    return W, F, s


def paper_linear(u, alive):
    s, _ = green(u)
    S = np.zeros((nn, 3)); np.add.at(S, I, (alive * w * s)[:, None] * PH)
    W = np.zeros(nn); np.add.at(W, I, 0.25 * alive * w * s * s)
    return W + 0.5 * np.einsum("na,nab,nb->n", S, Q, S)


def homog(Fg):
    return X @ (Fg - np.eye(2)).T


ok = True
full = np.ones(len(I), bool)
print("1  homogeneous finite F: max |W_i - Psi(E)| / Psi(E) over all nodes (BB alone in brackets)")
for kern in KERNELS:
    for pname, psi in (("SVK", psi_svk), ("neo-Hooke", psi_nh)):
        err = bb = 0.0
        for _ in range(5):
            Fg = np.eye(2) + 0.3 * rng.uniform(-1, 1, (2, 2))
            if np.linalg.det(Fg) < 0.5: continue
            E = to_mandel(0.5 * (Fg.T @ Fg - np.eye(2)))
            W, _, s = nodal(homog(Fg), kern, psi, full)
            Wt = psi(E)[0]
            err = max(err, np.max(np.abs(W - Wt)) / Wt)
            Wbb = np.zeros(nn); np.add.at(Wbb, I, 0.5 * w * KERNELS[kern][0](s))
            bb = max(bb, np.max(np.abs(Wbb - Wt)) / Wt)
        print(f"   {kern:18s} {pname:9s} {err:.1e}   [{bb:.2f}]")
        ok &= err < 1e-10

print("2  linear kernel against the paper's energy, random u, intact and 50% broken")
for frac in (0.0, 0.5):
    alive = rng.random(len(I)) >= frac
    u = 0.05 * rng.standard_normal((nn, 2))
    d = np.max(np.abs(nodal(u, "linear", psi_svk, alive)[0] - paper_linear(u, alive)))
    print(f"   broken {frac:.0%}: max |difference| = {d:.1e}")
    ok &= d < 1e-12

print("3  forces against central differences of the total energy")
for kern in KERNELS:
    alive = rng.random(len(I)) >= 0.3
    u = 0.05 * rng.standard_normal((nn, 2))
    _, F, _ = nodal(u, kern, psi_nh, alive)
    h, err = 1e-6, 0.0
    for k in rng.choice(nn, 6, replace=False):
        for c in range(2):
            up = u.copy(); up[k, c] += h; um = u.copy(); um[k, c] -= h
            fd = (nodal(up, kern, psi_nh, alive)[0].sum() - nodal(um, kern, psi_nh, alive)[0].sum()) / (2 * h)
            err = max(err, abs(fd - F[k, c]) / (np.abs(F).max()))
    print(f"   {kern:18s} max relative error {err:.1e}")
    ok &= err < 1e-7

print("4  convex kernel, SVK: min W_i / max W_i over random deformations and random damage")
for kern in KERNELS:
    rmin, nbad = np.inf, 0
    for _ in range(200):
        alive = rng.random(len(I)) >= rng.uniform(0, 0.9)
        u = rng.uniform(0.01, 0.3) * rng.standard_normal((nn, 2))
        with np.errstate(invalid="ignore"):
            W = nodal(u, kern, psi_svk, alive)[0]
        if not np.all(np.isfinite(W)):
            nbad += 1; continue                     # a fitted bond length went imaginary (a_b < -1/2)
        rmin = min(rmin, W.min() / W.max())
    print(f"   {kern:18s} min W_i / max W_i = {rmin:.1e}   ({nbad} of 200 cases outside the kernel's domain)")
    ok &= rmin >= -1e-14
print("all checks passed" if ok else "SOME CHECKS FAILED")
