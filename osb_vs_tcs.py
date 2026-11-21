"""Can OSB recover TC:S?  Node energy as a quadratic form in bond stretches, W_i = 1/2 s^T A s, on the 2D square
lattice (plane stress, nu = 0.3): TC:S against an OSB matched to it (omega = c/r, penalty weight as TC:S, c giving the
penalty the target shear modulus, own-family m_i, area modulus exact).  Bulk, mid-edge and corner nodes.
Usage: python osb_vs_tcs.py [m]"""
import sys
import numpy as np
m = int(sys.argv[1]) if len(sys.argv) > 1 else 3; E, nu = 1.0, 0.3                                   # plane stress target
C = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu)]])   # Mandel: C66 entry = 2 mu
mu, K2 = E / 2 / (1 + nu), E / 2 / (1 - nu)               # 2D shear and area moduli
off = [(a, b) for a in range(-m, m + 1) for b in range(-m, m + 1) if 0 < a * a + b * b <= m * m]
def fam(cut):                                            # cut: keep offsets with x>=cx, y>=cy (surface/corner node)
    return np.array([o for o in off if o[0] >= cut[0] and o[1] >= cut[1]], float)
def phi(X):
    n = X / np.linalg.norm(X, axis=1)[:, None]
    return np.c_[n[:, 0]**2, n[:, 1]**2, np.sqrt(2) * n[:, 0] * n[:, 1]]
def A_tcs(X, c, Ctarget=C):
    r = np.linalg.norm(X, axis=1); w = c * r; P = phi(X)
    M = P.T @ (w[:, None] * P); Q = np.linalg.solve(M, np.linalg.solve(M, Ctarget - M / 2).T)
    B = w[:, None] * P                                   # S = B^T s
    return 0.5 * np.diag(w) + B @ Q @ B.T
def A_osb(X, c, Kv, alpha):
    """W = Kv/2 th^2 + alpha/2 sum w (s - th/2)^2,  th = 2 sum w s / sum w  (own m_i, omega r^2 V = w = c r)."""
    r = np.linalg.norm(X, axis=1); w = c * r
    g = 2 * w / w.sum()                                  # th = g . s
    n = len(w); D = np.eye(n) - 0.5 * np.outer(np.ones(n), g)   # s - th/2
    return Kv * np.outer(g, g) + alpha * D.T @ (w[:, None] * D)
def Ceff(A, X):
    P = phi(X); return P.T @ A @ P                      # homogeneous strain: s = P eps
Xb = fam((-m, -m))
# c such that the BB-type penalty's shear equals mu in the bulk:  C_dev of (1/2) M  ->  pick c from C66
r = np.linalg.norm(Xb, axis=1); Pb = phi(Xb); M1 = Pb.T @ (r[:, None] * Pb)
c = 2 * mu / (0.5 * M1[2, 2])                             # (1/2) M66 = 2 mu  (Mandel)
alpha = 0.5                                               # penalty 1/4 sum w (.)^2, as TC:S
# Kv so that OSB's bulk area modulus is exact
for Kv in [None]:
    A = A_osb(Xb, c, 0.0, alpha); Ce = Ceff(A, Xb); e = np.array([1, 1, 0.]) / 2
    Kv = (2 * K2 * 1.0 - e @ Ce @ e * 2) / 2               # W(eps = I/2... ) fit below
# solve Kv from dilatation eps = I: W = 1/2 [1 1 0] C [1 1 0] = 2 K2 ; th = 2
A0 = A_osb(Xb, c, 0.0, alpha); i = np.array([1, 1, 0.])
Kv = (i @ C @ i - i @ Ceff(A0, Xb) @ i) / 4
for name, cut in [("bulk", (-m, -m)), ("edge", (0, -m)), ("corner", (0, 0))]:
    X = fam(cut)
    At, Ao = A_tcs(X, c), A_osb(X, c, Kv, alpha)
    d = np.abs(At - Ao).max() / np.abs(At).max()
    Co = Ceff(Ao, X)
    print(f"{name:6s} bonds {len(X):3d}  max|A_TC:S - A_OSB|/max|A| = {d:.1e}   "
          f"OSB C_eff/C: C11 {Co[0,0]/C[0,0]:.3f} C22 {Co[1,1]/C[1,1]:.3f} C12 {Co[0,1]/C[0,1]:.3f} C66 {Co[2,2]/C[2,2]:.3f} C16 {Co[0,2]:+.3f}")
print("TC:S C_eff = C exactly at every node by construction.")
