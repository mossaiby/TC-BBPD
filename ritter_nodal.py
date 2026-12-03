"""Nodal energy of BB with Ritter et al.'s half-bond factors on Example 1's free plate (24 x 16, m = 3, lattice with
linear partial volumes), uniaxial strain and shear, nu = 1/3 plane stress.  c is the lattice value that gives an
interior node the exact C11 (BB:L).  Ritter: phi_p(e) = (delta / d)^3, d = min(ray distance to the plate edge, delta)."""
import numpy as np
from finite_strain import Body
import hybrid as HY

SQ2 = np.sqrt(2.0)
m = 3.0; Lx, Ly = 24, 16
B = Body((Lx, Ly), m)
I, J = B.bonds.T


def ray(P, e):
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(e[:, 0] > 1e-12, (Lx - P[:, 0]) / e[:, 0], np.where(e[:, 0] < -1e-12, P[:, 0] / -e[:, 0], np.inf))
        ty = np.where(e[:, 1] > 1e-12, (Ly - P[:, 1]) / e[:, 1], np.where(e[:, 1] < -1e-12, P[:, 1] / -e[:, 1], np.inf))
    return np.minimum(tx, ty)


phiI = (m / np.minimum(ray(B.X[I], B.n), m)) ** 3
phiJ = (m / np.minimum(ray(B.X[J], -B.n), m)) ** 3
C = HY.C_ps(1 / 3)
nn = np.bincount(I, minlength=len(B.X)) + np.bincount(J, minlength=len(B.X))
bulk = nn == nn.max()
Mb = B.M[bulk][0]
c = C[0, 0] / (0.5 * Mb[0, 0])                       # BB:L: exact C11 at an interior node
lo = np.minimum(B.X, np.array([Lx, Ly]) - B.X); near = (lo < m + 0.5).sum(1)
for name, (fI, fJ) in (("BB:L", (1.0, 1.0)), ("BB:L + Ritter", (phiI, phiJ))):
    for label, eps in (("uniaxial", np.array([1e-3, 0, 0])), ("shear", np.array([0, 0, 1e-3]))):
        s = B.phi @ eps
        W = (np.bincount(I, 0.25 * c * B.k * fI * s * s, len(B.X)) + np.bincount(J, 0.25 * c * B.k * fJ * s * s, len(B.X)))
        err = W / (0.5 * eps @ C @ eps) - 1
        print(f"{name:14s} {label:8s} interior {err[bulk].min() * 100:+7.2f}..{err[bulk].max() * 100:+7.2f}%   "
              f"edge {err[near == 1].min() * 100:+7.2f}..{err[near == 1].max() * 100:+7.2f}%   "
              f"corner {err[near == 2].min() * 100:+7.2f}..{err[near == 2].max() * 100:+7.2f}%")
