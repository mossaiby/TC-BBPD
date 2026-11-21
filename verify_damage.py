"""
Lattice check of the TC-BBPD critical-stretch calibration.

A column of nodes is placed on a regular grid (spacing h) on both sides of a plane
z = 0 (nodes at z = (k+1/2) h).  In the critical state every bond crossing the plane
has stretch s0 and every other bond has zero stretch.  The fracture energy is the
energy per unit area,  G = sum_k W_k h^dim / h^(dim-1), with W_k evaluated by the
discrete TC-BBPD energy (moment form, discrete N_k).  It is compared with the
continuum formula:

    3D:  G0 = pi c delta^5 s0^2 (1 + rho3 zeta) / 10,   rho3 = 115/378
    2D:  G0 = c t delta^4 s0^2 (1 + rho2 zeta) / 4,     rho2 = 1 - (1919 - 90 Catalan)/(840 pi)

Without partial-volume corrections the lattice sums converge slowly in delta/h, so
the meaningful quantity is the *coupling ratio* (G(zeta) / G(0) - 1) / zeta, which
should converge to rho.
"""
import numpy as np

CATALAN = 0.915965594177219015
RHO3, RHO2 = 115 / 378, 1 - (1919 - 90 * CATALAN) / (840 * np.pi)


def lattice_G(dim, m, zeta, c=1.0, s0=1.0, h=1.0):
    delta = m * h
    R = int(np.ceil(m))
    rng1 = np.arange(-R, R + 1)
    off = np.stack(np.meshgrid(*([rng1] * dim), indexing="ij"), -1).reshape(-1, dim)
    off = off[(np.linalg.norm(off, axis=1) > 0) & (np.linalg.norm(off, axis=1) <= m + 1e-9)]
    xi = off * h
    r = np.linalg.norm(xi, axis=1)
    n = xi / r[:, None]
    V = h ** dim
    w = c * r * V
    N = (2 / 3 if dim == 3 else 1 / 2) * w.sum()
    G = 0.0
    for k in range(-R, R):
        zk = (k + 0.5) * h
        cross = np.sign(zk + xi[:, -1]) != np.sign(zk)
        s = np.where(cross, s0, 0.0)
        S0 = (w * s).sum()
        S2 = np.einsum("k,ka,kb->ab", w * s, n, n)
        sT = (S0 - np.einsum("ka,ab,kb->k", n, S2, n)) / N
        W = 0.25 * (w * s * s).sum() + 0.25 * zeta * (w * s * sT).sum()
        G += W * V / h ** (dim - 1)
    return G, delta


if __name__ == "__main__":
    print("dim  m    G(0)/G0_cont   coupling ratio (lattice)   rho (continuum)")
    for dim, rho in [(3, RHO3), (2, RHO2)]:
        for m in ([3, 4, 6, 8] if dim == 3 else [3, 4, 6, 10, 20]):
            G0_lat, delta = lattice_G(dim, m, 0.0)
            G1_lat, _ = lattice_G(dim, m, 1.0)
            G0_cont = np.pi * delta ** 5 / 10 if dim == 3 else delta ** 4 / 4
            print(f" {dim}D {m:3d}   {G0_lat / G0_cont:8.4f}       {G1_lat / G0_lat - 1:10.5f}"
                  f"              {rho:.5f}")
