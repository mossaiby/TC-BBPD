"""Continuum critical-state fracture energy G(phi) for a straight crack whose plane makes the angle phi with
the x axis (2D, unit thickness, constant influence/micromodulus, all crossing bonds at s = s0).

Models (all calibrated to the same isotropic C, plane stress, at nu2D):
  TC        W = 1/4 int c r s^2 + zeta/(4N) (S0^2 - S:S)                      (sin^2 kernel: rotation invariant)
  OSB       W = K th^2/2 + 4G/m int (e - th r/2)^2, th = 2/m int r e          (constant kernel)
  SZG       Scabbia-Zaccariotto-Galvanetto type: W = 1/(2m) int k(n) e^2 + lam_xyxy/(2 m^2) (int r n_x n_y e)^2,
            k(n) = k0 + k1 (n_x^4 + n_y^4) (quartic, cubic symmetry), double-bond kernel lam_xyxy n_x n_y n'_x n'_y
            (their 2D isotropic case, Eqs. 28-30: isotropic only for homogeneous deformation)
G is integrated over the node distance z to the crack plane: G = int_{-delta}^{delta} W(z) dz.
Also returns the homogeneous-strain moduli of each model as a check."""
import numpy as np

NR, NPHI, NZ = 400, 1440, 400
r = (np.arange(NR) + 0.5) / NR                       # delta = 1
ph = (np.arange(NPHI) + 0.5) * 2 * np.pi / NPHI
R, PH = np.meshgrid(r, ph, indexing="ij")
dA = (1.0 / NR) * (2 * np.pi / NPHI) * R           # r dr dphi
NX, NY = np.cos(PH), np.sin(PH)


def moduli_from_W(Wfun):
    """C11, C12, C66 (Voigt, engineering shear) from W(eps) for homogeneous strain."""
    def W(e11, e22, e12):
        eps = np.array([[e11, e12], [e12, e22]])
        s = NX * NX * eps[0, 0] + 2 * NX * NY * eps[0, 1] + NY * NY * eps[1, 1]
        return Wfun(s, np.ones_like(s, bool))
    C11 = 2 * W(1, 0, 0); C22 = 2 * W(0, 1, 0)
    C12 = (W(1, 1, 0) - W(1, 0, 0) - W(0, 1, 0))
    C66 = 2 * W(0, 0, 0.5)                            # W = 2 C66 e12^2 with e12 = 1/2 -> C66/2
    return C11, C22, C12, C66


def make(model, nu2d, E=1.0):
    lam = E * nu2d / (1 - nu2d ** 2); mu = E / (2 * (1 + nu2d))
    if model == "tc":
        zeta = 2 * (3 * nu2d - 1) / (5 - 3 * nu2d)
        c = 2 * E * (5 - 3 * nu2d) / (np.pi * (1 - nu2d ** 2))
        N = 0.5 * (c * R * dA).sum()
        def W(s, mask):
            w = c * R * dA * mask
            S0 = (w * s).sum()
            S = np.array([[(w * s * NX * NX).sum(), (w * s * NX * NY).sum()], [(w * s * NX * NY).sum(), (w * s * NY * NY).sum()]])
            return 0.25 * (w * s * s).sum() + zeta / (4 * N) * (S0 ** 2 - (S * S).sum())
        return W
    m = (R * R * dA).sum()
    if model == "osb":
        K = lam + mu
        def W(s, mask):
            e = R * s * mask
            th = 2 / m * (R * e * dA).sum()
            return 0.5 * K * th ** 2 + 4 * mu / m * (((e - th * R / 2) ** 2) * dA * mask).sum()
        return W
    # SZG: fit k0, k1, lam_xyxy to C11 = lam + 2 mu, C12 = lam, C66 = mu (linear in the three unknowns)
    def parts(s, mask):
        e = R * s * mask
        P0 = (e * e * dA).sum() / (2 * m)
        P1 = ((NX ** 4 + NY ** 4) * e * e * dA).sum() / (2 * m)
        P2 = (R * NX * NY * e * dA).sum() ** 2 / (2 * m * m)
        return np.array([P0, P1, P2])
    A = np.array([moduli_from_W(lambda s, mk, i=i: parts(s, mk)[i]) for i in range(3)]).T   # rows C11,C22,C12,C66
    coef = np.linalg.lstsq(A[[0, 2, 3]], np.array([lam + 2 * mu, lam, mu]), rcond=None)[0]
    def W(s, mask):
        return coef @ parts(s, mask)
    W.coef = coef
    return W


def G_of_angle(W, phis, nz=NZ):
    out = []
    zs = (np.arange(nz) + 0.5) / nz * 2 - 1           # z in (-1, 1)
    for a in phis:
        t = np.array([-np.sin(a), np.cos(a)])         # crack-plane normal
        proj = NX * t[0] + NY * t[1]
        G = 0.0
        for z in zs:
            cross = (z + R * proj) * z < 0
            if cross.any():
                G += W(np.ones_like(R), cross) * (2.0 / nz)
        out.append(G)
    return np.array(out)


if __name__ == "__main__":
    phis = np.radians([0, 15, 30, 45])
    for nu2d in (0.2, 0.3, 0.43):
        for mdl in ("tc", "osb", "szg"):
            W = make(mdl, nu2d)
            C = moduli_from_W(W)
            G = G_of_angle(W, phis, nz=100)
            extra = f" coef {np.round(W.coef, 3)}" if mdl == "szg" else ""
            print(f"nu2D {nu2d} {mdl:3s}: C11 {C[0]:.4f} C22 {C[1]:.4f} C12 {C[2]:.4f} C66 {C[3]:.4f} | "
                  f"G(phi)/G(0) at 0/15/30/45 deg: " + " / ".join(f"{g / G[0]:.4f}" for g in G) + extra, flush=True)
