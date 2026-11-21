"""Bloch-wave dispersion of the linearised TC-BBPD and OSB-PD lattice models (infinite regular grid).

For u_i = U exp(i k.x_i) every node has the same complex moments, and the energy per node is U^H H(k) U with
  TC : H = 1/4 sum w |a|^2 n n^T + 1/2 B^H Q B,   a = (exp(i k.xi) - 1)/r,  B = sum w a phi n^T
  OSB: H = (K/2 - aG/(2d^2)) b^* b^T + aG/(2m) sum om beta V |exp(i k.xi) - 1|^2 n n^T,
       b = d/m sum om beta r V (exp(i k.xi) - 1) n
rho omega^2 = eigenvalues of 2 H (checked against the continuum wave speeds for k -> 0)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import dyn3d as D3


def setup(model, nu, d=3, m=3, dx=1.0, E=1.0, profile="constant", plane="strain"):
    """model: 'tc' (lattice constants, sin^2 coupling), 'tcS' (bulk Q = M^-1 (C - M/2) M^-1: exact C), 'osb'."""
    base = "osb" if model == "osb" else "tc"
    if d == 2:
        base += "-strain" if plane == "strain" else ""
    lam, mu, _, _ = D3.lame(E, nu, d, base)
    off, beta = D3.family_offsets(m, d)
    rn = np.linalg.norm(off, axis=1)
    g = D3.PROFILES[profile](rn / m)
    xi = off * dx; r = rn * dx; n = off / rn[:, None]; V = dx ** d
    if model in ("tc", "tcS"):
        zeta, c = D3.lattice_constants(lam, mu, m, dx, profile, d)
        w = c * g * beta * r * V
        phi = D3.mandel_phi(n)
        N = (d - 1) / d * w.sum()
        Q = D3.Q_tc(zeta, N, d)[0]
        if model == "tcS":
            M = (phi.T * w) @ phi
            Mi = np.linalg.inv(M)
            Q = Mi @ (D3.C_iso(lam, mu, d) - 0.5 * M) @ Mi
        return dict(model="tc", xi=xi, r=r, n=n, w=w, phi=phi, Q=Q, lam=lam, mu=mu, d=d)
    K = lam + 2 * mu / d
    ob = g * beta
    return dict(model="osb", xi=xi, r=r, n=n, ob=ob, V=V, K=K, G=mu, m=(ob * r * r * V).sum(),
                a=8.0 if d == 2 else 15.0, lam=lam, mu=mu, d=d)


def H(p, k):
    ph = np.exp(1j * p["xi"] @ k) - 1.0
    n, d = p["n"], p["d"]
    if p["model"] == "tc":
        a = ph / p["r"]
        Hm = 0.25 * np.einsum("k,ki,kj->ij", p["w"] * np.abs(a) ** 2, n, n)
        B = np.einsum("k,ka,kj->aj", p["w"] * a, p["phi"], n)
        Hm = Hm + 0.5 * B.conj().T @ p["Q"] @ B
    else:
        b = d / p["m"] * np.einsum("k,ki->i", p["ob"] * p["r"] * p["V"] * ph, n)
        Hm = (p["K"] / 2 - p["a"] * p["G"] / (2 * d * d)) * np.outer(b.conj(), b) \
            + p["a"] * p["G"] / (2 * p["m"]) * np.einsum("k,ki,kj->ij", p["ob"] * p["V"] * np.abs(ph) ** 2, n, n)
    return Hm


def branches(p, kdir, kmax, nk=200, rho=1.0):
    kdir = np.asarray(kdir, float); kdir /= np.linalg.norm(kdir)
    ks = np.linspace(1e-4, kmax, nk)
    om = []
    for kk in ks:
        Hm = H(p, kk * kdir)
        ev, vec = np.linalg.eigh(2 * Hm)
        long = np.abs(vec.T.conj() @ kdir)            # longitudinal content of each mode
        order = np.argsort(long)
        om.append(np.sqrt(np.maximum(ev[order], 0) / rho))   # transverse first, longitudinal last
    return ks, np.array(om)


if __name__ == "__main__":
    for d in (3, 2):
        for nu in (0.3, 0.45, 0.49):
            for mdl in ("tc", "tcS", "osb"):
                p = setup(mdl, nu, d)
                ks, om = branches(p, [1] + [0] * (d - 1), np.pi, nk=5)
                cs, cp = np.sqrt(p["mu"]), np.sqrt(p["lam"] + 2 * p["mu"])
                v0 = om[0] / ks[0]
                print(f"d={d} nu={nu} {mdl:3s}: k->0 speeds T {v0[0]/cs:.4f} cs, L {v0[-1]/cp:.4f} cp | "
                      f"omega at k=pi/dx: T {om[-1][0]/cs:.3f} cs/dx, L {om[-1][-1]/cp:.3f} cp/dx | omega_max/(cs/dx) {om.max()/cs:.2f}")
