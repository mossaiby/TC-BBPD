"""perifit's 1-D bar benchmark (perifit.benchmarks.bar) with BB, TC variants and OSB, against perifit's corrections.

Problem (perifit's, unchanged): unit bar, E = 1, N = 1/dx nodes at cell centres, volume dx, horizon delta = m dx,
no partial-volume factor, node 0 held at u = 0, unit force on the last node; exact u = x; error = relative L2.

1-D models, all written as   W_i = sum_k a_ik s_ik^2 + b_i (sum_k g_ik s_ik)^2   (total energy sum_i V_i W_i):
  BB      W_i = 1/4 sum_k w_ik s^2,  w_ik = c g(r) r V_k                     (perifit's "standard PD": c = 2/delta^2)
  TC      sin^2 theta = 0 between collinear bonds, so s_perp = 0 and Q^TC = 0: TC = BB in 1-D (L, P options included)
  TC:..S  W_i = 1/4 sum w (s - sbar_i)^2 + E/2 sbar_i^2,  sbar_i = sum w s / M_i,  M_i = sum w  (Q_i = (E - M_i/2)/M_i^2)
  OSB     W_i = E/2 theta_i^2 + alpha/2 sum omega r^2 V (s - theta_i)^2,  theta_i = sum omega r^2 V s / m_i,  m_i its own
          (1-D LPS: e_d = e - theta r).  alpha m_bulk = E, so the penalty has TC:S's bulk weight.  omega = g(r);
          osb:W has omega = 1/r and is then identical to tc:S (same weights for the fit and the penalty).
  OSBF    OSB as perifit prescribes for state-based solvers: every deformation term (theta sum and penalty) multiplied
          by the bond factor f_ij, weighted volume m at its analytic full-horizon value (no own-family m_i):
          W_i = E/2 theta_i^2 + alpha/2 sum f omega r^2 V (s - theta_i)^2,  theta_i = sum f omega r^2 V s / m_an.
          osbf  f = 1 (uncorrected);  osbf:N  f = perifit 1-D nodal weights (w_i + w_j)/2;  osbf:B  f = perifit 1-D
          bond weights beta_ij (perifit offers bond weights for BB only; this applies its README rule to them).
          W in the options: omega = 1/r.  perifit's weights are fitted to BB's moments (kernel ~ r), so with
          omega = 1/r (theta weight r) they match OSB's moment exactly; with omega = 1 (weight r^2) they do not.
Usage: PERIFIT_SRC=<folder holding perifit> python bar1d.py [m ...]
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.environ.get("PERIFIT_SRC", ""))
try:
    import perifit
    from perifit.benchmarks import bar
except ImportError:
    perifit = None

E = 1.0
GRIDS = [25, 50, 100, 200, 400]
PROF = {"": lambda q: np.ones_like(q), "P": lambda q: 1 - q * q}


def family(x, delta):
    """Bonds (i, j) with i != j, |x_j - x_i| <= delta (both directions), signed offsets."""
    n = len(x)
    I, J = np.nonzero(np.abs(x[:, None] - x[None, :]) <= delta * (1 + 1e-12))
    k = I != J
    return I[k], J[k], x[J[k]] - x[I[k]]


def stiffness(x, V, I, J, xi, a, b, g):
    """K of E = sum_i V_i [sum_k a_k s_k^2 + b_i (sum_k g_k s_k)^2], s_k = (u_J - u_I)/xi."""
    n = len(x)
    K = np.zeros((n, n))
    # bond terms: V_i a_k s^2  ->  2 V_i a_k / xi^2 (e_J - e_I)(e_J - e_I)^T
    kk = 2 * V[I] * a / xi ** 2
    np.add.at(K, (I, I), kk); np.add.at(K, (J, J), kk); np.add.at(K, (I, J), -kk); np.add.at(K, (J, I), -kk)
    # node terms: V_i b_i (r_i . u)^2,  r_i = sum_k g_k (e_J - e_I)/xi
    R = np.zeros((n, n))
    np.add.at(R, (I, J), g / xi); np.add.at(R, (I, I), -g / xi)
    K += 2 * (R.T * (V * b)) @ R
    return K


def solve(K, F, fixed=0):
    free = np.arange(len(F)) != fixed
    u = np.zeros(len(F))
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    return u


def model(name, x, V, delta, I, J, xi, fac=None):
    """(a, b, g) for one of MODELS.  fac: dict "N"/"B" -> perifit factor per directed bond (I, J)."""
    kind, _, opt = name.partition(":")
    gr = PROF["P" if "P" in opt else ""](np.abs(xi) / delta)
    r = np.abs(xi)
    n = len(x)
    if kind == "bb" or kind == "tc":
        w1 = gr * r * V[J]                                       # w / c
        if "L" in opt or "S" in opt:                             # lattice c: bulk M/2 = E exactly
            Mb = np.bincount(I, w1, n)[n // 2]
            c = 2 * E / Mb
        else:                                                    # continuum c (perifit's 2/delta^2 for g = 1)
            q = np.linspace(0, 1, 20001)
            c = 2 * E / (2 * delta ** 2 * np.trapezoid(PROF["P" if "P" in opt else ""](q) * q, q))
        w = c * w1
        a = w / 4
        if "S" not in opt:
            return a, np.zeros(n), np.zeros(len(I))
        M = np.bincount(I, w, n)
        return a, (E - M / 2) / M ** 2 / 2, w                  # 1/4 sum w s^2 + Q_i S_i^2/2,  S_i = sum w s
    if kind == "osb":
        om = (1 / r if "W" in opt else gr) * r ** 2 * V[J]       # omega r^2 V;  W: omega = 1/r
        m_i = np.bincount(I, om, n)
        alpha = E / m_i[n // 2]
        # alpha/2 sum om (s - th)^2 + E/2 th^2 = alpha/2 sum om s^2 + (E - alpha m_i)/2 th^2,  th = sum om s / m_i
        return alpha / 2 * om, (E - alpha * m_i) / 2 / m_i ** 2, om
    if kind == "osbf":
        W = "W" in opt
        om = (1 / r if W else 1.0) * r ** 2 * V[J]
        m_an = delta ** 2 if W else 2 * delta ** 3 / 3            # int_{-delta}^{delta} omega r^2 dr
        f = fac["B"] if "B" in opt else fac["N"] if "N" in opt else 1.0
        g = f * om
        G = np.bincount(I, g, n)
        alpha = E / m_an
        # alpha/2 sum g (s - th)^2 + E/2 th^2 = alpha/2 sum g s^2 + (E/2 - alpha m_an + alpha G_i/2) th^2,  th = sum g s/m_an
        return alpha / 2 * g, (E / 2 - alpha * m_an + alpha * G / 2) / m_an ** 2, g
    raise ValueError(name)


MODELS = ["bb", "bb:L", "bb:LP", "tc:S", "tc:PS", "osb", "osb:P", "osb:W"]
PF_MODELS = ["osbf", "osbf:N", "osbf:B", "osbf:W", "osbf:WN", "osbf:WB"]     # need perifit


STRAIN = []


def main(ms):
    for m in ms:
        print(f"\nm = {m:g}   relative L2 error of u (perifit's measure)")
        models = MODELS + (PF_MODELS if perifit else [])
        hdr = "   N  " + "".join(f"{s:>10s}" for s in models) + ("    perifit:nodal   bond" if perifit else "")
        print(hdr)
        for N in GRIDS:
            dx = 1 / N
            x = (np.arange(N) + 0.5) * dx
            V = np.full(N, dx)
            delta = m * dx
            I, J, xi = family(x, delta)
            F = np.zeros(N); F[-1] = 1.0
            out, mid = [], []
            q = (x > 0.25) & (x < 0.75)
            fac, ref = {}, []
            if perifit:
                p = bar(dx, m)
                assert np.allclose(p.nodes[:, 0], x)
                for meth in ("nodal", "bond"):
                    cr = perifit.surface_correction(p.nodes, p.volumes, p.horizon, method=meth, bonds=p.bonds)
                    ref.append(p.error(cr.bonds, cr.factor))
                    Fm = np.full((N, N), np.nan)
                    Fm[cr.bonds[:, 0], cr.bonds[:, 1]] = cr.factor
                    Fm[cr.bonds[:, 1], cr.bonds[:, 0]] = cr.factor
                    fac[meth[0].upper()] = Fm[I, J]
                    assert not np.isnan(fac[meth[0].upper()]).any()
                pd = p.error(p.bonds, np.ones(len(p.bonds)))
            for name in models:
                a, b, g = model(name, x, V, delta, I, J, xi, fac)
                u = solve(stiffness(x, V, I, J, xi, a, b, g), F)
                out.append(np.linalg.norm(u - x) / np.linalg.norm(x))
                mid.append(np.polyfit(x[q], u[q], 1)[0] - 1)
            line = f"{N:5d} " + "".join(f"{e:10.2e}" for e in out)
            STRAIN.append((m, N, mid))
            if perifit:
                line += f"   {ref[0]:9.2e} {ref[1]:9.2e}   (perifit PD {pd:.2e})"
            print(line, flush=True)
        print("strain error, middle half:")
        for mm, N, mid in STRAIN:
            if mm == m:
                print(f"{N:5d} " + "".join(f"{e:10.1e}" for e in mid))


if __name__ == "__main__":
    main([float(a) for a in sys.argv[1:]] or [4.0])
