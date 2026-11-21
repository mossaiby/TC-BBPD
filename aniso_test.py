"""
Phase 4 step 1: orthotropic TC-BBPD through the surface-corrected form (target C = C_ortho, §8.3).

python aniso_test.py check    1. every node has exactly C (node stiffness 1/2 M_i + M_i Q_i M_i, and the plate energy
                                 under homogeneous strain = A eps.C.eps/2);
                              2. stability: eigenvalues of the plate stiffness for strong anisotropy, intact and damaged;
                              3. critical-state G (crack along x) vs fibre angle, i.e. the fracture anisotropy that the
                                 elastic anisotropy alone produces with one scalar s0.
"""
import sys
import numpy as np
import scipy.linalg as sla
import dyn_tcbbpd as D

E, NU, G0 = 1.0, 0.3, 1.0


def plate(nx, ny, m, dx=1.0):
    X, _ = D.grid(nx, ny, dx, 0.0, 0.0)
    _, I, J, beta = D.make_bonds(np.ones((nx, ny), bool), dx, m)
    return X, I, J, beta


def check():
    m, dx = 3, 1.0
    print("1. node moduli and plate energy (60 x 30 plate, m = 3)")
    X, I, J, beta = plate(60, 30, m)
    for r, t in ((1.0, 0.0), (0.1, 0.0), (0.1, 30.0), (0.02, 60.0), (10.0, 15.0)):
        v = f"tc:LPS+r{r:g}+t{t:g}"
        model, info, s0 = D.make_model(v, E, NU, G0, m * dx, X, I, J, beta, np.ones(len(I)), dx * dx, 1.0, dx=dx)
        C = D.C_ortho(E, r * E, NU, t)
        M = np.zeros((model.n, 3, 3)); w = model.cb * model.r * model.V
        for a in range(3):
            for b in range(3):
                M[:, a, b] = model._sum(w * model.phi[:, a] * model.phi[:, b])
        Ci = 0.5 * M + M @ model.Q @ M
        err = np.abs(Ci - C).max() / np.abs(C).max()
        eps = np.array([[1.0, 0.37], [0.37, -0.6]]) * 1e-8
        u = X @ eps.T
        em = np.array([eps[0, 0], eps[1, 1], D.SQ2 * eps[0, 1]])
        Wex = 0.5 * em @ C @ em * len(X) * dx * dx
        print(f"   E2/E1={r:5g} fibre {t:4.0f} deg: max|C_i - C|/|C| = {err:.1e}   plate energy / exact = "
              f"{model.energy(u) / Wex:.6f}   s0 = {s0:.4f}   C eigenvalues {np.round(np.linalg.eigvalsh(C), 4)}")

    print("2. stability: plate stiffness eigenvalues (20 x 14, m = 3), 3 rigid modes expected")
    X, I, J, beta = plate(20, 14, m)
    for r, t in ((0.1, 30.0), (0.02, 45.0), (50.0, 10.0)):
        for brk in (0.0, 0.3, 0.6):
            v = f"tc:LPS+r{r:g}+t{t:g}"
            model, _, _ = D.make_model(v, E, NU, G0, m * dx, X, I, J, beta, np.ones(len(I)), dx * dx, 1.0, dx=dx)
            model.mu[np.random.default_rng(3).random(len(I)) < brk] = 0.0
            K = D.stiffness(model, 20, 14, m).toarray()
            ev = np.sort(np.linalg.eigvalsh(0.5 * (K + K.T)))
            ev /= ev[-1]
            print(f"   E2/E1={r:5g} fibre {t:3.0f}  broken {brk:.0%}: lowest 5 = {np.array2string(ev[:5], precision=1)}"
                  f"  negatives = {(ev < -1e-10).sum()}  asym |K-K^T|/|K| = {np.abs(K - K.T).max() / np.abs(K).max():.1e}")

    print("3. critical-state G for a crack along x vs fibre angle (s0 fixed at the fibre-0 value), m = 3 and 4")
    for m_ in (3, 4):
        for r in (0.1, 0.3, 3.0):
            row = []
            for t in (0, 15, 30, 45, 60, 75, 90):
                p = D.tc_setup(f"tc:LPS+r{r:g}+t{t}", E, NU, G0, m_, dx)
                row.append(D.lattice_G(m_, dx, p["c"], p["Qb"], p["profile"]))
            row = np.array(row) / row[0]
            print(f"   m={m_} E2/E1={r:4g}: G(theta)/G(0) for theta = 0..90 step 15: {np.array2string(row, precision=3)}")


if __name__ == "__main__":
    check()
