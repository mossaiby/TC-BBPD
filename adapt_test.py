"""
Phase 5 step 3: adaptive coupling (dyn_tcbbpd.Model.set_adaptive, variant suffix '+c<tol>').

python adapt_test.py     1. all nodes active -> identical to full TC; none active -> identical to BB with the same c;
                         2. forces = -dE/du for a fixed random active set (damaged family);
                         3. stability: plate stiffness eigenvalues for random active sets (tc:LPS and plain tc);
                         4. dynamics: a pulse entering a quiet plate.  Active fraction over time, energy balance and
                            the displacement error against full TC, for several tolerances.
"""
import numpy as np
import dyn_tcbbpd as D

E, NU, RHO, G0 = 190e9, 0.3, 8000.0, 22170.0


def plate(nx, ny, variant, m=3, dx=1e-3):
    X, _ = D.grid(nx, ny, dx, 0.0, 0.0)
    _, I, J, beta = D.make_bonds(np.ones((nx, ny), bool), dx, m)
    model, info, s0 = D.make_model(variant, E, NU, G0, m * dx, X, I, J, beta, np.ones(len(I)), dx * dx, RHO, dx=dx)
    return X, model, s0


def main():
    rng = np.random.default_rng(0)
    print("1. limits")
    for v in ("tc-strain:LPS", "tc"):
        X, full, _ = plate(20, 16, v)
        X, ad, _ = plate(20, 16, v + "+c0.01")
        u = 1e-6 * rng.standard_normal(X.shape)
        ad.active[:] = True
        e_all = np.abs(ad.accel(u) - full.accel(u)).max() / np.abs(full.accel(u)).max()
        ad.active[:] = False; ad.s_act = np.inf
        bb = D.Model(X, full.I, full.J, np.ones(len(full.I)), full.mu, full.V, RHO, 1.0, 0.0, np.inf)
        bb.cb = full.cb
        e_none = np.abs(ad.accel(u) - bb.accel(u)).max() / np.abs(bb.accel(u)).max()
        print(f"   {v:14s} all active vs full TC {e_all:.1e}   none active vs BB {e_none:.1e}")

    print("2. forces = -dE/du, random fixed active set, 20% broken bonds")
    for v in ("tc-strain:LPS", "tc"):
        X, ad, _ = plate(14, 11, v + "+c0.01")
        ad.s0 = np.inf; ad.s_act = np.inf
        ad.active = rng.random(ad.n) < 0.5
        ad.mu[rng.random(len(ad.mu)) < 0.2] = 0.0
        u = 1e-6 * rng.standard_normal(X.shape)
        f = ad.accel(u) * RHO * ad.V
        err, h = 0.0, 1e-10
        for i in rng.integers(0, ad.n, 5):
            for c in (0, 1):
                up, um = u.copy(), u.copy(); up[i, c] += h; um[i, c] -= h
                fd = -(ad.energy(up) - ad.energy(um)) / (2 * h)
                err = max(err, abs(f[i, c] - fd) / abs(fd))
        print(f"   {v:14s} max rel error {err:.1e}")

    print("3. stability: plate stiffness eigenvalues (20 x 14, m = 3), random active sets; 3 rigid modes expected")
    for v in ("tc-strain:LPS", "tc-strain", "tc"):
        for frac, brk in ((0.5, 0.0), (0.3, 0.3), (0.7, 0.6)):
            X, ad, _ = plate(20, 14, v + "+c0.01")
            ad.s0 = np.inf; ad.s_act = np.inf
            ad.active = np.random.default_rng(5).random(ad.n) < frac
            ad.mu[np.random.default_rng(3).random(len(ad.mu)) < brk] = 0.0
            K = D.stiffness(ad, 20, 14, 3).toarray()
            ev = np.sort(np.linalg.eigvalsh(0.5 * (K + K.T))); ev /= ev[-1]
            print(f"   {v:14s} active {frac:.0%} broken {brk:.0%}: lowest 4 = {np.array2string(ev[:4], precision=1)}"
                  f"  negatives below -1e-6 (rigid-mode rounding excluded) = {(ev < -1e-6).sum()}")

    print("4. pulse into a quiet plate (200 x 100 mm, dx = 1 mm, m = 3, tc-strain:LPS, no fracture)")
    nx, ny = 200, 100
    ref = None
    for tol in (0.0, 1e-3, 1e-2, 5e-2):
        X, model, s0 = plate(nx, ny, "tc-strain:LPS" + (f"+c{tol:g}" if tol else ""))
        s_ref = float(np.min(s0))
        model.s0 = np.inf
        if tol:
            model.s_act = tol * s_ref
        dt = D.time_step(model)
        # Gaussian velocity pulse at the left edge, peak strain ~ 0.3 s0 (v / c_d)
        cd = np.sqrt(E * (1 - NU) / ((1 + NU) * (1 - 2 * NU) * RHO))
        r2 = (X[:, 0] - 0.01) ** 2 + (X[:, 1] - 0.05) ** 2
        v = np.zeros_like(X); v[:, 0] = 0.3 * s_ref * cd * np.exp(-r2 / (2 * 0.004 ** 2))
        u = np.zeros_like(X)
        E0 = 0.5 * RHO * model.V * (v * v).sum()
        a = model.accel(u)
        nsteps = int(40e-6 / dt)
        hist = []
        for step in range(1, nsteps + 1):
            v += 0.5 * dt * a; u += dt * v; a = model.accel(u); v += 0.5 * dt * a
            if step % (nsteps // 4) == 0:
                U, K = model.energy(u), 0.5 * RHO * model.V * (v * v).sum()
                hist.append((step * dt * 1e6, abs(U + K - E0) / E0,
                             model.active.mean() if tol else 1.0))
        if ref is None:
            ref = u.copy()
            line = "full TC"
        else:
            w = model.work
            line = (f"tol {tol:g}: |u - u_full|/|u_full| = {np.abs(u - ref).max() / np.abs(ref).max():.1e}, "
                    f"mean work: pass-1 nodes {w['nodes'] / w['calls']:.2f}, coupled bonds {w['bonds'] / w['calls']:.2f}")
        print("   " + line + "   [t us, |dE|/E0, active] " +
              "  ".join(f"({t:.0f}, {e:.1e}, {f_:.2f})" for t, e, f_ in hist), flush=True)


if __name__ == "__main__":
    main()
