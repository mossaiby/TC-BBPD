"""
Phase 4 step 3: thermo-mechanical coupling of TC:LPS through the node eigenstrain (dyn_tcbbpd.Model.set_eigenstrain).

Mechanics: e*_i = alpha (T_i - T_ref) (1, 1, 0) (Mandel), q_i = Q_i S_i - M_i^-1 C e*_i.  A uniform or linear temperature
in a free body is stress free, and the bond penalty 1/4 sum w (s - phi.eps)^2 is unaffected by thermal expansion.
Bonds break on the mechanical stretch s - alpha (dT_i + dT_j)/2.
Heat: bond-based conduction on the same bonds, rho c dT_i/dt = sum_j kap0 beta mu (T_j - T_i)/r V,
kap0 = 2 k / (V sum_family beta xi_x^2 / r) (exact Laplacian for quadratic T at an interior node);
broken bonds do not conduct (cracks insulate).

python thermal.py check         verification (free expansion, linear gradient, conduction, quench transient)
python thermal.py quench [dT] [scale] [dx_mm]   ceramic (Al2O3) plate 50 x 10 mm quenched on all edges
Writes results/thermal/quench_dT<dT>.npz
"""
import os
import sys
import time
import numpy as np
from scipy.special import erfc
import dyn_tcbbpd as D


class Heat:
    def __init__(self, model, k, rho_c, m, dx):
        self.mdl = model
        self.rho_c = rho_c
        off, beta = D.family_offsets(m)
        rn = np.linalg.norm(off, axis=1)
        V = dx * dx
        self.kap0 = 2 * k / (V * (beta * (off[:, 0] * dx) ** 2 / (rn * dx)).sum())

    def setup_beta(self, beta):
        self.kb = self.kap0 * beta / self.mdl.r * self.mdl.V
        lam = 2 * np.bincount(self.mdl.I, self.kb, self.mdl.n) + 2 * np.bincount(self.mdl.J, self.kb, self.mdl.n)
        self.dt_max = 2 * self.rho_c / lam.max()                   # explicit Euler bound

    def rate(self, T):
        q = self.kb * self.mdl.mu * (T[self.mdl.J] - T[self.mdl.I])
        return (np.bincount(self.mdl.I, q, self.mdl.n) - np.bincount(self.mdl.J, q, self.mdl.n)) / self.rho_c


def plate(nx, ny, dx, m, variant, E, nu, G0, rho, x0=0.0, y0=0.0):
    X, _ = D.grid(nx, ny, dx, x0, y0)
    _, I, J, beta = D.make_bonds(np.ones((nx, ny), bool), dx, m)
    model, info, s0 = D.make_model(variant, E, nu, G0, m * dx, X, I, J, beta, np.ones(len(I)), dx * dx, rho, dx=dx)
    return X, I, J, beta, model, info, s0


def check():
    E, nu, rho, alpha = 370e9, 0.22, 3980.0, 7.5e-6
    dx, m = 1e-4, 3
    X, I, J, beta, model, info, s0 = plate(40, 30, dx, m, "tc:LPS", E, nu, 24.4, rho)
    model.s0 = np.inf
    xc = X - X.mean(0)
    print("1. free body, uniform dT = 300 K: u = alpha dT x is force free at every node")
    dT = 300.0
    model.set_eigenstrain(alpha * dT * np.array([1, 1, 0.0]))
    a = model.accel(alpha * dT * xc)
    print(f"   max |force| / (E alpha dT dx) = {np.abs(a).max() * rho * model.V / (E * alpha * dT * dx):.1e}"
          f"   (nonlinear stretch: O(alpha dT) = {alpha * dT:.1e})")
    print("2. free body, linear T = g.x: compatible u = alpha [T0 x + (g.x) x - |x|^2 g / 2] is force free")
    g = np.array([3e5, -2e5])                 # K/m: 300 K over 1 mm
    T = 50.0 + xc @ g
    model.set_eigenstrain(alpha * T[:, None] * np.array([1, 1, 0.0]))
    u = alpha * (50.0 * xc + (xc @ g)[:, None] * xc - 0.5 * (xc * xc).sum(1)[:, None] * g)
    a = model.accel(u)
    inner = np.all(np.abs(xc) < np.abs(xc).max(0) - m * dx - 1e-9, axis=1)
    sc = E * alpha * np.abs(g).max() * dx * dx
    print(f"   max |force| interior / (E alpha |g| dx^2) = {np.abs(a[inner]).max() * rho * model.V / sc:.1e}   "
          f"boundary layer = {np.abs(a[~inner]).max() * rho * model.V / sc:.2f}  (LS fit of a quadratic u near the edge)")
    print("3. energy consistency with an eigenstrain field (forces = -dE/du)")
    rng = np.random.default_rng(0)
    model.set_eigenstrain(1e-3 * rng.standard_normal((model.n, 3)))
    model.mu[rng.random(len(model.mu)) < 0.2] = 0.0
    u = 1e-7 * rng.standard_normal(X.shape)
    f = model.accel(u) * rho * model.V
    err, h = 0.0, 1e-11
    for i in rng.integers(0, model.n, 4):
        for c in (0, 1):
            up, um = u.copy(), u.copy(); up[i, c] += h; um[i, c] -= h
            fd = -(model.energy(up) - model.energy(um)) / (2 * h)
            err = max(err, abs(f[i, c] - fd) / abs(fd))
    print(f"   max rel error {err:.1e}")
    print("4. conduction: quadratic T gives the exact Laplacian at interior nodes")
    X, I, J, beta, model, info, s0 = plate(40, 30, dx, m, "tc:LPS", E, nu, 24.4, rho)
    k, rc = 31.0, rho * 880.0
    H = Heat(model, k, rc, m, dx); H.setup_beta(beta)
    xc = X - X.mean(0)
    T = 1e6 * (1.3 * xc[:, 0] ** 2 - 0.4 * xc[:, 0] * xc[:, 1] + 0.7 * xc[:, 1] ** 2)
    ex = k * 1e6 * 2 * (1.3 + 0.7) / rc
    inner = np.all(np.abs(xc) < np.abs(xc).max(0) - m * dx - 1e-9, axis=1)
    print(f"   interior max |rate - k lap T / rho c| / |exact| = {np.abs(H.rate(T)[inner] - ex).max() / ex:.1e}")
    print("5. conduction transient: slab quenched on one side vs erfc (semi-infinite, Dirichlet layer)")
    X, I, J, beta, model, info, s0 = plate(300, 30, dx, m, "tc:LPS", E, nu, 24.4, rho)
    H = Heat(model, k, rc, m, dx); H.setup_beta(beta)
    T = np.full(model.n, 300.0)
    wall = X[:, 0] < m * dx                          # Dirichlet layer of thickness delta at 0
    T[wall] = 0.0
    dt = 0.5 * H.dt_max; D_ = k / rc; t_end = (8e-3) ** 2 / (16 * D_)
    for _ in range(int(t_end / dt)):
        T += dt * H.rate(T); T[wall] = 0.0
    xs = X[:, 0] - m * dx                            # distance from the edge of the wall layer
    sel = (~wall) & (np.abs(X[:, 1] - X[:, 1].mean()) < dx) & (xs < 6e-3)
    ref = 300 * (1 - erfc(xs[sel] / (2 * np.sqrt(D_ * t_end))))
    print(f"   t = {t_end * 1e3:.2f} ms: max |T - T_erf| = {np.abs(T[sel] - ref).max():.1f} K of 300 K   "
          f"(wall offset: erf with x measured from the wall-layer edge)")


def quench(dT=280.0, scale=2.5e4, dx=0.1e-3, m=3, T_end=50e-6, eta=5e5, t_ramp=0.0):
    """Al2O3 plate 50 x 10 mm at T0, all edges held at T0 - dT (Dirichlet layer, one node row), free mechanically.
    Thermal diffusivity scaled by `scale` so the quench fits in T_end; the mechanics stays quasi-static (wave transit
    across the width ~1 us << T_end) with mass-proportional damping eta.  Crack pattern vs the hierarchical edge
    cracks of quench experiments (Jiang et al. 2012).
    t_ramp > 0: the edge temperature falls linearly to T0 - dT over t_ramp instead of stepping (tests whether the
    damage band parallel to the edge is a sudden-step artefact)."""
    E, nu, rho, alpha, k, cp, G0 = 370e9, 0.22, 3980.0, 7.5e-6, 31.0, 880.0, 24.4
    nx, ny = int(round(50e-3 / dx)), int(round(10e-3 / dx))
    X, I, J, beta, model, info, s0 = plate(nx, ny, dx, m, "tc:LPS", E, nu, G0, rho)
    H = Heat(model, k * scale, rho * cp, m, dx); H.setup_beta(beta)
    ix, iy = np.divmod(np.arange(model.n), ny)
    wall = (ix == 0) | (ix == nx - 1) | (iy == 0) | (iy == ny - 1)
    Tw = lambda t: -dT * (min(t / t_ramp, 1.0) if t_ramp > 0 else 1.0)
    T = np.zeros(model.n); T[wall] = Tw(0.0)             # temperature change from T0
    # the Dirichlet row is the bath, not material: its bonds may not fail.  Otherwise the instantaneous jump of
    # alpha dT/2 in s_free breaks every bath bond in the first step, and since broken bonds insulate, no heat enters.
    model.s0 = np.where(wall[I] | wall[J], np.inf, s0)
    dt = D.time_step(model)
    sub = int(np.ceil(dt / (0.8 * H.dt_max)))
    print(dict(info, dT=dT, scale=scale, t_ramp=t_ramp, dt=dt, heat_substeps=sub, nodes=model.n, bonds=len(I),
               depth_at_end_mm=1e3 * np.sqrt(k * scale / (rho * cp) * T_end)), flush=True)
    u = np.zeros_like(X); v = np.zeros_like(X)
    e1 = np.array([1, 1, 0.0])

    def load():
        model.set_eigenstrain(alpha * T[:, None] * e1)
        model.s_free = alpha * 0.5 * (T[I] + T[J])

    load(); a = model.accel(u)
    nsteps = int(np.ceil(T_end / dt))
    snaps, temps, times = [], [], []
    t0 = time.time()
    for step in range(1, nsteps + 1):
        for j in range(sub):
            T += (dt / sub) * H.rate(T); T[wall] = Tw((step - 1 + (j + 1) / sub) * dt)
        load()
        v += 0.5 * dt * (a - eta * v)
        u += dt * v
        a = model.accel(u)
        v += 0.5 * dt * (a - eta * v)
        if step % (nsteps // 5) == 0 or step == nsteps:
            snaps.append(model.damage().astype(np.float32)); temps.append(T.astype(np.float32)); times.append(step * dt)
        if step % 500 == 0:
            print(f"  [quench dT={dT:g}] step {step}/{nsteps} t={step * dt * 1e6:.1f} us broken={int((model.mu == 0).sum())} "
                  f"Tmid={T[np.argmin(np.linalg.norm(X - X.mean(0), axis=1))]:.0f} wall={time.time() - t0:.0f}s", flush=True)
    dmg = snaps[-1]
    # edge cracks on the two long edges: number of cracks crossing a line parallel to the edge at depth d, and
    # their mean spacing (hierarchical pattern: count falls with d).  Row-wise crossings, not columns near the
    # edge: a damage band parallel to the edge 0.2-0.5 mm in (sudden-step artefact) would merge all columns.
    G = np.zeros((nx, ny)); G[ix, iy] = dmg
    line = "edge cracks crossing depth d [mm] (both long edges, 1 < x < 49 mm; mean spacing mm):"
    for dmm in (0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        r, n, sp = int(round(dmm * 1e-3 / dx)), 0, []
        for row in (G[10:-10, r], G[10:-10, ny - 1 - r]):
            on = row > 0.35; st = np.where(on[1:] & ~on[:-1])[0]; n += len(st)
            if len(st) > 1:
                sp += list(np.diff(st) * dx * 1e3)
        line += f"  {dmm:g}: {n}" + (f" ({np.mean(sp):.1f})" if sp else "")
    print(line)
    print("row-mean damage 0-1.1 mm from the bottom edge (parallel band):", np.round(G[50:-50, :12].mean(0), 2))
    os.makedirs("results/thermal", exist_ok=True)
    tag = f"_ramp{t_ramp * 1e6:g}us" if t_ramp > 0 else ""
    np.savez_compressed(f"results/thermal/quench_dT{dT:g}{tag}.npz", X=X.astype(np.float32), snaps=np.array(snaps),
                        temps=np.array(temps), times=np.array(times),
                        info=np.array([dict(info, dT=dT, scale=scale, dt=dt, dx=dx, m=m, t_ramp=t_ramp)], dtype=object))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        args = [float(a) for a in sys.argv[2:]]
        kw = dict(zip(("dT", "scale"), args[:2]))
        if len(args) > 2:
            kw["dx"] = args[2] * 1e-3
        if len(args) > 3:
            kw["t_ramp"] = args[3] * 1e-6
        quench(**kw)
