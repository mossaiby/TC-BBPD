"""
Phase 4 step 1: crack path in an orthotropic plate (TC:LPS with orthotropic C and two toughnesses).

Plate 60 x 60 mm (+ grip layers), dx = 0.25 mm, m = 3, edge pre-crack 10 mm on y = 0, fixed grips with the
initial uniform strain u = (0, eps y) (as energy_test.py), free left/right edges (no-fail within 2 delta).
Material: E1 = 72 GPa, nu12 = 0.3, E2 = r E1, fibre angle theta, G_L = G0 = 135 J/m^2 (crack along fibres),
G_T = x G0 (across), angular weight p.  eps from C22 eps^2 H = lam G0.
Output: crack angle (from the damaged nodes ahead of the pre-crack tip), damage map.

Usage: python aniso_crack.py <theta_deg> [r] [x] [p] [lam]
"""
import os
import sys
import time
import numpy as np
import dyn_tcbbpd as D

E, NU, RHO, G0 = 72e9, 0.3, 2440.0, 135.0
OUT = "results/aniso"


def crack_angle(X, dmg, tip, delta, rmin=None, rmax=25e-3):
    """Angle (deg, from +x) of the damaged band ahead of the tip: damage-weighted principal direction of the
    damaged nodes with rmin < |x - tip| < rmax and x > tip_x."""
    rmin = 2 * delta if rmin is None else rmin
    P = X - tip
    r = np.hypot(P[:, 0], P[:, 1])
    sel = (dmg > 0.35) & (r > rmin) & (r < rmax) & (P[:, 0] > 0)
    if sel.sum() < 5:
        return np.nan, int(sel.sum())
    w = dmg[sel]
    Q = P[sel]
    Cm = (Q * w[:, None]).T @ Q
    ev, V = np.linalg.eigh(Cm)
    v = V[:, -1] * np.sign(V[0, -1])
    return np.degrees(np.arctan2(v[1], v[0])), int(sel.sum())


def run(theta, r=0.1, x=5.0, p=16.0, lam=2.0, m=3, dx=0.25e-3, nxc=240, nyh=120, a0c=40, T=60e-6):
    iso = r == 1 and x == 1
    variant = "tc:LPS" if iso else f"tc:LPS+r{r:g}+t{theta:g}+x{x:g}+p{p:g}"
    delta = m * dx
    g = int(np.ceil(m)) + 1
    nx, ny = nxc, 2 * (nyh + g)
    X, _ = D.grid(nx, ny, dx, 0.0, -ny * dx / 2)
    H = nyh * dx
    _, I, J, beta = D.make_bonds(np.ones((nx, ny), bool), dx, m)
    mu = np.ones(len(I))
    a0 = a0c * dx
    mu[D.cut_bonds(X, I, J, 0.0, -1.0, a0)] = 0.0
    model, info, s0 = D.make_model(variant, E, NU, G0, delta, X, I, J, beta, mu, dx * dx, RHO, dx=dx)
    p_ = D.tc_setup(variant, E, NU, G0, m, dx)
    C = p_["C"]
    L = nx * dx
    fix = np.abs(X[:, 1]) > H
    near = (np.abs(X[:, 1]) > H - delta) | (X[:, 0] < 2 * delta) & (np.abs(X[:, 1]) > 2 * delta) | (X[:, 0] > L - 2 * delta)
    model.s0 = np.where(near[I] | near[J], np.inf, s0)
    eps = np.sqrt(lam * G0 / (C[1, 1] * H))
    dt = D.time_step(model)
    u = np.zeros_like(X); u[:, 1] = eps * X[:, 1]
    v = np.zeros_like(X)
    a = model.accel(u); a[fix] = 0.0
    nsteps = int(np.ceil(T / dt))
    snaps, snap_t = [], []
    t0 = time.time()
    for step in range(1, nsteps + 1):
        v += 0.5 * dt * a
        u += dt * v
        a = model.accel(u); a[fix] = 0.0
        v += 0.5 * dt * a
        v[fix] = 0.0
        if step % max(1, nsteps // 6) == 0 or step == nsteps:
            snaps.append(model.damage()); snap_t.append(step * dt)
        if step % 500 == 0:
            print(f"  [{variant}] step {step}/{nsteps} t={step * dt * 1e6:.1f} us broken={int((model.mu == 0).sum())} "
                  f"wall={time.time() - t0:.0f}s", flush=True)
    dmg = snaps[-1]
    ang, npts = crack_angle(X, dmg, np.array([a0, 0.0]), delta)
    ang_near, _ = crack_angle(X, dmg, np.array([a0, 0.0]), delta, rmax=10e-3)
    tag = "iso" if iso else f"t{theta:g}_r{r:g}_x{x:g}_p{p:g}" + (f"_lam{lam:g}" if lam != 2 else "")
    print(f"{tag}: eps={eps:.3e}  s0(min)={np.min(s0):.3e}  crack angle {ang:+.1f} deg (near tip {ang_near:+.1f}), "
          f"fibre angle {theta:g} deg, damaged nodes {npts}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/plate_{tag}.npz", X=X, snaps=np.array(snaps), snap_t=np.array(snap_t),
                        info=np.array([dict(info, variant=variant, theta=theta, r=r, x=x, p=p, lam=lam, eps=eps,
                                            angle=ang, angle_near=ang_near, a0=a0, delta=delta, dx=dx)], dtype=object))


if __name__ == "__main__":
    th = float(sys.argv[1])
    args = [float(a) for a in sys.argv[2:]]
    keys = ("r", "x", "p", "lam")
    run(th, **dict(zip(keys, args)))
