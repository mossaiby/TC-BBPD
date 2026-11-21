"""
Phase 2, step 1: energy dissipated per unit crack length by a running crack, measured by energy balance.

Set-up (2D, explicit dynamics, nonlinear stretch, same Model/OSBModel as dyn_tcbbpd.py):
  * strip L x 2H with grip layers (thickness ceil(m)+1 rows) above y = H and below y = -H, and a pinned
    right end (x > L - delta);
  * initial state u = (0, eps y) everywhere, v = 0.  Grips and the right end stay at this state.
    Uncracked, this is exact equilibrium, so all motion comes from the pre-crack (length a0 on y = 0);
  * no external work is done (all prescribed nodes are fixed), so
        D(t) = E0 - U(t) - K(t)
    is exactly the energy that has left with the broken bonds (plus the small Verlet error, checked on an
    intact run);
  * far behind the tip both halves are stress free, so the energy released per unit crack length is
        G_avail = C22 eps^2 H,   C22 = E2D / (1 - nu2D^2),
    and eps is set from G_avail = lam G0;
  * crack length a = (broken bonds crossing y = 0) / (crossing bonds per unit length).
    G_meas = dD/da, fitted over the steady part of the run.

Paths: 'prescribed' (only bonds crossing y = 0 may break) and 'free' (any bond, except within delta of
the grips and the pinned end).

Usage: python energy_test.py <variant> <nu> [lam] [path] [m] [dx_mm]
       python energy_test.py check      (energy conservation of an intact strip; OSB energy vs forces)
Writes results/energy/<variant>_nu<nu>_lam<lam>_<path>_m<m>.npz
"""
import os
import sys
import time
import numpy as np
import dyn_tcbbpd as D

E, RHO, G0 = 72e9, 2440.0, 135.0          # glass, as in the branching benchmark
OUT = "results/energy"


def setup(variant, nu, lam=2.0, path="prescribed", m=3, dx=0.25e-3, nxc=400, nyh=20, a0c=40, intact=False):
    delta = m * dx
    g = int(np.ceil(m)) + 1
    nx, ny = nxc, 2 * (nyh + g)
    X, _ = D.grid(nx, ny, dx, 0.0, -ny * dx / 2)
    H = nyh * dx
    keep = np.ones((nx, ny), bool)
    _, I, J, beta = D.make_bonds(keep, dx, m)
    mu = np.ones(len(I))
    a0 = a0c * dx
    cross = D.cut_bonds(X, I, J, 0.0, -1.0, 1.0)
    xc = 0.5 * (X[I, 0] + X[J, 0])
    if not intact:
        mu[cross & (xc < a0)] = 0.0
    model, info, s0 = D.make_model(variant, E, nu, G0, delta, X, I, J, beta, mu, dx * dx, RHO, dx=dx)
    L = nx * dx
    fix = (np.abs(X[:, 1]) > H) | (X[:, 0] > L - delta)
    near = (np.abs(X[:, 1]) > H - delta) | (X[:, 0] > L - 2 * delta)          # no-fail zone
    nofail = near[I] | near[J]
    if path == "prescribed":
        nofail |= ~cross
    model.s0 = np.where(nofail, np.inf, s0)
    E2D, nu2D = info.get("E2D", None), info["nu2D"]
    if E2D is None:
        E2D = E if not variant.split(":")[0].endswith("strain") else E / (1 - nu ** 2)
    C22 = E2D / (1 - nu2D ** 2)
    eps = np.sqrt(lam * G0 / (C22 * H))
    # crossing bonds per unit length, counted in the steady bulk
    sel = cross & (xc > 0.25 * L) & (xc < 0.75 * L)
    ncross = sel.sum() / (0.5 * L)
    return dict(model=model, info=info, s0=s0, X=X, I=I, J=J, cross=cross, xc=xc, fix=fix, eps=eps, H=H, L=L,
                a0=a0, ncross=ncross, C22=C22, delta=delta, dx=dx, m=m, lam=lam, path=path)


def kinetic(model, v):
    return 0.5 * RHO * model.V * (v * v).sum()


def run(variant, nu, lam=2.0, path="prescribed", m=3, dx=0.25e-3, T=None, every=10, intact=False, label=""):
    S = setup(variant, nu, lam, path, m, dx, intact=intact)
    model, X, fix = S["model"], S["X"], S["fix"]
    dt = D.time_step(model)
    if T is None:
        T = 1.3 * (S["L"] - S["a0"]) / 1500.0          # ~ time for a 1500 m/s crack to cross the strip
    u = np.zeros_like(X); u[:, 1] = S["eps"] * X[:, 1]
    v = np.zeros_like(X)
    E0 = model.energy(u)
    a = model.accel(u)
    a[fix] = 0.0
    hist = []
    nsteps = int(np.ceil(T / dt))
    t0 = time.time()
    for step in range(1, nsteps + 1):
        v += 0.5 * dt * a
        u += dt * v
        a = model.accel(u)
        a[fix] = 0.0
        v += 0.5 * dt * a
        v[fix] = 0.0
        if step % every == 0 or step == nsteps:
            U, K = model.energy(u), kinetic(model, v)
            br = (model.mu == 0)
            nb_cross = (br & S["cross"]).sum()
            new = br & ~((S["xc"] < S["a0"]) & S["cross"])
            xtip = S["xc"][new & S["cross"]].max() if (new & S["cross"]).any() else S["a0"]
            hist.append((step * dt, U, K, E0 - U - K, nb_cross / S["ncross"], xtip,
                         (new & ~S["cross"]).sum(), new.sum()))
        if step % 500 == 0:
            h = hist[-1]
            print(f"  [{label}] step {step}/{nsteps} t={h[0] * 1e6:.1f} us  a={h[4] * 1e3:.1f} mm  "
                  f"D={h[3]:.3e}  off-plane={h[6]}  wall={time.time() - t0:.0f}s", flush=True)
        if hist and hist[-1][5] > S["L"] - 3 * S["delta"]:
            break
    h = np.array(hist)
    return S, h, E0, dt


def fit(S, h, lo=0.3, hi=0.8):
    """G_meas = dD/da over a in [a0 + lo (Lfree), a0 + hi (Lfree)], Lfree = L - 2 delta - a0.
    Also returns the crack speed from xtip(t) over the same window and the off-plane share of broken bonds."""
    t, U, K, Dd, a, xt, off, nb = h.T
    Lf = S["L"] - 2 * S["delta"] - S["a0"]
    w = (xt > S["a0"] + lo * Lf) & (xt < S["a0"] + hi * Lf)
    if w.sum() < 5:
        return dict(G=np.nan, Gx=np.nan, v=np.nan, off=np.nan, n=int(w.sum()))
    G = np.polyfit(a[w], Dd[w], 1)[0]
    Gx = np.polyfit(xt[w], Dd[w], 1)[0]          # per unit tip advance (free path: includes branching)
    vel = np.polyfit(t[w], xt[w], 1)[0]
    offs = (off[w][-1] - off[w][0]) / max(nb[w][-1] - nb[w][0], 1)
    return dict(G=G, Gx=Gx, v=vel, off=offs, n=int(w.sum()), Kshare=np.polyfit(xt[w], K[w], 1)[0] / Gx)


def check():
    for variant in ("tc", "tc:LPS", "osb"):
        S, h, E0, dt = run(variant, 0.22, lam=2.0, T=30e-6, intact=True, label=f"intact {variant}")
        drift = np.abs(h[:, 1] + h[:, 2] - E0).max() / E0
        print(f"intact {variant:8s}: E0={E0:.4e} J/m  max |U+K-E0|/E0 = {drift:.2e}  "
              f"(should be ~0: uniform strain is equilibrium)  K_max/E0={h[:, 2].max() / E0:.1e}")
    # OSB energy vs forces (finite differences, damaged family)
    S = setup("osb", 0.3, nxc=40, nyh=6, a0c=10)
    mdl = S["model"]; mdl.s0 = np.inf
    rng = np.random.default_rng(0)
    mdl.mu[rng.random(len(mdl.mu)) < 0.3] = 0.0
    u = 1e-4 * S["dx"] * rng.standard_normal(S["X"].shape)
    f = mdl.accel(u) * RHO * mdl.V
    k = rng.integers(0, len(u), 5); hstep = 1e-6 * S["dx"]
    for i in k:
        for c in (0, 1):
            up, um = u.copy(), u.copy(); up[i, c] += hstep; um[i, c] -= hstep
            fd = -(mdl.energy(up) - mdl.energy(um)) / (2 * hstep)
            print(f"  OSB node {i} comp {c}: force {f[i, c]:+.6e}  -dE/du {fd:+.6e}  rel {abs(f[i, c] - fd) / abs(fd):.1e}")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(); sys.exit()
    variant, nu = sys.argv[1], float(sys.argv[2])
    lam = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    path = sys.argv[4] if len(sys.argv) > 4 else "prescribed"
    m = float(sys.argv[5]) if len(sys.argv) > 5 else 3
    dx = float(sys.argv[6]) * 1e-3 if len(sys.argv) > 6 else 0.25e-3
    tag = f"{variant.replace(':', '_')}_nu{nu:g}_lam{lam:g}_{path}_m{m:g}"
    S, h, E0, dt = run(variant, nu, lam, path, m, dx, label=tag)
    r = fit(S, h)
    print(f"{tag}: s0={S['info']['s0']:.4e} eps={S['eps']:.3e} (eps/s0={S['eps'] / S['info']['s0']:.2f})  "
          f"G_meas/G0={r['G'] / G0:.3f}  per tip advance {r['Gx'] / G0:.3f}  v={r['v']:.0f} m/s  "
          f"off-plane share={r['off']:.3f}  K rate/G={r.get('Kshare', np.nan):.2f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{tag}.npz", h=h, E0=E0, dt=dt, info=np.array([dict(S["info"], eps=S["eps"], H=S["H"], L=S["L"],
             a0=S["a0"], ncross=S["ncross"], lam=lam, path=path, m=m, dx=dx, **{k: v for k, v in r.items()})], dtype=object))
