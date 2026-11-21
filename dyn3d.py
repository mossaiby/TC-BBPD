"""
Dimension-generic (d = 2 or 3) explicit dynamics for TC-BBPD (folded form, §8.1) and OSB-PD (LPS),
for the phase-3 3D runs.  d = 2 reproduces dyn_tcbbpd.py (check_2d) and is used only to verify this file.

TC-BBPD (Mandel vectors with d(d+1)/2 components):
    phi(n)  = (nx^2, ny^2, nz^2, sqrt2 ny nz, sqrt2 nx nz, sqrt2 nx ny)        (3D)
    S_i     = sum w s phi,  w = c g beta mu r V
    W_i     = 1/4 sum w s^2 + 1/2 S_i.Q_i.S_i
    original: Q_i = zeta/(2 N_i) [11^T - I (normal block), -I (shear block)],  N_i = (d-1)/d sum w_ref
              (coupling zeta/(4N)((tr S)^2 - S:S), i.e. the sin^2 kernel)
    3D constants (§3): zeta = (5 - 20 nu)/(16 nu - 9),  c = 18 kappa / (pi delta^4 (1 + zeta)),
                       G0 = pi c delta^5 s0^2 (1 + rho3 zeta) / 10,  rho3 = 115/378 (§6.2)
    phase-1 options as in 2D: L lattice c0, zeta;  P parabolic c(r);  S surface correction
                       Q_i = M_i^-1 (C - M_i/2) M_i^-1;  any option -> lattice s0 (lattice_G)
OSB-PD (LPS, omega = 1):
    theta_i = (d/m_i) sum beta mu r e V,  t_i = (d K theta_i/m_i) r + (a G/m_i)(e - theta_i r/d),
    a = 8 (2D), 15 (3D);  potential (m_i fixed, also after damage):
    W_i = K theta^2/2 + (a G/(2 m_i)) sum beta mu V e^2 - (a G/(2 d^2)) theta^2
    s0 from the lattice critical state with this energy (osb_lattice_G).

Usage: python dyn3d.py check                       (2D cross-check, moduli, energy, stability, s0)
       python dyn3d.py kalthoff  tc|tc:LPS|osb [m] [dx_mm] [thick_mm]
       python dyn3d.py branching tc|tc:LPS|osb [m] [dx_mm] [thick_mm]
Writes results/3d/<case>_<variant>_m<m>_dx<dx>.npz
"""
import os
import sys
import time
import itertools
import numpy as np
import dyn_tcbbpd as D2

RHO3 = 115 / 378
SQ2 = np.sqrt(2.0)
PROFILES = D2.PROFILES
DT_FRAC = D2.DT_FRAC_OSB


# ------------------------------------------------------------------ tensors
def nsym(d):
    return d * (d + 1) // 2


def mandel_phi(n):
    if n.shape[1] == 2:
        return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, SQ2 * n[:, 0] * n[:, 1]])
    return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2,
                            SQ2 * n[:, 1] * n[:, 2], SQ2 * n[:, 0] * n[:, 2], SQ2 * n[:, 0] * n[:, 1]])


def q_unit(d):
    A = np.zeros((nsym(d), nsym(d)))
    A[:d, :d] = 1 - np.eye(d)
    A[d:, d:] = -np.eye(nsym(d) - d)
    return A


def Q_tc(zeta, N, d):
    return (zeta / (2 * np.atleast_1d(np.asarray(N, float))))[:, None, None] * q_unit(d)


def C_iso(lam, mu, d):
    C = np.zeros((nsym(d), nsym(d)))
    C[:d, :d] = lam
    C += 2 * mu * np.eye(nsym(d))
    return C


def lame(E, nu, d, base):
    """(lam, mu, nu_d, E_d) of the d-dimensional model.  3D: the true constants.
    2D: 'tc'/'osb' plane stress, '*-strain' plane strain (as dyn_tcbbpd)."""
    if d == 3:
        return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu)), nu, E
    if base.endswith("strain"):
        E, nu = E / (1 - nu ** 2), nu / (1 - nu)
    return E * nu / (1 - nu ** 2), E / (2 * (1 + nu)), nu, E


# ------------------------------------------------------------------ lattice
def family_offsets(m, d, pv=True, half=False):
    R = int(np.ceil(m + 0.5))
    lim = (m + 0.5) if pv else (m + 1e-9)
    off, beta = [], []
    for o in itertools.product(range(-R, R + 1), repeat=d):
        r = np.sqrt(sum(a * a for a in o))
        if r == 0 or r > lim:
            continue
        if half and next(a for a in o if a != 0) < 0:
            continue
        off.append(o); beta.append(1.0 if (not pv or r <= m - 0.5) else (m + 0.5 - r))
    return np.array(off, float), np.array(beta)


def family_w(m, dx, c, profile, d):
    off, beta = family_offsets(m, d)
    rn = np.linalg.norm(off, axis=1)
    w = c * PROFILES[profile](rn / m) * beta * rn * dx ** (d + 1)            # c g beta r V
    return off, w, mandel_phi(off / rn[:, None])


def bulk_tensors(m, dx, profile, c, d):
    _, w, phi = family_w(m, dx, c, profile, d)
    return (phi.T * w) @ phi, (d - 1) / d * w.sum()


def lattice_constants(lam, mu, m, dx, profile, d):
    """(zeta, c0): an interior node has exactly C11 = lam + 2 mu and C12 = lam."""
    M, N = bulk_tensors(m, dx, profile, 1.0, d)
    B = 0.5 * M
    T = M @ Q_tc(1.0, N, d)[0] @ M
    r = lam / (lam + 2 * mu)
    zeta = (r * B[0, 0] - B[0, 1]) / (T[0, 1] - r * T[0, 0])
    return zeta, (lam + 2 * mu) / (B[0, 0] + zeta * T[0, 0])


def lattice_G(m, dx, c0, Q, profile, d):
    """Critical-state energy per unit crack area (3D) / length (2D) per s0^2: crossing bonds of the plane
    y = 0 (between node layers) at s = 1, all others 0."""
    off, w, phi = family_w(m, dx, c0, profile, d)
    G = 0.0
    for k in range(-int(np.ceil(m + 1)), int(np.ceil(m + 1)) + 1):
        y = k + 0.5
        cr = np.sign(y) != np.sign(y + off[:, 1])
        if cr.any():
            S = (w[cr, None] * phi[cr]).sum(0)
            G += dx ** d * (0.25 * w[cr].sum() + 0.5 * S @ Q @ S) / dx ** (d - 1)
    return G


def osb_lattice_G(m, dx, K, G, d, profile="constant"):
    """OSB critical state on the lattice (crossing bonds at s = 1).  The influence function omega = g(r/delta)
    (profile) multiplies beta in every sum."""
    off, beta = family_offsets(m, d)
    r = np.linalg.norm(off, axis=1) * dx
    beta = beta * PROFILES[profile](r / (m * dx))
    V = dx ** d
    mi = (beta * r * r * V).sum()
    a = 8.0 if d == 2 else 15.0
    Gc = 0.0
    for k in range(-int(np.ceil(m + 1)), int(np.ceil(m + 1)) + 1):
        y = k + 0.5
        cr = np.sign(y) != np.sign(y + off[:, 1])
        if cr.any():
            e = r[cr]                                                           # s = 1
            th = d / mi * (beta[cr] * r[cr] * e * V).sum()
            W = 0.5 * K * th ** 2 + a * G / (2 * mi) * (beta[cr] * V * e * e).sum() - a * G / (2 * d * d) * th ** 2
            Gc += V * W / dx ** (d - 1)
    return Gc


def grid(shape, dx, origin):
    axes = [o + (np.arange(n) + 0.5) * dx for n, o in zip(shape, origin)]
    G = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([g.ravel() for g in G])


def make_bonds(keep, dx, m, pv=True):
    """Bonds between kept nodes of a box grid (any d).  Returns newid, I, J (int32), beta."""
    shape, d = keep.shape, keep.ndim
    newid = -np.ones(shape, np.int64)
    newid[keep] = np.arange(keep.sum())
    offs, betas = family_offsets(m, d, pv, half=True)
    I, J, B = [], [], []
    for o, b in zip(offs.astype(int), betas):
        src = tuple(slice(0, n - a) if a >= 0 else slice(-a, n) for a, n in zip(o, shape))
        dst = tuple(slice(a, n) if a >= 0 else slice(0, n + a) for a, n in zip(o, shape))
        s, t = newid[src], newid[dst]
        ok = (s >= 0) & (t >= 0)
        I.append(s[ok].astype(np.int32)); J.append(t[ok].astype(np.int32)); B.append(np.full(ok.sum(), b, np.float32))
    return newid, np.concatenate(I), np.concatenate(J), np.concatenate(B)


# ------------------------------------------------------------------ models
class Base:
    def __init__(self, X, I, J, V, rho, s0):
        self.X, self.I, self.J, self.V, self.rho = X, I, J, V, rho
        self.n, self.d = X.shape
        dv = X[J] - X[I]
        self.r = np.linalg.norm(dv, axis=1)
        self.s0 = s0

    def _sum(self, v):
        return np.bincount(self.I, v, self.n) + np.bincount(self.J, v, self.n)

    def _geom(self, u):
        dv = (self.X[self.J] + u[self.J]) - (self.X[self.I] + u[self.I])
        l = np.sqrt((dv * dv).sum(1))
        return dv, l

    def _apply(self, F, dv, l, b):
        a = np.empty((self.n, self.d))
        k = self.V / self.rho
        for c in range(self.d):
            fc = F * dv[:, c] / l
            a[:, c] = k * (np.bincount(self.I, fc, self.n) - np.bincount(self.J, fc, self.n))
        if b is not None:
            a += b / self.rho
        return a

    def omega_max(self, iters=60):
        mu0 = self.mu.copy(); s0 = self.s0; self.s0 = np.inf
        v = np.random.default_rng(1).standard_normal((self.n, self.d)); lam = 0.0
        eps = 1e-9 * self.r.min()
        for _ in range(iters):
            v /= np.linalg.norm(v)
            w = -self.accel(eps * v) / eps
            lam = float((v * w).sum()); v = w
        self.mu, self.s0 = mu0, s0
        return np.sqrt(abs(lam))


class TC(Base):
    def __init__(self, X, I, J, beta, mu, V, rho, c, zeta, s0, g=None, C=None):
        super().__init__(X, I, J, V, rho, s0)
        n = (X[J] - X[I]) / self.r[:, None]
        self.phi = mandel_phi(n).astype(np.float32)             # memory: 6 floats per bond in 3D
        g = np.ones(len(I)) if g is None else g
        self.cb = c * beta * g
        self.mu = mu.astype(np.float32)
        self.zeta = zeta
        wref = self.cb * self.r * V
        self.N = (self.d - 1) / self.d * self._sum(wref)
        ns = nsym(self.d)
        if C is None:
            self.Q = Q_tc(zeta, self.N, self.d)
        else:
            M = np.zeros((self.n, ns, ns))
            for a in range(ns):
                for b in range(a, ns):
                    M[:, a, b] = M[:, b, a] = self._sum(wref * self.phi[:, a] * self.phi[:, b])
            Mi = np.linalg.pinv(M)
            self.Q = Mi @ (C[None] - 0.5 * M) @ Mi
        self.coupled = C is not None or zeta != 0.0

    def _moments(self, ws):
        return np.column_stack([self._sum(ws * self.phi[:, a]) for a in range(self.phi.shape[1])])

    def accel(self, u, b=None):
        dv, l = self._geom(u)
        s = (l - self.r) / self.r
        self.mu[s > self.s0] = 0.0
        cm = self.cb * self.mu
        F = s.copy()
        if self.coupled:
            q = np.einsum("nab,nb->na", self.Q, self._moments(cm * self.r * self.V * s))
            for a in range(q.shape[1]):
                F += self.phi[:, a] * (q[self.I, a] + q[self.J, a])
        F *= cm
        return self._apply(F, dv, l, b)

    def energy(self, u):
        dv, l = self._geom(u)
        s = (l - self.r) / self.r
        ws = self.cb * self.mu * self.r * self.V * s
        S = self._moments(ws)
        return self.V * (0.25 * self._sum(ws * s) + 0.5 * np.einsum("na,nab,nb->n", S, self.Q, S)).sum()

    def damage(self):
        return 1.0 - self._sum(self.mu * self.cb) / (self._sum(self.cb) * getattr(self, "dfac", 1.0))


class OSB(Base):
    """LPS with influence function omega = g (default 1); omega enters every sum as omega * beta."""
    def __init__(self, X, I, J, beta, mu, V, rho, K, G, s0, g=None):
        super().__init__(X, I, J, V, rho, s0)
        self.beta0 = beta
        beta = beta if g is None else beta * g
        self.beta, self.mu, self.K, self.G = beta, mu.astype(np.float32), K, G
        self.m = self._sum(beta * self.r ** 2 * V)
        self.a = 8.0 if self.d == 2 else 15.0

    def accel(self, u, b=None):
        dv, l = self._geom(u)
        e = l - self.r
        self.mu[e / self.r > self.s0] = 0.0
        bm = self.beta * self.mu
        th = self.d / self.m * self._sum(bm * self.r * e * self.V)
        tI = (self.d * self.K * th / self.m)[self.I] * self.r + (self.a * self.G / self.m)[self.I] * (e - th[self.I] * self.r / self.d)
        tJ = (self.d * self.K * th / self.m)[self.J] * self.r + (self.a * self.G / self.m)[self.J] * (e - th[self.J] * self.r / self.d)
        return self._apply(bm * (tI + tJ), dv, l, b)

    def energy(self, u):
        dv, l = self._geom(u)
        e = l - self.r
        bm = self.beta * self.mu
        th = self.d / self.m * self._sum(bm * self.r * e * self.V)
        W = (0.5 * self.K - self.a * self.G / (2 * self.d ** 2)) * th ** 2 \
            + self.a * self.G / (2 * self.m) * self._sum(bm * self.V * e * e)
        return self.V * W.sum()

    def damage(self):
        return 1.0 - self._sum(self.mu * self.beta) / (self._sum(self.beta) * getattr(self, "dfac", 1.0))


def make_model(variant, E, nu, G0, m, dx, X, I, J, beta, mu, rho):
    d = X.shape[1]
    base, _, opts = variant.partition(":")
    opts = set(opts.upper())
    lam, muL, nud, Ed = lame(E, nu, d, base)
    delta = m * dx
    V = dx ** d
    if base.startswith("osb"):
        K = lam + 2 * muL / d
        profile = "parabolic" if "P" in opts else "constant"
        s0 = np.sqrt(G0 / osb_lattice_G(m, dx, K, muL, d, profile))
        g = PROFILES[profile](np.linalg.norm(X[J] - X[I], axis=1) / delta) if profile != "constant" else None
        model = OSB(X, I, J, beta, mu, V, rho, K, muL, s0, g=g)
        model.gprof = PROFILES[profile]                        # damage weights omega beta
        info = dict(K=K, G=muL, nu=nud, s0=s0, profile=profile)
    else:
        profile = "parabolic" if "P" in opts else "constant"
        if "L" in opts:
            zeta, c = lattice_constants(lam, muL, m, dx, profile, d)
        elif d == 3:
            zeta = (5 - 20 * nud) / (16 * nud - 9)
            c = 18 * (lam + 2 * muL / 3) / (np.pi * delta ** 4 * (1 + zeta))
        else:
            zeta, _, _, c, _ = D2.tc_constants(E, nu, G0, delta, base)
        if profile != "constant" and "L" not in opts:
            q = np.linspace(0, 1, 20001)
            c = c * (1 / (d + 1)) / np.trapezoid(PROFILES[profile](q) * q ** d, q)
        C = C_iso(lam, muL, d) if "S" in opts else None
        Mb, Nb = bulk_tensors(m, dx, profile, c, d)
        Qb = np.linalg.inv(Mb) @ (C - 0.5 * Mb) @ np.linalg.inv(Mb) if C is not None else Q_tc(zeta, Nb, d)[0]
        if opts:
            s0 = np.sqrt(G0 / lattice_G(m, dx, c, Qb, profile, d))
        elif d == 3:
            s0 = np.sqrt(10 * G0 / (np.pi * c * delta ** 5 * (1 + RHO3 * zeta)))
        else:
            s0 = D2.tc_constants(E, nu, G0, delta, base)[4]
        g = PROFILES[profile](np.linalg.norm(X[J] - X[I], axis=1) / delta)
        model = TC(X, I, J, beta, mu, V, rho, c, zeta, s0, g=g, C=C)
        model.gprof = PROFILES[profile]                        # damage weights c beta g
        info = dict(zeta=zeta, c=c, nu=nud, s0=s0, profile=profile, surface=C is not None)
    return model, info, s0


# ------------------------------------------------------------------ dynamics
def integrate(model, T, dt, b=None, vfix=None, snap_times=(), every=200, label=""):
    n, d = model.n, model.d
    u = np.zeros((n, d)); v = np.zeros((n, d))
    if vfix is not None:
        v[vfix[0], vfix[1]] = vfix[2]
    a = model.accel(u, b)
    nsteps = int(np.ceil(T / dt))
    snaps, snap_t = [], []
    snap_steps = {int(round(ts / dt)) for ts in snap_times}
    t0 = time.time()
    for step in range(1, nsteps + 1):
        v += 0.5 * dt * a
        if vfix is not None:
            v[vfix[0], vfix[1]] = vfix[2]
        u += dt * v
        a = model.accel(u, b)
        v += 0.5 * dt * a
        if vfix is not None:
            v[vfix[0], vfix[1]] = vfix[2]
        if step in snap_steps or step == nsteps:
            snaps.append(model.damage().astype(np.float32)); snap_t.append(step * dt)
        if step % every == 0:
            print(f"  [{label}] step {step}/{nsteps}  t={step * dt * 1e6:.1f} us  broken={int((model.mu == 0).sum())}  "
                  f"wall={time.time() - t0:.0f}s", flush=True)
    return u, np.array(snaps), np.array(snap_t)


def kalthoff(variant, m=3, dx=1e-3, thick=9e-3, T=90e-6):
    """Kalthoff-Winkler plate 100 x 200 mm, thickness `thick`, notches 50 mm at y = +-25 mm through the
    thickness (width 1.5 mm), impact v = 16.5 m/s on x < 3 dx between the notches, all z."""
    E, nu, rho, G0, v0 = 190e9, 0.30, 8000.0, 22170.0, 16.5
    Lx, Ly, yn, ln, wn = 0.1, 0.2, 0.025, 0.05, 1.5e-3
    shape = (int(round(Lx / dx)), int(round(Ly / dx)), max(1, int(round(thick / dx))))
    Xall = grid(shape, dx, (0.0, -Ly / 2, 0.0))
    Xg = Xall.reshape(*shape, 3)
    keep = ~((Xg[..., 0] < ln) & (np.abs(np.abs(Xg[..., 1]) - yn) < wn / 2 + 1e-12))
    _, I, J, beta = make_bonds(keep, dx, m)
    X = Xall[keep.ravel()]
    mu = np.ones(len(I), np.float32)
    for yc in (yn, -yn):
        mu[D2.cut_bonds(X, I, J, yc, -1.0, ln)] = 0.0
    model, minfo, s0 = make_model(variant, E, nu, G0, m, dx, X, I, J, beta, mu, rho)
    model.dfac = D2.notch_factor(keep, m, model.gprof)     # damage relative to the plate before the notches
    imp = np.where((X[:, 0] < 3 * dx) & (np.abs(X[:, 1]) < yn - wn / 2))[0]
    dt = DT_FRAC * 2.0 / model.omega_max()
    info = dict(case="kalthoff3d", variant=variant, dmg_ref="plate", **minfo, m=m, dx=dx, thick=shape[2] * dx, delta=m * dx,
                dt=dt, nodes=len(X), bonds=len(I))
    print(info, flush=True)
    u, snaps, snap_t = integrate(model, T, dt, vfix=(imp, 0, v0), snap_times=(30e-6, 60e-6),
                                 label=f"kalthoff3d/{variant}")
    return X, u, snaps, snap_t, info


def branching(variant, m=3, dx=0.5e-3, thick=4e-3, T=46e-6):
    """Ha-Bobaru glass plate 100 x 40 mm, thickness `thick`, pre-crack 50 mm through the thickness,
    sigma = 12 MPa on top/bottom (body force over the delta-thick edge layers, no-fail there)."""
    E, nu, rho, G0, sig = 72e9, 0.22, 2440.0, 135.0, 12e6
    Lx, Ly, a0 = 0.1, 0.04, 0.05
    delta = m * dx
    shape = (int(round(Lx / dx)), int(round(Ly / dx)), max(1, int(round(thick / dx))))
    X = grid(shape, dx, (0.0, -Ly / 2, 0.0))
    _, I, J, beta = make_bonds(np.ones(shape, bool), dx, m)
    mu = np.ones(len(I), np.float32)
    mu[D2.cut_bonds(X, I, J, 0.0, -1.0, a0)] = 0.0
    model, minfo, s0 = make_model(variant, E, nu, G0, m, dx, X, I, J, beta, mu, rho)
    edge = np.abs(X[:, 1]) > Ly / 2 - delta
    model.s0 = np.where(edge[I] | edge[J], np.inf, s0).astype(np.float32)
    b = np.zeros_like(X)
    b[X[:, 1] > Ly / 2 - delta, 1] = sig / delta
    b[X[:, 1] < -Ly / 2 + delta, 1] = -sig / delta
    dt = DT_FRAC * 2.0 / model.omega_max()
    info = dict(case="branching3d", variant=variant, **minfo, m=m, dx=dx, thick=shape[2] * dx, delta=delta,
                dt=dt, nodes=len(X), bonds=len(I))
    print(info, flush=True)
    u, snaps, snap_t = integrate(model, T, dt, b=b, snap_times=(20e-6, 28e-6, 36e-6), label=f"branching3d/{variant}")
    return X, u, snaps, snap_t, info


# ------------------------------------------------------------------ checks
def check():
    rng = np.random.default_rng(0)
    print("1. d = 2 cross-check against dyn_tcbbpd (same grid, accelerations at a random displacement)")
    dx, m = 1e-3, 3
    keep = np.ones((14, 10), bool)
    X = grid(keep.shape, dx, (0, 0))
    _, I, J, b = make_bonds(keep, dx, m)
    _, I2, J2, b2 = D2.make_bonds(keep, dx, m)
    X2, _ = D2.grid(14, 10, dx, 0, 0)
    u = 1e-4 * dx * rng.standard_normal(X.shape)
    for v in ("tc-strain", "tc-strain:LPS", "osb-strain"):
        mdl, _, s0 = make_model(v, 190e9, 0.3, 22170, m, dx, X, I, J, b, np.ones(len(I)), 8000)
        mdl2, _, s02 = D2.make_model(v, 190e9, 0.3, 22170, m * dx, X2, I2, J2, b2, np.ones(len(I2)), dx * dx, 8000, dx=dx)
        mdl.s0 = mdl2.s0 = np.inf
        a1, a2 = mdl.accel(u), mdl2.accel(u)
        print(f"   {v:14s} bonds {len(I)} vs {len(I2)}  max|a - a_2D|/max|a| = {np.abs(a1 - a2).max() / np.abs(a2).max():.1e}"
              f"   s0 {s0:.5e} vs {s02:.5e}")
    print("2. 3D: homogeneous strain moduli on a 9^3 box (centre node and a corner node), m = 3")
    dx = 1e-3
    keep = np.ones((9, 9, 9), bool)
    X = grid(keep.shape, dx, (0, 0, 0))
    _, I, J, b = make_bonds(keep, dx, m)
    E, nu = 190e9, 0.3
    lam, mu_ = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    Ct = C_iso(lam, mu_, 3)
    ctr = np.argmin(np.linalg.norm(X - X.mean(0), axis=1)); cor = 0
    for v in ("tc", "tc:L", "tc:LP", "tc:LPS", "osb"):
        mdl, info, _ = make_model(v, E, nu, 22170, m, dx, X, I, J, b, np.ones(len(I)), 8000)
        mdl.s0 = np.inf
        # node stiffness from the node energy: C_ab = d2 W_i / d eps_a d eps_b (W_i = node energy density)
        Cn = np.zeros((2, 6, 6))
        basis = []
        for k in range(6):
            e = np.zeros(6); e[k] = 1.0
            eps = np.array([[e[0], e[5] / SQ2, e[4] / SQ2], [e[5] / SQ2, e[1], e[3] / SQ2], [e[4] / SQ2, e[3] / SQ2, e[2]]])
            basis.append(eps)
        h = 1e-7
        def node_W(epsm):
            u = X @ epsm.T
            if isinstance(mdl, TC):
                dv, l = mdl._geom(u); s = (l - mdl.r) / mdl.r
                ws = mdl.cb * mdl.mu * mdl.r * mdl.V * s
                S = mdl._moments(ws)
                return 0.25 * mdl._sum(ws * s) + 0.5 * np.einsum("na,nab,nb->n", S, mdl.Q, S)
            dv, l = mdl._geom(u); e_ = l - mdl.r; bm = mdl.beta * mdl.mu
            th = 3 / mdl.m * mdl._sum(bm * mdl.r * e_ * mdl.V)
            return (0.5 * mdl.K - mdl.a * mdl.G / 18) * th ** 2 + mdl.a * mdl.G / (2 * mdl.m) * mdl._sum(bm * mdl.V * e_ * e_)
        for p in range(6):
            for q in range(p, 6):
                Wpp = node_W(h * (basis[p] + basis[q])); Wmm = node_W(-h * (basis[p] - basis[q]))
                Wpm = node_W(h * (basis[p] - basis[q])); Wmp = node_W(-h * (basis[p] + basis[q]))
                val = (Wpp + Wmp - Wpm - Wmm) / (4 * h * h)      # p.C.q by polarisation (odd orders cancel)
                Cn[:, p, q] = Cn[:, q, p] = val[[ctr, cor]]
        for name, Ci in (("centre", Cn[0]), ("corner", Cn[1])):
            err = np.abs(Ci - Ct).max() / Ct[0, 0]
            print(f"   {v:7s} {name}: C11 {Ci[0, 0] / Ct[0, 0]:.4f}  C12 {Ci[0, 1] / Ct[0, 1]:.4f}  C44 {Ci[3, 3] / Ct[3, 3]:.4f}"
                  f"   max|C - C_target|/C11 = {err:.1e}" + (f"   zeta={info['zeta']:+.4f}" if "zeta" in info else ""))
    print("3. forces = -dE/du (damaged, 3D)")
    for v in ("tc", "tc:LPS", "osb"):
        mdl, _, _ = make_model(v, E, nu, 22170, m, dx, X, I, J, b, np.ones(len(I)), 8000)
        mdl.s0 = np.inf
        mdl.mu[rng.random(len(I)) < 0.3] = 0.0
        u = 1e-4 * dx * rng.standard_normal(X.shape)
        f = mdl.accel(u) * mdl.rho * mdl.V
        err = 0.0; hh = 1e-6 * dx
        for i in rng.integers(0, len(X), 4):
            for c in range(3):
                up, um = u.copy(), u.copy(); up[i, c] += hh; um[i, c] -= hh
                fd = -(mdl.energy(up) - mdl.energy(um)) / (2 * hh)
                err = max(err, abs(f[i, c] - fd) / abs(fd))
        print(f"   {v:7s} max rel error {err:.1e}")
    print("4. stability: smallest eigenvalues of K on a 6^3 box (6 rigid modes expected), intact and 30 % broken")
    keep = np.ones((6, 6, 6), bool)
    X = grid(keep.shape, dx, (0, 0, 0))
    _, I, J, b = make_bonds(keep, dx, m)
    for v in ("tc", "tc:LPS"):
        for nu_ in (0.0, 0.3, 0.45):
            for brk in (0.0, 0.3):
                mdl, _, _ = make_model(v, E, nu_, 22170, m, dx, X, I, J, b, np.ones(len(I)), 8000)
                mdl.s0 = np.inf
                mdl.mu[np.random.default_rng(2).random(len(I)) < brk] = 0.0
                n3 = 3 * len(X); Kmat = np.zeros((n3, n3)); eps = 1e-9 * dx
                for k in range(n3):
                    du = np.zeros(n3); du[k] = eps
                    Kmat[:, k] = -(mdl.accel(du.reshape(-1, 3)) * mdl.rho * mdl.V).ravel() / eps
                ev = np.linalg.eigvalsh(0.5 * (Kmat + Kmat.T))
                ev /= ev.max()
                print(f"   {v:7s} nu={nu_:.2f} broken {brk:.0%}: lowest 8 = {np.array2string(ev[:8], precision=1, floatmode='fixed', suppress_small=False)}"
                      f"  negatives < -1e-9: {(ev < -1e-9).sum()}")
    print("5. 3D s0 for the Kalthoff steel (nu = 0.3, G0 = 22170, dx = 1 mm, m = 3)")
    for v in ("tc", "tc:LPS", "osb"):
        keep = np.ones((2, 2, 2), bool); X = grid(keep.shape, dx, (0, 0, 0)); _, I, J, b = make_bonds(keep, dx, m)
        _, info, s0 = make_model(v, E, nu, 22170, m, dx, X, I, J, b, np.ones(len(I)), 8000)
        print(f"   {v:7s} s0 = {s0:.5f}" + (f"  zeta = {info['zeta']:+.4f}" if "zeta" in info else ""))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(); sys.exit()
    case, variant = sys.argv[1], sys.argv[2]
    kw = {}
    if len(sys.argv) > 3: kw["m"] = float(sys.argv[3])
    if len(sys.argv) > 4: kw["dx"] = float(sys.argv[4]) * 1e-3
    if len(sys.argv) > 5: kw["thick"] = float(sys.argv[5]) * 1e-3
    fn = kalthoff if case == "kalthoff" else branching
    X, u, snaps, snap_t, info = fn(variant, **kw)
    os.makedirs("results/3d", exist_ok=True)
    out = f"results/3d/{case}_{variant.replace(':', '_')}_m{info['m']:g}_dx{info['dx'] * 1e3:g}.npz"
    np.savez_compressed(out, X=X.astype(np.float32), u=u.astype(np.float32), snaps=snaps, snap_t=snap_t,
                        info=np.array([info], dtype=object))
    print("wrote", out)
