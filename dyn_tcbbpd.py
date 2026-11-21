"""
Explicit dynamic 2D TC-BBPD with bond breaking, and two standard dynamic-fracture benchmarks.

Model (§2-§3, §6 of TC-BBPD_derivation.md), per unit volume:
    rho u_tt(i) = sum_j c beta mu [ s + (zeta/2)(sT_i + sT_j) ] e_ij V_j + b
    s     = (|y_j - y_i| - r)/r                                    (nonlinear stretch)
    sT_i  = (S0_i - n.S_i.n) / N_i ,  S0_i = sum w s,  S_i = sum w s n(x)n,  w = c r beta mu V
    N_i   = 1/2 sum c r beta V   over the *reference* (intact) family, kept fixed
    c     = 2 E2D (5 - 3 nu2D) / (pi delta^3 (1 - nu2D^2)),   zeta = 2(3 nu2D - 1)/(5 - 3 nu2D)
    s0    = sqrt( 4 G0 / (c delta^4 (1 + rho2 zeta)) )          (critical stretch, §6.3)
n is the reference bond direction (S is a material-frame tensor of invariant stretches).
zeta = 0, nu2D = 1/3 is standard bond-based PD (plane stress).

Cases
  branching : Ha & Bobaru (2010) soda-lime glass plate 100 x 40 mm, pre-crack 50 mm, G0 = 135 J/m^2,
              sigma = 12 MPa step traction on top/bottom, 46 us.
  kalthoff  : Kalthoff-Winkler plate 100 x 200 mm, two notches 50 mm long at y = +-25 mm,
              impact v = 16.5 m/s between the notches, 90 us.

Usage:  python dyn_tcbbpd.py branching|kalthoff  bb|tc|tc-strain|osb|osb-strain[:LPS]  [m] [dx_mm] [seed]
        (phase-1 options after ':' for TC variants: L lattice constants, P parabolic c(r), S surface
         correction; see parse_variant.  Output name uses '_' for ':')
        (kalthoff with seed: grid jittered by up to 0.15 dx if seed > 0; output tagged _m<m>_dx<dx>_s<seed>)
        python dyn_tcbbpd.py check_osb      (OSB vs Navier equation; critical time steps)
        python dyn_tcbbpd.py check          (force check against fracture_test.node_K)
        python dyn_tcbbpd.py check_navier|check_G|check_energy|check_patch|check_dt   (phase-1 checks)
Writes results/<case>_<variant>.npz (positions, damage snapshots, crack-tip history).
"""
import os
import sys
import time
import itertools
import numpy as np

CATALAN = 0.915965594177219015
RHO2 = 1 - (1919 - 90 * CATALAN) / (840 * np.pi)


# ------------------------------------------------------------------ material
def tc_constants(E, nu, G0, delta, variant):
    """Return (zeta, nu2D, E2D, c, s0) for 'bb' (classical, nu2D = 1/3), 'tc' (plane stress),
    'tc-strain' (plane strain)."""
    if variant == "bb":
        E2D, nu2D = E, 1 / 3
    elif variant == "tc":
        E2D, nu2D = E, nu
    elif variant == "tc-strain":
        E2D, nu2D = E / (1 - nu ** 2), nu / (1 - nu)
    else:
        raise ValueError(variant)
    zeta = 2 * (3 * nu2D - 1) / (5 - 3 * nu2D)
    c = 2 * E2D * (5 - 3 * nu2D) / (np.pi * delta ** 3 * (1 - nu2D ** 2))
    s0 = np.sqrt(4 * G0 / (c * delta ** 4 * (1 + RHO2 * zeta)))
    return zeta, nu2D, E2D, c, s0


# 2D OSB-PD (LPS, omega = 1) critical-state integrals, same calibration principle as §6.2:
# crossing bonds at s0, all others at 0, G0 = 2 int_0^delta W(z) dz with
# W = 2 K s0^2 phi^2 + 4 G s0^2 phi (1 - phi),  phi(z) = (4/pi) int_{z}^{1} r^3 acos(z/r) dr  (z, r in units of delta).
OSB_I1 = 0.088130921756        # int_0^1 phi^2
OSB_I2 = 0.166516987238        # int_0^1 phi (1 - phi)


def osb_constants(E, nu, G0, delta, variant):
    """2D LPS: return (K2D, G, nu2D, E2D, s0) for 'osb' (plane stress) or 'osb-strain'."""
    if variant == "osb":
        E2D, nu2D = E, nu
    elif variant == "osb-strain":
        E2D, nu2D = E / (1 - nu ** 2), nu / (1 - nu)
    else:
        raise ValueError(variant)
    K2, G = E2D / (2 * (1 - nu2D)), E2D / (2 * (1 + nu2D))
    s0 = np.sqrt(G0 / (delta * (4 * K2 * OSB_I1 + 8 * G * OSB_I2)))
    return K2, G, nu2D, E2D, s0


# ------------------------------------------------------------------ discretisation
def grid(nx, ny, dx, x0, y0):
    """Nodes at cell centres; returns X (n,2) and the (nx, ny) index map."""
    xs = x0 + (np.arange(nx) + 0.5) * dx
    ys = y0 + (np.arange(ny) + 0.5) * dx
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([Xg.ravel(), Yg.ravel()]), (nx, ny)


def notch_factor(keep, m, g, pv=True):
    """Damage reference for a grid with removed (notch) nodes, any dimension: per kept node, the lattice weight
    sum beta g(r/delta) of its family in the box before the notch is cut, divided by that of its notched family.
    Dividing the intact fraction by it counts the bonds to the removed nodes as broken."""
    d, R = keep.ndim, int(np.ceil(m + 0.5))
    lim = (m + 0.5) if pv else (m + 1e-9)
    kp = np.pad(keep, R).astype(float)
    box = np.pad(np.ones(keep.shape), R)
    own, full = np.zeros(keep.shape), np.zeros(keep.shape)
    for o in itertools.product(range(-R, R + 1), repeat=d):
        r = np.sqrt(sum(a * a for a in o))
        if r == 0 or r > lim:
            continue
        w = (1.0 if (not pv or r <= m - 0.5) else (m + 0.5 - r)) * float(g(np.array(r / m)))
        sl = tuple(slice(R + a, R + a + n) for a, n in zip(o, keep.shape))
        own += w * kp[sl]; full += w * box[sl]
    return (full / np.where(own > 0, own, 1.0))[keep]


def make_bonds(keep, dx, m, pv=True):
    """Bonds on a (nx, ny) grid between kept nodes, horizon delta = m dx.
    keep: bool (nx, ny).  Returns node renumbering, bond ends (I, J) and beta."""
    nx, ny = keep.shape
    newid = -np.ones(keep.shape, int)
    newid[keep] = np.arange(keep.sum())
    R = int(np.ceil(m + 0.5))
    lim = (m + 0.5) if pv else (m + 1e-9)
    I, J, B = [], [], []
    for a in range(0, R + 1):
        for b in range(-R, R + 1):
            if a == 0 and b <= 0:
                continue
            r = np.hypot(a, b)
            if r > lim:
                continue
            beta = 1.0 if (not pv or r <= m - 0.5) else (m + 0.5 - r)
            i0, i1 = max(0, -b), ny - max(0, b)
            src = newid[: nx - a, i0:i1]
            dst = newid[a:, i0 + b: i1 + b]
            ok = (src >= 0) & (dst >= 0)
            I.append(src[ok]); J.append(dst[ok]); B.append(np.full(ok.sum(), beta))
    return newid, np.concatenate(I), np.concatenate(J), np.concatenate(B)


def cut_bonds(X, I, J, y_c, x_a, x_b):
    """True for bonds whose segment crosses the line y = y_c within x in [x_a, x_b]."""
    yi, yj = X[I, 1] - y_c, X[J, 1] - y_c
    cross = np.sign(yi) != np.sign(yj)
    t = np.where(cross, yi / np.where(cross, yi - yj, 1.0), 0.0)
    xc = X[I, 0] + t * (X[J, 0] - X[I, 0])
    return cross & (xc >= x_a) & (xc <= x_b)


# ------------------------------------------------------------------ phase-1 tools
# Micromodulus profiles c(r) = c0 g(r/delta)
PROFILES = {"constant": lambda q: np.ones_like(q),           # g(q), q = r/delta; zero beyond delta
            "conical": lambda q: np.clip(1 - q, 0, None),
            "parabolic": lambda q: np.clip(1 - q * q, 0, None)}
SQ2 = np.sqrt(2.0)


def mandel_phi(n):
    """phi(n) = (nx^2, ny^2, sqrt2 nx ny), so that n.eps.n = phi . eps_M (Mandel vector)."""
    return np.column_stack([n[:, 0] ** 2, n[:, 1] ** 2, SQ2 * n[:, 0] * n[:, 1]])


def Q_tc(zeta, N):
    """Per-node coupling matrix of the original TC energy: zeta/(4N)(S0^2 - S:S) = 1/2 S_M.Q.S_M."""
    N = np.atleast_1d(N)
    Q = np.zeros((len(N), 3, 3))
    Q[:, 0, 1] = Q[:, 1, 0] = zeta / (2 * N)
    Q[:, 2, 2] = -zeta / (2 * N)
    return Q


def C_iso(E2D, nu2D):
    """2D isotropic stiffness in Mandel form."""
    C11 = E2D / (1 - nu2D ** 2)
    return np.array([[C11, nu2D * C11, 0], [nu2D * C11, C11, 0], [0, 0, (1 - nu2D) * C11]])


def mandel_rot(theta):
    """Mandel rotation of a symmetric 2D tensor by theta (rad): A' = R A for A' = Qr A Qr^T."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c * c, s * s, -SQ2 * c * s], [s * s, c * c, SQ2 * c * s],
                     [SQ2 * c * s, -SQ2 * c * s, c * c - s * s]])


def C_ortho(E1, E2, nu12, theta_deg=0.0, G12=None):
    """2D orthotropic stiffness (Mandel), material axis 1 (fibre) at theta_deg from x.
    G12 defaults to the Saint-Venant estimate 1/G12 = (1 + nu12)/E1 + (1 + nu21)/E2 (isotropic for E1 = E2)."""
    nu21 = nu12 * E2 / E1
    if G12 is None:
        G12 = 1.0 / ((1 + nu12) / E1 + (1 + nu21) / E2)
    Sm = np.array([[1 / E1, -nu12 / E1, 0], [-nu12 / E1, 1 / E2, 0], [0, 0, 1 / (2 * G12)]])
    if np.linalg.eigvalsh(Sm).min() <= 0:
        raise ValueError(f"C_ortho: compliance not positive definite (need nu12^2 < E1/E2 and G12 > 0)")
    R = mandel_rot(np.radians(theta_deg))
    return R @ np.linalg.inv(Sm) @ R.T


def family_offsets(m, pv=True):
    """Offsets (a, b) and partial-volume factors of a full interior family (same rule as make_bonds)."""
    R = int(np.ceil(m + 0.5))
    lim = (m + 0.5) if pv else (m + 1e-9)
    off, beta = [], []
    for a in range(-R, R + 1):
        for b in range(-R, R + 1):
            r = np.hypot(a, b)
            if 0 < r <= lim:
                off.append((a, b)); beta.append(1.0 if (not pv or r <= m - 0.5) else (m + 0.5 - r))
    return np.array(off, float), np.array(beta)


def _family_w(m, dx, c, profile):
    off, beta = family_offsets(m)
    rn = np.linalg.norm(off, axis=1)
    w = c * PROFILES[profile](rn / m) * beta * rn * dx * dx * dx          # c g beta r V
    return off, w, mandel_phi(off / rn[:, None])


def bulk_tensors(m, dx, profile="constant", c=1.0):
    """Interior node: moment matrix M = sum w phi phi^T and N = 1/2 sum w."""
    _, w, phi = _family_w(m, dx, c, profile)
    return (phi.T * w) @ phi, 0.5 * w.sum()


def lattice_constants(E2D, nu2D, m, dx, profile="constant"):
    """(zeta, c0) such that an interior lattice node has exactly the target C11 and C12.
    Homogeneous moduli of a node: C = M/2 + M Q M (Mandel); both terms are linear in c0."""
    M, N = bulk_tensors(m, dx, profile)
    B = 0.5 * M
    T = M @ Q_tc(1.0, N)[0] @ M
    C11t = E2D / (1 - nu2D ** 2)
    zeta = (nu2D * B[0, 0] - B[0, 1]) / (T[0, 1] - nu2D * T[0, 0])
    return zeta, C11t / (B[0, 0] + zeta * T[0, 0])


def lattice_G(m, dx, c0, Q, profile="constant", angle=0, sfun=None):
    """Critical-state energy per unit crack length per s0^2 on the lattice (crossing bonds at s = 1,
    all others 0) for a straight crack between node rows: angle 0 (line y = 0, nodes at y = +-(k-1/2) dx)
    or 45 (line y = x + dx/2).  Q is the bulk 3x3 coupling matrix.
    sfun(n) -> critical stretch per bond direction (default 1: G per s0^2)."""
    off, w, phi = _family_w(m, dx, c0, profile)
    sb = np.ones(len(w)) if sfun is None else sfun(off / np.linalg.norm(off, axis=1)[:, None])
    K = int(np.ceil(2 * m + 2))
    G = 0.0
    for k in range(-K, K + 1):
        if angle == 0:
            p, per = np.array([0.0, k + 0.5]), 1.0
            side = lambda P: P[..., 1]
        else:
            p, per = np.array([0.5, k + 0.5]), SQ2
            side = lambda P: P[..., 1] - P[..., 0] - 0.5
        cr = np.sign(side(p)) != np.sign(side(p + off))
        if not cr.any():
            continue
        S = (w[cr, None] * sb[cr, None] * phi[cr]).sum(0)
        G += dx * dx * (0.25 * (w[cr] * sb[cr] ** 2).sum() + 0.5 * S @ Q @ S) / (per * dx)
    return G


# ------------------------------------------------------------------ solver
class Model:
    """TC-BBPD in the folded form: per node S_i = sum_k w s phi (Mandel), q_i = Q_i S_i,
    bond force c beta g mu [ s + phi.(q_i + q_j) ].
    Q_i = Q_tc(zeta, N_i) is the original model.  With a target stiffness C (Mandel) the
    surface-corrected Q_i = M_i^-1 (C - M_i/2) M_i^-1 is used (M_i = reference moments of node i).
    Every node then has exactly the moduli C for homogeneous strain, and its energy is
        W_i = 1/4 sum w (s - n.eps_i.n)^2 + 1/2 eps_i:C:eps_i,   eps_i = M_i^-1 S_i (least-squares strain)."""

    def __init__(self, X, I, J, beta, mu, V, rho, c, zeta, s0, g=None, C=None):
        self.X, self.I, self.J = X, I, J
        self.n = len(X)
        d = X[J] - X[I]
        self.r = np.linalg.norm(d, axis=1)
        self.phi = mandel_phi(d / self.r[:, None])
        if g is None:
            g = np.ones(len(I))
        self.cb = c * beta * g                    # per-bond micromodulus * partial volume
        self.mu = mu.astype(float)
        self.V, self.rho, self.zeta, self.s0 = V, rho, zeta, s0
        wref = self.cb * self.r * V               # reference family (incl. pre-cracked bonds)
        self.N = 0.5 * (self._sum(wref))
        self.beta_sum = self._sum(beta)
        if C is None:
            Q = Q_tc(zeta, self.N)
        else:
            Mref = np.zeros((self.n, 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    Mref[:, a, b] = Mref[:, b, a] = self._sum(wref * self.phi[:, a] * self.phi[:, b])
            cond = np.linalg.cond(Mref)
            if cond.max() > 1e8:
                print(f"warning: {int((cond > 1e8).sum())} nodes with ill-conditioned moments", flush=True)
            Minv = np.linalg.pinv(Mref)
            Q = Minv @ (C[None] - 0.5 * Mref) @ Minv
            self.Minv, self.C = Minv, C
        self.Q = Q
        # J2 plasticity on the least-squares strain (phase 4): off unless set_plastic() is called
        self.plastic, self.plastic_update = False, True
        self.estar = None                          # imposed eigenstrain per node (thermal, pore pressure), Mandel (n, 3)
        self.s_free = 0.0                          # free (stress-free) bond stretch, e.g. alpha dT: breaking uses s - s_free
        self.coupled = C is not None or zeta != 0.0
        self.alpha = 0.0                           # mixed-mode criterion s + alpha s_perp >= s0 (phase 2)
        self.fpow = 0.0                            # damage-dependent coupling f_i = phi_i^fpow (phase 2; 0 = off)
        self.trM0 = self._sum(wref)                # trace of the reference moments (phi.phi = 1)
        self.phi_t = np.array([1.0, 1.0, 0.0]) - self.phi   # phi of the transverse direction t = n rotated 90 deg
        self.adapt = 0.0                           # adaptive coupling (phase 5): 0 = off, else activation tolerance
        self.active = None

    def set_adaptive(self, tol):
        """Adaptive coupling: q_i is applied only at *active* nodes, all others are plain BB.  A node becomes active
        (and stays active) as soon as one of its intact bonds has |s| > tol * s_ref, s_ref = smallest finite s0.
        Energy: W_i = 1/4 sum w s^2 + a_i 1/2 S_i.Q_i S_i (a_i = 0/1): with the surface-corrected Q both choices of a_i
        are PSD (W_i = 1/4 sum w (s - phi.eps)^2 + 1/2 eps:C:eps or the BB term alone), and for fixed flags the
        forces are -dE/du exactly.  The coupling a node misses while inactive is bounded by |Q_i S_i| with all its
        |s| < tol s_ref, i.e. O(tol) of the coupling at the critical stretch.  Work counters: pass 1 (S_i, q_i) runs
        over active nodes only, pass 2 adds the contraction only on bonds with an active end."""
        s0 = np.atleast_1d(self.s0)
        self.adapt = tol
        self.s_act = tol * s0[np.isfinite(s0)].min()
        self.active = np.zeros(self.n, bool)
        self.work = dict(calls=0, nodes=0.0, bonds=0.0)

    def _sum(self, v):
        return np.bincount(self.I, v, self.n) + np.bincount(self.J, v, self.n)

    def _stretch(self, u):
        d = (self.X[self.J] + u[self.J]) - (self.X[self.I] + u[self.I])
        l = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
        return d, l, (l - self.r) / self.r

    def _moments(self, ws):
        return np.column_stack([self._sum(ws * self.phi[:, a]) for a in range(3)])

    def accel(self, u, b=None):
        I, J = self.I, self.J
        d, l, s = self._stretch(u)
        self.mu[self._s_eff(s) - self.s_free > self.s0] = 0.0       # irreversible breaking
        cm = self.cb * self.mu
        F = s.copy()
        if self.coupled:
            S = self._moments(cm * self.r * self.V * s)
            q = np.einsum("nab,nb->na", self.Q, S)
            if self.plastic or self.estar is not None:
                if self.adapt:
                    raise ValueError("adaptive coupling with plasticity / eigenstrain is not supported")
                q -= self._plastic_q(S)
            if self.fpow:
                q *= self.coupling_factor()[:, None]
            if self.adapt:
                hot = (np.abs(s) > self.s_act) & (self.mu > 0)
                self.active[I[hot]] = True; self.active[J[hot]] = True
                q[~self.active] = 0.0
                w = self.work; w["calls"] += 1
                w["nodes"] += self.active.mean(); w["bonds"] += (self.active[I] | self.active[J]).mean()
            F += ((q[I] + q[J]) * self.phi).sum(1)
        F *= cm
        fx, fy = F * d[:, 0] / l, F * d[:, 1] / l
        a = np.empty((self.n, 2))
        k = self.V / self.rho
        a[:, 0] = k * (np.bincount(I, fx, self.n) - np.bincount(J, fx, self.n))
        a[:, 1] = k * (np.bincount(I, fy, self.n) - np.bincount(J, fy, self.n))
        if b is not None:
            a += b / self.rho
        return a

    def s_perp(self, s):
        """Transverse stretch of each bond: s_perp = (t.eps_I.t + t.eps_J.t)/2, eps_i = M_i^-1 S_i the
        least-squares strain of the *current* (intact) family of node i, t perpendicular to the bond.
        Nodes that have lost more than 70 % of their family (by moment trace) contribute 0."""
        wm = self.cb * self.mu * self.r * self.V
        S = self._moments(wm * s)
        M = np.empty((self.n, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                M[:, a, b] = M[:, b, a] = self._sum(wm * self.phi[:, a] * self.phi[:, b])
        tr = M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2]
        ok = tr > 0.3 * self.trM0
        M[~ok] = np.eye(3)
        M += (1e-6 * tr)[:, None, None] * np.eye(3)
        eps = np.linalg.solve(M, S[..., None])[..., 0]
        eps[~ok] = 0.0
        return 0.5 * ((eps[self.I] + eps[self.J]) * self.phi_t).sum(1)

    def coupling_factor(self):
        """f_i = phi_i^fpow, phi_i = intact fraction of node i's family (weights c beta r V).
        W_i = (1 - f_i) W_BB + f_i W_TC is a convex combination of two PSD energies, so any f in [0, 1]
        keeps the damaged energy PSD; the coupling fades as the neighbourhood fails."""
        return (self._sum(self.cb * self.mu * self.r * self.V) / self.trM0) ** self.fpow

    def _s_eff(self, s):
        return s + self.alpha * self.s_perp(s) if self.alpha else s

    def energy(self, u):
        """Total stored energy sum_i V W_i (hyperelasticity check)."""
        _, _, s = self._stretch(u)
        ws = self.cb * self.mu * self.r * self.V * s
        S = self._moments(ws)
        f = self.coupling_factor() if self.fpow else 1.0
        if self.adapt:
            f = f * self.active
        Wn = 0.25 * self._sum(ws * s) + 0.5 * f * np.einsum("na,nab,nb->n", S, self.Q, S)
        if self.plastic or self.estar is not None:     # - S.M^-1 C e* + e*.C.e* / 2,  e* = eps_p + eps_star
            et = self.eigen()
            Cep = et @ self.C.T
            Wn += -np.einsum("na,nab,nb->n", S, self.Minv, Cep) + 0.5 * (et * Cep).sum(1)
        return self.V * Wn.sum()

    def set_plastic(self, sy, H=0.0):
        """J2 plasticity driven by the node's least-squares strain eps_i = M_i^-1 S_i (needs the S option).
        Node energy W_i = 1/4 sum w (s - phi.eps_i)^2 + 1/2 (eps_i - eps_p,i):C:(eps_i - eps_p,i); the bond force keeps
        its form with q_i = Q_i S_i - M_i^-1 C eps_p,i.  2D von Mises sigma_eq = sqrt(3/2 s:s) (s = 2D deviator),
        linear isotropic hardening H, radial return (C must be isotropic).  Tracks the plastic work Wp."""
        if getattr(self, "C", None) is None:
            raise ValueError("plasticity needs the surface-corrected form (S option)")
        self.plastic, self.sy, self.H = True, sy, H
        self.G2 = 0.5 * self.C[2, 2]                     # shear modulus (Mandel C66 = 2 G)
        self.ep = np.zeros((self.n, 3)); self.alp = np.zeros(self.n); self.Wp = 0.0

    def set_eigenstrain(self, estar):
        """Imposed eigenstrain per node (Mandel (n, 3) or (3,)): thermal alpha dT (1, 1, 0), or b p C^-1 (1, 1, 0)
        for a pore pressure p.  Same route as plasticity: q_i -= M_i^-1 C e*_i (needs the S option)."""
        if getattr(self, "C", None) is None:
            raise ValueError("eigenstrains need the surface-corrected form (S option)")
        self.estar = np.broadcast_to(np.asarray(estar, float), (self.n, 3)).copy()

    def eigen(self):
        e = np.zeros((self.n, 3)) if self.estar is None else self.estar.copy()
        return e + self.ep if self.plastic else e

    def node_stress(self, S):
        eps = np.einsum("nab,nb->na", self.Minv, S)
        return (eps - self.eigen()) @ self.C.T

    def _plastic_q(self, S):
        if self.plastic and self.plastic_update:
            sig = self.node_stress(S)
            tr = sig[:, 0] + sig[:, 1]
            dev = sig.copy(); dev[:, 0] -= 0.5 * tr; dev[:, 1] -= 0.5 * tr
            seq = np.sqrt(1.5 * (dev * dev).sum(1))
            f = seq - (self.sy + self.H * self.alp)
            y = f > 0
            if y.any():
                dg = f[y] / (3 * self.G2 + self.H)
                dep = (1.5 * dg / seq[y])[:, None] * dev[y]
                self.ep[y] += dep; self.alp[y] += dg
                sigmid = sig[y] - 0.5 * dep @ self.C.T
                self.Wp += self.V * (sigmid * dep).sum()      # = stored energy released by the return map, exactly
        return np.einsum("nab,nb->na", self.Minv, self.eigen() @ self.C.T)

    def damage(self):
        """Broken-bond fraction; dfac (notch_factor) refers it to the plate before the notches are cut."""
        return 1.0 - self._sum(self.mu * self.cb) / (self._sum(self.cb) * getattr(self, "dfac", 1.0))

    def stable_dt(self):
        stiff = self._sum(self.cb * self.V / self.r)
        return np.sqrt(2 * self.rho / stiff.max())

    def omega_max(self, iters=60):
        """Largest natural frequency of the linearised model (power iteration on -accel)."""
        mu0 = self.mu.copy(); s0 = self.s0; self.s0 = np.inf
        pu = getattr(self, "plastic_update", True); self.plastic_update = False
        ad = getattr(self, "adapt", 0.0); self.adapt = 0.0          # full coupling: the step must hold when all are active
        v = np.random.default_rng(1).standard_normal((self.n, 2)); lam = 0.0
        eps = 1e-9 * self.r.min()
        for _ in range(iters):
            v /= np.linalg.norm(v)
            w = -self.accel(eps * v) / eps
            lam = float((v * w).sum()); v = w
        self.mu, self.s0 = mu0, s0
        self.plastic_update = pu; self.adapt = ad
        return np.sqrt(abs(lam))


class OSBModel(Model):
    """2D ordinary state-based PD (LPS, omega = 1), same bonds, breaking rule and integrator as Model.
    theta_i = (2/m_i) sum beta mu r e V,   e^d = e - theta r/2,
    t_i = (2 K theta_i / m_i) r + (8 G / m_i) e^d,   bond force density = beta mu (t_i + t_j).
    m_i uses the reference family (incl. pre-cracked bonds) and is kept fixed, like N_i in TC."""

    def __init__(self, X, I, J, beta, mu, V, rho, K2, G, s0):
        super().__init__(X, I, J, beta, mu, V, rho, 1.0, 0.0, s0)
        self.beta, self.K2, self.G = beta, K2, G
        self.cb = beta.astype(float)              # damage() weights
        self.m = self._sum(beta * self.r ** 2 * V)

    def accel(self, u, b=None):
        I, J = self.I, self.J
        d = (self.X[J] + u[J]) - (self.X[I] + u[I])
        l = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
        e = l - self.r
        self.mu[e / self.r > self.s0] = 0.0
        bm = self.beta * self.mu
        th = 2.0 / self.m * self._sum(bm * self.r * e * self.V)
        thI, thJ, mI, mJ = th[I], th[J], self.m[I], self.m[J]
        tI = 2 * self.K2 * thI / mI * self.r + 8 * self.G / mI * (e - 0.5 * thI * self.r)
        tJ = 2 * self.K2 * thJ / mJ * self.r + 8 * self.G / mJ * (e - 0.5 * thJ * self.r)
        F = bm * (tI + tJ)
        fx, fy = F * d[:, 0] / l, F * d[:, 1] / l
        a = np.empty((self.n, 2))
        k = self.V / self.rho
        a[:, 0] = k * (np.bincount(I, fx, self.n) - np.bincount(J, fx, self.n))
        a[:, 1] = k * (np.bincount(I, fy, self.n) - np.bincount(J, fy, self.n))
        if b is not None:
            a += b / self.rho
        return a

    def energy(self, u):
        """Exact potential of accel() with m_i fixed (also after damage):
            W_i = K theta^2 / 2 + (4G/m_i) sum beta mu V e^2 - G theta^2.
        Equals the usual K theta^2/2 + (4G/m) sum (e^d)^2 for an intact family, and is >= K theta^2/2
        under damage (Cauchy-Schwarz), so damage keeps it positive semi-definite."""
        d = (self.X[self.J] + u[self.J]) - (self.X[self.I] + u[self.I])
        e = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2) - self.r
        bm = self.beta * self.mu
        th = 2.0 / self.m * self._sum(bm * self.r * e * self.V)
        W = (0.5 * self.K2 - self.G) * th ** 2 + 4 * self.G / self.m * self._sum(bm * self.V * e * e)
        return self.V * W.sum()


def parse_variant(variant):
    """'tc-strain:LPS' -> ('tc-strain', opts).  Options (phase 1):
    L  lattice-calibrated c0, zeta (interior node has the exact C11, C12)
    P  parabolic micromodulus profile c0 (1 - (r/delta)^2)
    S  surface correction: per-node Q_i from the target stiffness (exact moduli at every node)
    Any option also switches s0 to the lattice critical-state value (lattice_G, crack along a grid row)."""
    variant = variant.split("+")[0]                 # '+a<alpha>' suffix: mixed-mode criterion, see make_model
    base, _, opts = variant.partition(":")
    return base, set(opts.upper())


def tc_setup(variant, E, nu, G0, m, dx):
    """Constants of a TC variant: dict(zeta, nu2D, E2D, c, s0, profile, C, Qb)."""
    base, opts = parse_variant(variant)
    delta = m * dx
    zeta, nu2D, E2D, c, s0 = tc_constants(E, nu, G0, delta, base)
    profile = "parabolic" if "P" in opts else "constant"
    if "L" in opts:
        zeta, c = lattice_constants(E2D, nu2D, m, dx, profile)
    elif profile != "constant":                     # analytic c rescaled by the profile's second moment
        q = np.linspace(0, 1, 20001)
        c = c * (1 / 3) / np.trapezoid(PROFILES[profile](q) * q * q, q)
    C = C_iso(E2D, nu2D) if "S" in opts else None
    # anisotropy (phase 4): '+r<E2/E1>' and '+t<fibre angle, deg>' (and optionally '+g<G12/E1>') replace the
    # target by an orthotropic C with E1 = E2D, nu12 = nu2D.  Needs the surface-corrected form (S): every node
    # then has exactly this C, and W_i >= 0 for any positive definite C (§8.1).  c0, zeta stay those of the
    # isotropic (E1, nu12) lattice; they set only the BB share M/2 and the time step.
    ex = {o[0]: float(o[1:]) for o in variant.split("+")[1:] if o[:1] in "rtg"}
    if ex:
        if C is None:
            raise ValueError("anisotropic target needs the S option, e.g. tc:LPS+r0.1+t30")
        g12 = ex["g"] * E2D if "g" in ex else None
        C = C_ortho(E2D, ex.get("r", 1.0) * E2D, nu2D, ex.get("t", 0.0), g12)
    # fracture anisotropy (phase 4): '+x<G_T/G_L>' with G_L = G0 for cracks parallel to the fibres and G_T for cracks
    # across them.  Critical stretch per bond s0(n) = s0m sqrt(1 + (kap - 1)(n.a)^2), a = fibre direction; kap and
    # s0m from the two critical states (crack along x with fibres along x, resp. along y), in the fibre frame.
    xo = {o[0]: float(o[1:]) for o in variant.split("+")[1:] if o[:1] in "xp"}
    xT, pw = xo.get("x"), xo.get("p", 2.0)            # '+p<p>': angular weight |n.a|^p (default 2)
    Mb, Nb = bulk_tensors(m, dx, profile, c)
    if C is not None:
        Mi = np.linalg.inv(Mb)
        Qb = Mi @ (C - 0.5 * Mb) @ Mi
    else:
        Qb = Q_tc(zeta, Nb)[0]
    if opts:
        s0 = np.sqrt(G0 / lattice_G(m, dx, c, Qb, profile))
    s0fn = None
    if xT is not None:
        th = np.radians(ex.get("t", 0.0))
        Rr = mandel_rot(-th)                                 # material frame: fibres along x
        Mi = np.linalg.inv(Mb)
        Q0 = Mi @ (Rr @ C @ Rr.T - 0.5 * Mb) @ Mi            # fibres along x
        R90 = mandel_rot(np.pi / 2) @ Rr
        Q90 = Mi @ (R90 @ C @ R90.T - 0.5 * Mb) @ Mi         # fibres along y
        hx = lambda kap: (lambda n: np.sqrt(1 + (kap - 1) * np.abs(n[:, 0]) ** pw))
        hy = lambda kap: (lambda n: np.sqrt(1 + (kap - 1) * np.abs(n[:, 1]) ** pw))
        ratio = lambda kap: lattice_G(m, dx, c, Q90, profile, sfun=hy(kap)) / lattice_G(m, dx, c, Q0, profile, sfun=hx(kap))
        lo, hi = 1e-3, 1e6
        if ratio(hi) < xT:
            raise ValueError(f"G_T/G_L = {xT} not reachable with p = {pw} (max {ratio(hi):.2f} at m = {m}); raise p")
        for _ in range(100):                                  # ratio increases with kap
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if ratio(mid) < xT else (lo, mid)
        kap = np.sqrt(lo * hi)
        s0m = np.sqrt(G0 / lattice_G(m, dx, c, Q0, profile, sfun=hx(kap)))
        a = np.array([np.cos(th), np.sin(th)])
        s0fn = lambda n: s0m * np.sqrt(1 + (kap - 1) * np.abs(n @ a) ** pw)
        s0 = s0m
    return dict(zeta=zeta, nu2D=nu2D, E2D=E2D, c=c, s0=s0, profile=profile, C=C, Qb=Qb, s0fn=s0fn)


def make_model(variant, E, nu, G0, delta, X, I, J, beta, mu, V, rho, dx=None):
    """Model + info for any variant (bb, tc, tc-strain, osb, osb-strain; TC variants may carry
    phase-1 options, e.g. tc-strain:LPS).  dx = nominal grid spacing (default sqrt(V))."""
    if variant.startswith("osb"):
        K2, G, nu2D, E2D, s0 = osb_constants(E, nu, G0, delta, variant)
        model = OSBModel(X, I, J, beta, mu, V, rho, K2, G, s0)
        model.gprof = PROFILES["constant"]                      # damage weights beta (omega = 1)
        info = dict(zeta=np.nan, nu2D=nu2D, c=np.nan, K2D=K2, G=G, s0=s0)
    else:
        dx = np.sqrt(V) if dx is None else dx
        p = tc_setup(variant, E, nu, G0, delta / dx, dx)
        d = X[J] - X[I]
        g = PROFILES[p["profile"]](np.linalg.norm(d, axis=1) / delta)
        s0 = p["s0"]
        if p["s0fn"] is not None:                              # direction-dependent critical stretch (per bond)
            s0 = p["s0fn"](d / np.linalg.norm(d, axis=1)[:, None])
        model = Model(X, I, J, beta, mu, V, rho, p["c"], p["zeta"], s0, g=g, C=p["C"])
        model.gprof = PROFILES[p["profile"]]                    # damage weights c beta g
        info = dict(zeta=p["zeta"], nu2D=p["nu2D"], c=p["c"], s0=p["s0"], profile=p["profile"],
                    surface=p["C"] is not None)
        model.omega_dt = bool(parse_variant(variant)[1])     # phase-1 variants: step from omega_max
        # mixed-mode criterion (phase 2): '+a<alpha>' breaks at s + alpha s_perp >= s0 (1 + alpha kappa);
        # kappa = KAPPA_CRIT (energy-weighted s_perp/s of the crossing bonds in the critical state of
        # lattice_G, so the critical-state G0 is kept on average) unless overridden by '+k<kappa>'
        extra = {o[0]: float(o[1:]) for o in variant.split("+")[1:]}
        if extra.get("y", 0.0):                              # '+y<sigma_y MPa>[+h<H MPa>]': J2 plasticity on S
            model.set_plastic(extra["y"] * 1e6, extra.get("h", 0.0) * 1e6)
            info.update(sy=model.sy, H=model.H)
        if extra.get("c", 0.0):                              # '+c<tol>': adaptive coupling (phase 5 step 3)
            model.set_adaptive(extra["c"]); info["adapt"] = extra["c"]
        if extra.get("f", 0.0):                              # '+f<p>': damage-dependent coupling phi^p
            model.fpow = extra["f"]; info["fpow"] = model.fpow
        if extra.get("a", 0.0):
            model.alpha = extra["a"]
            kappa = extra.get("k", KAPPA_CRIT)
            s0 = s0 * (1 + model.alpha * kappa)
            model.s0 = s0
            info.update(alpha=model.alpha, kappa=kappa, s0=s0)
    return model, info, s0


KAPPA_CRIT = 0.266     # see make_model; m = 3 and 4, tc-strain and tc-strain:LPS give 0.257-0.266
DT_FRAC_OSB = 0.41       # dt / (2/omega_max) for OSB; matches the fraction the BB/TC runs use (check_dt)


def time_step(model):
    """BB/TC: 0.7 x the Silling-Askari bound (as in the earlier runs).
    OSB and phase-1 TC variants (coupling/profile change the bound): DT_FRAC_OSB x the true critical step 2/omega_max."""
    if isinstance(model, OSBModel) or getattr(model, "omega_dt", False):
        return DT_FRAC_OSB * 2.0 / model.omega_max()
    return 0.7 * model.stable_dt()


def integrate(model, T, dt, b=None, vfix=None, snap_times=(), tip_fn=None, label=""):
    """Velocity Verlet.  vfix = (node_idx, comp, value) prescribed velocity."""
    n = model.n
    u = np.zeros((n, 2)); v = np.zeros((n, 2))
    if vfix is not None:
        v[vfix[0], vfix[1]] = vfix[2]
    a = model.accel(u, b)
    nsteps = int(np.ceil(T / dt))
    snaps, snap_t, tips = [], [], []
    snap_steps = {int(round(ts / dt)): ts for ts in snap_times}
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
        if tip_fn is not None and step % 10 == 0:
            tips.append((step * dt, *tip_fn(model.damage())))
        if step in snap_steps or step == nsteps:
            snaps.append(model.damage()); snap_t.append(step * dt)
        if step % 200 == 0:
            print(f"  [{label}] step {step}/{nsteps}  t={step * dt * 1e6:.1f} us  "
                  f"broken={int((model.mu == 0).sum())}  wall={time.time() - t0:.0f}s", flush=True)
    return u, np.array(snaps), np.array(snap_t), np.array(tips)


# ------------------------------------------------------------------ benchmarks
def branching(variant, m=4, dx=0.25e-3, T=46e-6, snap_times=(20e-6, 28e-6, 36e-6)):
    E, nu, rho, G0, sig = 72e9, 0.22, 2440.0, 135.0, 12e6
    Lx, Ly, a0 = 0.1, 0.04, 0.05
    delta = m * dx
    nx, ny = int(round(Lx / dx)), int(round(Ly / dx))
    X, _ = grid(nx, ny, dx, 0.0, -Ly / 2)
    keep = np.ones((nx, ny), bool)
    newid, I, J, beta = make_bonds(keep, dx, m)
    mu = np.ones(len(I))
    mu[cut_bonds(X, I, J, 0.0, -1.0, a0)] = 0.0
    model, minfo, s0 = make_model(variant, E, nu, G0, delta, X, I, J, beta, mu, dx * dx, rho)
    # no-fail layer (thickness delta) along the loaded edges, as in Ha & Bobaru
    edge = np.abs(X[:, 1]) > Ly / 2 - delta
    model.s0 = np.where(edge[I] | edge[J], np.inf, s0)
    b = np.zeros((len(X), 2))
    # traction applied as a body force spread over the delta-thick edge layer
    top = X[:, 1] > Ly / 2 - delta; bot = X[:, 1] < -Ly / 2 + delta
    b[top, 1] = sig / delta; b[bot, 1] = -sig / delta
    dt = time_step(model)

    def tip(dmg):                                 # right-most strongly damaged node
        sel = dmg > 0.35
        return (X[sel, 0].max(),) if sel.any() else (0.0,)

    info = dict(case="branching", variant=variant, **minfo, delta=delta,
                dx=dx, m=m, dt=dt, nodes=len(X), bonds=len(I))
    print(info, flush=True)
    u, snaps, snap_t, tips = integrate(model, T, dt, b=b, snap_times=snap_times,
                                       tip_fn=tip, label=f"branching/{variant}")
    return X, u, snaps, snap_t, tips, info


def kalthoff(variant, m=3, dx=0.5e-3, seed=0, jitter=0.15):
    E, nu, rho, G0, v0 = 190e9, 0.30, 8000.0, 22170.0, 16.5
    Lx, Ly, yn, ln, wn, T = 0.1, 0.2, 0.025, 0.05, 1.5e-3, 90e-6
    delta = m * dx
    nx, ny = int(round(Lx / dx)), int(round(Ly / dx))
    Xall, _ = grid(nx, ny, dx, 0.0, -Ly / 2)
    Xg = Xall.reshape(nx, ny, 2)
    keep = ~((Xg[..., 0] < ln) & (np.abs(np.abs(Xg[..., 1]) - yn) < wn / 2 - 1e-12))
    newid, I, J, beta = make_bonds(keep, dx, m)
    X = Xall[keep.ravel()]
    if seed:                                      # perturbed grid: same connectivity, nodes moved by up to jitter*dx
        X = X + jitter * dx * np.random.default_rng(seed).uniform(-1, 1, X.shape)
    mu = np.ones(len(I))
    for yc in (yn, -yn):
        mu[cut_bonds(X, I, J, yc, -1.0, ln)] = 0.0
    model, minfo, s0 = make_model(variant, E, nu, G0, delta, X, I, J, beta, mu, dx * dx, rho)
    model.dfac = notch_factor(keep, m, model.gprof)        # damage relative to the plate before the notches
    imp = np.where((X[:, 0] < 3 * dx) & (np.abs(X[:, 1]) < yn - wn / 2))[0]
    dt = time_step(model)

    def tip(dmg):                                 # upper crack: farthest damaged point from the tip
        sel = (dmg > 0.35) & (X[:, 1] > yn) & (X[:, 0] > ln - 2 * delta)
        if not sel.any():
            return (ln, yn)
        P = X[sel]
        k = np.argmax(np.hypot(P[:, 0] - ln, P[:, 1] - yn))
        return tuple(P[k])

    info = dict(case="kalthoff", variant=variant, dmg_ref="plate", **minfo, delta=delta,
                dx=dx, m=m, dt=dt, nodes=len(X), bonds=len(I))
    print(info, flush=True)
    u, snaps, snap_t, tips = integrate(model, T, dt, vfix=(imp, 0, v0),
                                       snap_times=(30e-6, 60e-6), tip_fn=tip,
                                       label=f"kalthoff/{variant}")
    if getattr(model, "plastic", False):
        info.update(Wp=model.Wp, alp=model.alp.astype(np.float32))
    if getattr(model, "adapt", 0.0):
        w = model.work
        info.update(work_nodes=w["nodes"] / w["calls"], work_bonds=w["bonds"] / w["calls"],
                    active=model.active.copy())
    return X, u, snaps, snap_t, tips, info


# ------------------------------------------------------------------ check
def check():
    """Linearised forces of Model vs the independent stiffness assembly in fracture_test.node_K."""
    from fracture_test import build, node_K
    import scipy.sparse as sps
    m, L, H = 3, 14, 5
    Xf, nbr, hb_bond, bonds, _ = build(m, H, 0, L)
    nn = len(Xf)
    for zeta in (-0.5, 0.0, 0.8):
        mu = np.ones(len(bonds))
        mu[::7] = 0.0                                   # some broken bonds
        N = np.array([0.5 * np.linalg.norm(Xf[nbr[i]] - Xf[i], axis=1).sum() for i in range(nn)])
        Ii, Jj, Vv = [], [], []
        for i in range(nn):
            dofs, K = node_K(i, Xf, nbr, hb_bond, mu, N, zeta)
            Ii.append(np.repeat(dofs, len(dofs))); Jj.append(np.tile(dofs, len(dofs))); Vv.append(K.ravel())
        K = sps.csr_matrix((np.concatenate(Vv), (np.concatenate(Ii), np.concatenate(Jj))), shape=(2 * nn,) * 2)
        model = Model(Xf, bonds[:, 0], bonds[:, 1], np.ones(len(bonds)), mu, 1.0, 1.0, 1.0, zeta, np.inf)
        u = 1e-7 * np.random.default_rng(0).standard_normal((nn, 2))
        f_dyn = model.accel(u).ravel()                  # rho = V = 1: force per node
        f_lin = -(K @ u.ravel())                        # total energy = 1/2 u.K u
        err = np.abs(f_dyn - f_lin).max() / np.abs(f_lin).max()
        print(f"zeta={zeta:+.1f}  max rel diff (nonlinear vs linear stiffness) = {err:.2e}")


def check_navier(nus=(0.3, 0.4286), ms=(3, 4, 6), variants=("tc", "tc:L", "tc:LP", "tc:LPS", "osb")):
    """Interior accelerations for a quadratic displacement field vs the Navier equation,
    rho a = G lap u + K2D grad div u (2D), plane-stress variants at E2D = 1, several nu2D and m.
    Also prints the interior node's homogeneous-strain isotropy ratio 2 C66 / (C11 - C12)."""
    L = 81
    X, _ = grid(L, L, 1.0, -L / 2, -L / 2)
    x, y = X[:, 0], X[:, 1]
    A = 1e-6 * np.array([[1.0, -0.6, 0.4], [0.3, 0.8, -0.5]])     # u_k = A_k0 x^2 + A_k1 x y + A_k2 y^2
    u = np.column_stack([A[k, 0] * x ** 2 + A[k, 1] * x * y + A[k, 2] * y ** 2 for k in range(2)])
    c0 = np.argmin(np.hypot(x, y))
    print(f"{'nu2D':>6s} {'m':>2s} " + " ".join(f"{v:>14s}" for v in variants) + "   (Navier error %, isotropy)")
    for nu2D in nus:
        K2, G = 1 / (2 * (1 - nu2D)), 1 / (2 * (1 + nu2D))
        lap = np.array([2 * A[k, 0] + 2 * A[k, 2] for k in range(2)])
        gdiv = np.array([2 * A[0, 0] + A[1, 1], A[0, 1] + 2 * A[1, 2]])
        exact = G * lap + K2 * gdiv
        for m in ms:
            _, I, J, beta = make_bonds(np.ones((L, L), bool), 1.0, m)
            row = []
            for v in variants:
                model, info, _ = make_model(v, 1.0, nu2D, 1.0, m * 1.0, X, I, J, beta, np.ones(len(I)), 1.0, 1.0)
                model.s0 = np.inf
                err = np.linalg.norm(model.accel(u)[c0] - exact) / np.linalg.norm(exact)
                iso = ""
                if not v.startswith("osb"):
                    Mb, _ = bulk_tensors(m, 1.0, info["profile"], info["c"])
                    Cn = 0.5 * Mb + Mb @ model.Q[c0] @ Mb
                    iso = f"/{Cn[2, 2] / (Cn[0, 0] - Cn[0, 1]):.3f}"
                row.append(f"{100 * err:6.2f}%{iso:>7s}")
            print(f"{nu2D:6.3f} {m:2d} " + " ".join(f"{r:>14s}" for r in row))


def check_G(ms=(3, 4, 6), nus=(0.22, 0.3, 0.4286)):
    """Lattice critical-state energy (crack along a grid row, 0 deg, and along a diagonal, 45 deg)
    against the continuum G0 = c delta^4 s0^2 (1 + rho2 zeta)/4 of the analytic constants."""
    print(f"{'nu2D':>6s} {'m':>2s}  {'tc lat/cont 0deg':>17s} {'45deg':>7s}   {'tc:LPS 45/0':>11s}  {'tc:LPS s0/tc s0':>15s}")
    for nu2D in nus:
        for m in ms:
            p = tc_setup("tc", 1.0, nu2D, 1.0, m, 1.0)
            cont = p["c"] * m ** 4 * (1 + RHO2 * p["zeta"]) / 4
            g0, g45 = (lattice_G(m, 1.0, p["c"], p["Qb"], "constant", a) for a in (0, 45))
            q = tc_setup("tc:LPS", 1.0, nu2D, 1.0, m, 1.0)
            h0, h45 = (lattice_G(m, 1.0, q["c"], q["Qb"], q["profile"], a) for a in (0, 45))
            print(f"{nu2D:6.3f} {m:2d}  {g0 / cont:17.4f} {g45 / cont:7.4f}   {h45 / h0:11.4f}  {q['s0'] / p['s0']:15.4f}")


def check_energy():
    """Forces = -dE/du (central differences) for every TC variant, on a small free plate with a broken bond set."""
    X, _ = grid(14, 11, 1.0, 0, 0)
    _, I, J, beta = make_bonds(np.ones((14, 11), bool), 1.0, 3)
    rng = np.random.default_rng(3)
    for v in ("tc", "tc:LP", "tc:LPS"):
        mu = (rng.random(len(I)) > 0.1).astype(float)
        model, _, _ = make_model(v, 1.0, 0.3, 1.0, 3.0, X, I, J, beta, mu, 1.0, 1.0)
        model.s0 = np.inf
        u = 1e-3 * rng.standard_normal(X.shape)
        f = model.accel(u)
        h, fd = 1e-6, np.zeros_like(u)
        for k in range(len(X)):
            for a in range(2):
                e = np.zeros_like(u); e[k, a] = h
                fd[k, a] = -(model.energy(u + e) - model.energy(u - e)) / (2 * h)
        print(f"{v:7s} max |f + dE/du| / max|f| = {np.abs(f - fd).max() / np.abs(f).max():.1e}")


def stiffness(model, nx, ny, m, eps=1e-7):
    """Sparse linearised stiffness K = -d(accel)/du (rho = V = 1) by grouped perturbations
    (nodes P apart on the (nx, ny) grid do not share any force support)."""
    import scipy.sparse as sps
    P = 4 * int(np.ceil(m + 0.5)) + 1
    ix, iy = np.divmod(np.arange(model.n), ny)
    rows, cols, vals = [], [], []
    s0 = model.s0; model.s0 = np.inf
    for cx in range(P):
        for cy in range(P):
            sel = (ix % P == cx) & (iy % P == cy)
            if not sel.any():
                continue
            kx = cx + P * np.round((ix - cx) / P).astype(int)
            ky = cy + P * np.round((iy - cy) / P).astype(int)
            k = kx * ny + ky
            for a in range(2):
                u = np.zeros((model.n, 2)); u[sel, a] = eps
                f = -model.accel(u) / eps
                nz = np.abs(f) > 1e-12 * np.abs(f).max()
                i, comp = np.nonzero(nz)
                rows.append(2 * i + comp); cols.append(2 * k[i] + a); vals.append(f[nz])
    model.s0 = s0
    n2 = 2 * model.n
    return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n2, n2))


def check_patch(nx=60, ny=30, m=3, nus=(0.3, 0.4286), variants=("tc", "tc:L", "tc:LP", "tc:LPS", "osb")):
    """Static uniaxial-stress patch test on a free-edged plate (E2D = 1): u_x = eps0 x on grip layers of
    width m at both ends, u_y free.  Continuum answer: uniform eps_xx = eps0, eps_yy = -nu eps0, reaction E eps0 W.
    Reports E_eff = (reaction / W) / eps_xx(middle), nu_eff = -eps_yy / eps_xx (least-squares fit over the
    middle third, all rows) and the RMS deviation of u from that fit near the edges (edge bulging)."""
    import scipy.sparse.linalg as spla
    X, _ = grid(nx, ny, 1.0, -nx / 2, -ny / 2)
    _, I, J, beta = make_bonds(np.ones((nx, ny), bool), 1.0, m)
    eps0 = 1e-3
    ix = np.arange(len(X)) // ny
    left, right = ix < m, ix >= nx - m
    mid = np.abs(X[:, 0]) < nx / 6
    print(f"plate {nx} x {ny}, m = {m} (delta/W = {m / ny:.2f})")
    print(f"{'nu2D':>6s} {'variant':8s} {'E_eff':>7s} {'nu_eff':>7s} {'edge dev':>9s}")
    for nu in nus:
        for v in variants:
            model, _, _ = make_model(v, 1.0, nu, 1.0, float(m), X, I, J, beta, np.ones(len(I)), 1.0, 1.0)
            K = stiffness(model, nx, ny, m)
            K = 0.5 * (K + K.T)
            pres = np.zeros(2 * len(X), bool); up = np.zeros(2 * len(X))
            g = np.where(left | right)[0]
            pres[2 * g] = True; up[2 * g] = eps0 * X[g, 0]
            k0 = np.where(left)[0][ny // 2]; pres[2 * k0 + 1] = True
            fr = ~pres
            uf = spla.spsolve(K[fr][:, fr].tocsc(), -K[fr][:, pres] @ up[pres])
            uu = up.copy(); uu[fr] = uf
            U = uu.reshape(-1, 2)
            R = K @ uu
            Fx = R[2 * np.where(right)[0]].sum()
            Am = np.column_stack([np.ones(mid.sum()), X[mid, 0], X[mid, 1]])
            cx, *_ = np.linalg.lstsq(Am, U[mid, 0], rcond=None)
            cy, *_ = np.linalg.lstsq(Am, U[mid, 1], rcond=None)
            exx, eyy = cx[1], cy[2]
            dev = np.sqrt(np.mean((U[mid, 1] - Am @ cy) ** 2 + (U[mid, 0] - Am @ cx) ** 2)) / (eps0 * ny)
            print(f"{nu:6.3f} {v:8s} {Fx / ny / exx:7.4f} {-eyy / exx:7.4f} {dev:9.2e}")


def check_dt(variants=("bb", "tc-strain", "tc-strain:LPS", "osb", "osb-strain")):
    """Critical step 2/omega_max vs the step actually used, Kalthoff-Winkler material, coarse grid."""
    dx, m = 1e-3, 3
    keep = np.ones((60, 60), bool)
    X, _ = grid(60, 60, dx, 0, 0)
    _, I, J, beta = make_bonds(keep, dx, m)
    for v in variants:
        model, info, _ = make_model(v, 190e9, 0.3, 22170.0, m * dx, X, I, J, beta, np.ones(len(I)), dx * dx, 8000.0)
        crit = 2.0 / model.omega_max()
        print(f"{v:14s} critical dt = {crit * 1e9:.1f} ns   used dt = {time_step(model) * 1e9:.1f} ns "
              f"({time_step(model) / crit:.2f} of critical)")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(); sys.exit()
    if sys.argv[1] == "check_osb":
        check_navier(); check_dt(); sys.exit()
    if sys.argv[1].startswith("check_"):                # check_navier, check_G, check_energy, check_patch, check_dt
        globals()[sys.argv[1]](); sys.exit()
    case, variant = sys.argv[1], sys.argv[2]
    kw = {}
    if len(sys.argv) > 3:
        kw["m"] = float(sys.argv[3])
    if len(sys.argv) > 4:
        kw["dx"] = float(sys.argv[4]) * 1e-3
    tag = ""
    if len(sys.argv) > 5:                         # kalthoff only: grid-jitter seed and run tag
        kw["seed"] = int(sys.argv[5])
        tag = f"_m{sys.argv[3]}_dx{sys.argv[4]}_s{sys.argv[5]}"
    fn = branching if case == "branching" else kalthoff
    X, u, snaps, snap_t, tips, info = fn(variant, **kw)
    os.makedirs("results", exist_ok=True)
    out = f"results/{case}_{variant.replace(':', '_').replace('+', '_')}{tag}.npz"
    np.savez_compressed(out, X=X, u=u, snaps=snaps, snap_t=snap_t, tips=tips, info=np.array([info], dtype=object))
    print("wrote", out)
