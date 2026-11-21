"""Driver for pdlat2.exe / pdlat3.exe (compiled lattice solver, pdlat.c): TC-BBPD and OSB-PD with any of the
phase-1 options, on regular or jittered grids, Kalthoff-Winkler or branching, 2D (plane strain/stress) or 3D.

Variants (as dyn3d.make_model): tc[:L][P][S], osb[:P]; 2D plane strain: tc-strain..., osb-strain...
  A suffix '@<nu>' sets Poisson's ratio (default: the case's value), e.g. tc-strain:LPS@0.45.
  P on OSB = influence function omega = 1 - (r/delta)^2.

Usage: python pdlat_run.py check <variant> <d> <case> [seed]          accelerations against dyn3d.py (dx = 1 mm)
       python pdlat_run.py run   <variant> <d> <case> <m> <dx_mm> [seed] [thick_mm] [T_us]
Writes results/pdlat/<case>_<variant>_d<d>_m<m>_dx<dx>[_t<thick>]_s<seed>.npz with
  X, u, snaps (model damage weights), snapsb (beta weights, comparable across profiles), snap_t, tips, info."""
import os
import subprocess
import sys
import numpy as np
import dyn3d as D3
import dyn_tcbbpd as D2

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"kalthoff": dict(id=0, E=190e9, nu=0.30, rho=8000.0, G0=22170.0, Lx=0.1, Ly=0.2, T=90e-6, snaps=(30e-6, 60e-6)),
         "branching": dict(id=1, E=72e9, nu=0.22, rho=2440.0, G0=135.0, Lx=0.1, Ly=0.04, T=46e-6,
                           snaps=(20e-6, 28e-6, 36e-6))}
# Wing cracks: uniaxial compression of a 76.2 x 152.4 mm gypsum-like plate with two open 45-degree flaws of 12.7 mm
# (Bobet & Einstein 1998 geometry, as Li et al. IJRMMS 2025 Sec. 8.4): E = 5.96 GPa, nu = 0.24, Gc = 24 N/m.
# 'wing_c': coplanar flaws, ligament 12.7 mm; 'wing_s': stepped, inner tips 12.7 mm apart along and across the flaws
# (ligament 17.96 mm).  rho is not given (quasi-static); 1500 kg/m^3 only sets the time scale.  The top platen moves
# at VLOAD (ramped over TRAMP), mass-proportional damping DAMP = 0.5 pi c_p / H damps the first axial mode by 50 %.
WING = dict(id=2, E=5.96e9, nu=0.24, rho=1500.0, G0=24.0, Lx=0.0762, Ly=0.1524, flaw=12.7e-3, angle=45.0)
VLOAD, TRAMP = float(os.environ.get("PDLAT_VLOAD", "0.4")), 100e-6
CONTACT = int(os.environ.get("PDLAT_CONTACT", "1"))   # 1 open flaws (contact on broken bonds), 2 closed flaws
WING_U = tuple(np.round(np.arange(0.45, 0.826, 0.025), 4) * 1e-3)        # 16 snapshot platen displacements (m)


def wing_time(U):
    """Time at which the platen displacement reaches U (linear ramp of the velocity over TRAMP)."""
    return U / VLOAD + TRAMP / 2


CASES["wing_c"] = dict(WING, lig=12.7e-3, step=0.0, T=wing_time(1.0e-3), snaps=tuple(wing_time(U) for U in WING_U))
CASES["wing_s"] = dict(WING, lig=12.7e-3, step=12.7e-3, T=wing_time(1.0e-3), snaps=tuple(wing_time(U) for U in WING_U))
JITTER = 0.15
EXE = os.environ.get("PDLAT_EXE", "")             # e.g. "w" for pdlat2w.exe while pdlat2.exe is busy


def wing_segments(case):
    """Flaw segments (x1, y1, x2, y2), centre of the plate at (Lx/2, 0); flaws run from upper left to lower right."""
    c = CASES[case]
    a = np.radians(c["angle"])
    t = np.array([np.cos(a), -np.sin(a)]); nrm = np.array([np.sin(a), np.cos(a)])
    C = np.array([c["Lx"] / 2, 0.0])
    segs = []
    for sg in (-1, 1):
        mid = C + sg * ((c["flaw"] + c["lig"]) / 2 * t + c["step"] / 2 * nrm)
        p, q = mid - c["flaw"] / 2 * t, mid + c["flaw"] / 2 * t
        segs.append((p[0], p[1], q[0], q[1]))
    return segs


def seg_cut(X, I, J, segs):
    """Bonds crossing any of the segments (same predicate as pdlat.c cut_seg)."""
    def orient(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    xi, xj = X[I, :2], X[J, :2]
    out = np.zeros(len(I), bool)
    for s in segs:
        p = np.broadcast_to(np.array(s[:2]), xi.shape); q = np.broadcast_to(np.array(s[2:]), xi.shape)
        out |= (np.sign(orient(p, q, xi)) * np.sign(orient(p, q, xj)) < 0) & \
               (np.sign(orient(xi, xj, p)) * np.sign(orient(xi, xj, q)) < 0)
    return out


def split_nu(variant, case):
    """'tc:LPS@0.45' -> ('tc:LPS', nu = 0.45); without '@' the case's nu."""
    v, _, nu = variant.partition("@")
    return v, float(nu) if nu else CASES[case]["nu"]


def consts(variant, d, case, m, dx):
    """Model constants from dyn3d.make_model on a small box (no geometry dependence).
    Hybrids '<tc variant>|osb' and '<tc variant>|bb' (optionally '@nu'): TC:S on the nodes whose reference family is
    truncated, OSB or BB elsewhere (pdlat.c hyb 2 / 1).  |osb: TC constants c, lam, mu of the TC variant (material
    nu) and K, G, s0 of OSB.  |bb: all constants of the TC variant at BB's Poisson's ratio (1/4 in 3D and plane
    strain, 1/3 in plane stress), with q = 0 in the bulk, i.e. BB there."""
    if "|" in variant:
        v, _, nus = variant.partition("@")
        tcv, _, bulk = v.partition("|")
        at = f"@{nus}" if nus else ""
        if bulk == "osb":
            k, info = consts(tcv + at, d, case, m, dx)
            ko, _ = consts(("osb-strain" if "-strain" in tcv else "osb") + at, d, case, m, dx)
            k.update(K=ko["K"], G=ko["G"], s0=ko["s0"], hyb=2)
        elif bulk == "bb":
            nubb = 0.25 if (d == 3 or "-strain" in tcv) else 1 / 3
            k, info = consts(f"{tcv}@{nubb!r}", d, case, m, dx)
            k["hyb"] = 1
        else:
            raise ValueError(variant)
        return k, info
    c = dict(CASES[case])
    variant, c["nu"] = split_nu(variant, case)
    keep = np.ones((2,) * d, bool)
    X = D3.grid(keep.shape, dx, (0,) * d)
    _, I, J, b = D3.make_bonds(keep, dx, m)
    _, info, s0 = D3.make_model(variant, c["E"], c["nu"], c["G0"], m, dx, X, I, J, b, np.ones(len(I)), c["rho"])
    base, _, opts = variant.partition(":")
    lam, mu, _, _ = D3.lame(c["E"], c["nu"], d, base)
    opts = set(opts.upper())
    return dict(model=1 if base.startswith("osb") else 0, prof=int("P" in opts), surf=int("S" in opts and not base.startswith("osb")),
                c=info.get("c", 0.0), zeta=info.get("zeta", 0.0), s0=float(s0), lam=lam, mu=mu,
                K=info.get("K", 0.0), G=info.get("G", 0.0), rho=c["rho"]), info


def geometry(d, case, m, dx, thick, seed):
    """Lattice, kept nodes, jittered positions (as dyn_tcbbpd.kalthoff / dyn3d)."""
    c = CASES[case]
    shape = (int(round(c["Lx"] / dx)), int(round(c["Ly"] / dx))) + ((max(1, int(round(thick / dx))),) if d == 3 else ())
    Xall = D3.grid(shape, dx, (0.0, -c["Ly"] / 2) + ((0.0,) if d == 3 else ()))
    if case == "kalthoff":
        Xg = Xall.reshape(*shape, d)
        eps = 1e-12 if d == 3 else -1e-12                   # dyn3d / dyn_tcbbpd notch tests
        keep = ~((Xg[..., 0] < 0.05) & (np.abs(np.abs(Xg[..., 1]) - 0.025) < 0.75e-3 + eps))
    else:
        keep = np.ones(shape, bool)
    X = Xall[keep.ravel()]
    jit = JITTER * dx * np.random.default_rng(seed).uniform(-1, 1, X.shape) if seed else None
    return shape, keep, X, jit


def params(variant, d, case, m, dx, thick, seed, tag, extra=None):
    k, _ = consts(variant, d, case, m, dx)
    shape, keep, X, jit = geometry(d, case, m, dx, thick, seed)
    c = CASES[case]
    P = dict(case=c["id"], model=k["model"], prof=k["prof"], surf=k["surf"], m=m, dx=dx, nx=shape[0], ny=shape[1],
             nz=shape[2] if d == 3 else 1, c=k["c"], zeta=k["zeta"], s0=k["s0"], lam=k["lam"], mu=k["mu"], K=k["K"],
             G=k["G"], rho=k["rho"], dt=0.0, dtfrac=D3.DT_FRAC, T=c["T"], notch_eps=1e-12 if d == 3 else -1e-12,
             sig=12e6, nsnap=len(c["snaps"]), out=tag + ".bin", jitfile="-", hyb=k.get("hyb", 0))
    for i, t in enumerate(c["snaps"]):
        P[f"snap{i}"] = t
    if c["id"] == 2:
        base, _, opts = split_nu(variant, case)[0].partition(":")
        ktc, _ = consts("tc" + ("-strain" if base.endswith("strain") else ""), d, case, m, dx)
        cp = np.sqrt(c["E"] / c["rho"])
        P.update(contact=CONTACT, cc=ktc["c"], damp=0.5 * np.pi * cp / c["Ly"], vload=VLOAD, tramp=TRAMP)
        for i, s in enumerate(wing_segments(case)):
            P[f"seg{i}"] = ",".join(repr(float(v)) for v in s)
    if jit is not None:
        jit.astype(np.float64).tofile(tag + "_jit.bin")
        P["jitfile"] = tag + "_jit.bin"
    P.update(extra or {})
    with open(tag + ".par", "w") as f:
        for key, v in P.items():
            f.write(f"{key} {repr(float(v)) if isinstance(v, (float, np.floating)) else v}\n")
    return P, k, X, jit


def check(variant, d, case, seed=0, dx=1e-3, thick=3e-3, m=3):
    """Python (dyn3d) and C accelerations at a random displacement, no breaking."""
    c = dict(CASES[case])
    vmod, c["nu"] = split_nu(variant, case)
    shape, keep, X, jit = geometry(d, case, m, dx, thick, seed)
    _, I, J, beta = D3.make_bonds(keep, dx, m)
    Xj = X + jit if jit is not None else X
    mu = np.ones(len(I), np.float32)
    if case.startswith("wing"):
        mu[seg_cut(Xj, I, J, wing_segments(case))] = 0.0
    else:
        for yc in ((0.025, -0.025) if case == "kalthoff" else (0.0,)):
            mu[D2.cut_bonds(Xj, I, J, yc, -1.0, 0.05)] = 0.0
    model, _, _ = D3.make_model(vmod, c["E"], c["nu"], c["G0"], m, dx, Xj, I, J, beta, mu, c["rho"])
    model.s0 = np.inf
    u = 1e-4 * dx * np.random.default_rng(7).standard_normal(Xj.shape)
    a_py = model.accel(u)
    os.makedirs("results/pdlat", exist_ok=True)
    tag = "results/pdlat/_check"
    P, _, _, _ = params(variant, d, case, m, dx, thick, seed, tag,
                        extra=dict(check=1, ufile=tag + "_u.bin", afile=tag + "_a.bin"))
    u.astype(np.float64).tofile(tag + "_u.bin")
    r = subprocess.run([os.path.join(HERE, f"pdlat{d}{EXE}.exe"), tag + ".par"], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    a_c = np.fromfile(tag + "_a.bin").reshape(-1, d)
    for f in ("_u.bin", "_a.bin", ".par", "_jit.bin"):
        if os.path.exists(tag + f):
            os.remove(tag + f)
    err = np.abs(a_c - a_py).max() / np.abs(a_py).max()
    print(f"CHECK {variant:16s} d={d} {case:9s} seed {seed}: nodes {len(X)}, bonds {len(I)} (pre-cut {(mu == 0).sum()}): "
          f"max|a_C - a_py|/max|a_py| = {err:.1e}", flush=True)
    return err


def hybrid_energy(Xj, I, J, beta, mu, u, k, V, d):
    """Total energy sum_i V W_i of the hybrid (nonlinear stretches), coded independently of pdlat.c from the node
    energies:  TC:S  1/4 sum c beta r V s^2 + 1/2 S.Q S;  BB  1/4 sum c beta r V s^2;
    OSB  K th^2/2 + (aG/2m) sum beta V e^2 - (aG/2d^2) th^2  (a = 8 in 2D, 15 in 3D; the exact potential of the
    LPS forces with the reference m kept fixed).  Reference sums (M, m) include pre-cut bonds."""
    n = len(Xj); NS = d * (d + 1) // 2
    xi = Xj[J] - Xj[I]; r = np.linalg.norm(xi, axis=1); nb = xi / r[:, None]
    dv = xi + u[J] - u[I]; l = np.linalg.norm(dv, axis=1); s = (l - r) / r; e = l - r
    if d == 2:
        ph = np.column_stack([nb[:, 0] ** 2, nb[:, 1] ** 2, np.sqrt(2) * nb[:, 0] * nb[:, 1]])
    else:
        ph = np.column_stack([nb[:, 0] ** 2, nb[:, 1] ** 2, nb[:, 2] ** 2, np.sqrt(2) * nb[:, 1] * nb[:, 2],
                              np.sqrt(2) * nb[:, 0] * nb[:, 2], np.sqrt(2) * nb[:, 0] * nb[:, 1]])
    cnt = np.bincount(I, minlength=n) + np.bincount(J, minlength=n)
    trunc = cnt < k["nfam"]                                       # fewer bonds than the full lattice family
    ty = np.where(trunc, 0, k["hyb"])
    w = k["c"] * beta * r * V                                     # c beta g r V (g = 1)
    alive = mu > 0
    Wn = np.zeros(n)
    pair = 0.25 * w * s * s * alive
    Wn += np.where(ty != 2, np.bincount(I, pair, n) + np.bincount(J, pair, n), 0.0)
    # TC:S nodes
    C = np.full((NS, NS), 0.0); C[:d, :d] = k["lam"]; C += 2 * k["mu"] * np.eye(NS)
    M = np.zeros((n, NS, NS)); S = np.zeros((n, NS))
    for a in range(NS):
        S[:, a] = np.bincount(I, w * s * ph[:, a] * alive, n) + np.bincount(J, w * s * ph[:, a] * alive, n)
        for b in range(NS):
            v = w * ph[:, a] * ph[:, b]
            M[:, a, b] = np.bincount(I, v, n) + np.bincount(J, v, n)
    tc = ty == 0
    Mi = np.linalg.inv(M[tc]); Q = Mi @ (C[None] - 0.5 * M[tc]) @ Mi
    Wn[tc] += 0.5 * np.einsum("ia,iab,ib->i", S[tc], Q, S[tc])
    # OSB nodes
    os_ = ty == 2
    if os_.any():
        a8 = 8.0 if d == 2 else 15.0
        mref = np.bincount(I, beta * r * r * V, n) + np.bincount(J, beta * r * r * V, n)
        th = d / mref * (np.bincount(I, beta * r * e * V * alive, n) + np.bincount(J, beta * r * e * V * alive, n))
        se2 = np.bincount(I, beta * V * e * e * alive, n) + np.bincount(J, beta * V * e * e * alive, n)
        Wo = 0.5 * k["K"] * th ** 2 + a8 * k["G"] / (2 * mref) * se2 - a8 * k["G"] / (2 * d * d) * th ** 2
        Wn[os_] = Wo[os_]
    return V * Wn.sum(), trunc


def hybrid_check(variant, d, case, dx=2e-3, thick=14e-3, m=3, ndof=24):
    """pdlat.c hybrid forces against central differences of hybrid_energy (no breaking, regular grid)."""
    c = dict(CASES[case])
    shape, keep, X, _ = geometry(d, case, m, dx, thick, 0)
    _, I, J, beta = D3.make_bonds(keep, dx, m)
    mu = np.ones(len(I))
    for yc in ((0.025, -0.025) if case == "kalthoff" else (0.0,)):
        mu[D2.cut_bonds(X, I, J, yc, -1.0, 0.05)] = 0.0
    k, _ = consts(variant, d, case, m, dx)
    k["nfam"] = len(D3.family_offsets(m, d)[0])
    V = dx ** d
    u = 1e-4 * dx * np.random.default_rng(7).standard_normal(X.shape)
    tag = "results/pdlat/_hcheck"
    params(variant, d, case, m, dx, thick, 0, tag, extra=dict(check=1, ufile=tag + "_u.bin", afile=tag + "_a.bin"))
    u.astype(np.float64).tofile(tag + "_u.bin")
    r = subprocess.run([os.path.join(HERE, f"pdlat{d}{EXE}.exe"), tag + ".par"], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    a_c = np.fromfile(tag + "_a.bin").reshape(-1, d)
    for f in ("_u.bin", "_a.bin", ".par"):
        if os.path.exists(tag + f):
            os.remove(tag + f)
    E0, trunc = hybrid_energy(X, I, J, beta.astype(float), mu, u, k, V, d)
    rng = np.random.default_rng(3)
    # half the DOFs on layer nodes, half in the bulk, plus nodes next to the layer edge
    nodes = np.concatenate([rng.choice(np.flatnonzero(trunc), ndof // 2), rng.choice(np.flatnonzero(~trunc), ndof // 2)])
    h = 1e-3 * 1e-4 * dx
    errs = []
    for i in nodes:
        cpt = rng.integers(d)
        up, um = u.copy(), u.copy(); up[i, cpt] += h; um[i, cpt] -= h
        f_fd = -(hybrid_energy(X, I, J, beta.astype(float), mu, up, k, V, d)[0]
                 - hybrid_energy(X, I, J, beta.astype(float), mu, um, k, V, d)[0]) / (2 * h)
        f_c = k["rho"] * V * a_c[i, cpt]
        errs.append(abs(f_c - f_fd) / max(abs(f_fd), 1e-300))
    scale = np.abs(k["rho"] * V * a_c).max()
    print(f"HCHECK {variant:18s} d={d} {case}: nodes {len(X)}, layer {trunc.sum()}, hyb {k['hyb']}: "
          f"max rel. force error (FD of energy vs C) {max(errs):.1e}, median {np.median(errs):.1e} (force scale {scale:.2e})", flush=True)
    return max(errs)


def run(variant, d, case, m, dx, seed=0, thick=9e-3, T=None):
    os.makedirs("results/pdlat", exist_ok=True)
    tag = f"results/pdlat/{case}_{variant.replace(':', '_').replace('|', '_in_').replace('@', '_nu')}_d{d}_m{m:g}_dx{dx * 1e3:g}" + \
          (f"_t{thick * 1e3:g}" if d == 3 else "") + ("_closed" if case.startswith("wing") and CONTACT == 2 else "") + (f"_v{VLOAD:g}" if case.startswith("wing") and VLOAD != 0.4 else "") + f"_s{seed}"
    extra = {"T": T} if T else None
    P, k, X, jit = params(variant, d, case, m, dx, thick, seed, tag, extra)
    print({"variant": variant, "d": d, "case": case, "m": m, "dx": dx, "seed": seed, **k}, flush=True)
    r = subprocess.run([os.path.join(HERE, f"pdlat{d}{EXE}.exe"), tag + ".par"])
    if r.returncode:
        sys.exit(r.returncode)
    with open(tag + ".bin", "rb") as f:
        n = int(np.fromfile(f, np.int64, 1)[0]); dd = int(np.fromfile(f, np.int32, 1)[0]); ns = int(np.fromfile(f, np.int32, 1)[0])
        snap_t = np.fromfile(f, np.float64, ns); dt = float(np.fromfile(f, np.float64, 1)[0])
        Xo = np.fromfile(f, np.float32, dd * n).reshape(n, dd); u = np.fromfile(f, np.float32, dd * n).reshape(n, dd)
        snaps = np.fromfile(f, np.float32, ns * n).reshape(ns, n); snapsb = np.fromfile(f, np.float32, ns * n).reshape(ns, n)
        broken = int(np.fromfile(f, np.int64, 1)[0]); nt = int(np.fromfile(f, np.int32, 1)[0])
        tips = np.fromfile(f, np.float64, 2 * nt).reshape(nt, 2)
    info = dict(case=case, variant=variant, nu=split_nu(variant, case)[1], solver="pdlat.c", dmg_ref="plate", d=d, m=m, dx=dx, delta=m * dx, seed=seed, jitter=JITTER if seed else 0.0,
                thick=(P["nz"] * dx if d == 3 else None), dt=dt, nodes=n, broken=broken, **k)
    np.savez_compressed(tag + ".npz", X=Xo, u=u, snaps=snaps, snapsb=snapsb, snap_t=snap_t, tips=tips,
                        info=np.array([info], dtype=object))
    for f in (".bin", "_jit.bin"):
        if os.path.exists(tag + f):
            os.remove(tag + f)
    print("wrote", tag + ".npz", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "check":
        check(a[1], int(a[2]), a[3], int(a[4]) if len(a) > 4 else 0)
    elif a[0] == "hcheck":
        hybrid_check(a[1], int(a[2]), a[3])
    else:
        run(a[1], int(a[2]), a[3], float(a[4]), float(a[5]) * 1e-3, int(a[6]) if len(a) > 6 else 0,
            float(a[7]) * 1e-3 if len(a) > 7 else 9e-3, float(a[8]) * 1e-6 if len(a) > 8 else None)
