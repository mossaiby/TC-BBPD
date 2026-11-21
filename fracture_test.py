"""
Quasi-static fracture check of the TC-BBPD critical-stretch calibration (2D, linearised).

Set-up: a long strip with a pre-crack on its mid-plane y = 0.  The top and bottom
grip layers (thickness delta) get u = (0, +-Delta) (fixed grips).  The model is solved
by direct equilibrium for the current set of intact bonds.  Bonds break one at a time
(the most over-stretched first) when s >= s0, re-solving after every break at fixed
Delta.  The load is raised only when no bond is critical.

Under fixed grips the external work is zero during a break, so the drop of stored
energy at a break is exactly the energy dissipated.  In steady growth the slope
dD/da is the measured fracture energy G_meas.  It is compared with
  * G0_cont = c t delta^4 s0^2 (1 + rho2 zeta) / 4    (continuum calibration, §6)
  * G0_lat  = the same critical-state integral done on this lattice (verify_damage.py)
If the calibration captures the zeta-dependence, G_meas / G0 is independent of zeta.

Usage:  python fracture_test.py [m] [zeta ...] [--cross-only]
  --cross-only  only bonds crossing y = 0 may break (prescribed crack path).

Units: c = t = h = s0 = 1, delta = m h.
"""
import sys
import time
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from verify_damage import lattice_G, RHO2


def build(m, H, G, L):
    """Lattice x = 0..L-1, rows y = j + 1/2 for j = -(H+G)..(H+G)-1.  Grip rows: |y| > H."""
    R = int(np.ceil(m))
    ys = np.arange(-(H + G), H + G) + 0.5
    X, Y = np.meshgrid(np.arange(L, dtype=float), ys, indexing="ij")
    X = np.column_stack([X.ravel(), Y.ravel()])
    nn = len(X)
    idx = -np.ones((L, len(ys)), int)
    idx.ravel()[:] = np.arange(nn)
    rng = np.arange(-R, R + 1)
    offs = np.array([(a, b) for a in rng for b in rng if 0 < a * a + b * b <= m * m + 1e-9])
    ii, jj = np.divmod(np.arange(nn), len(ys))
    # half-bond lists
    nbr, hb_bond = [], []
    bond_of = {}
    bonds = []
    for i in range(nn):
        lst, bl = [], []
        for o in offs:
            a, b = ii[i] + o[0], jj[i] + o[1]
            if 0 <= a < L and 0 <= b < len(ys):
                j = idx[a, b]
                key = (min(i, j), max(i, j))
                if key not in bond_of:
                    bond_of[key] = len(bonds)
                    bonds.append(key)
                lst.append(j)
                bl.append(bond_of[key])
        nbr.append(np.array(lst))
        hb_bond.append(np.array(bl))
    return X, nbr, hb_bond, np.array(bonds), offs


def node_K(i, X, nbr, hb_bond, mu, N, zeta, c=1.0):
    """Local stiffness of node i's energy: dofs [u_i, u_j1, u_j2, ...] (2 each)."""
    J = nbr[i]
    xi = X[J] - X[i]
    r = np.linalg.norm(xi, axis=1)
    n = xi / r[:, None]
    w = c * r * 1.0 * mu[hb_bond[i]]                  # V = 1
    k = len(J)
    Bm = np.zeros((k, 2 * (k + 1)))
    Bm[:, 0:2] = -n / r[:, None]
    for q in range(k):
        Bm[q, 2 + 2 * q: 4 + 2 * q] = n[q] / r[q]
    K = 0.5 * (Bm.T * w) @ Bm
    if zeta != 0.0:
        g0 = w @ Bm
        gxx = (w * n[:, 0] ** 2) @ Bm
        gxy = (w * n[:, 0] * n[:, 1]) @ Bm
        gyy = (w * n[:, 1] ** 2) @ Bm
        K += zeta / (2 * N[i]) * (np.outer(g0, g0) - np.outer(gxx, gxx)
                                  - 2 * np.outer(gxy, gxy) - np.outer(gyy, gyy))
    dofs = np.concatenate([[2 * i, 2 * i + 1], np.column_stack([2 * J, 2 * J + 1]).ravel()])
    return dofs, K


def run(zeta, m=3, H=10, L=120, a0=15, window=(30, 55), a_stop=80, refactor=60, verbose=True,
        cross_only=False, grips="fixed"):
    """grips: 'fixed' (u = (0, +-Delta) on grip layers) or 'sliding' (u_y = +-Delta, u_x free;
    one grip node keeps u_x = 0 to remove the rigid translation).  Sliding grips remove the
    lateral constraint and with it the T-stress sigma_xx ~ nu2D sigma_yy that fixed grips induce."""
    G = int(np.ceil(m))
    X, nbr, hb_bond, bonds, offs = build(m, H, G, L)
    nn = len(X)
    nb = len(bonds)
    mu = np.ones(nb)
    N = np.array([0.5 * np.linalg.norm(X[nbr[i]] - X[i], axis=1).sum() for i in range(nn)])

    # bond geometry (reference, linearised stretch s = n.(u_j-u_i)/r)
    d = X[bonds[:, 1]] - X[bonds[:, 0]]
    rb = np.linalg.norm(d, axis=1)
    nbv = d / rb[:, None]
    rows = np.repeat(np.arange(nb), 4)
    cols = np.column_stack([2 * bonds[:, 0], 2 * bonds[:, 0] + 1, 2 * bonds[:, 1], 2 * bonds[:, 1] + 1]).ravel()
    vals = np.column_stack([-nbv / rb[:, None], nbv / rb[:, None]]).ravel()
    Bs = sps.csr_matrix((vals, (rows, cols)), shape=(nb, 2 * nn))

    crossing = np.sign(X[bonds[:, 0], 1]) != np.sign(X[bonds[:, 1], 1])
    xmid = 0.5 * (X[bonds[:, 0], 0] + X[bonds[:, 1], 0])
    ncross = sum(o[1] for o in offs if o[1] > 0)              # crossing bonds per unit length
    mu[crossing & (xmid < a0)] = 0.0                          # pre-crack
    # no-fail zone: bonds with an end within delta of the grips never break
    nofail = (np.abs(X[bonds[:, 0], 1]) > H - m) | (np.abs(X[bonds[:, 1], 1]) > H - m)
    if cross_only:
        nofail |= ~crossing
    ymax_off = 0.0

    # assemble
    I, Jc, V = [], [], []
    for i in range(nn):
        dofs, K = node_K(i, X, nbr, hb_bond, mu, N, zeta)
        I.append(np.repeat(dofs, len(dofs)))
        Jc.append(np.tile(dofs, len(dofs)))
        V.append(K.ravel())
    K = sps.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(Jc))), shape=(2 * nn, 2 * nn))

    grip = np.abs(X[:, 1]) > H
    up = np.zeros(2 * nn)
    up[2 * np.where(grip)[0] + 1] = np.sign(X[grip, 1])        # unit Delta
    pres = np.zeros(2 * nn, bool)
    if grips == "fixed":
        pres[2 * np.where(grip)[0]] = True
    else:
        pres[2 * np.where(grip)[0][0]] = True
    pres[2 * np.where(grip)[0] + 1] = True
    free = np.where(~pres)[0]
    fmap = -np.ones(2 * nn, int)
    fmap[free] = np.arange(len(free))
    Kff = K[free][:, free].tocsr()
    rhs = -(K[free][:, pres] @ up[pres])

    lu = spla.splu(Kff.tocsc())
    since = 0
    uf = lu.solve(rhs)

    def full(uf_):
        u = up.copy()
        u[free] = uf_
        return u

    def energy_unit(uf_):          # stored energy at Delta = 1, up to a constant
        return -0.5 * uf_ @ rhs

    Delta = 0.0
    a_hist, D_hist, Delta_hist = [], [], []
    D = 0.0
    D_off = 0.0
    Doff_hist = []
    stop = "no critical bond"
    off_plane = 0
    t0 = time.time()
    nbreak = 0
    while True:
        s = Bs @ full(uf)
        s_act = np.where((mu > 0) & ~nofail, s, -np.inf)
        k = int(np.argmax(s_act))
        if s_act[k] <= 0:
            break
        need = 1.0 / s_act[k]                                  # Delta at which bond k reaches s0 = 1
        if need > Delta:
            Delta = need
        # break bond k at fixed Delta
        E_before = Delta ** 2 * energy_unit(uf)
        i, j = bonds[k]
        old = [node_K(p, X, nbr, hb_bond, mu, N, zeta) for p in (i, j)]
        mu[k] = 0.0
        new = [node_K(p, X, nbr, hb_bond, mu, N, zeta) for p in (i, j)]
        dI, dJ, dV = [], [], []
        for (dofs, Ko), (_, Kn) in zip(old, new):
            f = fmap[dofs]
            ok = f >= 0
            if (~ok).any():
                raise RuntimeError("break touched a grip dof")
            dI.append(np.repeat(f, len(f)))
            dJ.append(np.tile(f, len(f)))
            dV.append((Kn - Ko).ravel())
        Kff = (Kff + sps.csr_matrix((np.concatenate(dV), (np.concatenate(dI), np.concatenate(dJ))),
                                    shape=Kff.shape)).tocsr()
        since += 1
        if since >= refactor:
            lu = spla.splu(Kff.tocsc())
            since = 0
            uf = lu.solve(rhs)
        else:
            M = spla.LinearOperator(Kff.shape, lu.solve)
            uf, info = spla.cg(Kff, rhs, x0=uf, M=M, rtol=1e-13, maxiter=500)
            if info != 0:
                lu = spla.splu(Kff.tocsc())
                since = 0
                uf = lu.solve(rhs)
        E_after = Delta ** 2 * energy_unit(uf)
        D += E_before - E_after
        nbreak += 1
        if not crossing[k]:
            D_off += E_before - E_after
            off_plane += 1
            ymax_off = max(ymax_off, np.abs(X[bonds[k], 1]).max())
        a = (mu[crossing] == 0).sum() / ncross
        a_hist.append(a)
        D_hist.append(D)
        Delta_hist.append(Delta)
        Doff_hist.append(D_off)
        if a >= a_stop:
            stop = "a_stop"
            break
        if Delta > 2 * Delta_hist[0]:
            stop = f"Delta doubled at a={a:.1f}"
            break
        if verbose and nbreak % 200 == 0:
            print(f"   zeta={zeta:+.2f} breaks={nbreak} a={a:.1f} Delta={Delta:.4f} "
                  f"t={time.time() - t0:.0f}s", flush=True)
    a_hist, D_hist, Delta_hist, Doff_hist = map(np.array, (a_hist, D_hist, Delta_hist, Doff_hist))
    sel = (a_hist >= window[0]) & (a_hist <= window[1])
    if sel.sum() < 10:
        raise RuntimeError(f"zeta={zeta}: fit window not reached ({stop}); a_max={a_hist.max():.1f}, "
                           f"Delta first/last={Delta_hist[0]:.4f}/{Delta_hist[-1]:.4f}, breaks={nbreak}")
    Gm = np.polyfit(a_hist[sel], D_hist[sel], 1)[0]
    Goff = np.polyfit(a_hist[sel], Doff_hist[sel], 1)[0]
    return dict(G=Gm, Goff=Goff, stop=stop, breaks=nbreak, off=off_plane, ymax_off=ymax_off, Delta=np.median(Delta_hist[sel]),
                Dmin=Delta_hist[sel].min(), Dmax=Delta_hist[sel].max())


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cross_only = "--cross-only" in sys.argv
    grips = "sliding" if "--sliding" in sys.argv else "fixed"
    Hs = [a for a in sys.argv[1:] if a.startswith("--H=")]
    H = int(Hs[0][4:]) if Hs else 10
    m = float(args[0]) if args else 3
    zetas = [float(z) for z in args[1:]] or [-0.5, 0.0, 0.5, 1.0, 1.5]
    out = []
    for z in zetas:
        try:
            r = run(z, m=m, H=H, cross_only=cross_only, verbose=False, grips=grips)
        except RuntimeError as e:
            print("FAILED:", e, flush=True)
            continue
        Gc = m ** 4 * (1 + RHO2 * z) / 4
        Gl = lattice_G(2, m, z)[0]
        out.append((z, r, Gc, Gl))
        print(f"zeta={z:+.2f}  G_meas={r['G']:.3f}  G0_cont={Gc:.3f}  G0_lat={Gl:.3f}  "
              f"G/G0_cont={r['G'] / Gc:.4f}  G/G0_lat={r['G'] / Gl:.4f}  off-share={r['Goff'] / r['G']:.3f}  breaks={r['breaks']} "
              f"off-plane={r['off']} (max |y| {r['ymax_off']:.1f})  Delta_c in [{r['Dmin']:.4f},{r['Dmax']:.4f}]", flush=True)
