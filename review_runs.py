"""Static runs added in revision (2D plane stress or plane strain, linearised stretch, E = 1).

ritter   Ritter et al. (2022) bond-direction correction on the periodic strip and on the plate with a hole.
         A half-bond of node p in direction e gets phi_p(e) = int_0^delta g xi^2 dxi / int_0^d g xi^2 dxi
         (= (delta/d)^3 for g = 1), d = min(distance from x_p to the free surface along e, delta); the bond factor
         in the pair energy is (phi_i + phi_j)/2.  BB, nu = 1/3, constant profile.
nu49     nearly incompressible plane strain, nu = 0.49 (plane-stress nu' = nu/(1 - nu) = 0.961, E' = E/(1 - nu^2)):
         strip and hole, TC:S, OSB, OSB+TC:S.
cloud    plate with a hole on irregular point clouds: one node uniformly at random in each cell, volumes from a
         fine-grid Voronoi estimate; displacement error, and nodal energy under homogeneous strain.
ortho    periodic strip with an orthotropic C (E2/E1 = 0.1, fibre angle 0, 30, 60, 90 deg): uniaxial stress along x,
         TC:S only (no other model has a free anisotropic C).
cond     condition numbers of M_i: 2D and 3D boxes, by node class, the irregular cloud and a 0.15 dx jittered grid.
Usage: python review_runs.py ritter | nu49 | cloud | ortho | cond | all
"""
import math
import os
import sys
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

import hybrid as HY

os.makedirs("results/review", exist_ok=True)
SQ2 = math.sqrt(2.0)


# ------------------------------------------------------------------------------------------------ Ritter et al.
def ritter_phi(d_ray, delta, profile="constant"):
    t = np.minimum(d_ray, delta) / delta
    if profile == "constant":
        return t ** -3.0
    F = lambda x: x ** 3 / 3 - x ** 5 / 5                        # int g q^2 dq for g = 1 - q^2
    return F(1.0) / F(t)


def strip_ray(g):
    """Distance from each bond end along the bond to the strip surfaces y = 0, H: (from I along +xi, from J along -xi)."""
    I, J = g.bonds.T; e = g.xi / np.linalg.norm(g.xi, axis=1)[:, None]
    def dist(y, ey):
        with np.errstate(divide="ignore"):
            return np.where(ey > 1e-12, (g.H - y) / ey, np.where(ey < -1e-12, y / -ey, np.inf))
    return dist(g.X[I, 1], e[:, 1]), dist(g.X[J, 1], -e[:, 1])


def circle_ray(P, e, a):
    """Distance from P along unit e to the circle |x| = a (P outside), inf if the ray misses it."""
    pe = np.einsum("ij,ij->i", P, e); disc = pe ** 2 - (np.einsum("ij,ij->i", P, P) - a * a)
    hit = (pe < 0) & (disc > 0)
    out = np.full(len(P), np.inf)
    out[hit] = -pe[hit] - np.sqrt(disc[hit])
    return out


def hole_ray(g):
    I, J = g.bonds.T; e = g.xi / np.linalg.norm(g.xi, axis=1)[:, None]
    return circle_ray(g.X[I], e, g.a), circle_ray(g.X[J], -e, g.a)


def ritter_factor(g, rays, profile="constant", delta=None):
    delta = g.m * g.dx if delta is None else delta
    di, dj = rays(g)
    return 0.5 * (ritter_phi(di, delta, profile) + ritter_phi(dj, delta, profile))


def ritter():
    out = open("results/review/ritter.csv", "w")
    out.write("problem,case,n,model,err1,err2\n")
    m, H = 4.0, 1.0
    print("Periodic strip, nu = 1/3, m = 4: stiffness error [%] (tension, bending), Poisson contraction [%]")
    for n in (25, 50, 100, 200):
        dx = H / n; gp = HY.strip_grid(H, dx, m, pv=False); gq = HY.strip_grid(H, dx, m, pv=True)
        cP = 9 / (math.pi * gp.delta ** 3); cL, _ = HY.lattice_c(1 / 3, m, dx, pv=True)
        runs = [("BB", gp, "BB", cP, None), ("BB+Ritter", gp, "BB", cP, ritter_factor(gp, strip_ray, delta=gp.delta)),
                ("BB:L", gq, "BB", cL, None), ("BB:L+Ritter", gq, "BB", cL, ritter_factor(gq, strip_ray)),
                ("TC:S", gp, "TC:S", cP, None), ("BB:L+TC:S", gq, "TC|BB", cL, None)]
        for name, g, base, c, fac in runs:
            kt, ct, _, _ = HY.solve_strip(g, "tension", base, 1 / 3, c, fac)
            kb, _, _, _ = HY.solve_strip(g, "bending", base, 1 / 3, c, fac)
            out.write(f"strip,tension_bending,{n},{name},{kt:.6e},{kb:.6e}\nstrip,contraction,{n},{name},{ct:.6e},nan\n")
            print(f"  n={n:4d} {name:12s} tension {kt * 100:+8.4f}  bending {kb * 100:+8.4f}  contraction {ct * 100:+7.3f}", flush=True)
    print("Plate with a hole, nu = 1/3, m = 4: relative L2 displacement error [%], hoop stress at the edge node")
    for n in (10, 20, 30):
        dx = 1.0 / n; gp = HY.hole_grid(1.0, 4.0, dx, m, pv=False); gq = HY.hole_grid(1.0, 4.0, dx, m, pv=True)
        cP = 9 / (math.pi * gp.delta ** 3); cL, _ = HY.lattice_c(1 / 3, m, dx, pv=True)
        lig = (np.abs(gq.X[:, 0]) < dx) & (gq.X[:, 0] > 0) & (gq.X[:, 1] > 0) & ~gq.fixed
        edge = np.flatnonzero(lig)[np.argmin(gq.X[lig, 1])]
        runs = [("BB", gp, "BB", cP, None), ("BB+Ritter", gp, "BB", cP, ritter_factor(gp, hole_ray, delta=gp.delta)),
                ("BB:L", gq, "BB", cL, None), ("BB:L+Ritter", gq, "BB", cL, ritter_factor(gq, hole_ray)),
                ("TC:S", gq, "TC:S", cL, None)]
        for name, g, base, c, fac in runs:
            err, st, _, _, _ = HY.solve_hole(g, base, 1 / 3, c, fac)
            out.write(f"hole,u_hoop,{n},{name},{err:.6e},{st[edge]:.6f}\n"); out.flush()
            print(f"  a/dx={n:3d} {name:12s} u error {err * 100:7.3f}%  hoop at edge {st[edge]:.4f}", flush=True)


# ------------------------------------------------------------------------------------------------ nu = 0.49
def c_from_mu(nu, m, dx):
    """Penalty weight scaled with the shear modulus: the lattice BB micromodulus whose shear modulus is mu (E = 1)."""
    c13, _ = HY.lattice_c(1 / 3, m, dx, pv=True)
    return c13 * (1 / (2 * (1 + nu))) / (3 / 8)


def nu49():
    """Nearly incompressible plane strain.  c only weights the non-affine penalty of the corrected nodes; the L
    calibration ties it to C11, which grows without bound as nu -> 1/2, while c_mu scales it with the shear modulus."""
    nu = 0.49; nu2 = nu / (1 - nu); m = 4.0
    out = open("results/review/nu49.csv", "w")
    out.write("problem,n,model,err1,err2,err3\n")
    print(f"Plane strain nu = {nu} (plane-stress nu' = {nu2:.4f}); strip errors [%] and hole displacement error [%]")
    runs = (("OSB", "OSB", "L"), ("OSB+TC:S", "TC|OSB", "L"), ("OSB+TC:S mu", "TC|OSB", "mu"),
            ("TC:S", "TC:S", "L"), ("TC:S mu", "TC:S", "mu"))
    for n in (25, 50, 100, 200):
        g = HY.strip_grid(1.0, 1.0 / n, m, pv=True); cL, z = HY.lattice_c(nu2, m, g.dx, pv=True); cm = c_from_mu(nu2, m, g.dx)
        for name, mod, cal in runs:
            c = cL if cal == "L" else cm
            kt, ct, _, _ = HY.solve_strip(g, "tension", mod, nu2, c)
            kb, _, _, _ = HY.solve_strip(g, "bending", mod, nu2, c)
            out.write(f"strip,{n},{name},{kt:.6e},{kb:.6e},{ct:.6e}\n"); out.flush()
            print(f"  strip n={n:4d} {name:12s} tension {kt * 100:+8.4f}  bending {kb * 100:+8.4f}  contraction {ct * 100:+7.3f}",
                  flush=True)
    for n in (10, 20, 30):
        g = HY.hole_grid(1.0, 4.0, 1.0 / n, m, pv=True); cL, _ = HY.lattice_c(nu2, m, g.dx, pv=True); cm = c_from_mu(nu2, m, g.dx)
        for name, mod, cal in runs:
            err, _, _, _, _ = HY.solve_hole(g, mod, nu2, cL if cal == "L" else cm)
            out.write(f"hole,{n},{name},{err:.6e},nan,nan\n"); out.flush()
            print(f"  hole a/dx={n:3d} {name:12s} u error {err * 100:7.3f}%", flush=True)


# ------------------------------------------------------------------------------------------------ irregular cloud
def cloud_grid(a, W, dx, m, seed, sub=8):
    rng = np.random.default_rng(seed)
    n = int(round(2 * W / dx))
    c = (np.arange(n) + 0.5) * dx - W
    Xg, Yg = np.meshgrid(c, c, indexing="ij")
    X = np.column_stack([Xg.ravel(), Yg.ravel()]) + rng.uniform(-0.5, 0.5, (n * n, 2)) * dx
    X = X[np.hypot(X[:, 0], X[:, 1]) > a]
    # Voronoi volumes clipped to the body: nearest node of each point of a fine grid inside the body
    f = (np.arange(n * sub) + 0.5) * dx / sub - W
    Fx, Fy = np.meshgrid(f, f, indexing="ij"); P = np.column_stack([Fx.ravel(), Fy.ravel()])
    P = P[np.hypot(P[:, 0], P[:, 1]) > a]
    _, owner = cKDTree(X).query(P)
    V = np.bincount(owner, minlength=len(X)) * (dx / sub) ** 2
    keep = V > 0
    X, V = X[keep], V[keep]
    delta = m * dx; R = HY.bond_radius(m, dx, True)
    pairs = cKDTree(X).query_pairs(R, output_type="ndarray")
    pairs = np.sort(pairs, axis=1); bonds = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    g = HY.Grid(X, V, bonds, X[bonds[:, 1]] - X[bonds[:, 0]], delta, dx, m, True)
    g.a, g.W = a, W
    g.surf_dist = np.hypot(X[:, 0], X[:, 1]) - a
    g.fixed = np.max(np.abs(X), axis=1) > W - 2 * R
    g.truncated = g.surf_dist < R                                     # horizon cut by the hole
    return g


def nodal_energy_error(g, model, nu, c):
    """max |W_i / W_exact - 1| over free nodes under uniaxial strain and shear (homogeneous, linearised)."""
    B, Ks, lab = HY.assemble(g, model, nu, c)
    worst = 0.0
    for eps in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        E = np.array([[eps[0], eps[2] / SQ2], [eps[2] / SQ2, eps[1]]])
        u = g.X @ E.T
        s = B @ u.ravel()
        # nodal energies: split Ks s s by end node.  Use the identity W_i = d E / d V_i is awkward; instead
        # compute through the bond-space form restricted to each node's own terms (assemble's structure).
        Wn = nodal_from_parts(g, model, nu, c, s)
        Wex = 0.5 * eps @ HY.C_ps(nu) @ eps
        free = ~g.fixed & (g.surf_dist < 3 * g.delta)
        worst = max(worst, np.abs(Wn[free] / Wex - 1).max())
    return worst


def nodal_from_parts(g, model, nu, c, s):
    """Nodal energy density W_i of BB / TC:S nodes (constant profile, linearised stretch)."""
    X, V, (I, J), xi = g.X, g.V, g.bonds.T, g.xi
    n = len(X); r = np.linalg.norm(xi, axis=1); ph = HY.phi_of(xi / r[:, None]); k = c * r
    W = np.zeros(n); S = np.zeros((n, 3)); M = np.zeros((n, 3, 3))
    for p, Vo in ((I, V[J] * g.beta), (J, V[I] * g.beta)):
        w = k * Vo
        W += np.bincount(p, 0.25 * w * s * s, n)
        for a_ in range(3):
            S[:, a_] += np.bincount(p, w * ph[:, a_] * s, n)
            for b_ in range(3):
                M[:, a_, b_] += np.bincount(p, w * ph[:, a_] * ph[:, b_], n)
    if model == "TC:S":
        Mi = np.linalg.inv(M); Q = Mi @ (HY.C_ps(nu)[None] - 0.5 * M) @ Mi
        W += 0.5 * np.einsum("na,nab,nb->n", S, Q, S)
    return W


def cloud():
    m, nu = 4.0, 1 / 3
    out = open("results/review/cloud.csv", "w")
    out.write("n,seed,model,u_err,nodal_energy_err,tc_fraction,cond_max\n")
    print("Plate with a hole on irregular clouds (one random node per cell, Voronoi volumes), nu = 1/3, m = 4")
    for n in (10, 20, 30):
        for seed in (1, 2, 3):
            g = cloud_grid(1.0, 4.0, 1.0 / n, m, seed)
            cL, _ = HY.lattice_c(nu, m, g.dx, pv=True)
            cond = cond_numbers(g)[~g.fixed].max()
            for name, base, fac in (("BB:L", "BB", None), ("BB:L+Ritter", "BB", ritter_factor(g, hole_ray)),
                                    ("OSB", "OSB", None), ("BB+TC:S", "TC|BB", None),
                                    ("OSB+TC:S", "TC|OSB", None), ("TC:S", "TC:S", None)):
                err, _, _, lab, _ = HY.solve_hole(g, base, nu, cL, fac)
                ne = nodal_energy_error(g, base, nu, cL) if base in ("BB", "TC:S") and fac is None else float("nan")
                out.write(f"{n},{seed},{name},{err:.6e},{ne:.6e},{np.mean(lab == 1):.4f},{cond:.4e}\n"); out.flush()
                print(f"  a/dx={n:3d} seed {seed} N={len(g.X):6d} {name:12s} u error {err * 100:7.3f}%"
                      + (f"  max nodal energy error {ne * 100:8.2e}%" if ne == ne else "")
                      + f"  layer {np.mean(lab == 1) * 100:4.1f}%  max cond(M_i) {cond:.1f}", flush=True)


# ------------------------------------------------------------------------------------------------ orthotropic strip
def ortho():
    from dyn_tcbbpd import C_ortho
    m = 4.0
    out = open("results/review/ortho.csv", "w")
    out.write("theta,n,stiff_err,shear_jump_err\n")
    print("Periodic strip, orthotropic C (E1 = 1, E2 = 0.1, nu12 = 0.3), uniaxial stress along x, TC:S: stiffness error [%]")
    for theta in (0, 30, 60, 90):
        C = C_ortho(1.0, 0.1, 0.3, theta)
        Sm = np.linalg.inv(C)
        for n in (25, 50, 100, 200):
            g = HY.strip_grid(1.0, 1.0 / n, m, pv=True); cL, _ = HY.lattice_c(1 / 3, m, g.dx, pv=True)
            B, Ks, _ = HY.assemble(g, "TC:S", 1 / 3, cL, Ct=C)
            eps = Sm @ np.array([1.0, 0.0, 0.0])                 # sigma_xx = 1
            Fm = np.array([[eps[0], SQ2 * eps[2]], [0.0, eps[1]]])  # u = (exx x + 2 exy y, eyy y)
            I = g.bonds[:, 0]; r = np.linalg.norm(g.xi, axis=1); e = g.xi / r[:, None]
            se = np.einsum("ij,ij->i", e, g.xi @ Fm.T) / r
            K = (B.T @ Ks @ B).tocsr(); f0 = B.T @ (Ks @ se)
            free = np.arange(2, 2 * len(g.X))
            w = np.zeros(2 * len(g.X)); w[free] = spsolve(K[free][:, free].tocsc(), -f0[free])
            s = B @ w + se
            Eh = 0.5 * s @ (Ks @ s); Eex = 0.5 * Sm[0, 0] * g.L * g.H      # 1/2 sigma S11 sigma per area
            out.write(f"{theta},{n},{Eh / Eex - 1:.6e},nan\n"); out.flush()
            print(f"  theta={theta:3d} n={n:4d} stiffness {(Eh / Eex - 1) * 100:+8.4f}%", flush=True)


# ------------------------------------------------------------------------------------------------ condition numbers
def cond_numbers(g):
    X, V, (I, J), xi = g.X, g.V, g.bonds.T, g.xi
    n = len(X); r = np.linalg.norm(xi, axis=1); d = X.shape[1]
    ph = HY.phi_of(xi / r[:, None]) if d == 2 else None
    M = np.zeros((n, ph.shape[1], ph.shape[1]))
    for p, Vo in ((I, V[J] * g.beta), (J, V[I] * g.beta)):
        w = r * Vo
        for a_ in range(ph.shape[1]):
            for b_ in range(ph.shape[1]):
                M[:, a_, b_] += np.bincount(p, w * ph[:, a_] * ph[:, b_], n)
    return np.linalg.cond(M)


def cond():
    from finite_strain import Body
    out = open("results/review/cond.csv", "w")
    out.write("case,class,count,cond_min,cond_max,lmin_ratio_min\n")
    print("Condition number of M_i and lambda_min(M_i)/lambda_min(M_bulk), m = 3 (lattice, partial volumes)")
    for shape in ((24, 16), (14, 14, 14)):
        B = Body(shape, 3.0); d = len(shape)
        ev = np.linalg.eigvalsh(B.M); cnd = ev[:, -1] / ev[:, 0]
        # node class: number of box faces within the horizon
        lo = B.X; hi = np.array(shape) - B.X
        near = ((lo < B.m + 0.5) | (hi < B.m + 0.5)).sum(1)
        bulk = near == 0
        lb = ev[bulk, 0].min() if bulk.any() else np.nan
        names = {0: "bulk", 1: "face" if d == 3 else "edge", 2: "edge" if d == 3 else "corner", 3: "corner"}
        for k in range(d + 1):
            sel = near == k
            if sel.any():
                out.write(f"{d}D box,{names[k]},{sel.sum()},{cnd[sel].min():.4e},{cnd[sel].max():.4e},{ev[sel, 0].min() / lb:.4e}\n")
                print(f"  {d}D box {shape}: {names[k]:6s} nodes {sel.sum():5d}  cond {cnd[sel].min():7.2f} - {cnd[sel].max():7.2f}"
                      f"   lambda_min / bulk >= {ev[sel, 0].min() / lb:.3f}", flush=True)
    for label, g in (("irregular cloud, hole, a/dx=20", cloud_grid(1.0, 4.0, 1 / 20, 3.0, 1)),):
        c = cond_numbers(g)[~g.fixed]; t = g.truncated[~g.fixed]
        out.write(f"{label},interior,{(~t).sum()},{c[~t].min():.4e},{c[~t].max():.4e},nan\n")
        out.write(f"{label},truncated,{t.sum()},{c[t].min():.4e},{c[t].max():.4e},nan\n")
        print(f"  {label}: interior cond {c[~t].min():.2f} - {c[~t].max():.2f}, truncated {c[t].min():.2f} - {c[t].max():.2f}")


if __name__ == "__main__":
    jobs = {"ritter": ritter, "nu49": nu49, "cloud": cloud, "ortho": ortho, "cond": cond}
    for j in (jobs if sys.argv[1] == "all" else [sys.argv[1]]):
        jobs[j]()
