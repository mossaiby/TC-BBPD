"""Patch tests and error maps for the surface corrections (companion to surface_compare.py).

Same unit-square grid, horizon and supports as perifit.benchmarks.cantilever (exact displacement on the x = 0
column, load on the x = 1 column, plane stress nu = 1/3), but loads whose exact solution is affine:
    tension : t = (1, 0) on x = 1            exact u = (x, -nu y) / E   (centred in y)
    shear   : t = (0, 1) on x = 1 and shear tractions on y = 0, 1 so that sigma_xy = 1 everywhere
              exact u = (0, x) / G  (with the rotation fixed by the x = 0 column)
Every correction makes the nodal energy exact for a uniform strain, so any error here comes from the
forces near the boundaries.  Also writes the cantilever error maps at dx = 1/50.

Usage: python surface_patch.py"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import surface_compare as SC
import perifit
from perifit.benchmarks import cantilever, solve, stiffness

E, NU = 1.0, 1 / 3
G = E / (2 * (1 + NU))


def patch_problem(dx, m, kind):
    prob = cantilever(dx, m)
    x, y = prob.nodes.T
    load = np.zeros(2 * len(x))
    right = np.flatnonzero(x >= 1 - dx / 100)
    if kind == "tension":
        load[2 * right] = dx                                         # sigma_xx = 1 on x = 1
        load[2 * right[[np.argmin(y[right]), np.argmax(y[right])]]] = dx / 2
        exact = np.column_stack([x / E, -NU * (y - 0.5) / E])
    else:                                                            # sigma_xy = 1
        load[2 * right + 1] = dx
        top, bot = np.flatnonzero(y >= 1 - dx / 100), np.flatnonzero(y <= dx / 100)
        load[2 * top] += dx; load[2 * bot] -= dx
        for k in (top, bot):                                         # corner nodes carry half
            for e in (k[np.argmin(x[k])], k[np.argmax(x[k])]):
                load[2 * e] *= 0.5
        for e in right[[np.argmin(y[right]), np.argmax(y[right])]]:
            load[2 * e + 1] *= 0.5
        exact = np.column_stack([0 * x, x / G])
    prob.load, prob.exact = load, exact
    return prob


def solutions(prob):
    """{label: displacement} for standard BB, perifit nodal / bond, TC:S."""
    bonds = prob.bonds
    vals = prob.exact.ravel()[prob.fixed]
    out = {}
    K = stiffness(prob.nodes, prob.volumes, bonds, np.ones(len(bonds)), prob.c)
    out["BB"] = solve(K, prob.load, prob.fixed, vals)
    for method in ("nodal", "bond"):
        corr = perifit.surface_correction(prob.nodes, prob.volumes, prob.horizon, method=method, bonds=bonds)
        K = stiffness(prob.nodes, prob.volumes, corr.bonds, corr.factor, prob.c)
        out[method] = solve(K, prob.load, prob.fixed, vals)
    K, _ = SC.tc_stiffness(prob, "tc:S")
    out["TC:S"] = solve(K, prob.load, prob.fixed, vals)
    return out


def rel(u, prob):
    return float(np.linalg.norm(u - prob.exact.ravel()) / np.linalg.norm(prob.exact))


def ghost(prob, label, factor=None):
    """Patch test without solving: forces K u_affine at nodes farther than 2 delta from every edge, relative to
    the boundary-layer forces (exact continuum: zero in the interior)."""
    x, y = prob.nodes.T
    dist = np.minimum.reduce([x, 1 - x, y, 1 - y])
    if label == "TC:S":
        K, _ = SC.tc_stiffness(prob, "tc:S")
    else:
        K = stiffness(prob.nodes, prob.volumes, prob.bonds, factor, prob.c)
    res = {}
    for name, u in (("xx", np.column_stack([x, 0 * y])), ("xy", np.column_stack([y, x]) / 2)):
        f = (K @ u.ravel()).reshape(-1, 2)
        fn = np.linalg.norm(f, axis=1)
        res[name] = (fn[dist > 2 * prob.horizon].max() / fn.max(),          # interior (should be 0)
                     fn[(dist > prob.horizon) & (dist <= 2 * prob.horizon)].max() / fn.max())   # second layer
    return res


if __name__ == "__main__":
    m = 4.0
    print("patch tests (relative L2 displacement error)")
    for kind in ("tension", "shear"):
        for dx in SC.DXS[:3]:
            prob = patch_problem(dx, m, kind)
            sol = solutions(prob)
            print(f"  {kind:8s} dx=1/{round(1 / dx):<4d} " + "  ".join(f"{k} {rel(u, prob):.3e}" for k, u in sol.items()),
                  flush=True)
    print("spurious forces under a uniform strain, max |f| / max |f| (interior > 2 delta ; layer delta..2 delta)")
    prob = cantilever(1 / 50, m)
    bonds = prob.bonds
    facs = {"BB": np.ones(len(bonds))}
    for method in ("nodal", "bond"):
        corr = perifit.surface_correction(prob.nodes, prob.volumes, prob.horizon, method=method, bonds=bonds)
        facs[method] = corr.factor
    facs["TC:S"] = None
    for k, f in facs.items():
        g = ghost(prob, k, f)
        print(f"  {k:6s} " + "  ".join(f"{n}: {a:.2e} ; {b:.2e}" for n, (a, b) in g.items()))
    # cantilever error maps
    prob = cantilever(1 / 50, m)
    sol = solutions(prob)
    X = prob.nodes
    scale = np.linalg.norm(prob.exact, axis=1).max()
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2), sharey=True)
    for ax, (k, u) in zip(axs, sol.items()):
        e = np.linalg.norm(u.reshape(-1, 2) - prob.exact, axis=1) / scale
        sc = ax.scatter(X[:, 0], X[:, 1], c=e, s=1.6, cmap="magma_r", vmin=0, vmax=0.05, lw=0, rasterized=True)
        ax.set_title(f"{k}: {rel(u, prob) * 100:.2f}%", fontsize=8); ax.set_aspect("equal")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.tick_params(labelsize=7)
    fig.colorbar(sc, ax=axs, shrink=0.8, label="|u - u_exact| / max|u_exact|").ax.tick_params(labelsize=7)
    os.makedirs("report/figs", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"report/figs/surface_errmap.{ext}", dpi=220, bbox_inches="tight")
