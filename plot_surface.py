"""Figures for the surface-correction comparison (results/surface/*.csv from surface_compare.py, surface_strip.py).

surface_cantilever : perifit's README cantilever, m = 4, four boundary treatments
surface_strip_conv : periodic free-surface strip, stiffness error against dx (three grids, tension and bending)
surface_strip_thick: the same against strip thickness H / delta (dx = 1/50)
surface_strip_prof : nodal energy density across the thickness, tension, dx = 1/50
Writes report/figs/<name>.{pdf,png}."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d3"
SER = [("pd", "BB", "standard BB", "#8a8985", "--", "o"), ("nodal", "nodal", "perifit nodal", "#0a72b6", "-", "s"),
       ("bond", "bond", "perifit bond", "#d65f00", "-", "D"), ("tc:S", "TC:S", "TC:S", "#1a9e77", "-", "^"),
       ("tc:PS", "TC:PS", "TC:PS", "#7a52b3", "-", "v")]


def read(name):
    with open(f"results/surface/{name}.csv") as f:
        return list(csv.DictReader(f))


def style(ax, title=None):
    if title:
        ax.set_title(title, fontsize=8, color=INK)
    ax.grid(color=GRID, lw=0.5); ax.tick_params(labelsize=7, colors=INK2)
    for s in ax.spines.values():
        s.set_color(GRID)


def dx_axis(ax, dx):
    ax.set_xticks(dx); ax.set_xticklabels([f"1/{round(1 / d)}" for d in dx]); ax.minorticks_off()
    ax.set_xlim(dx.max() * 1.25, dx.min() / 1.25)


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"report/figs/{name}.{ext}", dpi=220)
    plt.close(fig)


def cantilever():
    panels = [("cantilever_m4", "(a) README set-up: clamp column,\nfull volumes"),
              ("cantilever_layer_m4", "(b) clamp layer $x<\\delta$,\nfull volumes"),
              ("cantilever_trap_m4", "(c) clamp column,\nconsistent volumes"),
              ("cantilever_layer_trap_m4", "(d) clamp layer $x<\\delta$,\nconsistent volumes")]
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.75), sharey=True)
    for ax, (name, title) in zip(axs, panels):
        rows = read(name); dx = np.array([float(r["dx"]) for r in rows])
        for key, _, lab, col, ls, mk in SER:
            ax.loglog(dx, np.array([float(r[key]) for r in rows]) * 100, ls=ls, marker=mk, ms=3.5, lw=1.4,
                      color=col, label=lab, mec="white", mew=0.5)
        style(ax, title); dx_axis(ax, dx); ax.set_xlabel("$\\Delta x$", fontsize=8, color=INK2)
    axs[0].set_ylabel("relative $L^2$ displacement error (%)", fontsize=8, color=INK2)
    axs[0].legend(fontsize=6, frameon=False, loc="lower left")
    save(fig, "surface_cantilever")


def strip_conv():
    rows = read("strip_conv_m4")
    grids = [("cell", "cell-centred grid\n(exact volumes)"), ("vertex", "vertex grid,\nfull volumes (perifit)"),
             ("trap", "vertex grid,\nconsistent volumes")]
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True, sharey="row")
    for j, (g, gt) in enumerate(grids):
        for i, case in enumerate(("tension", "bending")):
            ax = axs[i, j]; rr = [r for r in rows if r["grid"] == g and r["case"] == case]
            dx = np.array([float(r["dx"]) for r in rr])
            for _, key, lab, col, ls, mk in SER:
                e = np.array([float(r[key]) for r in rr]) * 100
                ax.loglog(dx, np.abs(e), ls=ls, color=col, lw=1.4, label=lab)
                pos, neg = e > 0, e <= 0                 # filled marker: too stiff; open marker: too soft
                ax.loglog(dx[pos], e[pos], ls="none", marker=mk, ms=4, color=col, mec=col)
                ax.loglog(dx[neg], -e[neg], ls="none", marker=mk, ms=4, mfc="white", mec=col, mew=1)
            style(ax, gt if i == 0 else None); dx_axis(ax, dx)
            if j == 0:
                ax.set_ylabel(f"{case}: |stiffness error| (%)", fontsize=8, color=INK2)
            if i == 1:
                ax.set_xlabel("$\\Delta x$", fontsize=8, color=INK2)
    axs[0, 0].legend(fontsize=6, frameon=False, loc="lower left")
    save(fig, "surface_strip_conv")


def strip_thick():
    rows = read("strip_thick_m4")
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for ax, case in zip(axs, ("tension", "bending")):
        rr = [r for r in rows if r["grid"] == "cell" and r["case"] == case]
        h = np.array([float(r["H_over_delta"]) for r in rr])
        for _, key, lab, col, ls, mk in SER:
            ax.plot(h, np.array([float(r[key]) for r in rr]) * 100, ls=ls, marker=mk, ms=3.5, lw=1.4, color=col,
                    label=lab, mec="white", mew=0.5)
        ax.axhline(0, color=INK2, lw=0.6); ax.set_xscale("log")
        ax.set_xticks([1.5, 2, 3, 5, 10, 20]); ax.set_xticklabels(["1.5", "2", "3", "5", "10", "20"]); ax.minorticks_off()
        style(ax, f"{case}, cell-centred grid, $\\Delta x=1/50$, $m=4$")
        ax.set_xlabel("strip thickness $H/\\delta$", fontsize=8, color=INK2)
    axs[0].set_ylabel("stiffness error (%)", fontsize=8, color=INK2)
    axs[1].legend(fontsize=6, frameon=False, loc="lower right")
    save(fig, "surface_strip_thick")


def strip_profile():
    rows = read("strip_profile_m4")
    grids = [("cell", "cell-centred grid"), ("vertex", "vertex grid, full volumes"), ("trap", "vertex grid, consistent volumes")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    for ax, (g, gt) in zip(axs, grids):
        rr = sorted([r for r in rows if r["grid"] == g], key=lambda r: float(r["y"]))
        y = np.array([float(r["y"]) for r in rr]); half = y <= 0.5
        for _, key, lab, col, ls, mk in SER:
            ax.plot(y[half] / (4 * (1 + 0.02 / 100) * 0.02), np.array([float(r[key]) for r in rr])[half], ls=ls, marker=mk, ms=3, lw=1.2,
                    color=col, label=lab, mec="white", mew=0.4)
        ax.axhline(1, color=INK2, lw=0.6); ax.set_xlim(-0.05, 3.0)
        style(ax, gt); ax.set_xlabel("distance from the free surface $y/\\delta$", fontsize=8, color=INK2)
    axs[0].set_ylabel("nodal energy density / exact", fontsize=8, color=INK2)
    axs[0].legend(fontsize=6, frameon=False, loc="lower right")
    save(fig, "surface_strip_prof")


if __name__ == "__main__":
    import sys
    for f in (sys.argv[1:] or ["cantilever", "strip_conv", "strip_thick", "strip_profile"]):
        globals()[f if f == "cantilever" else f]()
