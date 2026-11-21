"""Wing-crack (uniaxial compression with two inclined flaws) runs of pdlat.c: load curves and damage maps.

Reads results/pdlat/wing_*.npz (pdlat_run.py, cases wing_c / wing_s).  The 'tips' array holds (t, top-platen
reaction per unit thickness); the platen displacement is U(t) = VLOAD (t - TRAMP/2) after the ramp.
Prints peak stress and the platen displacement at the peak; writes report/figs/wing_curves.{pdf,png} and
report/figs/wing_maps.{pdf,png}.

Usage: python ana_wing.py [pattern ...]"""
import glob
import re
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pdlat_run as PR

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d3"
COL = {"tc": "#2a78d6", "osb": "#eb6834"}
DMG = LinearSegmentedColormap.from_list("dmg", ["#f7f6f2", "#c9c6bd", "#52514e", "#0b0b0b"])
LABEL = {"tc": "TC", "tc_L": "TC:L", "tc_LP": "TC:LP", "tc_LPS": "TC:LPS", "osb": "OSB", "osb_P": "OSB:P"}


def platen_U(t, v=None):
    t = np.asarray(t)
    tr, v = PR.TRAMP, PR.VLOAD if v is None else v
    return np.where(t < tr, 0.5 * v * t ** 2 / tr, v * (t - tr / 2))


def load(fn):
    z = np.load(fn, allow_pickle=True)
    info = z["info"][0]
    t, F = z["tips"][:, 0], z["tips"][:, 1]
    width = PR.CASES[info["case"]]["Lx"]
    mv = re.search(r"_v([0-9.]+)_s", os.path.basename(fn))
    v = float(mv.group(1)) if mv else 0.4
    return dict(fn=fn, info=info, X=z["X"].astype(float), snaps=z["snaps"], snap_t=z["snap_t"], v=v,
                U=platen_U(t, v) * 1e3, sig=F / width / 1e6)


def summary(runs):
    lines = []
    for r in runs:
        k = int(np.argmax(r["sig"]))
        lines.append(f"{os.path.basename(r['fn'])[:-4]:46s} peak {r['sig'][k]:6.2f} MPa at U = {r['U'][k]:.3f} mm"
                     f"  dt {r['info']['dt'] * 1e9:.1f} ns  broken {r['info']['broken']}")
    print("\n".join(lines))
    return lines


def variant_key(r):
    return r["info"]["variant"].replace(":", "_").split("@")[0]


def fig_curves(runs, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, case, title in zip(axs, ("wing_c", "wing_s"), ("coplanar flaws", "stepped flaws")):
        for r in runs:
            if r["info"]["case"] != case:
                continue
            v = variant_key(r)
            ax.plot(r["U"], r["sig"], lw=1.6 if v.endswith("P") else 1.0, color=COL["osb" if v.startswith("osb") else "tc"],
                    ls="-" if v.endswith(("P", "PS")) else "--", label=LABEL.get(v, v))
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("platen displacement $U$ (mm)", fontsize=8, color=INK2)
        ax.grid(color=GRID, lw=0.5); ax.tick_params(labelsize=7, colors=INK2)
        for s in ax.spines.values():
            s.set_color(GRID)
    axs[0].set_ylabel("mean stress (MPa)", fontsize=8, color=INK2)
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    plt.close(fig)


def fig_maps(runs, out, Us=(0.55, 0.65, 0.8)):
    rows = sorted(runs, key=lambda r: (r["info"]["case"], variant_key(r)))
    fig, axs = plt.subplots(len(rows), len(Us), figsize=(1.35 * len(Us) + 0.6, 2.35 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        su = platen_U(r["snap_t"], r["v"]) * 1e3
        for j, U in enumerate(Us):
            ax = axs[i, j]
            k = int(np.argmin(np.abs(su - U)))
            X = r["X"]; d = r["snaps"][k]
            sel = d > 0.05
            ax.scatter(X[sel, 0] * 1e3, X[sel, 1] * 1e3, s=0.4, c=d[sel], cmap=DMG, vmin=0, vmax=0.6, lw=0, rasterized=True)
            for s in PR.wing_segments(r["info"]["case"]):
                ax.plot([s[0] * 1e3, s[2] * 1e3], [s[1] * 1e3, s[3] * 1e3], color="#e87ba4", lw=1.0)
            ax.set_xlim(0, PR.CASES[r["info"]["case"]]["Lx"] * 1e3); ax.set_ylim(-76.2, 76.2); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if i == 0:
                ax.set_title(f"$U$ = {su[k]:.2f} mm", fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel(f"{LABEL.get(variant_key(r), variant_key(r))}\n{'coplanar' if r['info']['case'] == 'wing_c' else 'stepped'}",
                              fontsize=8, color=INK)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    pats = sys.argv[1:] or [""]
    files = sorted({f for p in pats for f in glob.glob(f"results/pdlat/wing_*{p}*.npz")})
    runs = [load(f) for f in files]
    lines = summary(runs)
    with open("results/pdlat/summary_wing.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.makedirs("report/figs", exist_ok=True)
    main = [r for r in runs if "_m4_dx0.375_s0" in r["fn"]]
    fig_curves(main, "report/figs/wing_curves")
    fig_maps([r for r in main if variant_key(r) in ("tc_LPS", "osb_P")], "report/figs/wing_maps")
    fig_curves([r for r in runs if "_m3_" in r["fn"] or ("_m4_" in r["fn"] and "_s1" in r["fn"])],
               "report/figs/wing_sens")
