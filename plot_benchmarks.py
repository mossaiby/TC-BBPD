"""Damage plots and simple measurements for the dyn_tcbbpd.py benchmark runs."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
LABEL = {"bb": "BB-PD (ζ = 0, ν = 1/3)",
         "tc": "TC-BBPD, plane stress",
         "tc-strain": "TC-BBPD, plane strain",
         "osb": "OSB-PD (LPS), plane stress",
         "osb-strain": "OSB-PD (LPS), plane strain"}


def damaged_area(X, dmg, thr=0.35, h=None):
    """Area (mm^2) of nodes with damage above thr: a rough measure of crack length x width.
    h: nominal grid spacing (needed for jittered grids)."""
    h = h or np.min(np.diff(np.unique(X[:, 0])))
    return (dmg > thr).sum() * h * h * 1e6


def load(case, v):
    p = f"{R}/{case}_{v}.npz"
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    return d["X"], d["snaps"], d["snap_t"], d["tips"], d["info"][0]


def branch_point(X, dmg, delta, thr=0.35):
    """Smallest x (ahead of the pre-crack) where damage exists both above +2δ and below -2δ."""
    sel = dmg > thr
    xs = np.unique(np.round(X[sel, 0], 6))
    for x in xs[xs > 0.05]:
        col = sel & np.isclose(X[:, 0], x)
        y = X[col, 1]
        if (y > 2 * delta).any() and (y < -2 * delta).any():
            return x
    return np.nan


def kw_angle(X, dmg, delta, tip=(0.05, 0.025), thr=0.35, rmin=3e-3, rmax=25e-3):
    """Median direction (deg from +x) of damaged points 3-25 mm from the upper notch tip."""
    P = X[(dmg > thr) & (X[:, 1] > tip[1] + delta)]
    dx, dy = P[:, 0] - tip[0], P[:, 1] - tip[1]
    r = np.hypot(dx, dy)
    k = (r > rmin) & (r < rmax)
    return np.degrees(np.median(np.arctan2(dy[k], dx[k]))) if k.any() else np.nan


def scatter(ax, X, dmg, title, s=None, h=None):
    """Damage as an image on the regular node grid (missing nodes = blank).
    h: nominal grid spacing; jittered nodes (|jitter| < h/2) are snapped back to it."""
    h = h or np.min(np.diff(np.unique(X[:, 0])))
    ix = np.round((X[:, 0] - X[:, 0].min()) / h).astype(int)
    iy = np.round((X[:, 1] - X[:, 1].min()) / h).astype(int)
    img = np.full((iy.max() + 1, ix.max() + 1), np.nan)
    img[iy, ix] = dmg
    ext = [(X[:, 0].min() - h / 2) * 1e3, (X[:, 0].max() + h / 2) * 1e3,
           (X[:, 1].min() - h / 2) * 1e3, (X[:, 1].max() + h / 2) * 1e3]
    cm = plt.get_cmap("inferno_r").copy(); cm.set_bad("white")
    ax.imshow(img, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=0.6, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (mm)", fontsize=8); ax.tick_params(labelsize=7)



def main():
    lines = []
    # ------------------------------------------------------------------ branching
    runs = [(v, load("branching", v)) for v in ("bb", "tc", "osb")]
    runs = [(v, r) for v, r in runs if r is not None]
    if runs:
        fig, axs = plt.subplots(len(runs), 4, figsize=(15, 2.0 * len(runs) + 0.6), squeeze=False)
        for row, (v, (X, snaps, st, tips, info)) in zip(axs, runs):
            for ax, dmg, t in zip(row, snaps, st):
                scatter(ax, X, dmg, f"{LABEL[v]}   t = {t * 1e6:.0f} µs", 0.6)
            xb = branch_point(X, snaps[-1], info["delta"])
            t, xt = tips[:, 0], tips[:, 1]
            mv = xt > 0.0505
            t_init = t[mv][0] if mv.any() else np.nan
            k = (xt > 0.055) & (xt < 0.09)
            vel = np.polyfit(t[k], xt[k], 1)[0] if k.sum() > 3 else np.nan
            # branch time = first time the tip passes the branch point
            tb = t[np.argmax(xt >= xb)] if np.isfinite(xb) else np.nan
            lines.append(f"branching {v:9s} zeta={info['zeta']:+.3f} nu2D={info['nu2D']:.3f} s0={info['s0']:.3e}  "
                         f"initiation t={t_init * 1e6:.1f} us  mean tip speed={vel:.0f} m/s  "
                         f"branch at x={xb * 1e3:.1f} mm (t~{tb * 1e6:.1f} us)  "
                         f"damaged area={damaged_area(X, snaps[-1]):.0f} mm2")
        for ax in axs[:, 0]:
            ax.set_ylabel("y (mm)", fontsize=8)
        fig.suptitle("Crack branching (Ha & Bobaru set-up: glass, σ = 12 MPa, δ = 1 mm, m = 4) — damage", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{R}/branching.png", dpi=150)

    # ------------------------------------------------------------------ Kalthoff-Winkler
    runs = [(v, load("kalthoff", v)) for v in ("bb", "tc", "tc-strain", "osb", "osb-strain")]
    runs = [(v, r) for v, r in runs if r is not None]
    if runs:
        fig, axs = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 7.2), squeeze=False)
        for ax, (v, (X, snaps, st, tips, info)) in zip(axs[0], runs):
            dmg = snaps[-1]
            ang = kw_angle(X, dmg, info["delta"])
            scatter(ax, X, dmg, f"{LABEL[v]}\nν2D = {info['nu2D']:.3f}, t = {st[-1] * 1e6:.0f} µs, "
                                f"angle = {ang:.1f}°", 0.35)
            x0 = 0.05; y0 = 0.025
            for sgn in (1, -1):
                L = 0.04
                ax.plot([x0 * 1e3, (x0 + L * np.cos(np.radians(70))) * 1e3],
                        [sgn * y0 * 1e3, sgn * (y0 + L * np.sin(np.radians(70))) * 1e3], "c--", lw=0.8)
            moved = np.hypot(tips[:, 1] - 0.05, tips[:, 2] - 0.025) > 2 * info["delta"]
            t_init = tips[moved, 0][0] if moved.any() else np.nan
            lines.append(f"kalthoff  {v:9s} zeta={info['zeta']:+.3f} nu2D={info['nu2D']:.3f} s0={info['s0']:.4f}  "
                         f"initiation t~{t_init * 1e6:.1f} us  crack angle={ang:.1f} deg (experiment ~70)  "
                         f"damaged area={damaged_area(X, dmg):.0f} mm2")
        axs[0, 0].set_ylabel("y (mm)", fontsize=8)
        fig.suptitle("Kalthoff–Winkler (maraging steel, v = 16.5 m/s, δ = 1.5 mm, m = 3) — damage at 90 µs;"
                     " dashed = 70°", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{R}/kalthoff.png", dpi=150)

    print("\n".join(lines))
    with open(f"{R}/summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
