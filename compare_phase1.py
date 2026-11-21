"""Phase-1 dynamic comparison: original TC (analytic constants) vs TC:LPS (lattice constants, parabolic c(r),
surface correction, lattice s0), same measurements as plot_benchmarks.py / study_kw.py.
Writes results/phase1/summary.txt and results/phase1/phase1.png."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_benchmarks import kw_angle, damaged_area, scatter, branch_point

D = "results/phase1"
BANDS = ((3e-3, 25e-3), (25e-3, 50e-3), (50e-3, 80e-3))        # as in study_kw.py


def angles(X, dmg, delta):
    up = [kw_angle(X, dmg, delta, rmin=a, rmax=b) for a, b in BANDS]
    lo = [kw_angle(X * np.array([1, -1]), dmg, delta, rmin=a, rmax=b) for a, b in BANDS]
    return np.array(up), np.array(lo)


RUNS = [("kalthoff", "tc-strain", "results/kalthoff_tc-strain.npz"),
        ("kalthoff", "tc-strain:LPS", f"{D}/kalthoff_tc-strain_LPS.npz"),
        ("kalthoff", "osb-strain", "results/kalthoff_osb-strain.npz"),
        ("branching", "tc", "results/branching_tc.npz"),
        ("branching", "tc:LPS", f"{D}/branching_tc_LPS.npz"),
        ("branching", "osb", "results/branching_osb.npz")]

lines, panels = [], []
for case, v, f in RUNS:
    if not os.path.exists(f):
        lines.append(f"{case:9s} {v:14s} (missing)")
        continue
    d = np.load(f, allow_pickle=True)
    X, snaps, st, tips, info = d["X"], d["snaps"], d["snap_t"], d["tips"], d["info"][0]
    dmg = snaps[-1]
    area = damaged_area(X, dmg, h=info["dx"])
    if case == "kalthoff":
        up, lo = angles(X, dmg, info["delta"])
        main = np.abs(X[:, 1]) > 27e-3
        back = int(((dmg > 0.35) & (X[:, 0] > 85e-3) & (np.abs(X[:, 1]) < 30e-3)).sum())
        moved = np.hypot(tips[:, 1] - 0.05, tips[:, 2] - 0.025) > 2 * info["delta"]
        t_init = tips[moved, 0][0] if moved.any() else np.nan
        lines.append(f"kalthoff  {v:14s} s0={info['s0']:.4f} init~{t_init * 1e6:.1f} us  angle upper "
                     + "/".join(f"{a:.1f}" for a in up) + "  lower " + "/".join(f"{a:.1f}" for a in lo)
                     + f"  area={area:.0f} (main {damaged_area(X[main], dmg[main], h=info['dx']):.0f}) mm2  back={back}")
        panels.append((case, v, X, dmg, info, f"{v}\nangles {up[0]:.1f}/{up[1]:.1f}/{up[2]:.1f}°"))
    else:
        xb = branch_point(X, dmg, info["delta"])
        t, xt = tips[:, 0], tips[:, 1]
        mv = xt > 0.0505
        t_init = t[mv][0] if mv.any() else np.nan
        k = (xt > 0.055) & (xt < 0.09)
        vel = np.polyfit(t[k], xt[k], 1)[0] if k.sum() > 3 else np.nan
        lines.append(f"branching {v:14s} s0={info['s0']:.3e} init t={t_init * 1e6:.1f} us  tip speed={vel:.0f} m/s  "
                     f"branch at x={xb * 1e3:.1f} mm  area={area:.0f} mm2")
        panels.append((case, v, X, dmg, info, f"{v}\nbranch x = {xb * 1e3:.1f} mm"))

print("\n".join(lines))
os.makedirs(D, exist_ok=True)
with open(f"{D}/summary.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

kw = [p for p in panels if p[0] == "kalthoff"]
br = [p for p in panels if p[0] == "branching"]
fig = plt.figure(figsize=(4 * max(len(kw), len(br)), 10))
gs = fig.add_gridspec(2, max(len(kw), len(br)), height_ratios=[2.2, 1])
for j, (case, v, X, dmg, info, title) in enumerate(kw):
    ax = fig.add_subplot(gs[0, j]); scatter(ax, X, dmg, title, h=info["dx"])
for j, (case, v, X, dmg, info, title) in enumerate(br):
    ax = fig.add_subplot(gs[1, j]); scatter(ax, X, dmg, title, h=info["dx"])
fig.suptitle("Phase 1: original TC vs TC:LPS vs OSB — Kalthoff–Winkler plane strain (top), branching (bottom)", fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/phase1.png", dpi=130)
