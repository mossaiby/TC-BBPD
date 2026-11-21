"""Analyse the plane-strain Kalthoff-Winkler resolution study (run_study.sh, run_study_lps.sh):
TC-BBPD, TC:LPS (phase 1, §8) and OSB-PD.
Crack angle in three distance bands from the notch tip, for the upper and the mirrored lower crack,
damaged area and bonds broken by 75 us (from the run logs; damaged areas are not comparable between
constant and parabolic c(r), because the damage index is weighted by c).
Writes results/study/summary.txt and results/study/kw_study.png."""
import glob
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_benchmarks import kw_angle, damaged_area, scatter

D = "results/study"
BANDS = ((3e-3, 25e-3), (25e-3, 50e-3), (50e-3, 80e-3))
MODELS = ("tc-strain", "tc-strain_LPS", "osb-strain")
NAME = {"tc-strain": "TC", "tc-strain_LPS": "TC:LPS", "osb-strain": "OSB"}
BASE = {"results/kalthoff_tc-strain.npz": "results/kalthoff_tc-strain.log",
        "results/kalthoff_osb-strain.npz": "results/kalthoff_osb-strain.log",
        "results/phase1/kalthoff_tc-strain_LPS.npz": "results/phase1/kalthoff_tc-strain_LPS.log"}


def angles(X, dmg, delta):
    up = [kw_angle(X, dmg, delta, rmin=a, rmax=b) for a, b in BANDS]
    Xm = X * np.array([1, -1])
    lo = [kw_angle(Xm, dmg, delta, rmin=a, rmax=b) for a, b in BANDS]
    return np.array(up), np.array(lo)


def broken_at(f, t_us=75.0):
    """Bonds broken after the start at t_us, interpolated from the run log.  The first log line (step 200,
    t <= 15 us, before initiation at ~26 us) gives the pre-cut count, which is subtracted."""
    log = BASE.get(f, f"{D}/" + os.path.basename(f)[9:-4] + ".log")
    if not os.path.exists(log):
        return np.nan
    t, b = [], []
    for line in open(log):
        mm = re.search(r"t=([\d.]+) us\s+broken=(\d+)", line)
        if mm:
            t.append(float(mm.group(1))); b.append(int(mm.group(2)))
    return np.interp(t_us, t, b) - b[0] if t else np.nan


runs = []
files = sorted(glob.glob(f"{D}/kalthoff_*.npz")) + list(BASE)
for f in files:
    if not os.path.exists(f):
        continue
    d = np.load(f, allow_pickle=True)
    info = d["info"][0]
    X, dmg = d["X"], d["snaps"][-1]
    tag = os.path.basename(f)[9:-4]
    if "_m" not in tag:
        tag += "_m3_dx0.5_s0"
    model = tag[:tag.index("_m")]
    up, lo = angles(X, dmg, info["delta"])
    main = np.abs(X[:, 1]) > 27e-3
    runs.append(dict(tag=tag, model=model, cfg=tag[len(model) + 1:], m=info["m"], dx=info["dx"] * 1e3,
                     delta=info["delta"] * 1e3, up=up, lo=lo, area=damaged_area(X, dmg, h=info["dx"]),
                     area_main=damaged_area(X[main], dmg[main], h=info["dx"]),
                     back=int(((dmg > 0.35) & (X[:, 0] > 85e-3) & (np.abs(X[:, 1]) < 30e-3)).sum()),
                     broken=broken_at(f), X=X, dmg=dmg))

runs.sort(key=lambda r: (r["cfg"], MODELS.index(r["model"])))
lines = [f"{'run':34s} {'delta':>5s}  upper 3-25/25-50/50-80 deg   lower 3-25/25-50/50-80 deg   "
         f"area (main) mm2  back-edge nodes  broken@75us"]
for r in runs:
    lines.append(f"{r['tag']:34s} {r['delta']:5.2f}  " + " / ".join(f"{a:5.1f}" for a in r["up"]) + "        "
                 + " / ".join(f"{a:5.1f}" for a in r["lo"])
                 + f"        {r['area']:4.0f} ({r['area_main']:3.0f})     {r['back']:4d}     {r['broken']:7.0f}")

cfg = sorted({r["cfg"] for r in runs})
mean = lambda r: 0.5 * (r["up"] + r["lo"])
for ref, oth in (("tc-strain", "osb-strain"), ("tc-strain_LPS", "tc-strain"), ("tc-strain_LPS", "osb-strain")):
    lines.append(f"\n{NAME[ref]} - {NAME[oth]} (mean of upper and lower crack), per band;  "
                 f"broken bonds {NAME[oth]}/{NAME[ref]}:")
    for c in cfg:
        pr = {r["model"]: r for r in runs if r["cfg"] == c}
        if ref in pr and oth in pr:
            dlt = mean(pr[ref]) - mean(pr[oth])
            lines.append(f"  {c:20s} " + " / ".join(f"{a:+5.1f}" for a in dlt)
                         + f"   broken {pr[oth]['broken'] / pr[ref]['broken']:.2f}")
lines.append("\nupper - lower crack (symmetry), per band:")
for r in runs:
    lines.append(f"  {r['tag']:34s} " + " / ".join(f"{a:+5.1f}" for a in r["up"] - r["lo"]))
lines.append("\nmean angle (upper+lower)/2 per band, by model and configuration:")
for mdl in MODELS:
    for r in [r for r in runs if r["model"] == mdl]:
        lines.append(f"  {NAME[mdl]:7s} {r['cfg']:16s} " + " / ".join(f"{a:5.1f}" for a in mean(r)))
print("\n".join(lines))
with open(f"{D}/summary.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

fig, axs = plt.subplots(len(MODELS), len(cfg), figsize=(3.2 * len(cfg), 4.5 * len(MODELS)), squeeze=False)
for j, c in enumerate(cfg):
    for i, mdl in enumerate(MODELS):
        r = [r for r in runs if r["tag"] == f"{mdl}_{c}"]
        ax = axs[i, j]
        if not r:
            ax.axis("off"); continue
        r = r[0]
        scatter(ax, r["X"], r["dmg"], f"{NAME[mdl]}  {c}\n"
                f"angles {r['up'][0]:.1f}/{r['up'][1]:.1f}/{r['up'][2]:.1f}°", h=r["dx"] * 1e-3)
        ax.set_ylim(0, 100)
fig.suptitle("Kalthoff–Winkler, plane strain (ν2D = 0.43): TC-BBPD, TC:LPS, OSB-PD — damage at 90 µs, upper half",
             fontsize=10)
fig.tight_layout()
fig.savefig(f"{D}/kw_study.png", dpi=130)
