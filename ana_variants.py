"""Seed-averaged tables of the 2D Kalthoff-Winkler and branching runs per model variant (from results/pdlat/summary.txt,
written by ana_pdlat.py).  Kalthoff: crack angle (mean of upper and mirrored lower crack, 25-50 mm band; spread =
max - min over seeds and both cracks), damage-band width, broken bonds, damage at the far edge, x > 85 mm ('back').
Branching: crack-tip position at 28 and 36 us and the branch point.  Prints LaTeX rows.

Usage: python ana_variants.py [nu-suffix]   e.g. '' (case nu) or '_nu0.45'"""
import re
import sys
from collections import defaultdict
import numpy as np

suffix = sys.argv[1] if len(sys.argv) > 1 else ""
ORDER = ["tc", "tc_L", "tc_LS", "tc_LP", "tc_LPS", "osb", "osb_P"]
NAME = {"tc": "TC", "tc_L": "TC:L", "tc_LS": "TC:LS", "tc_LP": "TC:LP", "tc_LPS": "TC:LPS", "osb": "OSB", "osb_P": "OSB:P"}
kw, br = defaultdict(list), defaultdict(list)
for line in open("results/pdlat/summary.txt", encoding="utf-8"):
    f = line.split()[0]
    m = re.match(r"kalthoff_(\w+?)-strain(?:_(\w+?))?" + re.escape(suffix) + r"_d2_m(\d)_dx([\d.]+)_s(\d)$", f)
    if m:
        v = m.group(1) + ("_" + m.group(2) if m.group(2) else "")
        up = [float(a) for a in re.search(r"up ([\d./]+)", line).group(1).split("/")]
        lo = [float(a) for a in re.search(r"lo ([\d./]+)", line).group(1).split("/")]
        kw[(v, m.group(3), m.group(4))].append(dict(a=(up[1] + lo[1]) / 2, au=up[1], al=lo[1],
            w=float(re.search(r"width +([\d.]+)", line).group(1)), b=int(re.search(r"broken (\d+)", line).group(1)),
            back=float(re.search(r"back +([\d.]+)", line).group(1))))
        continue
    m = re.match(r"branching_(\w+?)_d2_m(\d)_dx([\d.]+)_s(\d)$", f)
    if m and not suffix:
        t = [float(a) for a in re.search(r"us +([\d./ ]+) mm", line).group(1).replace(" ", "").split("/")]
        bp = re.search(r"branch +([\d.na]+)", line).group(1)
        br[m.group(1)].append(dict(t28=t[1], t36=t[2], bp=float(bp) if bp != "nan" else np.nan,
                                   b=int(re.search(r"broken (\d+)", line).group(1))))

grids = sorted({(k[1], k[2]) for k in kw}, key=lambda g: (g[0], -float(g[1])))
print("% Kalthoff: angle (25-50 mm, mean of seeds and both cracks) [spread] / band width mm / broken bonds / back mm^2")
for m, dx in grids:
    print(f"% --- m={m} dx={dx}")
    for v in ORDER:
        rr = kw.get((v, m, dx))
        if not rr:
            continue
        a = np.mean([r["a"] for r in rr]); sp = max(max(r["au"], r["al"]) for r in rr) - min(min(r["au"], r["al"]) for r in rr)
        print(f"{NAME[v]:7s} & {m} & {dx} & {a:.1f} & {sp:.1f} & {np.mean([r['w'] for r in rr]):.2f} & "
              f"{np.mean([r['b'] for r in rr]) / 1e3:.1f}k & {np.mean([r['back'] for r in rr]):.0f} & {len(rr)}\\\\")
if br:
    print("% Branching: tip at 28 / 36 us (mm), branch point (mm, mean [min-max] over seeds), broken bonds")
    for v in ORDER:
        rr = br.get(v)
        if not rr:
            continue
        bp = np.array([r["bp"] for r in rr])
        print(f"{NAME[v]:7s} & {np.mean([r['t28'] for r in rr]):.1f} & {np.mean([r['t36'] for r in rr]):.1f} & "
              f"{np.nanmean(bp):.1f} & {np.nanmin(bp):.1f}--{np.nanmax(bp):.1f}{' (1 n/a)' if np.isnan(bp).any() else ''} & "
              f"{np.mean([r['b'] for r in rr]) / 1e3:.1f}k\\\\")
