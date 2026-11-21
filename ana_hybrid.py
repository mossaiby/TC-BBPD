"""Tables for the boundary-layer hybrids in dynamic fracture (paper, Example 6), mean over seeds 0-2.

Kalthoff-Winkler 3D (dx 0.5 mm, m 3, 9 mm):  angle in the 25-50 mm band (mean of upper and mirrored lower crack),
spread (max - min over seeds and cracks), damaged volume (dmgb > 0.35), far-edge volume, broken bonds, run time.
Branching 2D (dx 0.25 mm, m 4):  tip at 28 / 36 us, branch point (mean [range]), broken bonds, run time.
Run time: 'total ... s' of the solver log (wall clock, machine shared with other runs: indicative only).
Usage: python ana_hybrid.py         writes results/pdlat/summary_hybrid.txt"""
import re
import numpy as np
from ana_pdlat import kalthoff_metrics, branching_metrics

KW = [("tc", "TC"), ("tc_LS", "TC:LS"), ("tc_LPS", "TC:LPS"), ("tc_LS_in_osb", "TC:S layer + OSB"), ("osb", "OSB"),
      ("osb_P", "OSB:P"),
      ("tc_LS_nu0.25", "TC:LS, nu = 1/4"), ("tc_LS_in_bb", "TC:S layer + BB"), ("tc_L_nu0.25", "TC:L, nu = 1/4 (~BB)")]
BR = [("tc_LS", "TC:LS"), ("tc_LS_in_osb", "TC:S layer + OSB"), ("osb", "OSB"),
      ("tc_LS_nu0.3333333333333333", "TC:LS, nu = 1/3"), ("tc_LS_in_bb", "TC:S layer + BB"),
      ("tc_L_nu0.3333333333333333", "TC:L, nu = 1/3 (~BB)")]


def wall(tag):
    try:
        m = re.findall(r"total ([0-9.]+) s", open(tag + ".log").read())
        return float(m[-1]) if m else np.nan
    except OSError:
        return np.nan


def load(tag):
    try:
        z = np.load(tag + ".npz", allow_pickle=True)
    except OSError:
        return None
    return z, z["info"][0]


def main():
    out = []
    out.append("3D Kalthoff-Winkler, dx 0.5 mm, m 3, 9 mm thick, seeds 0-2")
    out.append(f"{'variant':26s} {'angle 25-50':>11s} {'spread':>6s} {'dmg vol':>8s} {'far edge':>8s} {'bonds':>8s} {'time s':>7s} n")
    for key, name in KW:
        A, V, B, F, T = [], [], [], [], []
        for s in (0, 1, 2):
            tag = f"results/pdlat/kalthoff_{key}_d3_m3_dx0.5_t9_s{s}"
            r = load(tag)
            if r is None:
                continue
            z, info = r
            k = kalthoff_metrics(z["X"].astype(float), z["snaps"][-1], z["snapsb"][-1], info)
            A += [k["up"][1], k["lo"][1]]; V.append(k["size"]); F.append(k["back"]); B.append(info["broken"]); T.append(wall(tag))
        if A:
            out.append(f"{name:26s} {np.mean(A):11.1f} {np.ptp(A):6.1f} {np.mean(V):8.0f} {np.mean(F):8.0f} "
                       f"{np.mean(B) / 1e3:7.0f}k {np.nanmean(T):7.0f} {len(V)}")
    out.append("")
    out.append("2D branching, dx 0.25 mm, m 4, seeds 0-2")
    out.append(f"{'variant':26s} {'tip 28/36 us':>13s} {'branch point [range]':>22s} {'bonds':>7s} {'time s':>7s} n")
    for key, name in BR:
        t28, t36, bp, B, T = [], [], [], [], []
        for s in (0, 1, 2):
            tag = f"results/pdlat/branching_{key}_d2_m4_dx0.25_s{s}"
            r = load(tag)
            if r is None:
                continue
            z, info = r
            k = branching_metrics(z["X"].astype(float), z["snaps"][-1], z["tips"], info)
            t28.append(k["tip28"]); t36.append(k["tip36"]); bp.append(k["bp"]); B.append(info["broken"]); T.append(wall(tag))
        if B:
            bpv = np.array(bp, float)
            rng = f"{np.nanmin(bpv):.1f}-{np.nanmax(bpv):.1f}" if np.isfinite(bpv).any() else "-"
            out.append(f"{name:26s} {np.mean(t28):6.1f}/{np.mean(t36):5.1f} {np.nanmean(bpv):9.1f} [{rng:>10s}] "
                       f"{np.mean(B) / 1e3:6.1f}k {np.nanmean(T):7.0f} {len(B)}"
                       + (f"  (no branch point in {int(np.isnan(bpv).sum())})" if np.isnan(bpv).any() else ""))
    txt = "\n".join(out)
    print(txt)
    open("results/pdlat/summary_hybrid.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
