"""Analysis of the pdlat.c runs (results/pdlat/*.npz).

Kalthoff-Winkler: main-crack angle (median direction of damaged nodes from the notch tip, as
plot_benchmarks.kw_angle) in the 3-25 / 25-50 / 50-80 mm bands, upper and mirrored lower crack, from the
model-weighted damage; crack-band size from the beta-weighted damage of the bonds common to all profiles
(lattice r < delta), so it is comparable between constant and parabolic profiles:
  area/vol  = measure of nodes with dmgb > 0.35 (mm^2 in 2D, mm^3 in 3D)
  back      = same, restricted to x > 85 mm, |y| < 30 mm (spurious cracks at the far edge, opposite the impact at x = 0)
  broken    = bonds (lattice r < delta) broken by the end of the run
  width     = area of the main cracks (|y| > 27 mm) / their length (mm): mean band width
Branching: crack-tip x (largest x with model damage > 0.35, |y| < 18 mm) at 20 / 28 / 36 / 46 us,
branch point (first lattice column ahead of the pre-crack with damage above +2 delta and below -2 delta).

Usage: python ana_pdlat.py [pattern ...]      default: all; writes results/pdlat/summary.txt"""
import glob
import os
import re
import sys
import numpy as np
from plot_benchmarks import kw_angle

BANDS = ((3e-3, 25e-3), (25e-3, 50e-3), (50e-3, 80e-3))


def fracture_damage(X, dmg, dmgb, info):
    """Runs with dmg_ref = 'plate' measure damage against the plate before the notches are cut, so the notch
    flanks start damaged.  The metrics measure fracture only: refer both damages back to the notched family."""
    if info.get("dmg_ref") != "plate":
        return dmg, dmgb
    import dyn_tcbbpd as D2
    from pdlat_run import geometry
    d, m = X.shape[1], info["m"]
    _, keep, _, _ = geometry(d, "kalthoff", m, info["dx"], info.get("thick") or 0.0, 0)
    gm = D2.PROFILES["parabolic" if info.get("prof") else "constant"]
    fm = D2.notch_factor(keep, m, gm)                                   # model weights beta g
    fb = D2.notch_factor(keep, m, lambda q: float(q < 1 - 1e-12))      # beta weights, lattice r < delta
    return 1 - (1 - dmg) * fm, 1 - (1 - dmgb) * fb


def kalthoff_metrics(X, dmg, dmgb, info):
    dmg, dmgb = fracture_damage(X, np.asarray(dmg, float), np.asarray(dmgb, float), info)
    dl, h = info["delta"], info["dx"]
    P = X[:, :2]
    up = np.array([kw_angle(P, dmg, dl, rmin=a, rmax=b) for a, b in BANDS])
    lo = np.array([kw_angle(P * [1, -1], dmg, dl, rmin=a, rmax=b) for a, b in BANDS])
    vol = (h * 1e3) ** X.shape[1]
    hit = dmgb > 0.35
    back = hit & (P[:, 0] > 85e-3) & (np.abs(P[:, 1]) < 30e-3)
    main = hit & (np.abs(P[:, 1]) > 27e-3)
    # main-crack length: distance from the notch tip to the farthest main-crack node, per crack
    L = 0.0
    for sgn in (1, -1):
        sel = main & (sgn * P[:, 1] > 0)
        if sel.any():
            L += np.hypot(P[sel, 0] - 0.05, sgn * P[sel, 1] - 0.025).max()
    nz = 1 if X.shape[1] == 2 else len(np.unique(np.round(X[:, 2] / h)))
    width = main.sum() * (h * 1e3) ** 2 / nz / (L * 1e3) if L > 0 else np.nan
    return dict(up=up, lo=lo, size=hit.sum() * vol, back=back.sum() * vol, width=width)


def branching_metrics(X, dmg, tips, info):
    dl, h = info["delta"], info["dx"]
    out = {}
    for t in (20e-6, 28e-6, 36e-6, 46e-6):
        k = np.argmin(np.abs(tips[:, 0] - t)) if len(tips) else None
        out[f"tip{int(t * 1e6)}"] = tips[k, 1] * 1e3 if k is not None else np.nan
    sel = dmg > 0.35
    col = np.round(X[:, 0] / h - 0.5).astype(int)
    bp = np.nan
    for c in np.unique(col[sel & (X[:, 0] > 0.05)]):
        y = X[sel & (col == c), 1]
        if (y > 2 * dl).any() and (y < -2 * dl).any():
            bp = (c + 0.5) * h * 1e3
            break
    out["bp"] = bp
    return out


def main(patterns):
    files = sorted({f for p in patterns for f in glob.glob(f"results/pdlat/*{p}*.npz")})
    rows = []
    for fn in files:
        z = np.load(fn, allow_pickle=True)
        info = z["info"][0]
        X = z["X"].astype(float)
        r = dict(file=os.path.basename(fn)[:-4], info=info, broken=info["broken"], dt=info["dt"])
        if info["case"] == "kalthoff":
            r.update(kalthoff_metrics(X, z["snaps"][-1], z["snapsb"][-1], info))
        else:
            r.update(branching_metrics(X, z["snaps"][-1], z["tips"], info))
        rows.append(r)
    lines = []
    for r in rows:
        if r["info"]["case"] == "kalthoff":
            u = "mm2" if r["info"]["d"] == 2 else "mm3"
            lines.append(f"{r['file']:48s} up " + "/".join(f"{a:4.1f}" for a in r["up"]) + "  lo " + "/".join(f"{a:4.1f}" for a in r["lo"])
                         + f"  dmg {r['size']:7.1f} {u}  back {r['back']:6.1f}  width {r['width']:5.2f} mm  broken {r['broken']}")
        else:
            lines.append(f"{r['file']:48s} tip 20/28/36/46 us " + "/".join(f"{r[k]:5.1f}" for k in ("tip20", "tip28", "tip36", "tip46"))
                         + f" mm  branch {r['bp']:5.1f} mm  broken {r['broken']}")
    print("\n".join(lines))
    with open("results/pdlat/summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:] or [""])
