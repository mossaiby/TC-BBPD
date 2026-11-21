"""CSV data for the paper's gnuplot figures that were first drawn with matplotlib.

Writes paper/Figures/data/:
  ex1_<model>_<case>.csv   nodal energy error (%) on the free 24 x 16 plate, m = 3, nu = 0.3 (BB at 1/3):
                           rows x, y, err  (cell centres, for 'with image'); plus ex1_labels.csv (corner, mid-edge)
  ex2_<grid>_<case>.csv    periodic strip, stiffness error (%) vs n = 1/dx: n, BB, nodal, bond, TCS, TCPS
  ex3_bar_m<m>.csv         perifit's 1D bar, relative L2 error vs N for every model column of results/bar1d.txt
  ex6_kw_<variant>.csv     3D Kalthoff-Winkler (m 3, dx EX6_DX mm, default 0.25, lattice), final damage averaged
                           through the thickness: rows x, y (mm, cell centres, for 'with image'), damage;
                           the notch slots (no nodes) are written as damage 1
Usage:  python paper_figdata.py [ex1 ex2 ex3 ex6]   (no argument: all)"""
import csv
import os
import re
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "paper", "Figures", "data")
os.makedirs(OUT, exist_ok=True)


def ex1():
    sys.path.insert(0, os.path.join(ROOT, "report"))
    import make_figs as MF                     # node_energy(); chdir's to ROOT
    import dyn3d as D3
    nx, ny, dx, nu = 24, 16, 1.0, 0.3
    X = D3.grid((nx, ny), dx, (0, 0))
    _, I, J, b = D3.make_bonds(np.ones((nx, ny), bool), dx, 3)
    cases = {"uniaxial": np.array([[1, 0], [0, 0]]) * 1e-3, "shear": np.array([[0, 1], [1, 0]]) * 0.5e-3}
    models = {"bb": "tc", "osb": "osb", "tc": "tc", "tcs": "tc:LPS"}
    lab = open(os.path.join(OUT, "ex1_labels.csv"), "w")
    lab.write("model,case,corner,midedge,min,max\n")
    for cname, eps in cases.items():
        u = X @ eps.T
        for key, v in models.items():
            nuv = 1 / 3 if key == "bb" else nu
            Wn = MF.node_energy(v, X, I, J, b, u, nuv)
            lm, mm, _, _ = D3.lame(1.0, nuv, 2, "tc")
            Wc = 0.5 * lm * np.trace(eps) ** 2 + mm * (eps * eps).sum()
            R = (Wn / Wc - 1).reshape(nx, ny) * 100          # R[ix, iy]
            with open(os.path.join(OUT, f"ex1_{key}_{cname}.csv"), "w") as f:
                f.write("x,y,err\n")
                for iy in range(ny):
                    for ix in range(nx):
                        f.write(f"{ix + 0.5},{iy + 0.5},{R[ix, iy]:.4f}\n")
                    f.write("\n")
            lab.write(f"{key},{cname},{R[0, 0]:.1f},{R[0, ny // 2]:.1f},{R.min():.2f},{R.max():.2f}\n")
            print(f"ex1 {key:4s} {cname:8s} corner {R[0, 0]:+6.1f}  mid-edge {R[0, ny // 2]:+6.1f}  range {R.min():+.2f} {R.max():+.2f}")
    lab.close()


def ex2():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "surface", "strip_conv_m4.csv"))))
    for g in ("cell", "vertex", "trap"):
        for case in ("tension", "bending"):
            rr = sorted((r for r in rows if r["grid"] == g and r["case"] == case), key=lambda r: -float(r["dx"]))
            with open(os.path.join(OUT, f"ex2_{g}_{case}.csv"), "w") as f:
                f.write("n,BB,nodal,bond,TCS,TCPS\n")
                for r in rr:
                    vals = [float(r[k]) * 100 for k in ("BB", "nodal", "bond", "TC:S", "TC:PS")]
                    f.write(f"{round(1 / float(r['dx']))}," + ",".join(f"{v:.6e}" for v in vals) + "\n")
    print("ex2 written")


def ex3():
    txt = open(os.path.join(ROOT, "results", "bar1d.txt")).read()
    for m, body in re.findall(r"m = (\d+)\s+relative.*?\n(.*?)strain error", txt, re.S):
        lines = body.strip().splitlines()
        names = lines[0].split()[1:]
        names = names[:-2] + ["perifit_nodal", "perifit_bond"]
        with open(os.path.join(OUT, f"ex3_bar_m{m}.csv"), "w") as f:
            f.write(",".join(["N"] + [n.replace(":", "_") for n in names]) + "\n")
            for l in lines[1:]:
                f.write(",".join(re.sub(r"\(perifit PD.*\)", "", l).split()) + "\n")
    print("ex3 written")


KW6 = ["tc_LS", "tc_LPS", "osb", "osb_P", "tc_LS_in_osb", "tc_LS_in_bb"]
KW6_DX = os.environ.get("EX6_DX", "0.25")       # grid spacing (mm) of the runs drawn in Fig. 7


def family_weight(present, m, prof):
    """Sum of the lattice bond weights beta_k g(r_k) to the present sites (as pdlat.c den[i]), for every site."""
    from scipy.ndimage import correlate
    R = int(np.ceil(m + 0.5))
    a = np.arange(-R, R + 1)
    rn = np.sqrt(a[:, None, None] ** 2 + a[None, :, None] ** 2 + a[None, None, :] ** 2)
    beta = np.where(rn <= m - 0.5, 1.0, m + 0.5 - rn).astype(np.float32).astype(float)
    g = np.clip(1 - (rn / m) ** 2, 0, None) if prof else np.ones_like(rn)
    w = np.where((rn > 0) & (rn <= m + 0.5), beta * g, 0.0)
    return correlate(present.astype(float), w, mode="constant", cval=0.0)


def ex6():
    """Damage relative to the plate before the notches are cut: the notch nodes count as fully damaged, and the
    bonds their neighbours lose to the notch count as broken (pdlat.c measures damage against the notched family)."""
    for v in KW6:
        z = np.load(os.path.join(ROOT, "results", "pdlat", f"kalthoff_{v}_d3_m3_dx{KW6_DX}_t9_s0.npz"), allow_pickle=True)
        info = z["info"][0]
        h = info["dx"]
        X = z["X"].astype(float)
        nx, ny, nz = (int(round(L / h)) for L in (0.1, 0.2, 9e-3))
        ix = np.rint(X[:, 0] / h - 0.5).astype(int)
        iy = np.rint((X[:, 1] + 0.1) / h - 0.5).astype(int)
        iz = np.rint(X[:, 2] / h - 0.5).astype(int)
        keep = np.zeros((nx, ny, nz), bool); keep[ix, iy, iz] = True
        D3 = np.ones((nx, ny, nz))                                    # removed notch nodes: all bonds lost
        Dn = z["snaps"][-1].astype(float)
        if info.get("dmg_ref") == "plate":                            # solver already refers to the un-notched plate
            D3[ix, iy, iz] = Dn
        else:                                                         # older runs: damage against the notched family
            own = family_weight(keep, info["m"], info["prof"])
            full = family_weight(np.ones_like(keep), info["m"], info["prof"])
            D3[ix, iy, iz] = 1 - (1 - Dn) * own[ix, iy, iz] / full[ix, iy, iz]
        D = D3.mean(axis=2)
        y0 = -100 + 0.5 * h * 1e3
        with open(os.path.join(OUT, f"ex6_kw_{v}.csv"), "w") as f:
            for i in range(nx):
                f.write(chr(10).join(f"{(i + 0.5) * h * 1e3:.2f},{y0 + j * h * 1e3:.2f},{D[i, j]:.3f}" for j in range(ny)))
                f.write(chr(10) * 2)
    print("ex6 written")


def _cols(t):
    t.columns = [c.replace(":", "").replace("|", "_") for c in t.columns]
    return t


def ex45():
    """Examples 4 and 5 (boundary-layer hybrids) from results/hybrid/*_m4.csv, in percent."""
    import pandas as pd
    hyb = os.path.join(ROOT, "results", "hybrid")
    d = pd.read_csv(os.path.join(hyb, "strip_m4.csv"))
    for case in ("tension", "bending"):
        for nu, tag in ((1 / 3, "13"), (0.3, "03")):
            q = d[(abs(d.nu - nu) < 1e-3) & (d.case == case)]
            t = _cols(q.pivot(index="n", columns="model", values="stiff_err").abs() * 100)
            t.to_csv(os.path.join(OUT, f"ex4_{case}_nu{tag}.csv"))
    h = pd.read_csv(os.path.join(hyb, "hole_m4.csv"))
    t = _cols(h[abs(h.nu - 1 / 3) < 1e-3].pivot(index="n", columns="model", values="u_err") * 100)
    t.to_csv(os.path.join(OUT, "ex5_uerr_nu13.csv"))
    p = pd.read_csv(os.path.join(hyb, "hole_profile_m4.csv"))
    q = p[(abs(p.nu - 1 / 3) < 1e-3) & (p.n == 30)]
    w = _cols(q.pivot_table(index="y", columns="model", values="hoop"))
    ref = q[q.model == "TC:S"].set_index("y")[["hoop_exact_pp", "hoop_kirsch"]]
    w.join(ref).to_csv(os.path.join(OUT, "ex5_hoop_n30.csv"))
    print("ex4, ex5 written")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["ex2", "ex3", "ex1", "ex45", "ex6"]
    for name in todo:
        globals()[name]()
