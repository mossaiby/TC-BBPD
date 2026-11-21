"""Final damage of the 2D Kalthoff-Winkler runs at nu = 0.3, 0.45, 0.49 (m = 3, dx = 0.25 mm, seed 0), rows = variants.
Writes report/figs/kw_nu.pdf/.png.   Usage: python plot_kw_nu.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARS = [("tc-strain", "TC"), ("tc-strain_LPS", "TC:LPS"), ("osb-strain", "OSB"), ("osb-strain_P", "OSB:P")]
NUS = [("", r"$\nu=0.3$"), ("_nu0.45", r"$\nu=0.45$"), ("_nu0.49", r"$\nu=0.49$")]
fig, ax = plt.subplots(len(VARS), len(NUS), figsize=(5.0, 8.6), sharex=True, sharey=True)
for i, (v, vn) in enumerate(VARS):
    for j, (s, sn) in enumerate(NUS):
        a = ax[i, j]
        z = np.load(f"results/pdlat/kalthoff_{v}{s}_d2_m3_dx0.25_s0.npz", allow_pickle=True)
        X = z["X"].astype(float) * 1e3
        dm = z["snaps"][-1].astype(float)
        k = dm > 0.05
        a.scatter(X[k, 0], X[k, 1], c=dm[k], s=0.05, cmap="Greys", vmin=0, vmax=1, rasterized=True, linewidths=0)
        a.set_aspect("equal"); a.set_xlim(X[:, 0].min(), X[:, 0].max()); a.set_ylim(X[:, 1].min(), X[:, 1].max())
        a.tick_params(labelsize=7)
        for sp in a.spines.values():
            sp.set_linewidth(0.5)
        if i == 0:
            a.set_title(sn, fontsize=9)
        if j == 0:
            a.set_ylabel(vn, fontsize=9)
        b = int(z["info"][0]["broken"])
        a.text(0.03, 0.97, f"{b / 1e3:.0f}k bonds", transform=a.transAxes, fontsize=7, va="top")
fig.tight_layout(pad=0.4)
for e in ("pdf", "png"):
    fig.savefig(f"report/figs/kw_nu.{e}", dpi=200)
