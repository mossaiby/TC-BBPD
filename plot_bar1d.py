"""Convergence of perifit's 1-D bar (results/bar1d.txt from bar1d.py): relative L2 error vs N, m = 4 and 3.
Top row: BB / TC variants and perifit's BB corrections.  Bottom row: OSB variants, including OSB with perifit's
nodal and bond weights (README rule for state-based solvers, analytic m).
Writes report/figs/bar1d.pdf/.png.   Usage: python plot_bar1d.py"""
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

txt = open("results/bar1d.txt").read()
blocks = {}
for m, body in re.findall(r"m = (\d+)\s+relative.*?\n(.*?)strain error", txt, re.S):
    lines = body.strip().splitlines()
    names = lines[0].split()[1:]
    names = names[:-2] + ["perifit nodal", "perifit bond"]
    rows = [[float(v) for v in re.sub(r"\(perifit PD.*\)", "", l).split()] for l in lines[1:]]
    blocks[int(m)] = (dict(zip(names, range(1, len(names) + 1))), np.array(rows))

ROWS = [
    ("BB and TC", {
        "bb":            ("BB, c = 2/δ² (perifit 'standard PD')", "#9a9a92", "-", "o"),
        "bb:L":          ("BB:L = TC:L",   "#2a78d6", "-", "s"),
        "bb:LP":         ("BB:LP = TC:LP", "#1baf7a", "-", "D"),
        "tc:S":          ("TC:S",          "#eb6834", "-", "^"),
        "tc:PS":         ("TC:PS",         "#eda100", "-", "v"),
        "perifit nodal": ("BB + perifit nodal weights", "#222222", "--", "x"),
        "perifit bond":  ("BB + perifit bond weights",  "#222222", ":", "+"),
    }),
    ("OSB (LPS)", {
        "osbf":          ("OSB, analytic m, uncorrected", "#9a9a92", "-", "o"),
        "osbf:N":        ("OSB + perifit nodal weights", "#008300", "--", "x"),
        "osbf:B":        ("OSB + perifit bond weights", "#e34948", "-", "P"),
        "osbf:WB":       ("OSB ω = 1/r + perifit bond = BB + bond", "#222222", ":", "+"),
        "osb":           ("OSB, own m_i (ω = 1)", "#6250d6", "-", "<"),
        "osb:P":         ("OSB:P, own m_i", "#e87ba4", "-", ">"),
        "osb:W":         ("OSB ω = 1/r, own m_i = TC:S", "#eb6834", "-", "^"),
    }),
]
fig, axs = plt.subplots(2, 2, figsize=(8.6, 8.4), sharey=True, sharex=True)
for row, (title, style) in enumerate(ROWS):
    for col, m in enumerate((4, 3)):
        ax = axs[row, col]
        idx, d = blocks[m]
        N = d[:, 0]
        for nm, (lab, c, ls, mk) in style.items():
            ax.loglog(N, d[:, idx[nm]], ls=ls, color=c, marker=mk, ms=5, lw=1.6, label=lab)
        ax.loglog(N, 0.06 / N, color="#bbbbbb", lw=0.8, ls="-.")
        ax.text(N[1], 0.06 / N[1] * 0.6, "slope −1", fontsize=8, color="#777777", va="top")
        ax.set_title(f"{title},  m = {m}", fontsize=9.5)
        ax.set_xticks(N); ax.set_xticklabels([f"{n:g}" for n in N]); ax.minorticks_off()
        ax.grid(True, which="major", color="#e5e5e5", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if col == 0:
            ax.set_ylabel("relative L2 displacement error")
        if row == 1:
            ax.set_xlabel("nodes N (Δx = 1/N)")
    h, l = axs[row, 0].get_legend_handles_labels()
    axs[row, 1].legend(h, l, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(f"report/figs/bar1d.{e}", dpi=200, bbox_inches="tight")
