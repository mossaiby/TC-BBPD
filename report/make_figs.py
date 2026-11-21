"""Figures for report/TC-BBPD_report.tex.  Usage: python report/make_figs.py [name ...]  (default: all).
Colours: fixed categorical slots (TC blue, OSB orange, third series aqua); references in grey."""
import os
import sys
import glob
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
os.chdir(ROOT)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap

OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d3"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "lines.linewidth": 1.5, "legend.frameon": False, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef3fb", "#9cc0ec", BLUE, "#123d73"])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=160)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1. the idea
def fig_concept():
    import dyn3d as D3
    off, beta = D3.family_offsets(3, 2)
    rn = np.linalg.norm(off, axis=1)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axs[0]
    ref = np.array([3.0, 1.0]); nref = ref / np.linalg.norm(ref)
    n = off / rn[:, None]
    s2 = 1 - (n @ nref) ** 2
    for o, w in zip(off, s2):
        ax.plot([0, o[0]], [0, o[1]], color=SEQ(0.15 + 0.85 * w), lw=1.0 + 1.6 * w, solid_capstyle="round", zorder=2)
    ax.plot([0, ref[0]], [0, ref[1]], color=ORANGE, lw=3, zorder=3, solid_capstyle="round")
    ax.scatter(off[:, 0], off[:, 1], s=9, color=INK2, zorder=4)
    ax.scatter([0], [0], s=30, color=INK, zorder=5)
    ax.add_patch(plt.Circle((0, 0), 3.5, fill=False, ls="--", color=INK2, lw=0.8))
    ax.annotate(r"bond $\boldsymbol{\xi}$", ref, xytext=(1.2, 2.9), color=ORANGE, fontsize=8, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
    ax.set_aspect("equal"); ax.set_xlim(-3.8, 3.8); ax.set_ylim(-3.8, 3.8); ax.axis("off")
    ax.set_title(r"(a) weight of the other bonds: $\sin^2\theta$", loc="left")
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 0.5, 1]); cb.outline.set_visible(False)
    # (b) pair kernels as a function of the angle between the bonds
    ax = axs[1]
    th = np.linspace(0, 180, 361)
    ax.plot(th, np.sin(np.radians(th)) ** 2, color=BLUE, label=r"TC: $\sin^2\theta$")
    ax.plot(th, np.ones_like(th), color=ORANGE, label="OSB: constant (dilatation)")
    ax.plot(th, np.zeros_like(th), color=INK2, ls=":", label="BB: none")
    ax.set_xlabel(r"angle $\theta$ between the two bonds (deg)"); ax.set_ylabel("pair weight")
    ax.set_xticks([0, 45, 90, 135, 180]); ax.set_ylim(-0.1, 1.25)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.42))
    ax.set_title("(b) coupling kernel of each model", loc="left")
    # (c) axis-aligned kernel: depends on the absolute orientation, not only on theta
    ax = axs[2]
    phi = np.radians(np.linspace(0, 180, 361))
    for a, col, lab in ((0, AQUA, r"$\boldsymbol{\xi}$ along $x$"), (45, MAGENTA, r"$\boldsymbol{\xi}$ at 45°")):
        nr = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        k = 4 * nr[0] * nr[1] * np.cos(phi + np.radians(a)) * np.sin(phi + np.radians(a))
        ax.plot(np.degrees(phi), k, color=col, label=lab)
        ax.plot(np.degrees(phi), np.sin(phi) ** 2, color=BLUE, lw=0.8, ls="--")
    ax.text(100, 1.05, r"TC, both bonds", color=BLUE, fontsize=7)
    ax.set_xlabel(r"angle $\theta$ to the bond (deg)"); ax.set_ylabel("pair weight (normalised)")
    ax.set_xticks([0, 45, 90, 135, 180]); ax.set_ylim(-1.15, 1.3)
    ax.legend(loc="lower left")
    ax.set_title(r"(c) axis-aligned kernel $n_xn_y\,n'_xn'_y$", loc="left")
    fig.tight_layout()
    save(fig, "concept")


def fig_nu_zeta():
    z3 = np.linspace(-0.999, 4.999, 600); z2 = np.linspace(-0.999, 1.999, 600)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ax = axs[0]
    ax.plot(z3, (5 + 9 * z3) / (20 + 16 * z3), color=BLUE, label=r"3D: $\nu=\frac{5+9\zeta}{20+16\zeta}$")
    ax.plot(z2, (2 + 5 * z2) / (6 + 3 * z2), color=AQUA, label=r"2D: $\nu_{2D}=\frac{2+5\zeta}{6+3\zeta}$")
    ax.axhline(0.25, color=INK2, lw=0.8, ls=":"); ax.text(3.0, 0.27, "BB (3D): 1/4", color=INK2, fontsize=7)
    ax.axhline(1 / 3, color=INK2, lw=0.8, ls=":"); ax.text(1.0, 0.36, "BB (2D): 1/3", color=INK2, fontsize=7)
    ax.set_xlabel(r"coupling parameter $\zeta$"); ax.set_ylabel(r"Poisson's ratio")
    ax.set_ylim(-1.05, 1.05); ax.legend(loc="lower right")
    ax.set_title(r"(a) $\nu(\zeta)$ covers the whole admissible range", loc="left")
    ax = axs[1]
    ax.plot(z3, np.ones_like(z3), color=INK2, ls=":", label="1 (BB part)")
    ax.plot(z3, 1 + z3, color=BLUE, label=r"$1+\zeta$ (volumetric, $l=0$)")
    ax.plot(z3, 1 - z3 / 5, color=ORANGE, label=r"$1-\zeta/5$ (deviatoric, $l=2$)")
    ax.axhline(0, color=INK, lw=0.6)
    ax.fill_between([-1, 5], -0.6, 0, color=GRID, alpha=0.6, lw=0)
    ax.set_xlim(-1, 5); ax.set_ylim(-0.6, 6.2)
    ax.set_xlabel(r"$\zeta$ (3D)"); ax.set_ylabel("eigenvalue relative to BB")
    ax.legend(loc="upper left")
    ax.set_title(r"(b) stable for all $-1<\zeta<5$, i.e. $-1<\nu<\frac{1}{2}$", loc="left")
    fig.tight_layout()
    save(fig, "nu_zeta")


# ---------------------------------------------------------------- 2. decomposition (least-squares strain + BB penalty)
def fig_decomposition():
    import dyn3d as D3
    off, beta = D3.family_offsets(3, 2)
    rn = np.linalg.norm(off, axis=1); n = off / rn[:, None]
    ang = np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 180
    eps = np.array([[1.0, 0.35], [0.35, -0.4]]) * 1e-3
    rng = np.random.default_rng(3)
    s = np.einsum("ki,ij,kj->k", n, eps, n) + 0.25e-3 * rng.standard_normal(len(n)) * (rn > 2)   # non-affine part
    w = beta * rn
    phi = D3.mandel_phi(n)
    M = (phi.T * w) @ phi; S = phi.T @ (w * s)
    e_ls = np.linalg.solve(M, S)
    a = np.linspace(0, 180, 361); nn = np.column_stack([np.cos(np.radians(a)), np.sin(np.radians(a))])
    fit = D3.mandel_phi(nn) @ e_ls
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.plot(a, fit * 1e3, color=BLUE, label=r"fitted $\mathbf{n}\cdot\tilde{\boldsymbol{\varepsilon}}_i\cdot\mathbf{n}$ (least squares)")
    ax.scatter(ang, s * 1e3, s=12, color=ORANGE, zorder=3, label=r"bond stretches $s_{ik}$")
    ph_i = D3.mandel_phi(n) @ e_ls
    for x, y0, y1 in zip(ang, ph_i * 1e3, s * 1e3):
        ax.plot([x, x], [y0, y1], color=INK2, lw=0.6)
    ax.set_xlabel("bond direction (deg)"); ax.set_ylabel(r"stretch ($10^{-3}$)")
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.text(0.02, 0.04, r"$W_i=\frac{1}{4}\sum w\,(\mathrm{grey})^2+\frac{1}{2}\tilde{\boldsymbol{\varepsilon}}_i:\mathbf{C}:\tilde{\boldsymbol{\varepsilon}}_i$",
            transform=ax.transAxes, fontsize=8.5, color=INK)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "decomposition")


# ---------------------------------------------------------------- 3. surface effect
def node_energy(variant, X, I, J, b, u, nu, d=2):
    import dyn3d as D3
    m, dx = 3, 1.0
    mdl, info, _ = D3.make_model(variant, 1.0, nu, 1.0, m, dx, X, I, J, b, np.ones(len(I)), 1.0)
    dv, l = mdl._geom(u)
    if variant.startswith("osb"):
        e = l - mdl.r; bm = mdl.beta * mdl.mu
        th = d / mdl.m * mdl._sum(bm * mdl.r * e * mdl.V)
        return (0.5 * mdl.K - mdl.a * mdl.G / (2 * d * d)) * th ** 2 + mdl.a * mdl.G / (2 * mdl.m) * mdl._sum(bm * mdl.V * e * e)
    s = (l - mdl.r) / mdl.r
    ws = mdl.cb * mdl.mu * mdl.r * mdl.V * s
    S = mdl._moments(ws)
    return 0.25 * mdl._sum(ws * s) + 0.5 * np.einsum("na,nab,nb->n", S, mdl.Q, S)


def fig_surface():
    import dyn3d as D3
    nx, ny, dx, nu = 24, 16, 1.0, 0.3
    keep = np.ones((nx, ny), bool)
    X = D3.grid(keep.shape, dx, (0, 0))
    _, I, J, b = D3.make_bonds(keep, dx, 3)
    lam, mu, _, _ = D3.lame(1.0, nu, 2, "tc")
    cases = {"uniaxial $\\varepsilon_{xx}$": np.array([[1, 0], [0, 0]]) * 1e-3, "shear $\\varepsilon_{xy}$": np.array([[0, 1], [1, 0]]) * 0.5e-3}
    models = (("bb", "BB ($\\nu_{2D}=1/3$)"), ("osb", "OSB"), ("tc", "TC"), ("tc:LPS", "TC, surface-corrected (S)"))
    fig, axs = plt.subplots(len(cases), len(models), figsize=(7.4, 3.7))
    div = LinearSegmentedColormap.from_list("div", [ORANGE, "#f7f6f3", BLUE])
    for i, (cname, eps) in enumerate(cases.items()):
        u = X @ eps.T
        for j, (v, vname) in enumerate(models):
            nuv = 1 / 3 if v == "bb" else nu
            vv = "tc" if v == "bb" else v
            Wn = node_energy(vv, X, I, J, b, u, nuv)
            lm, mm, _, _ = D3.lame(1.0, nuv, 2, "tc")
            Wc = 0.5 * lm * np.trace(eps) ** 2 + mm * (eps * eps).sum()
            R = (Wn / Wc - 1).reshape(nx, ny).T * 100
            ax = axs[i, j]
            im = ax.imshow(R, origin="lower", cmap=div, vmin=-40, vmax=40, extent=[0, nx, 0, ny])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(vname, fontsize=8)
            if j == 0:
                ax.set_ylabel(cname, fontsize=8)
            ax.text(0.5, -0.06, f"corner {R[0, 0]:+.0f}%   mid-edge {R[ny // 2, 0]:+.0f}%",
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=INK2)
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02); cb.set_label("node energy error (%)"); cb.outline.set_visible(False)
    save(fig, "surface")


# ---------------------------------------------------------------- 4. nu -> 1/2: dispersion and time step
def fig_dispersion():
    import dispersion as DP
    nus = (0.3, 0.45, 0.49)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, nu in zip(axs, nus):
        for mdl, col, lab in (("tcS", BLUE, "TC (S)"), ("osb", ORANGE, "OSB")):
            p = DP.setup(mdl, nu, 3)
            ks, om = DP.branches(p, [1, 0, 0], np.pi, nk=120)
            cs = np.sqrt(p["mu"]); cp = np.sqrt(p["lam"] + 2 * p["mu"])
            ax.plot(ks / np.pi, om[:, 0] / cs, color=col, label=f"{lab}, transverse")
            ax.plot(ks / np.pi, om[:, -1] / cs, color=col, ls="--", label=f"{lab}, longitudinal")
        ax.plot(ks / np.pi, ks, color=INK2, lw=0.8, ls=":", label="continuum, transverse")
        ax.set_title(f"$\\nu$ = {nu}  ($c_p/c_s$ = {cp / cs:.1f})", loc="left")
        ax.set_xlabel(r"$k\,\Delta x/\pi$  (along [100])")
        ax.set_ylim(0, 5.2)
    axs[0].set_ylabel(r"$\omega\,\Delta x/c_s$")
    axs[0].legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "dispersion")


def fig_dt_nu():
    import dispersion as DP
    nus = np.array([0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.47, 0.49, 0.495])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for d, ax in zip((3, 2), axs):
        for mdl, col, lab in (("tcS", BLUE, "TC (S)"), ("osb", ORANGE, "OSB")):
            wm, ts = [], []
            for nu in nus:
                p = DP.setup(mdl, nu, d)
                ks = np.linspace(0.2, 1, 9) * np.pi
                dirs = [[1, 0, 0], [1, 1, 0], [1, 1, 1]] if d == 3 else [[1, 0], [1, 1]]
                best, tsw = 0, 0
                for kd in dirs:
                    kd = np.array(kd, float) / np.linalg.norm(kd)
                    for kk in ks:
                        ev = np.linalg.eigvalsh(2 * DP.H(p, kk * kd))
                        best = max(best, ev.max())
                    k_, om = DP.branches(p, kd, np.pi, nk=40)
                    tsw = max(tsw, om[:, 0].max())
                cp = np.sqrt(p["lam"] + 2 * p["mu"]); cs = np.sqrt(p["mu"])
                wm.append(np.sqrt(best) / cp); ts.append(tsw / cs)
            ax.plot(nus, wm, color=col, marker="o", ms=3, label=f"{lab}: $\\omega_{{max}}\\Delta x/c_p$")
            ax.plot(nus, ts, color=col, ls="--", marker="s", ms=3, label=f"{lab}: max transverse $\\omega\\Delta x/c_s$")
        ax.set_xlabel(r"$\nu$" + (" (plane strain)" if d == 2 else ""))
        ax.set_title(f"({'a' if d == 3 else 'b'}) {d}D, m = 3", loc="left")
        ax.set_ylim(0, None)
    axs[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "dt_nu")


# ---------------------------------------------------------------- 5. crack-orientation dependence of G
def fig_orientation():
    import orientation as OR
    phis = np.radians(np.linspace(0, 90, 13))
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    styles = {0.2: "-", 0.3: "--", 0.43: ":"}
    for nu2d in (0.2, 0.3, 0.43):
        G = OR.G_of_angle(OR.make("szg", nu2d), phis, nz=80)
        ax.plot(np.degrees(phis), G / G[0], color=AQUA, ls=styles[nu2d], label=f"axis-aligned kernel, $\\nu_{{2D}}$ = {nu2d}")
    for mdl, col, lab in (("tc", BLUE, "TC (any $\\nu$)"), ("osb", ORANGE, "OSB (any $\\nu$)")):
        G = OR.G_of_angle(OR.make(mdl, 0.3), phis[::3], nz=80)
        ax.plot(np.degrees(phis[::3]), G / G[0], color=col, marker="o" if mdl == "tc" else "x", ms=5, lw=0 if mdl == "osb" else 1.5, label=lab)
    ax.set_xlabel(r"crack-plane angle to the $x$ axis (deg)"); ax.set_ylabel(r"$G(\varphi)/G(0)$")
    ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "orientation")


# ---------------------------------------------------------------- 6. 3D Kalthoff-Winkler convergence (kw3d.c runs)
DMG = LinearSegmentedColormap.from_list("dmg", ["#ffffff", "#f6c9b3", ORANGE, "#7a2a0b"])


def damage_image(ax, X, dmg, h, ylim=(0, 100)):
    ix = np.round(X[:, 0] / h - 0.5).astype(int); iy = np.round((X[:, 1] + 0.1) / h - 0.5).astype(int)
    img = np.full((iy.max() + 1, ix.max() + 1), np.nan); img[iy, ix] = dmg
    ext = [0, 100, -100, 100]
    cm = DMG.copy(); cm.set_bad("#e8e7e3")
    ax.imshow(img, origin="lower", extent=ext, cmap=cm, vmin=0, vmax=0.6, interpolation="nearest")
    ax.set_ylim(*ylim); ax.set_xlim(0, 100); ax.grid(False)
    ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])


def fig_kw3d():
    import a3dlib
    files = {("tc:LPS", 1): "results/3d/kalthoff_tc_LPS_m3_dx1_c.npz", ("tc", 1): "results/3d/kalthoff_tc_m3_dx1_c.npz",
             ("osb", 1): "results/3d/kalthoff_osb_m3_dx1_c.npz"}
    for v in ("tc_LPS", "tc", "osb"):
        for dx in ("0.5", "0.25"):
            files[(v.replace("_", ":"), float(dx))] = f"results/3d/kalthoff_{v}_m3_dx{dx}_c.npz"
    names = {"tc:LPS": "TC (LPS)", "tc": "TC", "osb": "OSB"}
    fig = plt.figure(figsize=(7.4, 6.4))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 1.25])
    ang = {}
    for i, v in enumerate(("tc:LPS", "tc", "osb")):
        for j, dx in enumerate((1, 0.5, 0.25)):
            z = np.load(files[(v, dx)], allow_pickle=True)
            X = z["X"].astype(float); dmg = z["snaps"][-1]; h = dx * 1e-3
            zs = np.unique(np.round(X[:, 2] / h)); mid = np.isclose(np.round(X[:, 2] / h), zs[len(zs) // 2])
            ax = fig.add_subplot(gs[i, j])
            damage_image(ax, X[mid], dmg[mid], h)
            if i == 0:
                ax.set_title(f"$\delta$ = {3 * dx:g} mm", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"{names[v]}\ny (mm)")
            if i == 2:
                ax.set_xlabel("x (mm)")
            ang[(v, dx)] = a3dlib.angles(X, dmg, 3 * h)
    ax = fig.add_subplot(gs[:, 3])
    for v, col in (("tc:LPS", BLUE), ("tc", AQUA), ("osb", ORANGE)):
        for b, ls in ((0, "-"), (1, "--")):
            ax.plot([3, 1.5, 0.75], [ang[(v, dx)][b] for dx in (1, 0.5, 0.25)], color=col, ls=ls, marker="o", ms=3.5,
                    label=f"{names[v]}, {'3-25' if b == 0 else '25-50'} mm")
    ax.axhspan(67.1, 67.6, color=GRID, alpha=0.8, lw=0); ax.text(2.9, 67.2, "2D, δ = 0.75 mm,\n25–50 mm band", fontsize=6.5, color=INK2)
    ax.invert_xaxis(); ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([3, 1.5, 0.75]); ax.set_xticklabels(["3", "1.5", "0.75"])
    ax.set_xlabel(r"horizon $\delta$ (mm)"); ax.set_ylabel("crack angle (deg)")
    ax.legend(fontsize=6.3, loc="lower right")
    ax.set_title("main-crack angle", fontsize=8.5)
    fig.tight_layout()
    save(fig, "kw3d")


FIGS = {k[4:]: v for k, v in globals().items() if k.startswith("fig_")}
if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
