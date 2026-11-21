"""Driver for kw3d.exe (compiled lattice solver for the 3D Kalthoff-Winkler plate, same model as dyn3d.py).

Usage: python kw3d_run.py check tc|tc:LPS|osb [thick_mm]       accelerations against dyn3d.py at dx = 1 mm
       python kw3d_run.py run   tc|tc:LPS|osb dx_mm [thick_mm] [dt]
Writes results/3d/kalthoff_<variant>_m3_dx<dx>_c.npz in the dyn3d.py format (X, u, snaps, snap_t, info)."""
import os
import subprocess
import sys
import numpy as np
import dyn3d as D3
import dyn_tcbbpd as D2

E, NU, RHO, G0, M = 190e9, 0.30, 8000.0, 22170.0, 3
EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kw3d.exe")
MODEL = {"tc": 0, "tc:LPS": 1, "osb": 2}


def consts(variant, dx):
    keep = np.ones((2, 2, 2), bool)
    X = D3.grid(keep.shape, dx, (0, 0, 0))
    _, I, J, b = D3.make_bonds(keep, dx, M)
    _, info, s0 = D3.make_model(variant, E, NU, G0, M, dx, X, I, J, b, np.ones(len(I)), RHO)
    lam, mu, _, _ = D3.lame(E, NU, 3, variant)
    return info, dict(c=info.get("c", 0.0), zeta=info.get("zeta", 0.0), s0=s0, lam=lam, mu=mu,
                      K=info.get("K", 0.0), G=info.get("G", 0.0))


def args(variant, dx, thick, T, dt, out):
    _, k = consts(variant, dx)
    return [EXE, str(MODEL[variant]), str(M), repr(float(dx * 1e3)), repr(float(thick * 1e3)), repr(float(T)), repr(float(k["c"])), repr(float(k["zeta"])),
            repr(float(k["s0"])), repr(float(k["lam"])), repr(float(k["mu"])), repr(float(k["K"])), repr(float(k["G"])), repr(float(dt)), out]


def check(variant, thick=3e-3, dx=1e-3):
    """Build the dyn3d.py Kalthoff model and compare accelerations at a random displacement (no breaking)."""
    Lx, Ly, yn, ln, wn = 0.1, 0.2, 0.025, 0.05, 1.5e-3
    shape = (int(round(Lx / dx)), int(round(Ly / dx)), max(1, int(round(thick / dx))))
    Xall = D3.grid(shape, dx, (0.0, -Ly / 2, 0.0))
    Xg = Xall.reshape(*shape, 3)
    keep = ~((Xg[..., 0] < ln) & (np.abs(np.abs(Xg[..., 1]) - yn) < wn / 2 + 1e-12))
    _, I, J, beta = D3.make_bonds(keep, dx, M)
    X = Xall[keep.ravel()]
    mu = np.ones(len(I), np.float32)
    for yc in (yn, -yn):
        mu[D2.cut_bonds(X, I, J, yc, -1.0, ln)] = 0.0
    model, _, _ = D3.make_model(variant, E, NU, G0, M, dx, X, I, J, beta, mu, RHO)
    model.s0 = np.inf
    u = 1e-4 * dx * np.random.default_rng(0).standard_normal(X.shape)
    a_py = model.accel(u)
    tmp = "results/3d/_check"
    u.astype(np.float64).tofile(tmp + "_u.bin")
    r = subprocess.run(args(variant, dx, thick, 1e-6, 1e-9, tmp + ".bin") + ["check", tmp + "_u.bin", tmp + "_a.bin"],
                       capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    a_c = np.fromfile(tmp + "_a.bin").reshape(-1, 3)
    for f in ("_u.bin", "_a.bin"):
        os.remove(tmp + f)
    err = np.abs(a_c - a_py).max() / np.abs(a_py).max()
    print(f"{variant:7s} nodes {len(X)} (C {len(a_c)}), python bonds {len(I)} (pre-cut {(mu == 0).sum()}): "
          f"max|a_C - a_py|/max|a_py| = {err:.1e}")


def run(variant, dx, thick=9e-3, T=90e-6, dt=0.0):
    os.makedirs("results/3d", exist_ok=True)
    tag = f"kalthoff_{variant.replace(':', '_')}_m{M}_dx{dx * 1e3:g}"
    tag += "_c"                                    # compiled-solver result; dyn3d.py writes the plain name
    raw = f"results/3d/{tag}.bin"
    info, k = consts(variant, dx)
    print({"variant": variant, "dx": dx, **k}, flush=True)
    r = subprocess.run(args(variant, dx, thick, T, dt, raw))
    if r.returncode:
        sys.exit(r.returncode)
    with open(raw, "rb") as f:
        n = int(np.fromfile(f, np.int64, 1)[0]); ns = int(np.fromfile(f, np.int32, 1)[0])
        snap_t = np.fromfile(f, np.float64, ns); dt = float(np.fromfile(f, np.float64, 1)[0])
        X = np.fromfile(f, np.float32, 3 * n).reshape(n, 3); u = np.fromfile(f, np.float32, 3 * n).reshape(n, 3)
        snaps = np.fromfile(f, np.float32, ns * n).reshape(ns, n); broken = int(np.fromfile(f, np.int64, 1)[0])
    shape_z = max(1, int(round(thick / dx)))
    info = dict(case="kalthoff3d", variant=variant, solver="kw3d.c", dmg_ref="plate", **info, m=M, dx=dx, thick=shape_z * dx,
                delta=M * dx, dt=dt, nodes=n, broken=broken)
    np.savez_compressed(f"results/3d/{tag}.npz", X=X, u=u, snaps=snaps, snap_t=snap_t, info=np.array([info], dtype=object))
    os.remove(raw)
    print("wrote", f"results/3d/{tag}.npz", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2], thick=float(sys.argv[3]) * 1e-3 if len(sys.argv) > 3 else 3e-3)
    else:
        a = sys.argv[2:]
        run(a[0], float(a[1]) * 1e-3, thick=float(a[2]) * 1e-3 if len(a) > 2 else 9e-3,
            dt=float(a[3]) if len(a) > 3 else 0.0)
