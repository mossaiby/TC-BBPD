"""
Phase 4 step 2: J2 plasticity on the least-squares strain of S (dyn_tcbbpd.Model.set_plastic).

python plastic_test.py      1. homogeneous strain path (load, reverse, unload): every node (boundary included) follows
                               the single-point J2 return map exactly; interior forces vanish;
                            2. forces = -dE/du with a frozen non-zero plastic state;
                            3. dynamics without fracture: U + K + Wp = E0 (energy balance with plastic work).
"""
import numpy as np
import dyn_tcbbpd as D

E, NU, RHO = 200e9, 0.3, 7800.0
SY, H = 400e6, 2e9


def single_point(path, C, G2):
    """Reference: 2D J2 radial return at one material point for a strain path (Mandel)."""
    ep, al, out = np.zeros(3), 0.0, []
    for e in path:
        sig = C @ (e - ep)
        tr = sig[0] + sig[1]
        dev = sig - np.array([tr / 2, tr / 2, 0.0])
        seq = np.sqrt(1.5 * dev @ dev)
        f = seq - (SY + H * al)
        if f > 0:
            dg = f / (3 * G2 + H)
            dep = 1.5 * dg / seq * dev
            ep += dep; al += dg
            sig = sig - C @ dep
        out.append(sig.copy())
    return np.array(out)


def plate(nx=30, ny=20, m=3, dx=1e-3):
    X, _ = D.grid(nx, ny, dx, 0.0, 0.0)
    _, I, J, beta = D.make_bonds(np.ones((nx, ny), bool), dx, m)
    model, info, _ = D.make_model(f"tc:LPS+y{SY / 1e6:g}+h{H / 1e6:g}", E, NU, 1.0, m * dx, X, I, J, beta,
                                  np.ones(len(I)), dx * dx, RHO, dx=dx)
    model.s0 = np.inf
    return X, model


def main():
    print("1. homogeneous path (uniaxial-strain load in x with shear, then reversal and unloading)")
    X, model = plate()
    d1 = np.array([1.0, 0.0, 0.4])
    amp = np.concatenate([np.linspace(0, 6e-3, 60), np.linspace(6e-3, -3e-3, 90), np.linspace(-3e-3, 0, 30)])
    path = amp[:, None] * d1
    ref = single_point(path, model.C, model.G2)
    errs, ferr = [], []
    ctr = np.argmin(np.linalg.norm(X - X.mean(0), axis=1))
    inner = np.all((X > X.min(0) + 4e-3) & (X < X.max(0) - 4e-3), axis=1)
    for k, e in enumerate(path):
        eps = np.array([[e[0], e[2] / D.SQ2], [e[2] / D.SQ2, e[1]]])
        u = X @ eps.T
        a = model.accel(u)                                  # return map happens here
        _, _, s = model._stretch(u)
        S = model._moments(model.cb * model.mu * model.r * model.V * s)
        sig = model.node_stress(S)
        errs.append(np.abs(sig - ref[k]).max() / SY)
        ferr.append(np.abs(a[inner]).max() * RHO * model.V / (SY * 1e-3))
    print(f"   max |sigma_node - sigma_ref| / sigma_y over all nodes and steps = {max(errs):.1e} "
          f"(nonlinear stretch; strains up to 6e-3)")
    print(f"   max interior force / (sigma_y dx) = {max(ferr):.1e}   final eps_p (centre) = {np.round(model.ep[ctr], 5)}"
          f"   all nodes equal: {np.ptp(model.ep, axis=0).max():.1e}")
    print(f"   reference peak sigma_eq: {np.sqrt(1.5 * ((ref - ref[:, :2].mean(1, keepdims=True) * np.array([1, 1, 0])) ** 2).sum(1)).max() / 1e6:.0f} MPa")

    print("2. forces = -dE/du with a frozen plastic state")
    X, model = plate(14, 11)
    rng = np.random.default_rng(0)
    model.ep = 1e-3 * rng.standard_normal((model.n, 3)); model.plastic_update = False
    model.mu[rng.random(len(model.mu)) < 0.2] = 0.0
    u = 1e-6 * rng.standard_normal(X.shape)
    f = model.accel(u) * RHO * model.V
    err, h = 0.0, 1e-10
    for i in rng.integers(0, model.n, 5):
        for c in (0, 1):
            up, um = u.copy(), u.copy(); up[i, c] += h; um[i, c] -= h
            fd = -(model.energy(up) - model.energy(um)) / (2 * h)
            err = max(err, abs(f[i, c] - fd) / abs(fd))
    print(f"   max rel error {err:.1e}")

    print("3. energy balance in dynamics (free 40 x 40 mm plate, initial shear velocity field, no fracture)")
    X, model = plate(40, 40)
    dt = D.time_step(model)
    xc = X - X.mean(0)
    v = np.column_stack([60.0 * np.sin(np.pi * xc[:, 1] / 0.04), 40.0 * np.sin(np.pi * xc[:, 0] / 0.04)])
    u = np.zeros_like(X)
    E0 = 0.5 * RHO * model.V * (v * v).sum()
    a = model.accel(u)
    worst = 0.0
    for step in range(1, 1501):
        v += 0.5 * dt * a; u += dt * v; a = model.accel(u); v += 0.5 * dt * a
        if step % 100 == 0:
            U, K = model.energy(u), 0.5 * RHO * model.V * (v * v).sum()
            worst = max(worst, abs(U + K + model.Wp - E0) / E0)
            if step % 500 == 0:
                print(f"   step {step}: K/E0={K / E0:.3f}  U/E0={U / E0:.3f}  Wp/E0={model.Wp / E0:.3f}  "
                      f"|U+K+Wp-E0|/E0={abs(U + K + model.Wp - E0) / E0:.1e}  yielded nodes {(model.alp > 0).mean():.0%}")
    print(f"   max balance error {worst:.1e}")


if __name__ == "__main__":
    main()
