"""TC-BBPD surface correction (S) against perifit (nodal / bond weights) on perifit's own static benchmarks.

The problems, grids, horizons, loads, prescribed displacements and error measure are perifit's
(perifit.benchmarks.cantilever: unit square, plane stress nu = 1/3, exact displacement on the x = 0 column,
parabolic end shear on x = 1; relative L2 displacement error over all nodes).  Only the stiffness changes.

Linearised TC-BBPD (dyn3d.TC with small displacements), bond b = (i, j), s_b = n_b.(u_j - u_i)/r_b:
    E = sum_b 1/2 k_b V_i V_j s_b^2 + sum_i V_i 1/2 S_i.Q_i.S_i,   k_b = c g_b r_b,   S_i = sum_{j} k_b V_j s_b phi_b
    K = B^T diag(k V_i V_j) B + G^T diag(V_i Q_i) G,   G = rows S_i(u)
  'tc'    : Q_i = zeta/(2N_i)(...)  -- zeta = 0 at nu = 1/3 plane stress, so tc = standard BB here
  'tc:S'  : Q_i = M_i^-1 (C - M_i/2) M_i^-1  (nodal energy exact for every uniform strain, at every node)
  'tc:PS' : the same with the parabolic profile g = 1 - (r/delta)^2
No partial-volume factor (as perifit).  At nu = 1/3 plane stress TC's bulk coupling vanishes, so any difference
from standard BB comes from the surface correction alone.

Usage: python surface_compare.py [m ...] [--layer] [--trap]
  --layer: exact displacement on all nodes with x < delta;  --trap: consistent (trapezoid) nodal volumes        (PERIFIT_SRC = folder holding the perifit package)
Writes results/surface/cantilever_m<m>.csv and report/figs/surface_cantilever.{pdf,png}."""
import csv
import math
import os
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, diags
from scipy.sparse.linalg import spsolve, cg

sys.path.insert(0, os.environ.get("PERIFIT_SRC", ""))
import perifit                                                    # noqa: E402
from perifit.benchmarks import cantilever, solve                  # noqa: E402

NU, E = 1 / 3, 1.0
SQ2 = math.sqrt(2.0)
DXS = [1 / 25, 1 / 50, 1 / 100, 1 / 200]


def C_plane_stress(E=E, nu=NU):
    lam, mu = E * nu / (1 - nu ** 2), E / (2 * (1 + nu))
    C = np.zeros((3, 3)); C[:2, :2] = lam; C += 2 * mu * np.eye(3)
    return C


def tc_stiffness(prob, variant):
    X, bonds = prob.nodes, prob.bonds
    n, d = X.shape
    I, J = bonds[:, 0], bonds[:, 1]
    Vn = np.asarray(prob.volumes, float)                     # per-node volumes (node i's sums use V_j)
    delta = prob.horizon
    xi = X[J] - X[I]
    r = np.linalg.norm(xi, axis=1)
    nb = xi / r[:, None]
    prof = "P" in variant.partition(":")[2]
    g = 1 - (r / delta) ** 2 if prof else np.ones(len(r))
    c = 9 * E / (math.pi * delta ** 3)                      # BB plane stress, constant profile (= perifit's c)
    if prof:                                                # same bulk moduli: int g q^2 dq = 1/3 -> 2/15
        c *= (1 / 3) / (2 / 15)
    k = c * g * r                                           # w_b at node i = k_b V_j ; pair energy 1/2 k V_i V_j s^2
    # B: s = B u   (Nb x 2N)
    rows = np.repeat(np.arange(len(r)), 4)
    cols = np.column_stack([2 * I, 2 * I + 1, 2 * J, 2 * J + 1]).ravel()
    vals = (np.column_stack([-nb, nb]) / r[:, None]).ravel()
    B = csr_matrix((vals, (rows, cols)), shape=(len(r), 2 * n))
    K = B.T @ diags(k * Vn[I] * Vn[J]) @ B
    if "S" not in variant.partition(":")[2]:
        return K.tocsr(), None
    phi = np.column_stack([nb[:, 0] ** 2, nb[:, 1] ** 2, SQ2 * nb[:, 0] * nb[:, 1]])
    # nodal moment tensors M_i = sum_{b in i} w phi phi^T
    M = np.zeros((n, 3, 3))
    for a in range(3):
        for b in range(3):
            v = k * phi[:, a] * phi[:, b]
            M[:, a, b] = np.bincount(I, v * Vn[J], n) + np.bincount(J, v * Vn[I], n)
    Mi = np.linalg.inv(M)
    Q = Mi @ (C_plane_stress()[None] - 0.5 * M) @ Mi
    # G: S_(i,a) = sum_{b in i} w_b phi_ba s_b,  i.e. G = A B with A (3N x Nb)
    Ar = np.concatenate([3 * I[:, None] + np.arange(3), 3 * J[:, None] + np.arange(3)]).ravel()
    Ac = np.concatenate([np.repeat(np.arange(len(r)), 3)] * 2)
    Av = np.concatenate([((k * Vn[J])[:, None] * phi).ravel(), ((k * Vn[I])[:, None] * phi).ravel()])
    A = csr_matrix((Av, (Ar, Ac)), shape=(3 * n, len(r)))
    G = (A @ B).tocsr()
    qr = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, :, None]) * np.ones((1, 1, 3), int)
    qc = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, None, :]) * np.ones((1, 3, 1), int)
    Qb = csr_matrix(((Vn[:, None, None] * Q).ravel(), (qr.ravel(), qc.ravel())), shape=(3 * n, 3 * n))
    K = K + G.T @ (Qb @ G)
    return K.tocsr(), Q


def tc_error(prob, variant):
    K, _ = tc_stiffness(prob, variant)
    values = prob.exact.ravel()[prob.fixed]
    u = solve(K, prob.load, prob.fixed, values)
    return float(np.linalg.norm(u - prob.exact.ravel()) / np.linalg.norm(prob.exact)), u


def trapezoid_volumes(prob, dx):
    """Consistent volumes of the vertex grid: dx^2 inside, dx^2/2 on edges, dx^2/4 at corners."""
    x, y = prob.nodes.T
    fx = np.where((x < dx / 100) | (x > 1 - dx / 100), 0.5, 1.0)
    fy = np.where((y < dx / 100) | (y > 1 - dx / 100), 0.5, 1.0)
    prob.volumes = dx * dx * fx * fy
    return prob


def clamp_layer(prob):
    """Prescribe the exact displacement on every node with x < delta (instead of the x = 0 column only)."""
    left = np.flatnonzero(prob.nodes[:, 0] < prob.horizon)
    prob.fixed = np.concatenate([2 * left, 2 * left + 1])
    return prob


def run(m, layer=False, trap=False):
    rows = []
    for dx in DXS:
        prob = cantilever(dx, m)
        if layer:
            prob = clamp_layer(prob)
        if trap:
            prob = trapezoid_volumes(prob, dx)
        bonds = prob.bonds
        row = dict(m=m, dx=dx, nodes=len(prob.nodes), bonds=len(bonds),
                   pd=prob.error(bonds, np.ones(len(bonds))))
        for method in ("nodal", "bond"):
            corr = perifit.surface_correction(prob.nodes, prob.volumes, prob.horizon, method=method, bonds=bonds)
            row[method] = prob.error(corr.bonds, corr.factor)
        for v in ("tc", "tc:S", "tc:PS"):
            t0 = time.perf_counter()
            row[v], _ = tc_error(prob, v)
            row["t_" + v] = time.perf_counter() - t0
        rows.append(row)
        print(("layer " if layer else "") + ("trap " if trap else "") + f"m={m:g} dx=1/{round(1 / dx):<4d} N={row['nodes']:6d}  BB {row['pd']:.3e}  nodal {row['nodal']:.3e}  "
              f"bond {row['bond']:.3e}  tc {row['tc']:.3e}  tc:S {row['tc:S']:.3e}  tc:PS {row['tc:PS']:.3e}",
              flush=True)
    os.makedirs("results/surface", exist_ok=True)
    with open(f"results/surface/cantilever{'_layer' if layer else ''}{'_trap' if trap else ''}_m{m:g}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    return rows


if __name__ == "__main__":
    layer, trap = "--layer" in sys.argv, "--trap" in sys.argv
    for m in [float(a) for a in sys.argv[1:] if not a.startswith("--")] or [4.0]:
        run(m, layer, trap)
