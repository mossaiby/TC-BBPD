"""3D orthotropic check of the tensor correction: nodal energy under homogeneous strain on a free 12^3 box, m = 3.
Orthotropic C (E1 = 1, E2 = 0.3, E3 = 0.1, nu12 = nu13 = nu23 = 0.25, G from the Saint-Venant estimate), rotated
by a random rotation; linearised stretch.  Also the stiffness null space of a small box (rigid motions only)."""
import numpy as np
from finite_strain import Body, SVK, to_mandel, to_tensor, null_dims

rng = np.random.default_rng(7)
E = np.array([1.0, 0.3, 0.1]); nu = {(0, 1): 0.25, (0, 2): 0.25, (1, 2): 0.25}
Sv = np.zeros((6, 6))
for i in range(3):
    Sv[i, i] = 1 / E[i]
for (i, j), v in nu.items():
    Sv[i, j] = Sv[j, i] = -v / E[i]
G = {3: (1, 2), 4: (0, 2), 5: (0, 1)}
for k, (i, j) in G.items():
    Gij = 1 / ((1 + nu[(i, j)]) / E[i] + (1 + nu[(i, j)] * E[j] / E[i]) / E[j])
    Sv[k, k] = 1 / (2 * Gij)                          # Mandel: shear entry 1/(2G)
C0 = np.linalg.inv(Sv); assert np.linalg.eigvalsh(C0).min() > 0
q, _ = np.linalg.qr(rng.normal(size=(3, 3))); R = q * np.sign(np.linalg.det(q))
# Mandel rotation: C' = Rm C Rm^T with Rm built from basis tensors
Rm = np.zeros((6, 6))
for a in range(6):
    e = np.zeros(6); e[a] = 1
    Rm[:, a] = to_mandel(R @ to_tensor(e) @ R.T)
C = Rm @ C0 @ Rm.T
for shape in ((12, 12, 12),):
    B = Body(shape, 3.0); law = SVK(C)
    worst = 0.0
    for _ in range(10):
        eps = rng.normal(size=6) * 1e-3
        u = B.X @ to_tensor(eps).T
        W = B.nodal(u, law, "lin")[0]
        worst = max(worst, np.abs(W / law.psi(eps) - 1).max())
    print(f"3D orthotropic, box {shape}, m = 3, {len(B.X)} nodes ({B.surface.sum()} truncated): "
          f"max |W_i / W_exact - 1| = {worst:.1e};  cond(C) = {np.linalg.cond(C):.0f}")
B = Body((7, 6, 6), 3.0)
print("stiffness null space, 7x6x6 box (corrected, BB):", null_dims(B, SVK(C)))
