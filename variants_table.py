"""Static differences between the TC formulations on the regular lattice (interior node), against OSB.

Variant letters (dyn3d.make_model):
  (none) continuum constants zeta, c and continuum s0; constant profile; Q = zeta/(2N) (...)
  L      lattice constants: zeta, c chosen so that an interior lattice node has exactly C11 and C12; lattice s0
  P      parabolic micromodulus profile g = 1 - (r/delta)^2 (c rescaled to the same bulk moduli)
  S      tensor correction Q_i = M_i^-1 (C - M_i/2) M_i^-1: exact C at every node (interior, surfaces, corners)
Reports, per variant: interior lattice moduli C11, C12, C66 (C66 = shear) relative to the target, and the lattice
critical-state fracture energy G_lattice(s0 used) / G0 (the energy a straight crack along x dissipates in the
Silling-Askari critical state).  Units are irrelevant (ratios); default: Kalthoff steel, 2D plane strain, m = 3.

Usage: python variants_table.py [nu] [m] [d]"""
import sys
import numpy as np
import dyn3d as D3

nu = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
m = float(sys.argv[2]) if len(sys.argv) > 2 else 3
d = int(sys.argv[3]) if len(sys.argv) > 3 else 2
E, G0, dx = 190e9, 22170.0, 1e-3
base = "tc-strain" if d == 2 else "tc"
delta = m * dx
lam, mu, nud, Ed = D3.lame(E, nu, d, base)
C = D3.C_iso(lam, mu, d)
sh = 2 if d == 2 else 3                                  # first shear index in Mandel notation
print(f"d={d} m={m:g} nu={nu} (model nu_d={nud:.4f})   interior lattice moduli / target, and G_lattice/G0")
print(f"{'variant':10s} {'zeta':>8s} {'C11':>8s} {'C12':>8s} {'C66':>8s} {'G/G0':>8s}")
for v in ("tc", "tc:P", "tc:L", "tc:LP", "tc:S", "tc:LS", "tc:LPS"):
    opts = set(v.partition(":")[2])
    profile = "parabolic" if "P" in opts else "constant"
    if "L" in opts:
        zeta, c = D3.lattice_constants(lam, mu, m, dx, profile, d)
    elif d == 3:
        zeta = (5 - 20 * nud) / (16 * nud - 9)
        c = 18 * (lam + 2 * mu / 3) / (np.pi * delta ** 4 * (1 + zeta))
    else:
        zeta, _, _, c, _ = D3.D2.tc_constants(E, nu, G0, delta, base)
    if profile != "constant" and "L" not in opts:
        q = np.linspace(0, 1, 20001)
        c = c * (1 / (d + 1)) / np.trapezoid(D3.PROFILES[profile](q) * q ** d, q)
    M, N = D3.bulk_tensors(m, dx, profile, c, d)
    Q = np.linalg.inv(M) @ (C - 0.5 * M) @ np.linalg.inv(M) if "S" in opts else D3.Q_tc(zeta, N, d)[0]
    Ci = 0.5 * M + M @ Q @ M
    if opts:
        s0 = np.sqrt(G0 / D3.lattice_G(m, dx, c, Q, profile, d))
    elif d == 3:
        s0 = np.sqrt(10 * G0 / (np.pi * c * delta ** 5 * (1 + D3.RHO3 * zeta)))
    else:
        s0 = D3.D2.tc_constants(E, nu, G0, delta, base)[4]
    Gl = s0 ** 2 * D3.lattice_G(m, dx, c, Q, profile, d)
    print(f"{v:10s} {zeta:8.4f} {Ci[0, 0] / C[0, 0]:8.4f} {Ci[0, 1] / C[0, 1]:8.4f} {Ci[sh, sh] / C[sh, sh]:8.4f} {Gl / G0:8.4f}")
