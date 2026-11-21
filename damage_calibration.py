"""
Critical-stretch calibration for TC-BBPD.

Critical state (Silling-Askari picture): every bond crossing a plane has stretch s0,
every other bond has zero stretch.  G0 = int_{-delta}^{delta} W(z) dz, where W(z)
is the TC-BBPD energy density at distance z from the plane evaluated with that stretch
field.  For constant c:

   W(z) = s0^2/4 [ A(z) + zeta/N * B(z) ]
   A = int_C c r dV,   M = int_C c r n(x)n dV,   B = A^2 - M:M      (C = crossing set)

3D is done exactly (polynomials); 2D numerically (arccos terms).  The exact 2D value,
rho2D = 1 - (1919 - 90 Catalan)/(840 pi), comes from rho2d.wls (Mathematica).
"""
import sympy as sp
import numpy as np
from scipy.integrate import quad

z, c, d, zeta, s0, kap, G0 = sp.symbols("z c delta zeta s0 kappa G0", positive=True)

# ------------------------------------------------------------------ 3D (delta = 1, restored below)
A3 = 2 * sp.pi * c * (sp.Rational(1, 4) - z / 3 + z**4 / 12)
Mn3 = 2 * sp.pi * c / 3 * (sp.Rational(1, 4) - z**3 + sp.Rational(3, 4) * z**4)
B3 = A3**2 / 2 + A3 * Mn3 - sp.Rational(3, 2) * Mn3**2     # = A^2 - 2 Mt^2 - Mn^2
N3 = sp.Rational(2, 3) * sp.pi * c
IA3 = sp.integrate(A3, (z, 0, 1))
IB3 = sp.integrate(sp.expand(B3 / N3), (z, 0, 1))
rho3 = sp.nsimplify(sp.simplify(IB3 / IA3))
print("3D: int A dz =", IA3, " (x delta^5)")
print("3D: rho = int(B/N)dz / int A dz =", rho3, "=", float(rho3))
G3 = 2 * s0**2 / 4 * IA3 * (1 + rho3 * zeta) * d**5
print("3D: G0 =", sp.factor(G3))
G3k = sp.simplify(G3.subs(c, 18 * kap / (sp.pi * d**4 * (1 + zeta))))
print("3D: G0 =", sp.factor(G3k))
print("3D: s0 =", sp.simplify(sp.sqrt(sp.solve(sp.Eq(G3k, G0), s0**2)[0])))

# ------------------------------------------------------------------ 2D (c = t = delta = 1)
def A2(zz):
    return quad(lambda r: r * r * 2 * np.arccos(zz / r), zz, 1)[0]


def Mn2(zz):
    def f(r):
        a = np.arccos(zz / r)
        return r * r * (a + np.sin(a) * np.cos(a))
    return quad(f, zz, 1)[0]


N2 = 0.5 * 2 * np.pi / 3               # <sin^2> * int c r dA
IA2 = quad(A2, 0, 1, epsabs=1e-13)[0]
IB2 = quad(lambda zz: (2 * A2(zz) * Mn2(zz) - 2 * Mn2(zz) ** 2) / N2, 0, 1, epsabs=1e-13)[0]
rho2 = IB2 / IA2
print(f"\n2D: int A dz = {IA2:.12f}  (1/4 = {0.25})")
print(f"2D: rho = {rho2:.12f}")
for name, val in [("1/pi", 1 / np.pi), ("3/(4pi)", 3 / (4 * np.pi)), ("8/(9pi)", 8 / (9 * np.pi))]:
    print(f"     compare {name:8s} = {val:.12f}")
print("     exact 1-(1919-90G)/(840pi) =", f"{1 - (1919 - 90 * 0.915965594177219015) / (840 * np.pi):.12f}")
