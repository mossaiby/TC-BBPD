"""Critical-state fracture factor rho for a general micromodulus profile g(r) (continuum, 2D and 3D).

G0 = G0_BB (1 + rho zeta),   G0_BB = (s0^2 / 2) int_0^delta A(z) dz,
rho = int_0^delta (A^2 - M:M) dz / ( N int_0^delta A dz ),
with A(z), M(z) the w-weighted zeroth and second moments of the bonds of a node at distance z that cross the
crack plane (w = c g(xi/delta) xi), and N = (d-1)/d times the w-weight of a full family.

Bond length xi = delta q, angle u = cos(theta) to the crack normal; a bond crosses if q u > z/delta = t.
3D: A = 2 pi c d^4 int_t^1 du int_{t/u}^1 g q^3 dq,    Mn: weight u^2,  Mt (each tangent): weight (1-u^2)/2,
    A^2 - M:M = 4 Mn Mt + 2 Mt^2.
2D: angle a in (-pi/2, pi/2), u = cos a; A = 2 c d^3 int_0^{acos t} da int_{t/cos a}^1 g q^2 dq,
    Mn: weight cos^2 a, Mt: sin^2 a,  A^2 - M:M = 2 Mn Mt.
Checks: g = 1 gives rho_3D = 115/378 and rho_2D = 1 - (1919 - 90 G)/(840 pi) (G Catalan's constant).
Usage: python rho_general.py
"""
import mpmath as mp

mp.mp.dps = 30

PROFILES = {"constant": lambda q: mp.mpf(1), "parabolic": lambda q: 1 - q * q}


def moments3(g, t):
    """(A, Mn, Mt) / (c delta^4) for a node at t = z / delta, 3D."""
    def inner(u, wfun):
        if u <= t:
            return mp.mpf(0)
        return wfun(u) * mp.quad(lambda q: g(q) * q ** 3, [t / u, 1])
    A = 2 * mp.pi * mp.quad(lambda u: inner(u, lambda u: 1), [t, 1])
    Mn = 2 * mp.pi * mp.quad(lambda u: inner(u, lambda u: u * u), [t, 1])
    Mt = 2 * mp.pi * mp.quad(lambda u: inner(u, lambda u: (1 - u * u) / 2), [t, 1])
    return A, Mn, Mt


def moments2(g, t):
    """(A, Mn, Mt) / (c delta^3) for a node at t = z / delta, 2D (per unit thickness)."""
    amax = mp.acos(t)

    def inner(a, wfun):
        return wfun(a) * mp.quad(lambda q: g(q) * q * q, [t / mp.cos(a), 1])
    A = 2 * mp.quad(lambda a: inner(a, lambda a: 1), [0, amax])
    Mn = 2 * mp.quad(lambda a: inner(a, lambda a: mp.cos(a) ** 2), [0, amax])
    Mt = 2 * mp.quad(lambda a: inner(a, lambda a: mp.sin(a) ** 2), [0, amax])
    return A, Mn, Mt


def rho(g, d):
    if d == 3:
        N = mp.mpf(2) / 3 * 4 * mp.pi * mp.quad(lambda q: g(q) * q ** 3, [0, 1])
        f = lambda t: moments3(g, t)
        cross = lambda A, Mn, Mt: 4 * Mn * Mt + 2 * Mt * Mt
    else:
        N = mp.mpf(1) / 2 * 2 * mp.pi * mp.quad(lambda q: g(q) * q * q, [0, 1])
        f = lambda t: moments2(g, t)
        cross = lambda A, Mn, Mt: 2 * Mn * Mt
    num = mp.quad(lambda t: cross(*f(t)), [0, 1])
    den = mp.quad(lambda t: f(t)[0], [0, 1])
    return num / (N * den), den


def main():
    mp.mp.dps = 20
    ref3 = mp.mpf(115) / 378
    ref2 = 1 - (1919 - 90 * mp.catalan) / (840 * mp.pi)
    for name, g in PROFILES.items():
        for d in (2, 3):
            r, den = rho(g, d)
            ref = (ref3 if d == 3 else ref2) if name == "constant" else None
            # closed form of int A dz (per c delta^(d+2)): pi int g q^4 dq (3D), 2 int g q^3 dq (2D)
            dz = mp.pi * mp.quad(lambda q: g(q) * q ** 4, [0, 1]) if d == 3 else 2 * mp.quad(lambda q: g(q) * q ** 3, [0, 1])
            print(f"{name:9s} {d}D  rho = {mp.nstr(r, 12)}" + (f"   (reference {mp.nstr(ref, 12)})" if ref is not None else "")
                  + f"   int A dz = {mp.nstr(den, 10)} (closed form {mp.nstr(dz, 10)})", flush=True)


if __name__ == "__main__":
    main()
