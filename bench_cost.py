"""
Cost comparison of one internal-force evaluation: BB-PD vs OSB-PD (LPS) vs TC-BBPD.

All three use the same half-bond list (I, J), the same vectorised numpy style as dyn_tcbbpd.py,
nonlinear stretch, and a bond-intactness flag mu.  Only the operation count matters here; the OSB
coefficients are the 3D LPS ones (Silling et al. 2007) and are not used for anything physical.

    BB   : 1 bond pass (stretch + force), d scatters of the force
    OSB  : + 1 scatter of omega r e V  -> theta_i   (1 scalar per node)
    TC   : + d(d+1)/2 scatters of w s n_a n_b -> S_i (S0 = tr S is not stored)
           s_perp = (tr S - n.S.n)/N at both ends

Usage: python bench_cost.py
"""
import time
import itertools
import numpy as np


def bonds(shape, m):
    """Half-bond list on a regular grid (spacing 1), horizon m, no partial volumes."""
    d = len(shape)
    idx = np.arange(np.prod(shape)).reshape(shape)
    R = int(np.ceil(m))
    I, J = [], []
    for off in itertools.product(range(-R, R + 1), repeat=d):
        off = np.array(off)
        if not (0 < off @ off <= m * m):
            continue
        if tuple(off) <= tuple([0] * d):          # keep one direction of each pair
            continue
        src = tuple(slice(max(0, -o), s - max(0, o)) for o, s in zip(off, shape))
        dst = tuple(slice(max(0, o), s - max(0, -o)) for o, s in zip(off, shape))
        I.append(idx[src].ravel()); J.append(idx[dst].ravel())
    X = np.stack(np.meshgrid(*[np.arange(s, dtype=float) for s in shape], indexing="ij"), -1).reshape(-1, d)
    return X, np.concatenate(I), np.concatenate(J)


class Common:
    def __init__(self, X, I, J):
        self.X, self.I, self.J, self.n, self.d = X, I, J, len(X), X.shape[1]
        D = X[J] - X[I]
        self.r = np.linalg.norm(D, axis=1)
        self.nr = D / self.r[:, None]
        self.mu = np.ones(len(I))
        self.c = 1.0
        self.V = 1.0
        self.pairs = [(a, b) for a in range(self.d) for b in range(a, self.d)]
        self.nn = [self.nr[:, a] * self.nr[:, b] * (1 if a == b else 2) for a, b in self.pairs]
        self.diag = [a == b for a, b in self.pairs]
        w = self.c * self.r * self.V
        self.N = 0.5 * self.sum(w)                                         # value irrelevant for timing
        self.m = self.sum(self.r ** 2 * self.V)                            # LPS weighted volume (omega = 1)

    def sum(self, v):
        return np.bincount(self.I, v, self.n) + np.bincount(self.J, v, self.n)

    def kin(self, u):
        D = (self.X[self.J] + u[self.J]) - (self.X[self.I] + u[self.I])
        l = np.sqrt((D * D).sum(1))
        return D, l

    def scatter(self, F, D, l):
        f = F / l
        out = np.empty((self.n, self.d))
        for a in range(self.d):
            fa = f * D[:, a]
            out[:, a] = np.bincount(self.I, fa, self.n) - np.bincount(self.J, fa, self.n)
        return out


class BB(Common):
    def force(self, u):
        D, l = self.kin(u)
        s = (l - self.r) / self.r
        return self.scatter(self.c * self.mu * s, D, l)


class OSB(Common):
    K, G = 1.0, 0.6

    def force(self, u):
        D, l = self.kin(u)
        e = (l - self.r) * self.mu
        th = 3.0 / self.m * self.sum(self.r * e * self.V)                 # 1 extra scatter
        thI, thJ, mI, mJ = th[self.I], th[self.J], self.m[self.I], self.m[self.J]
        tI = 3 * self.K * thI * self.r / mI + 15 * self.G / mI * (e - thI * self.r / 3)
        tJ = 3 * self.K * thJ * self.r / mJ + 15 * self.G / mJ * (e - thJ * self.r / 3)
        return self.scatter(self.mu * (tI + tJ), D, l)


class TC(Common):
    zeta = 0.2

    def force(self, u):
        D, l = self.kin(u)
        s = (l - self.r) / self.r
        cs = self.c * self.mu * s
        ws = cs * self.r * self.V
        S = [self.sum(ws * self.nr[:, a] * self.nr[:, b]) for a, b in self.pairs]   # d(d+1)/2 scatters
        tr = sum(Sk for Sk, dg in zip(S, self.diag) if dg)
        sTI = tr[self.I] - sum(nn * Sk[self.I] for nn, Sk in zip(self.nn, S))
        sTJ = tr[self.J] - sum(nn * Sk[self.J] for nn, Sk in zip(self.nn, S))
        F = cs + self.c * self.mu * (0.5 * self.zeta) * (sTI / self.N[self.I] + sTJ / self.N[self.J])
        return self.scatter(F, D, l)


class TCq(TC):
    """Folded form: q_i = (zeta/2N_i)[(tr S_i) I - S_i] (Voigt, off-diagonals x2); coupling = (q_i + q_j).nn."""
    def force(self, u):
        D, l = self.kin(u)
        s = (l - self.r) / self.r
        cs = self.c * self.mu * s
        ws = cs * self.r * self.V
        S = [self.sum(ws * self.nr[:, a] * self.nr[:, b]) for a, b in self.pairs]
        tr = sum(Sk for Sk, dg in zip(S, self.diag) if dg)
        al = 0.5 * self.zeta / self.N
        q = [al * (tr - Sk) if dg else -al * Sk for Sk, dg in zip(S, self.diag)]
        F = cs + self.c * self.mu * sum((qk[self.I] + qk[self.J]) * nn for qk, nn in zip(q, self.nn))
        return self.scatter(F, D, l)


def bench(shape, m, reps):
    X, I, J = bonds(shape, m)
    rng = np.random.default_rng(0)
    u = 1e-3 * rng.standard_normal(X.shape)
    out = {}
    for cls in (BB, OSB, TC, TCq):
        mdl = cls(X, I, J)
        mdl.force(u)                                     # warm-up
        t = []
        for _ in range(reps):
            t0 = time.perf_counter(); mdl.force(u); t.append(time.perf_counter() - t0)
        out[cls.__name__] = np.median(t)
    return len(X), len(I), out


if __name__ == "__main__":
    cases = [((400, 400), 3, 15), ((400, 400), 4, 15), ((40, 40, 40), 3, 7)]
    print(f"{'case':22s} {'nodes':>8s} {'bonds':>9s} {'BB ms':>8s} {'OSB ms':>8s} {'TC ms':>8s} {'TCq ms':>8s} {'TC/OSB':>7s} {'TC/BB':>6s} {'TC/TCq':>7s}")
    for shape, m, reps in cases:
        n, nb, t = bench(shape, m, reps)
        name = f"{len(shape)}D {'x'.join(map(str, shape))} m={m}"
        print(f"{name:22s} {n:8d} {nb:9d} {t['BB']*1e3:8.1f} {t['OSB']*1e3:8.1f} {t['TC']*1e3:8.1f} {t['TCq']*1e3:8.1f} "
              f"{t['TC']/t['OSB']:7.2f} {t['TC']/t['BB']:6.2f} {t['TC']/t['TCq']:7.2f}")
