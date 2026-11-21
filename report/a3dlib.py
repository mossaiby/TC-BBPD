"""Kalthoff angle helpers shared by the report figures (same metric as plot_benchmarks.kw_angle)."""
import numpy as np
from plot_benchmarks import kw_angle

BANDS = ((3e-3, 25e-3), (25e-3, 50e-3), (50e-3, 80e-3))


def angles(X, dmg, delta, lower=False):
    P = X[:, :2] * ([1, -1] if lower else [1, 1])
    return np.array([kw_angle(P, dmg, delta, rmin=a, rmax=b) for a, b in BANDS])
