# Usage: PERIFIT_SRC=... python surface_free.py 25 50 100
# Free surfaces y=0,1 only; exact displacement on x<delta and x>1-delta.  Report the displacement error on the free
# region and the shear reaction on the right layer (exact = the applied end shear, -1): the reaction error is the
# bending-stiffness error, which is what a surface effect changes.
import sys, numpy as np, surface_compare as SC, perifit
from perifit.benchmarks import cantilever, stiffness, solve
for trap in (False, True):
  for n in [int(a) for a in sys.argv[1:]]:
    dx = 1/n; p = cantilever(dx, 4.0); d = p.horizon
    if trap: SC.trapezoid_volumes(p, dx)
    x,y = p.nodes.T; b = p.bonds
    right = np.flatnonzero(x > 1 - d)
    ends = np.flatnonzero((x < d) | (x > 1 - d)); fixed = np.concatenate([2*ends, 2*ends+1])
    free = np.flatnonzero((x >= d) & (x <= 1 - d)); ue = p.exact.ravel(); F0 = np.zeros_like(ue)
    Ks = {"BB": stiffness(p.nodes,p.volumes,b,np.ones(len(b)),p.c)}
    for m in ("nodal","bond"):
        c = perifit.surface_correction(p.nodes,p.volumes,p.horizon,method=m,bonds=b); Ks[m]=stiffness(p.nodes,p.volumes,c.bonds,c.factor,p.c)
    Ks["TC:S"] = SC.tc_stiffness(p,"tc:S")[0]; Ks["TC:PS"] = SC.tc_stiffness(p,"tc:PS")[0]
    line = f"{'consistent' if trap else 'full      '} dx=1/{n:<4d}"
    for k,K in Ks.items():
        u = solve(K, F0, fixed, ue[fixed]); f = (K@u).reshape(-1,2)
        uu = u.reshape(-1,2); err = np.linalg.norm(uu[free]-p.exact[free])/np.linalg.norm(p.exact[free])
        line += f" | {k} u {err*100:5.3f}% V {(-f[right,1].sum())-1:+.4f}"
    print(line, flush=True)
