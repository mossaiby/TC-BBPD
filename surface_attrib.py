# Usage: PERIFIT_SRC=... python surface_attrib.py 50
# Signed attribution: e = sum_R e_R (e_R = K_ff^-1 r restricted to region R); share_R = <e_R,e>/|e|^2 (sums to 1)
import sys, numpy as np, surface_compare as SC, perifit
from scipy.sparse.linalg import splu
from perifit.benchmarks import cantilever, stiffness
dx = 1/float(sys.argv[1])
for setup in ("readme", "layer", "layer+trap"):
    p = cantilever(dx, 4.0)
    if "layer" in setup: SC.clamp_layer(p)
    if "trap" in setup: SC.trapezoid_volumes(p, dx)
    x,y = p.nodes.T; b = p.bonds; d = p.horizon
    Ks = {"BB": stiffness(p.nodes,p.volumes,b,np.ones(len(b)),p.c)}
    for m in ("nodal","bond"):
        c = perifit.surface_correction(p.nodes,p.volumes,p.horizon,method=m,bonds=b); Ks[m]=stiffness(p.nodes,p.volumes,c.bonds,c.factor,p.c)
    Ks["TC:S"] = SC.tc_stiffness(p,"tc:S")[0]; Ks["TC:PS"] = SC.tc_stiffness(p,"tc:PS")[0]
    ue = p.exact.ravel(); nrm = np.linalg.norm(p.exact)
    free = np.setdiff1d(np.arange(2*len(x)), p.fixed); nd = free//2
    xl = x.min() if setup=="readme" else d     # free-region start
    tb = np.minimum(y,1-y)[nd]; rgt = (1-x)[nd]; lft = x[nd]-xl
    edge = (rgt<d)|(lft<d)
    reg = {"clamp edge": (lft<d), "load edge": (rgt<d)&~(lft<d),
           "surf <d": (tb<d)&~edge, "surf d-2d": (tb>=d)&(tb<2*d)&~edge, "interior": (tb>=2*d)&~edge}
    print(f"--- dx=1/{round(1/dx)} {setup}: error and share (% of error) by residual region")
    for k,K in Ks.items():
        lu = splu(K[free][:,free].tocsc()); r = (K@ue - p.load)[free]; e = lu.solve(r)
        line = f"{k:6s} {np.linalg.norm(e)/nrm*100:6.3f}% |"
        for rn, mask in reg.items():
            eR = lu.solve(np.where(mask, r, 0)); line += f" {rn} {eR@e/(e@e)*100:+6.0f}"
        print(line, flush=True)
