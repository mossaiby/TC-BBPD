#!/bin/sh
# 3D Kalthoff-Winkler convergence runs with the compiled lattice solver (kw3d.c), m = 3, 9 mm thick.
# Usage: sh run_kw3d_fine.sh dx_mm [variants...]
export OMP_PLACES=threads OMP_PROC_BIND=spread
dx=$1; shift
for v in ${@:-tc:LPS tc osb}; do
  python -u kw3d_run.py run $v $dx 9 > results/3d/kalthoff_$(echo $v | tr : _)_dx${dx}_c.log 2>&1
done
echo "done dx=$dx"
