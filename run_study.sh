#!/bin/sh
# Plane-strain Kalthoff-Winkler resolution study: TC vs OSB.  Runs in parallel; logs in results/study/.
cd "$(dirname "$0")"
run() { python -u dyn_tcbbpd.py kalthoff "$1" "$2" "$3" "$4" > "results/study/$1_m$2_dx$3_s$4.log" 2>&1; }
for v in tc-strain osb-strain; do
  run $v 3 0.5 1 &      # perturbed grid, seed 1
  run $v 3 0.5 2 &      # perturbed grid, seed 2
  run $v 4 0.5 0 &      # larger m (delta = 2 mm)
  run $v 4 0.375 0 &    # larger m at fixed delta = 1.5 mm
  run $v 3 0.25 0 &     # finer grid (delta = 0.75 mm)
done
wait
mv results/kalthoff_*_m*_dx*_s*.npz results/study/ 2>/dev/null
echo done
