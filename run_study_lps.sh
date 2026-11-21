#!/bin/sh
# Plane-strain Kalthoff-Winkler resolution/jitter study for tc-strain:LPS (phase 1), same configurations as run_study.sh.
# At most three runs at a time (memory). Logs and npz in results/study/.
cd "$(dirname "$0")"
V=tc-strain:LPS
run() { python -u dyn_tcbbpd.py kalthoff $V "$1" "$2" "$3" > "results/study/tc-strain_LPS_m$1_dx$2_s$3.log" 2>&1; }
run 3 0.25 0 &
( run 3 0.5 1; run 4 0.5 0 ) &
( run 3 0.5 2; run 4 0.375 0 ) &
wait
mv results/kalthoff_tc-strain_LPS_m*_dx*_s*.npz results/study/
echo done
