#!/bin/sh
# Rerun of the m=4 cases from run_study.sh that ran out of memory (fewer runs in parallel).
cd "$(dirname "$0")"
run() { python -u dyn_tcbbpd.py kalthoff "$1" "$2" "$3" "$4" > "results/study/$1_m$2_dx$3_s$4.log" 2>&1; }
run tc-strain 4 0.5 0 &
run osb-strain 4 0.5 0 &
wait
run tc-strain 4 0.375 0
mv results/kalthoff_*_m*_dx*_s*.npz results/study/ 2>/dev/null
echo done
