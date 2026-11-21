#!/bin/sh
# Phase 3 step 1: jitter repeats (seeds 1, 2) on the fine grids for TC, TC:LPS and OSB; 6 at a time.
cd "$(dirname "$0")"
for cfg in "3 0.25" "4 0.375"; do for s in 1 2; do for v in tc-strain tc-strain:LPS osb-strain; do
  echo "$v $cfg $s"
done; done; done | xargs -P 6 -L 1 sh -c 'python -u dyn_tcbbpd.py kalthoff "$0" "$1" "$2" "$3" > "results/study/$(echo $0 | tr : _)_m$1_dx$2_s$3.log" 2>&1; f="results/kalthoff_$(echo $0 | tr : _)_m$1_dx$2_s$3.npz"; [ -f "$f" ] && mv "$f" results/study/'
echo done
