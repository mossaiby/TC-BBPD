#!/bin/sh
# Phase 5 step 2: OpenMP strong scaling of bench_cost.c (CSR pull + store-once scatter), on an idle machine.
# Waits before every configuration until no python3.11 job is running and CPU load stays below 15 % for 60 s.
# Threads are spread one per physical core up to 8 (OMP_PLACES=threads, OMP_PROC_BIND=spread); 16 uses SMT.
# Each point: 3 repeats, the minimum is taken in the analysis. Output: $OUT (default results/omp_scaling.txt)
cd "$(dirname "$0")"
out=${OUT:-results/omp_scaling.txt}
load() { powershell -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average" | tr -d '\r'; }
wait_idle() {
    ok=0
    while [ $ok -lt 4 ]; do
        if tasklist | grep -qi python3; then ok=0; sleep 120; continue; fi
        l=$(load); l=${l%.*}
        if [ "${l:-100}" -lt 15 ]; then ok=$((ok + 1)); else ok=0; fi
        sleep 15
    done
}
export OMP_PLACES=threads OMP_PROC_BIND=spread
echo "# OpenMP scaling, $(date), $(powershell -NoProfile -Command '(Get-CimInstance Win32_Processor).Name' | tr -d '\r')" > $out
for cfg in "2 1000 3 20" "2 1000 4 15" "3 60 3 6" "3 40 4 10"; do
    set -- $cfg; d=$1; L=$2; m=$3; reps=$4
    wait_idle
    echo "## ${d}D L=$L m=$m serial (no OpenMP)  $(date +%H:%M)" >> $out
    for r in 1 2 3; do ./bench${d}.exe $L $m $reps >> $out; done
    for t in 1 2 4 8 16; do
        wait_idle
        echo "## ${d}D L=$L m=$m threads=$t  $(date +%H:%M)" >> $out
        for r in 1 2 3; do OMP_NUM_THREADS=$t ./bench${d}omp.exe $L $m $reps >> $out; done
    done
done
echo "# done $(date)" >> $out
