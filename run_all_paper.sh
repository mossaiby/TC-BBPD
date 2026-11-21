#!/bin/sh
# Rerun every computation behind the paper, one job at a time on an otherwise idle machine, then rebuild the paper.
#   1 static examples 1-5 (perifit comparisons, hybrids, patch tests)    results/surface, results/hybrid, results/bar1d.txt
#   2 cost benchmarks: CPU serial + OpenMP (run_omp_scaling.sh), GPU      results/omp_scaling3.txt, results/gpu_bench3.txt
#   3 Tables 5/6: 2D branching + 3D Kalthoff-Winkler dx 0.5, seeds 0-2  -> ana_hybrid.py (run times for the paper)
#   4 Fig. 12: 3D Kalthoff-Winkler dx 0.25, six models (about 3.5 h each)
#   5 figure data, gnuplot (PDF), pdflatex of main.tex and highlights.tex
# Old Example 6 outputs are moved to results/pdlat/prev_<date>/ first (run_pdlat.sh skips finished runs).
# Progress: results/rerun/progress.log ; stage logs next to it.  Usage: sh run_all_paper.sh [first stage, default 1]
cd "$(dirname "$0")"
ROOT=$(pwd -W 2>/dev/null || pwd)
export PERIFIT_SRC="$ROOT/external/perifit-main"
R=results/rerun
mkdir -p $R
P=$R/progress.log
FIRST=${1:-1}
say() { echo "$(date '+%F %T')  $*" | tee -a $P; }

# keep the machine awake while this script runs
FLAG=$R/running.flag
echo $$ > $FLAG
powershell -NoProfile -ExecutionPolicy Bypass -File keepawake.ps1 "$(cygpath -w $FLAG 2>/dev/null || echo $FLAG)" &
trap 'rm -f $FLAG' EXIT

step() {   # step <log name> <command...>
    name=$1; shift
    say "start $name: $*"
    t0=$(date +%s)
    "$@" > $R/$name.log 2>&1
    rc=$?
    say "end   $name: exit $rc, $(( $(date +%s) - t0 )) s"
}

aside() {  # move the old outputs of a job list aside
    old=results/pdlat/prev_$(date +%Y%m%d)
    mkdir -p $old
    python make_jobs_paper.py | tr -d '\r' > $R/tags.txt
    while read -r t; do
        for e in npz log par; do [ -f results/pdlat/$t.$e ] && mv results/pdlat/$t.$e $old/; done
    done < $R/tags.txt
    say "old Example 6 outputs moved to $old"
}

say "=== run_all_paper.sh from stage $FIRST, $(nproc) cores ==="

if [ $FIRST -le 1 ]; then
    step ex1_figdata   python -u paper_figdata.py ex1
    step strip_conv    python -u surface_strip.py conv
    step strip_nu      python -u surface_strip.py nu
    step bar1d         python -u bar1d.py 3 4
    step cantilever    python -u surface_compare.py 3 4 5
    step cant_layer    python -u surface_compare.py --layer 4
    step cant_trap     python -u surface_compare.py --trap 4
    step cant_lt       python -u surface_compare.py --layer --trap 4
    step surface_patch python -u surface_patch.py
    step hyb_patch     python -u hybrid.py patch
    step hyb_strip     python -u hybrid.py strip
    step hyb_hole      python -u hybrid.py hole
    step hyb_kirsch    python -u hybrid.py kirsch_check

fi

if [ $FIRST -le 2 ]; then
    step omp_scaling env OUT=results/omp_scaling3.txt sh run_omp_scaling.sh
    G=results/gpu_bench3.txt
    echo "# GPU benchmark, $(date), $(nvidia-smi -L 2>/dev/null | head -1)" > $G
    for cfg in "2 1000 3" "2 1000 4" "3 60 3" "3 40 4"; do
        set -- $cfg
        for r in 1 2 3; do ./benchgpu$1.exe $2 $3 50 >> $G 2>&1; done
    done
    say "GPU benchmark written to $G"
fi

if [ $FIRST -le 3 ]; then
    aside
    step tables sh run_pdlat.sh results/pdlat/jobs_paper_tables.txt
    step ana_hybrid python -u ana_hybrid.py
    cp results/pdlat/summary_hybrid.txt $R/summary_hybrid_tables.txt
fi

if [ $FIRST -le 4 ]; then
    step fig12 sh run_pdlat.sh results/pdlat/jobs_paper_fig12.txt
fi

# stage 5: figure data, figures, paper
step figdata env EX6_DX=0.25 python -u paper_figdata.py
step ana_hybrid2 python -u ana_hybrid.py
(
    cd paper/Figures
    for f in *.plt; do gnuplot -e "fmt='pdf'" "$f" || echo "gnuplot failed: $f"; done
    for f in Example*-Geometry.tex; do pdflatex -interaction=nonstopmode "$f" > /dev/null || echo "pdflatex failed: $f"; done
) > $R/figures.log 2>&1
say "figures rebuilt (see $R/figures.log)"
(
    cd paper
    pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
    pdflatex -interaction=nonstopmode highlights
) > $R/latex.log 2>&1
say "paper rebuilt: exit $?"
say "=== all done ==="
