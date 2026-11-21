# Phase 4 step 1 follow-up: higher load (lam = 4) for the fibre angles that arrested or stopped early at lam = 2
cd "$(dirname "$0")"
for t in 30 60 90; do python -u aniso_crack.py $t 0.1 5 16 4 > results/aniso/plate_t${t}_lam4.log 2>&1 & done
wait
