# Phase 5 step 3: Kalthoff with adaptive coupling (tolerance x smallest s0), vs results/phase1/kalthoff_tc-strain_LPS.npz
cd "$(dirname "$0")"
for c in 0.001 0.01 0.05; do
  python -u dyn_tcbbpd.py kalthoff "tc-strain:LPS+c$c" > "results/adapt/kalthoff_c$c.log" 2>&1 &
done
wait
mv results/kalthoff_tc-strain_LPS_c*.npz results/adapt/
