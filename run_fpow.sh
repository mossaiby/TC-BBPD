for f in 1 2; do
  python -u energy_test.py "tc:LPS+f$f" 0.43 2 prescribed > "results/energy/tc_LPS+f${f}_nu0.43_prescribed.log" 2>&1 &
  python -u energy_test.py "tc:LPS+f$f" 0.22 2 free > "results/energy/tc_LPS+f${f}_nu0.22_free.log" 2>&1 &
  python -u dyn_tcbbpd.py kalthoff "tc-strain:LPS+f$f" > "results/alpha/kalthoff_f$f.log" 2>&1 &
done
wait
mv results/kalthoff_tc-strain_LPS_f*.npz results/alpha/
