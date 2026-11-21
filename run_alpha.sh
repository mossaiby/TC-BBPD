for a in -0.3 0.3; do
  python -u energy_test.py "tc:LPS+a$a" 0.43 2 prescribed > "results/energy/tc_LPS+a${a}_nu0.43_prescribed.log" 2>&1 &
done
for a in -0.3 0.3 0.6; do
  python -u dyn_tcbbpd.py kalthoff "tc-strain:LPS+a$a" > "results/alpha/kalthoff_a$a.log" 2>&1 &
done
wait
mv results/kalthoff_tc-strain_LPS_a*.npz results/alpha/
