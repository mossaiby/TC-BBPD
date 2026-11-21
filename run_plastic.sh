for y in 2000 1000; do
  python -u dyn_tcbbpd.py kalthoff "tc-strain:LPS+y$y" > "results/plastic/kalthoff_y$y.log" 2>&1 &
done
wait
mv results/kalthoff_tc-strain_LPS_y*.npz results/plastic/
