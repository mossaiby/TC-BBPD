for v in tc tc:LPS osb; do
  w=${v/:/_}
  python -u energy_test.py $v 0.43 1.3 prescribed > "results/energy/${w}_nu0.43_lam1.3_prescribed.log" 2>&1 &
  python -u energy_test.py $v 0.43 3 prescribed > "results/energy/${w}_nu0.43_lam3_prescribed.log" 2>&1 &
  python -u energy_test.py $v 0.22 2 free > "results/energy/${w}_nu0.22_free.log" 2>&1 &
  python -u energy_test.py $v 0.43 2 free > "results/energy/${w}_nu0.43_free.log" 2>&1 &
  python -u energy_test.py $v 0.43 2 prescribed 4 0.1875 > "results/energy/${w}_nu0.43_prescribed_m4.log" 2>&1 &
done
wait
