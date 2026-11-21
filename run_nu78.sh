for v in tc tc:LPS osb; do
  python -u energy_test.py $v 0.7778 1.5 free > "results/energy/${v/:/_}_nu0.7778_free.log" 2>&1 &
done
wait
