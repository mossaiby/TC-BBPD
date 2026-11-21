for v in tc tc:LPS osb; do for nu in 0.22 0.3333 0.43; do
  python -u energy_test.py $v $nu 2 prescribed > "results/energy/${v/:/_}_nu${nu}_prescribed.log" 2>&1 &
done; done
wait
