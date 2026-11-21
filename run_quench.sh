for dT in 280 180; do
  python -u thermal.py quench $dT > results/thermal/quench_dT$dT.log 2>&1 &
done
wait
