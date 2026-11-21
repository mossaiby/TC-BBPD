python -u aniso_crack.py 0 1 1 > results/aniso/plate_iso.log 2>&1 &
for t in 0 30 60 90; do
  python -u aniso_crack.py $t 0.1 5 16 > results/aniso/plate_t${t}.log 2>&1 &
done
python -u aniso_crack.py 30 0.1 1 2 > results/aniso/plate_t30_x1.log 2>&1 &
wait
