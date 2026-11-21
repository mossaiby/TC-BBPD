# Wing-crack study (pdlat2w.exe, which has the compression case, while pdlat2.exe runs the 2D/nu/3D queue).
# Each line: [ENV=...] variant case m dx_mm seed.  Finished runs (npz present) are skipped.
cd "/c/Users/Farshid Mossaiby/source/repos/SPD"
export PDLAT_EXE=w
run() {   # env-assignments... -- variant case m dx seed
  envs=""; while [ "$1" != "--" ]; do envs="$envs $1"; shift; done; shift
  tag=$(env $envs python -c "
import pdlat_run as P, sys
v, case, m, dx, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]) * 1e-3, int(sys.argv[5])
print(f\"results/pdlat/{case}_{v.replace(':', '_').replace('@', '_nu')}_d2_m{m:g}_dx{dx * 1e3:g}\"
      + ('_closed' if P.CONTACT == 2 else '') + (f'_v{P.VLOAD:g}' if P.VLOAD != 0.4 else '') + f'_s{seed}')" "$@")
  if [ -f "$tag.npz" ]; then echo "skip $tag"; return; fi
  echo "start $tag $(date +%T)"
  env $envs python pdlat_run.py run "$1" 2 "$2" "$3" "$4" "$5" > "$tag.log" 2>&1 && echo "done  $tag $(date +%T)" || echo "FAIL  $tag"
}
# coarse sensitivity (delta = 1.5 mm, dx = 0.5 mm): loading rate and closed flaws
run PDLAT_VLOAD=0.2 -- tc:LP wing_c 3 0.5 0
run -- tc:LP wing_c 3 0.5 0
run PDLAT_CONTACT=2 -- osb:P wing_c 3 0.5 0
# main set, Li et al. resolution (delta = 1.5 mm, dx = 0.375 mm)
for case in wing_c wing_s; do
  for v in tc:LPS tc:LP osb:P osb tc; do run -- $v $case 4 0.375 0; done
done
# jittered repeats
for case in wing_c wing_s; do
  for v in tc:LPS osb:P; do run -- $v $case 4 0.375 1; done
done
echo all-done
