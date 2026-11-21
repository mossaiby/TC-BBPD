#!/bin/sh
# Run pdlat_run.py jobs one after another; each line of the jobs file: variant d case m dx_mm seed [thick_mm]
# Logs: results/pdlat/<case>_<variant>_d<d>_m<m>_dx<dx>[_t<thick>]_s<seed>.log ; finished runs are skipped.
cd "$(dirname "$0")"
mkdir -p results/pdlat
while read -r v d c m dx s th; do
  [ -z "$v" ] && continue
  case "$v" in \#*) continue;; esac
  tag="results/pdlat/${c}_$(echo $v | tr : _ | sed 's/|/_in_/; s/@/_nu/')_d${d}_m${m}_dx${dx}"
  [ "$d" = 3 ] && tag="${tag}_t${th:-9}"
  tag="${tag}_s${s}"
  [ -f "$tag.npz" ] && continue
  python -u pdlat_run.py run "$v" "$d" "$c" "$m" "$dx" "$s" "${th:-9}" > "$tag.log" 2>&1
done < "$1"
echo done
