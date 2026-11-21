#!/bin/sh
# Quench rerun with a 2 us linear ramp of the edge temperature (parallel-band artefact test, §11.3).
# Starts once the fine-grid jitter repeats (dyn_tcbbpd.py runs) have finished, so it does not slow them.
cd "$(dirname "$0")"
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'dyn_tcbbpd' }).Count" | tr -d '\r'; }
echo "waiting for fine repeats: $(busy) running  $(date +%H:%M)"
while [ "$(busy)" != "0" ]; do sleep 180; done
echo "start $(date +%H:%M)"
for dT in 280 180; do
  python -u thermal.py quench $dT 2.5e4 0.1 2 > results/thermal/quench_dT${dT}_ramp2us.log 2>&1 &
done
wait
echo "done $(date +%H:%M)"
