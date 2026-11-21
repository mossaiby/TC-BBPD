#!/bin/sh
# wait for the 2D batch, then the nu study and the 3D jobs
cd "$(dirname "$0")/../.."
until grep -q "^done" "$1" 2>/dev/null; do sleep 60; done
sh run_pdlat.sh results/pdlat/jobs_nu.txt
sh run_pdlat.sh results/pdlat/jobs_3d.txt
