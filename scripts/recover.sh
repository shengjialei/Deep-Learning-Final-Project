#!/usr/bin/env bash
set -euo pipefail
source env.sh
mkdir -p runs/study/log
for p in float64 float32; do
    for s in 2026 2027 2028; do
        nice -n 12 python -m study.recover "$p" "$s"
    done
    nice -n 12 python -m study.pilot "$p"
done
python -m study.pilot_fig
