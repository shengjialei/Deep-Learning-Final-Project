#!/usr/bin/env bash
set -eu
source env.sh
# CPU 备用路径。每个种子单线程运行，组别顺序循环轮换。
for spec in 2026:ABCDE 2027:CDEAB 2028:EABCD; do
    seed=${spec%:*}
    groups=${spec#*:}
    for precision in float64 float32; do
        log="runs/$precision-$seed.log"
        (
          date -Is
          nice -n 10 python -m src.run configs/pilot.json --out "runs/pilot-$precision" \
            --seed "$seed" --groups "$groups" --precision "$precision" "$@"
          date -Is
          echo SUCCESS
        ) > "$log" 2>&1 &
    done
done
wait
for log in runs/float{32,64}-202{6,7,8}.log; do
    grep -q SUCCESS "$log" || exit 1
done
echo ALL_DONE
