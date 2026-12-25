#!/usr/bin/env bash
set -euo pipefail
source env.sh
sha256sum -c docs/protocol.sha256
if [[ ${1:-} == --wait ]]; then
    for i in {1..720}; do
        if grep -q BATCH_OK runs/study/log/batch-1.log &&
           grep -q SWAP_BATCH_OK runs/study/log/swap-batch.log &&
           grep -q AUDIT_OK runs/study/log/watch; then break; fi
        sleep 20
    done
else
    python -m study.offline
fi
test "$(find runs/study/analysis -name '203?-?.json'|wc -l)" = 56
test "$(find runs/study/swap -name '*.pt' | wc -l)" = 96
python -m study.exchange
python -m study.stats
python -m study.tables
python -m study.pilot_fig
python -m study.figures
python -m study.cases
python -m study.contrast
python -m study.verify
echo FINISHED
date -Is
