#!/usr/bin/env bash
set -eu
source env.sh
sha256sum -c docs/protocol.sha256
mkdir -p runs/study/log
# 等待 C 的原子检查点；空闲时不加载 Torch。已有动作不重跑。
seq 2030 2037 | xargs -P "${SWAP_WORKERS:-2}" -n1 bash -c '
  for i in {1..720}; do
    if test -f runs/study/formal/$1/C/024.pt; then
      nice -n 14 python -m study.swap "$1" >>runs/study/log/swap-$1.log 2>&1
      exit $?
    fi
    sleep 15
  done
  exit 1
' bash
echo SWAP_BATCH_OK
