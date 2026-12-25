#!/usr/bin/env bash
# 每个进程一个 CPU 计算线程；组别轮换。每次启动单独记录日志，检查点仅续写。
set -eu
source env.sh
out=${1:-formal}
groups=${2:-ABCDEFG}
[[ $out =~ ^[a-zA-Z0-9_-]+$ && $groups =~ ^[A-G]+$ ]] || exit 2
sha256sum -c docs/protocol.sha256
mkdir -p runs/study/log
stamp=$(date +%Y%m%d-%H%M%S)
jobslist=()
for s in {2030..2037}; do
  for ((i=0;i<${#groups};i++)); do
    j=$(((i+s-2030)%${#groups}))
    jobslist+=("$s ${groups:j:1}")
  done
done
# 不同种子交错进入队列
{
  for ((i=0;i<${#groups};i++)); do
    for j in {0..7}; do
      echo "${jobslist[j*${#groups}+i]}"
    done
  done
} | xargs -n 2 -P "${WORKERS:-8}" bash -c '
   set -e
   nice -n 12 python -m study.run formal "$3" "$4" --out "$1" --resume >"runs/study/log/$1-$3-$4-$2.log" 2>&1
   date -Is
   echo "done $3 $4"
' bash "$out" "$stamp"
echo BATCH_OK
