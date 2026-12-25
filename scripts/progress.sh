#!/usr/bin/env bash
source env.sh
date -Is
cd runs/study
echo "主实验完成 $(find formal -name 024.pt | wc -l)/56，轮次检查点 $(find formal -name '*.pt' | wc -l)/1400"
echo "交换动作 $(find swap -name '*.pt' 2>/dev/null | wc -l)/96"
grep -HE 'Error|Traceback|Killed|failed' log/{formal-*,swap-*,batch-*} 2>/dev/null | tail -6
find log -name 'formal-*.log' -printf '%T@ %p\n' | sort -nr | head -2 | cut -d' ' -f2 | xargs -r tail -qn 1
tail -n 1 log/batch-1.log
uptime; free -h | head -2
