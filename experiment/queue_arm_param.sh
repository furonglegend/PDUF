#!/bin/bash
# Wait for the first free GPU among 1 3 4 5 7, then run one arm.
# Usage: queue_arm_param.sh ARM SFT_DS SFT_N DPO_DS DPO_N
set -u
W=/98/fr_hs_ext
ARM=$1; SFT_DS=$2; SFT_N=$3; DPO_DS=$4; DPO_N=$5
QLOG=$W/logs/queue_${ARM}.log
while true; do
  for g in 1 3 4 5 7; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null | tr -dc 0-9)
    if [ -n "${u:-}" ] && [ "$u" -lt 1000 ]; then
      sleep 240
      u2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null | tr -dc 0-9)
      if [ -n "${u2:-}" ] && [ "$u2" -lt 1000 ]; then
        echo "$(date "+%Y-%m-%d %H:%M") launch on GPU$g" >> "$QLOG"
        nohup "$W/bin/run_arm.sh" "$ARM" "$SFT_DS" "$SFT_N" "$DPO_DS" "$DPO_N" "$g" 0.1 2048 sft,dpo,gen,judge >> "$QLOG" 2>&1 &
        exit 0
      fi
    fi
  done
  sleep 300
done
