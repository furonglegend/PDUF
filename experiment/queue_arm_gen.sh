#!/bin/bash
# Usage: queue_arm_gen.sh ARM SFT_DS SFT_N DPO_DS DPO_N STAGES "GPU LIST"
set -u
W=/98/fr_hs_ext; ARM=$1; SD=$2; SN=$3; DD=$4; DN=$5; ST=$6; GPUS=$7
QLOG=$W/logs/queue_${ARM}.log
echo "$(date "+%H:%M") queued $ARM" >> "$QLOG"
while true; do
  for g in $GPUS; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null | tr -dc 0-9)
    if [ -n "${u:-}" ] && [ "$u" -lt 1000 ]; then
      sleep 240
      u2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null | tr -dc 0-9)
      if [ -n "${u2:-}" ] && [ "$u2" -lt 1000 ]; then
        echo "$(date "+%Y-%m-%d %H:%M") launch on GPU$g" >> "$QLOG"
        nohup "$W/bin/run_arm.sh" "$ARM" "$SD" "$SN" "$DD" "$DN" "$g" 0.1 2048 "$ST" >/dev/null 2>&1 &
        exit 0
      fi
    fi
  done
  sleep 300
done
