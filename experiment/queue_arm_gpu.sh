#!/bin/bash
# Wait for a free GPU in {3,4,5,6,7}, confirm it stays free, then launch one arm.
set -u
W=/98/fr_hs_ext; ARM=hh384_sft_synth9800; QLOG=$W/logs/queue_${ARM}.log
while true; do
  for g in 3 5 6 7; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null | tr -dc 0-9)
    if [ -n "${u:-}" ] && [ "$u" -lt 1000 ]; then
      sleep 240
      u2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null | tr -dc 0-9)
      if [ -n "${u2:-}" ] && [ "$u2" -lt 1000 ]; then
        echo "$(date "+%Y-%m-%d %H:%M") launch on GPU$g" >> "$QLOG"
        nohup "$W/bin/run_arm.sh" "$ARM" hh_train 384 synthetic_helpfulness 9800 "$g" 0.1 2048 dpo,gen,judge >/dev/null 2>&1 &
        exit 0
      fi
    fi
  done
  sleep 300
done
