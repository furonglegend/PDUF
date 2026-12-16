#!/bin/bash
set -euo pipefail
W=/98/fr_hs_ext
SFT_DIR=$W/models/qwen2.5-7B_sft-$2-$3
for i in $(seq 1 120); do
  [ -f "$SFT_DIR/results_summary.json" ] && break
  sleep 60
done
exec "$W/bin/run_arm.sh" "$@"
