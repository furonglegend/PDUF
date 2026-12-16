#!/usr/bin/env bash
set -euo pipefail

ROOT="${PYJL_ROOT:-/home/fr/human-synthetic-ext-rebuild}"
INCIDENT="${1:?usage: test512_incident_recovery_followup.sh INCIDENT_DIR}"
cd "$ROOT"
INCIDENT=$(python3 - "$INCIDENT" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve())
PY
)
mkdir -p logs "$INCIDENT/preflight_attempts"
exec 9>logs/test512-incident-recovery-followup.lock
flock -n 9 || { echo "Another test512 incident recovery follow-up is active"; exit 1; }
export PYTHONPATH=code:judge-deps:cpu-deps
export HF_HOME="$ROOT/hf-cache"
export HF_HUB_CACHE="$ROOT/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYJL_VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
export VLLM_RPC_TIMEOUT=600000
export VLLM_ENGINE_READY_TIMEOUT_S=600

REPLACEMENT="$INCIDENT/replacement_execution.json"
if [[ -f "$REPLACEMENT" ]]; then
  STATUS=$(python3 - "$REPLACEMENT" <<'PY'
import json, sys
print(json.load(open(sys.argv[1])).get('status', 'missing'))
PY
)
  if [[ "$STATUS" != "replacement_process_completed" ]]; then
    echo "Existing replacement requires inspection: $STATUS"
    exit 1
  fi
else
  for attempt in $(seq 1 96); do
    STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    CANARY="$INCIDENT/preflight_attempts/canary_${STAMP}_${attempt}.json"
    if python3 code/scripts/infrastructure_recovery.py preflight \
      --devices 3 --exclude-devices 0 --timeout-seconds 20 --output "$CANARY"; then
      READY="$INCIDENT/preflight_attempts/all_ready_${STAMP}_${attempt}.json"
      if python3 code/scripts/infrastructure_recovery.py preflight \
        --devices 2,3,4,5,6 --exclude-devices 0 --timeout-seconds 30 --output "$READY"; then
        echo "CUDA_PREFLIGHT_RECOVERED $READY"
        python3 code/scripts/infrastructure_recovery.py replacement \
          --root "$ROOT" --incident-dir "$INCIDENT" --preflight-manifest "$READY" \
          --cheap-devices 2 --strong-devices 3,4,5,6 \
          --allow-infrastructure-replacement --execute --manifest-path "$REPLACEMENT"
        break
      fi
    fi
    if [[ "$attempt" == 96 ]]; then
      echo "Timed out waiting for CUDA recovery"
      exit 1
    fi
    sleep 900
  done
fi

python3 - "$REPLACEMENT" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
if result.get('status') != 'replacement_process_completed' or result.get('returncode') != 0:
    raise SystemExit('Infrastructure replacement did not complete successfully')
print('REPLACEMENT_COMPLETED', result.get('replacement_id'))
PY
bash code/scripts/test512_online_followup.sh
