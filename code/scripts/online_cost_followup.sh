#!/usr/bin/env bash
set -euo pipefail

ROOT="${PYJL_ROOT:-/home/fr/human-synthetic-ext-rebuild}"
cd "$ROOT"
mkdir -p logs
exec 9>logs/online-cost-followup.lock
flock -n 9 || { echo "Another online-cost follow-up is active"; exit 1; }

for attempt in $(seq 1 240); do
  STATUS=$(python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/vote_collection/helpsteer3_online_cost_calibration128/collection_manifest.json')
print(json.loads(path.read_text()).get('status', 'missing') if path.exists() else 'missing')
PY
)
  if [[ "$STATUS" == "completed" ]]; then
    break
  fi
  if [[ "$STATUS" == failed* ]]; then
    echo "Online-cost collection is not completed: $STATUS"
    exit 1
  fi
  if [[ "$attempt" == 240 ]]; then
    echo "Timed out waiting for online-cost collection"
    exit 1
  fi
  sleep 60
done

python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/vote_collection/helpsteer3_online_cost_calibration128/collection_manifest.json')
result = json.loads(path.read_text())
if result.get('valid_panel_ready') is not True or result.get('valid_vote_count') != 512:
    raise SystemExit('Online-cost panel is incomplete; cost fitting and test votes are forbidden')
PY
bash code/scripts/run_rebuild_stage.sh fit-costs
