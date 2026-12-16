#!/usr/bin/env bash
set -euo pipefail

ROOT="${PYJL_ROOT:-/home/fr/human-synthetic-ext-rebuild}"
cd "$ROOT"
exec 9>logs/rebuild-calibration-followup.lock
flock -n 9 || { echo "Another calibration follow-up is active"; exit 1; }

for attempt in $(seq 1 720); do
  STATUS=$(python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/vote_collection/helpsteer3_calibration1024/collection_manifest.json')
print(json.loads(path.read_text()).get('status', 'missing') if path.exists() else 'missing')
PY
)
  if [[ "$STATUS" == "completed" ]]; then
    break
  fi
  if [[ "$STATUS" == failed* ]]; then
    echo "Source calibration is not completed: $STATUS"
    exit 1
  fi
  if [[ "$attempt" == 720 ]]; then
    echo "Timed out waiting for source calibration"
    exit 1
  fi
  sleep 60
done

bash code/scripts/run_rebuild_stage.sh repair
python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/vote_collection/helpsteer3_calibration1024_repair/repair_output.json')
result = json.loads(path.read_text())
if result.get('status') != 'completed' or result.get('valid') is not True:
    raise SystemExit('The sole repair was not a valid A/B vote; merge is forbidden')
PY
bash code/scripts/run_rebuild_stage.sh merge-repair
bash code/scripts/run_rebuild_stage.sh fit-calibrator
python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/g1/calibrators/helpsteer3_history_logistic.json')
result = json.loads(path.read_text())
if result.get('fit_split') != 'calibration' or result.get('training_pair_count') != 1024:
    raise SystemExit('Calibrator validation failed; online cost collection is forbidden')
PY
exec bash code/scripts/run_rebuild_stage.sh online-cost
