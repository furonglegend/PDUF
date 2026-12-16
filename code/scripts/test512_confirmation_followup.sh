#!/usr/bin/env bash
set -euo pipefail

ROOT="${PYJL_ROOT:-/home/fr/human-synthetic-ext-rebuild}"
cd "$ROOT"
mkdir -p logs
exec 9>logs/test512-confirmation-followup.lock
flock -n 9 || { echo "Another test512 confirmation follow-up is active"; exit 1; }

for attempt in $(seq 1 720); do
  STATUS=$(python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/vote_collection/helpsteer3_test512/collection_manifest.json')
print(json.loads(path.read_text()).get('status', 'missing') if path.exists() else 'missing')
PY
)
  if [[ "$STATUS" == "completed" ]]; then
    break
  fi
  if [[ "$STATUS" == failed* ]]; then
    echo "Test512 collection is not completed: $STATUS"
    exit 1
  fi
  if [[ "$attempt" == 720 ]]; then
    echo "Timed out waiting for test512 collection"
    exit 1
  fi
  sleep 60
done

python3 - <<'PY'
import json
from pathlib import Path
source = Path('artifacts/vote_collection/helpsteer3_test512/collection_manifest.json')
repaired = Path('artifacts/vote_collection/helpsteer3_test512/final_votes_manifest.json')
path = repaired if repaired.exists() else source
result = json.loads(path.read_text())
if result.get('status') != 'completed' or result.get('valid_panel_ready') is not True:
    raise SystemExit('Test512 vote panel is not complete and balanced')
if result.get('valid_vote_count') != 8192 or result.get('valid_all_groups_balanced') is not True:
    raise SystemExit('Test512 requires exactly 8192 valid balanced votes')
PY

bash code/scripts/run_rebuild_stage.sh finalize-test-repair
bash code/scripts/run_rebuild_stage.sh sanitize
bash code/scripts/run_rebuild_stage.sh prepare-confirmation
bash code/scripts/run_rebuild_stage.sh run-confirmation
python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/g1/allocations/test512_cap2_confirmation/test512_confirmation_validation.json')
result = json.loads(path.read_text())
if result.get('status') != 'completed_offline_action_validated':
    raise SystemExit('Offline action validation did not complete')
if result.get('confirmation_status') != 'ready_for_final_evaluation':
    raise SystemExit('Confirmation is not ready for final evaluation')
PY
bash code/scripts/run_rebuild_stage.sh initialize-key
bash code/scripts/run_rebuild_stage.sh evaluate
python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/g1/allocations/test512_cap2_confirmation/test512_confirmation_evaluation.json')
result = json.loads(path.read_text())
status = result.get('status')
print('TEST512_EVALUATION_STATUS', status)
if status != 'complete_confirmation_replicated':
    raise SystemExit('Confirmation did not replicate; online preparation is forbidden')
PY
bash code/scripts/run_rebuild_stage.sh prepare-online
