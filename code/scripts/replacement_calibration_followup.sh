#!/usr/bin/env bash
set -euo pipefail

ROOT="${PYJL_ROOT:-/home/fr/human-synthetic-ext-rebuild}"
cd "$ROOT"
mkdir -p logs
exec 9>logs/replacement-calibration-followup.lock
flock -n 9 || { echo "Another replacement calibration follow-up is active"; exit 1; }

python3 - <<'PY'
import json
from pathlib import Path

path = Path('artifacts/vote_collection/helpsteer3_calibration1024_replacement1/replacement_policy.json')
policy = json.loads(path.read_text())
expected = {
    'status': 'frozen',
    'candidate_rank': 1025,
    'candidate_rank_after_current_panel': 1,
    'replacement_pair_id': 'helpsteer3_c9e4e005c64e2b89',
    'single_replacement_only': True,
    'no_second_candidate': True,
    'test_labels_read': False,
    'test_results_read_or_modified': False,
}
for key, value in expected.items():
    if policy.get(key) != value:
        raise SystemExit(f'Replacement policy gate failed for {key}')
PY

for attempt in $(seq 1 720); do
  READY=$(python3 - <<'PY'
import subprocess

try:
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True,
        timeout=25,
    )
    free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.splitlines()}
    required = {index: free.get(index, 0) for index in (3, 4, 5, 6)}
    print('ready' if all(memory >= 36000 for memory in required.values()) else 'wait ' + str(required))
except Exception as error:
    print('wait nvidia-smi unavailable: ' + str(error))
PY
)
  if [[ "$READY" == "ready" ]]; then
    break
  fi
  if [[ "$attempt" == 720 ]]; then
    echo "Timed out waiting for GPUs 3,4,5,6: $READY"
    exit 1
  fi
  if (( attempt == 1 || attempt % 30 == 0 )); then
    echo "Waiting for replacement GPU resources: $READY"
  fi
  sleep 60
done

bash code/scripts/run_rebuild_stage.sh replacement-votes
python3 - <<'PY'
import json
from pathlib import Path

path = Path('artifacts/vote_collection/helpsteer3_calibration1024_replacement1/collection/collection_manifest.json')
result = json.loads(path.read_text())
if result.get('status') != 'completed':
    raise SystemExit('Replacement collection is not completed')
if result.get('valid_panel_ready') is not True or result.get('valid_vote_count') != 16:
    raise SystemExit('Replacement panel is incomplete; finalize and a second candidate are forbidden')
PY
bash code/scripts/run_rebuild_stage.sh finalize-replacement
python3 - <<'PY'
import json
from pathlib import Path

path = Path('artifacts/vote_collection/helpsteer3_calibration1024/final_votes_manifest.json')
result = json.loads(path.read_text())
if result.get('status') != 'completed' or result.get('post_replacement_valid_vote_count') != 16384:
    raise SystemExit('Final replacement manifest validation failed')
print(json.dumps(result, indent=2, sort_keys=True))
PY
