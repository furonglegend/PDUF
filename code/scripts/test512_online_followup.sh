#!/usr/bin/env bash
set -euo pipefail

ROOT="${PYJL_ROOT:-/home/fr/human-synthetic-ext-rebuild}"
cd "$ROOT"
mkdir -p logs
exec 9>logs/test512-online-followup.lock
flock -n 9 || { echo "Another test512 online follow-up is active"; exit 1; }

for attempt in $(seq 1 720); do
  READY=$(python3 - <<'PY'
import json
from pathlib import Path
prepared = Path('artifacts/g1/allocations/test512_online/generated_configs.json')
evaluation = Path('artifacts/g1/allocations/test512_cap2_confirmation/test512_confirmation_evaluation.json')
if prepared.exists():
    result = json.loads(prepared.read_text())
    print('ready' if result.get('status') == 'prepared_test512_online' else 'invalid')
elif evaluation.exists():
    result = json.loads(evaluation.read_text())
    status = result.get('status')
    print('not_replicated' if status == 'complete_confirmation_not_replicated' else 'waiting')
else:
    print('waiting')
PY
)
  if [[ "$READY" == "ready" ]]; then
    break
  fi
  if [[ "$READY" == "invalid" || "$READY" == "not_replicated" ]]; then
    echo "Test512 online execution gate failed: $READY"
    exit 1
  fi
  if [[ "$attempt" == 720 ]]; then
    echo "Timed out waiting for prepared test512 online configs"
    exit 1
  fi
  sleep 60
done

for attempt in $(seq 1 720); do
  if python3 - <<'PY'
import subprocess
output = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
    text=True,
    timeout=25,
)
free = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.splitlines()}
required = {index: free.get(index, 0) for index in (2, 3, 4, 5, 6)}
if any(memory < 36000 for memory in required.values()):
    raise SystemExit(f'Test512 online GPU preflight is waiting for memory: {required}')
print('TEST512_ONLINE_GPU_PREFLIGHT', required)
PY
  then
    break
  fi
  if [[ "$attempt" == 720 ]]; then
    echo "Timed out waiting for test512 online GPU memory"
    exit 1
  fi
  sleep 60
done

for seed in 13 37 101; do
  for budget in 0.5B0 1B0; do
    for method in random_strong_cap2 random_strong_vote; do
      echo "START_TEST512_ONLINE seed=$seed budget=$budget method=$method"
      bash code/scripts/run_rebuild_stage.sh online "$seed" "$budget" "$method"
    done
  done
done

python3 - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/g1/allocations/test512_online/online_test512_validation.json')
result = json.loads(path.read_text())
if result.get('status') != 'completed_online_test512_validated' or result.get('completed_run_count') != 12:
    raise SystemExit('Test512 online execution did not complete all twelve validated runs')
print(json.dumps({
    'status': result['status'],
    'completed_run_count': result['completed_run_count'],
    'expected_run_count': result['expected_run_count'],
}, indent=2))
PY
