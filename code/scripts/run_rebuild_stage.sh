#!/usr/bin/env bash
set -euo pipefail

DEFAULT_ROOT=/home/fr/human-synthetic-ext-rebuild
ROOT="${PYJL_ROOT:-$DEFAULT_ROOT}"
STAGE="${1:-}"

if [[ -z "$STAGE" ]]; then
  echo "Usage: bash code/scripts/run_rebuild_stage.sh STAGE [SEED BUDGET METHOD]" >&2
  exit 2
fi

cd "$ROOT"
if [[ "$ROOT" != "$DEFAULT_ROOT" ]]; then
  python3 - "$DEFAULT_ROOT" <<'PY'
from pathlib import Path
import sys

default_root = sys.argv[1]
for config in Path("code/configs/rebuild").glob("*.json"):
    if default_root in config.read_text(encoding="utf-8"):
        raise SystemExit(
            f"Custom PYJL_ROOT requires updating absolute paths in {config}"
        )
PY
fi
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

case "$STAGE" in
  smoke|calibration-votes|replacement-votes|online-cost|test-votes)
    export CUDA_VISIBLE_DEVICES=3,4,5,6
    ;;
  repair)
    export CUDA_VISIBLE_DEVICES=1
    ;;
  test-repair)
    export CUDA_VISIBLE_DEVICES=3
    ;;
  online)
    export CUDA_VISIBLE_DEVICES=2,3,4,5,6
    export PYJL_ONLINE_CHEAP_DEVICES=2
    export PYJL_ONLINE_STRONG_DEVICES=3,4,5,6
    ;;
esac

case "$STAGE" in
  smoke)
    python3 -m budgeted_pref collect-votes code/configs/rebuild/collect_votes.helpsteer3.reboot_smoke1.server.json
    ;;
  calibration-votes)
    python3 -m budgeted_pref collect-votes code/configs/rebuild/collect_votes.helpsteer3.calibration1024.server.json
    ;;
  prepare-replacement)
    python3 code/scripts/replace_calibration_pair.py prepare-selection \
      --root "$ROOT" --request code/configs/rebuild/replace_calibration_pair.helpsteer3.json
    ;;
  replacement-votes)
    python3 -m budgeted_pref collect-votes \
      artifacts/vote_collection/helpsteer3_calibration1024_replacement1/collect_votes.replacement1.json
    ;;
  finalize-replacement)
    python3 code/scripts/replace_calibration_pair.py finalize \
      --policy artifacts/vote_collection/helpsteer3_calibration1024_replacement1/replacement_policy.json
    ;;
  repair)
    python3 code/scripts/repair_calibration_vote.py run --policy code/configs/rebuild/repair_calibration_vote.helpsteer3.json
    ;;
  merge-repair)
    python3 code/scripts/repair_calibration_vote.py merge --policy code/configs/rebuild/repair_calibration_vote.helpsteer3.json
    ;;
  fit-calibrator)
    python3 -m budgeted_pref fit-calibrator code/configs/rebuild/calibrate.helpsteer3.history.server.json
    ;;
  online-cost)
    python3 -m budgeted_pref collect-votes code/configs/rebuild/collect_votes.helpsteer3.online_cost_calibration128.server.json
    ;;
  fit-costs)
    python3 code/scripts/fit_rebuild_cost_models.py --root "$ROOT"
    ;;
  test-votes)
    python3 -m budgeted_pref collect-votes code/configs/rebuild/collect_votes.helpsteer3.test512.server.json
    ;;
  prepare-test-repair)
    python3 code/scripts/repair_test512_vote.py prepare --root "$ROOT" \
      --request code/configs/rebuild/repair_test512_vote.helpsteer3.json
    ;;
  test-repair)
    python3 code/scripts/repair_test512_vote.py run \
      --policy artifacts/vote_collection/helpsteer3_test512_repair/repair_policy.json
    ;;
  merge-test-repair)
    python3 code/scripts/repair_test512_vote.py merge \
      --policy artifacts/vote_collection/helpsteer3_test512_repair/repair_policy.json
    python3 code/scripts/finalize_test512_repair.py \
      --policy artifacts/vote_collection/helpsteer3_test512_repair/repair_policy.json
    ;;
  finalize-test-repair)
    python3 code/scripts/finalize_test512_repair.py \
      --policy artifacts/vote_collection/helpsteer3_test512_repair/repair_policy.json
    ;;
  sanitize)
    python3 code/scripts/sanitize_test512_pairs.py --root "$ROOT"
    ;;
  prepare-confirmation)
    python3 code/scripts/prepare_test512_confirmation.py --root "$ROOT"
    ;;
  run-confirmation)
    python3 code/scripts/run_test512_confirmation.py --root "$ROOT"
    ;;
  initialize-key)
    python3 code/scripts/initialize_test512_evaluation_receipt_key.py --root "$ROOT"
    ;;
  evaluate)
    python3 code/scripts/evaluate_test512_confirmation.py --root "$ROOT"
    ;;
  prepare-online)
    python3 code/scripts/prepare_test512_online.py --root "$ROOT"
    ;;
  online)
    SEED="${2:?online requires SEED BUDGET METHOD}"
    BUDGET="${3:?online requires SEED BUDGET METHOD}"
    METHOD="${4:?online requires SEED BUDGET METHOD}"
    python3 code/scripts/run_test512_online.py \
      --root "$ROOT" --seed "$SEED" --budget-id "$BUDGET" \
      --only "$METHOD" --allow-online-test512
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2
    ;;
esac
