#!/usr/bin/env bash
# GPU engineering smoke only: 32 synthetic-helpfulness pairs, never the main matrix.
set -euo pipefail

ROOT="${ROOT:-/97/fr/human-synthetic-ext}"
ORIGINAL="${ORIGINAL:-$ROOT/human-or-synthetic-master/human-or-synthetic-master}"
CODE="${CODE:-$ROOT/code}"
ARTIFACTS="$ROOT/artifacts"
PREPARED="$ARTIFACTS/prepared/slices/smoke32"
SMOKE="$ARTIFACTS/smoke"
SFT="$ARTIFACTS/models/qwen2.5-7B_sft-synthetic_helpfulness-32"
SOFT_DPO="$ARTIFACTS/models/qwen-smoke32-soft-dpo"
HARD_DPO="$ARTIFACTS/models/qwen-smoke32-hard-dpo"
TUNING_PYTHON="${TUNING_PYTHON:-python3}"
JUDGE_PYTHON="${JUDGE_PYTHON:-python3}"
TUNING_DEPS="${TUNING_DEPS:-$ROOT/tuning-deps}"
JUDGE_DEPS="${JUDGE_DEPS:-$ROOT/judge-deps}"
RUN_SENSITIVITY_SMOKE="${RUN_SENSITIVITY_SMOKE:-1}"

export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="${HF_HOME:-$ROOT/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset WANDB_DISABLED
export WANDB_MODE="disabled"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="$CODE:$ORIGINAL${PYTHONPATH:+:$PYTHONPATH}"

for path in "$ORIGINAL" "$CODE" "$ROOT/data/synthetic" "$ROOT/data/helpsteer3" "$ROOT/data/hh"; do
    if [[ ! -d "$path" ]]; then
        echo "Missing required directory: $path" >&2
        exit 1
    fi
done
command -v "$TUNING_PYTHON" >/dev/null
command -v "$JUDGE_PYTHON" >/dev/null
mkdir -p "$ARTIFACTS" "$SMOKE"
cd "$CODE"

run_tuning() {
    if [[ "$1" == "env" ]]; then
        shift
        env PYTHONPATH="$TUNING_DEPS:$PYTHONPATH" "$@"
    else
        env PYTHONPATH="$TUNING_DEPS:$PYTHONPATH" "$TUNING_PYTHON" "$@"
    fi
}
run_judge() {
    if [[ "$1" == "env" ]]; then
        shift
        env PYTHONPATH="$JUDGE_DEPS:$ORIGINAL" "$@"
    else
        env PYTHONPATH="$JUDGE_DEPS:$ORIGINAL" "$JUDGE_PYTHON" "$@"
    fi
}

# List the immutable local inputs before preparation. Both task classifiers must
# match the full path; adjust prepare.server.json if the actual layout differs.
run_tuning - "$ROOT" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
files = sorted((root / "data/synthetic").rglob("*.parquet"))
print("Synthetic parquet inputs:")
for path in files:
    print(f"  {path}")
if len(files) != 4:
    raise SystemExit(f"Expected exactly 4 synthetic parquet files, found {len(files)}")
for marker in ("helpful", "summar"):
    matched = [p for p in files if marker in str(p).lower()]
    print(f"{marker}: {len(matched)} file(s)")
    if not matched:
        raise SystemExit(f"No synthetic path contains {marker!r}; fix prepare.server.json")
PY

run_tuning -m budgeted_pref prepare-data "$CODE/configs/prepare.server.json"
run_tuning -m budgeted_pref smoke-labels "$CODE/configs/smoke_labels.server.json"

# Original SFT entrypoint. Its default output name matches the shared SFT path.
# Remove only its generated subset cache so reruns cannot reuse stale input rows.
rm -rf -- "$PREPARED/sft-synthetic_helpfulness-32"
QWEN25_7B_LOCAL="${QWEN25_7B_LOCAL:-$HF_HOME/models--unsloth--Qwen2.5-7B/snapshots/86e6e1eccea424c7fb77d59f7d2a9125c0673bfd}"
run_tuning env CUDA_VISIBLE_DEVICES=0 QWEN25_7B_LOCAL="$QWEN25_7B_LOCAL" "$TUNING_PYTHON" "$CODE/scripts/run_sft_cached.py" \
    --model qwen2.5-7B \
    --dataset synthetic_helpfulness \
    --train_size 32 \
    --data_dir "$PREPARED" \
    --models_dir "$ARTIFACTS/models"
test -d "$SFT"

if [[ "$RUN_SENSITIVITY_SMOKE" == "1" ]]; then
    # Exact per-pair LoRA gradients on the same 32 pairs; no projected shortcut.
    run_tuning env CUDA_VISIBLE_DEVICES=0 "$TUNING_PYTHON" -m budgeted_pref.sensitivity \
        --config "$CODE/configs/sensitivity.smoke.server.json"
fi

# Exercise both hard labels and genuinely fractional soft labels. Both sets are
# explicitly engineering-only and never enter a scientific results table.
run_tuning env CUDA_VISIBLE_DEVICES=0 "$TUNING_PYTHON" -m budgeted_pref.soft_dpo \
    --config "$CODE/configs/hard_dpo.smoke.server.json"
test -d "$HARD_DPO/adapter"
run_tuning env CUDA_VISIBLE_DEVICES=0 "$TUNING_PYTHON" -m budgeted_pref.soft_dpo \
    --config "$CODE/configs/soft_dpo.smoke.server.json"
test -d "$SOFT_DPO/merged"

# Loading the merged checkpoint in the original generation stack is the
# checkpoint-reload gate. These 32 responses are not a formal evaluation set.
run_tuning env CUDA_VISIBLE_DEVICES=0 "$TUNING_PYTHON" -m tuning.inference.generate_responses \
    --model "$SOFT_DPO/merged" \
    --model_name qwen2.5-7B \
    --input_file "$PREPARED/pt-synthetic_helpfulness.jsonl" \
    --output_file "$SMOKE/responses.jsonl" \
    --num_samples 32 \
    --batch_size 4 \
    --seed 13 \
    --tensor_parallel_size 1

# Original judge module in its separate environment. GPT-OSS uses GPUs 2 and 3.
run_judge env CUDA_VISIBLE_DEVICES=2,3 "$JUDGE_PYTHON" -m tuning.evaluation.judge_helpfulness \
    --judge_model openai/gpt-oss-20b \
    --trained_file "$SMOKE/responses.jsonl" \
    --base_file "$PREPARED/pt-synthetic_helpfulness.jsonl" \
    --output_file "$SMOKE/judge_results.jsonl" \
    --raw_output_file "$SMOKE/judge_raw.jsonl" \
    --batch_size 4 \
    --tensor_parallel_size 2

printf 'Engineering smoke completed. Artifacts: %s\n' "$SMOKE"
printf 'No development1024 run or main experiment matrix was started.\n'
