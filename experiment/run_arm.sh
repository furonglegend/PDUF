#!/bin/bash
# Run one arm of the two-stage pipeline (SFT -> DPO -> generation -> gpt-oss judge).
# Usage: run_orig_pipeline_arm.sh ARM SFT_DS SFT_N DPO_DS DPO_N GPU [BETA] [NSAMP] [STAGES]
# STAGES: any of sft,dpo,gen,judge (comma separated). Default: sft,dpo,gen,judge
set -euo pipefail

ARM=$1; SFT_DS=$2; SFT_N=$3; DPO_DS=$4; DPO_N=$5; GPU=$6
BETA=${7:-0.1}; NSAMP=${8:-2048}; STAGES=${9:-sft,dpo,gen,judge}

REPO=/97/fr/human-synthetic-ext/human-or-synthetic-master/human-or-synthetic-master
DEPS=/97/fr/human-synthetic-ext/tuning-deps
JD=/97/fr/human-synthetic-ext/judge-deps
W=/98/fr_hs_ext
LOG=$W/logs

export PYTHONPATH=$DEPS:$REPO
export HF_HOME=$W/hf-home
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline WANDB_SILENT=true
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_USE_V1=1
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$LOG" "$W/out" "$W/eval" "$W/hf-home"
cd "$REPO"

SFT_DIR=$W/models/qwen2.5-7B_sft-${SFT_DS}-${SFT_N}
DPO_GLOB="$W/models/qwen2.5-7B_sft-${SFT_DS}-${SFT_N}_pt-${DPO_DS}-${DPO_N}_*"
EVAL_TAG=${ARM}_${DPO_DS}${DPO_N}

want() { case ",$STAGES," in *",$1,"*) return 0;; *) return 1;; esac; }

if want sft; then
  if [ -f "$SFT_DIR/config.json" ]; then
    echo "[$ARM] SFT exists: $SFT_DIR"
  else
    echo "[$ARM] SFT start"
    python3 "$W/bin/run_sft_local.py" --model qwen2.5-7B --dataset "$SFT_DS" \
      --train_size "$SFT_N" --data_dir "$W/data" --models_dir "$W/models" \
      --results_csv "$W/out/${ARM}_sft.csv" 2>&1 | tee "$LOG/${ARM}_sft.log"
  fi
fi

if want dpo; then
  DPO_DIR=$(ls -dt $DPO_GLOB 2>/dev/null | head -1 || true)
  if [ -n "${DPO_DIR:-}" ] && [ -f "$DPO_DIR/config.json" ]; then
    echo "[$ARM] DPO exists: $DPO_DIR"
  else
    echo "[$ARM] DPO start"
    python3 -m tuning.run_dpo --model qwen2.5-7B --init_model "$SFT_DIR" \
      --dataset "$DPO_DS" --train_size "$DPO_N" --data_dir "$W/data" \
      --models_dir "$W/models" --beta "$BETA" \
      --results_csv "$W/out/${ARM}_dpo.csv" 2>&1 | tee "$LOG/${ARM}_dpo.log"
    DPO_DIR=$(ls -dt $DPO_GLOB 2>/dev/null | head -1 || true)
  fi
  if [ -z "${DPO_DIR:-}" ]; then echo "[$ARM] no DPO dir"; exit 1; fi
fi

GEN=$W/eval/${EVAL_TAG}_gen.jsonl
JUDGE=$W/eval/${EVAL_TAG}_judge.jsonl

if want gen; then
  if [ -s "$GEN" ]; then
    echo "[$ARM] generation exists: $GEN ($(wc -l < "$GEN") lines)"
  else
    echo "[$ARM] generation start"
    python3 -m tuning.inference.generate_responses --model "$DPO_DIR" \
      --model_name qwen2.5-7B --input_file "$W/data/hh_test.jsonl" \
      --output_file "$GEN" --num_samples "$NSAMP" --batch_size 64 \
      2>&1 | tee "$LOG/${ARM}_gen.log"
  fi
fi

if want judge; then
  if [ -s "$JUDGE" ]; then
    echo "[$ARM] judge exists: $(tail -1 "$JUDGE")"
  else
    echo "[$ARM] judge start"
    PYTHONPATH=$JD:$REPO python3 "$W/bin/judge_helpfulness_mem.py" \
      --judge_model "$W/base_gptoss" --trained_file "$GEN" \
      --base_file "$W/data/hh_test.jsonl" --output_file "$JUDGE" \
      --raw_output_file "$W/eval/${EVAL_TAG}_judge_raw.jsonl" --batch_size 32 \
      2>&1 | tee "$LOG/${ARM}_judge.log"
  fi
fi
if [ -n "${DPO_DIR:-}" ] && [ -s "$GEN" ] && [ -s "$JUDGE" ]; then
  echo "[$ARM] cleanup-after-eval: removing merged DPO $DPO_DIR"
  rm -rf "$DPO_DIR"
fi
echo "[$ARM] done"
