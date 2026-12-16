#!/bin/bash
set -euo pipefail
TAG=$1; MODEL=$2; GPU=$3; NSAMP=${4:-2048}
REPO=/97/fr/human-synthetic-ext/human-or-synthetic-master/human-or-synthetic-master
DEPS=/97/fr/human-synthetic-ext/tuning-deps
JD=/97/fr/human-synthetic-ext/judge-deps
W=/98/fr_hs_ext
export HF_HOME=$W/hf-home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PYTHONUNBUFFERED=1 VLLM_USE_V1=1
cd $REPO
GEN=$W/eval/${TAG}_gen.jsonl
if [ ! -s $GEN ]; then
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$DEPS:$REPO python3 -m tuning.inference.generate_responses --model $MODEL --model_name qwen2.5-7B --input_file $W/data/hh_test.jsonl --output_file $GEN --num_samples $NSAMP --batch_size 64 2>&1 | tee $W/logs/${TAG}_gen.log
fi
if [ ! -s $W/eval/${TAG}_judge.jsonl ]; then
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$JD:$REPO python3 $W/bin/judge_helpfulness_mem.py --judge_model $W/base_gptoss --trained_file $GEN --base_file $W/data/hh_test2048.jsonl --output_file $W/eval/${TAG}_judge.jsonl --raw_output_file $W/eval/${TAG}_judge_raw.jsonl --batch_size 32 2>&1 | tee $W/logs/${TAG}_judge.log
fi
