#!/bin/bash
# Usage: judge_proto.sh MODE GPU BASE_FILE; MODE is A or C.
set -u
W=/98/fr_hs_ext; MODE=$1; GPU=$2; BASE=$3
REPO=/97/fr/human-synthetic-ext/human-or-synthetic-master/human-or-synthetic-master
JD=/97/fr/human-synthetic-ext/judge-deps
if [[ "$BASE" != /* ]]; then BASE=$W/data/$BASE; fi
export PYTHONPATH=$JD:$REPO
export HF_HOME=$W/hf-home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_USE_V1=1
export CUDA_VISIBLE_DEVICES=$GPU
echo "[proto$MODE] gpu=$GPU base=$BASE"
cd $REPO
for A in anchor9800_synthetic_helpfulness9800 hhtrain_sft769_synthdpo9800_synthetic_helpfulness9800 hh769_sft_synth49k_synthetic_helpfulness49000 hh576_sft_synth9800_synthetic_helpfulness9800 hs692_9800_synthetic_helpfulness9800 hs640_16470_synthetic_helpfulness16470 hs576_24627_synthetic_helpfulness24627 shedpo9800_hh_train9800 sh9800_hh_train9800; do
  G=$W/eval/${A}_gen.jsonl; if [ ! -s "$G" ]; then continue; fi
  O=$W/eval/proto${MODE}_${A}_judge.jsonl
  if [ -s "$O" ]; then continue; fi
  echo "[proto$MODE][$A] start $(date +%H:%M)"
  python3 $W/bin/judge_helpfulness_mem.py --judge_model $W/base_gptoss --trained_file "$G" --base_file "$BASE" --output_file "$O" --raw_output_file $W/eval/proto${MODE}_${A}_judge_raw.jsonl --batch_size 32 2>&1 | tail -3
done
echo "[proto$MODE] done"
