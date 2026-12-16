# Our method

Experiment code for our method. The study builds on the fixed-budget
protocol of the earlier study (arXiv:2611.16895). The untouched upstream
repository is not vendored here, and the drivers below call it from a fixed
path.

## Layout

- `experiment/run_arm.sh` - one arm of the study. Runs the supervised stage,
  the preference stage, the 2,048 prompt generation and the gpt-oss judge, and
  skips any stage whose output already exists.
- `experiment/run_sft_local.py` - the upstream supervised entry point with the
  model map pinned to a local directory. Offline mode still asks the Hugging
  Face API for the model name, so the base model must be a local path.
- `experiment/run_sft_seed.py`, `experiment/run_dpo_seed.py` - seed wrappers.
  They replace `TrainingArgumentsConfig`, `LoraConfig` and `DPOTrainingConfig`
  with lambdas that inject `SEED` from the environment.
- `experiment/judge_helpfulness_mem.py` - the upstream judge with
  `gpu_memory_utilization` lowered from 0.9 to 0.55 for a 40 GB card.
- `experiment/eval_model.sh` - generation and judge only, for a model that is
  already trained.
- `experiment/queue_arm_gpu.sh`, `experiment/queue_arm_param.sh`,
  `experiment/queue_arm_gen.sh` - wait for a free card among a fixed list and
  then start an arm, so idle cards are used between manual checks. The third
  variant takes the arm parameters on the command line.
- `experiment/judge_proto.sh` - rejudge the generated responses of one arm
  against a second reference, either the human chosen response of the held-out
  pair or the generated responses of the stronger baseline arm. It shares the
  prompts, the generations and the judge with the main protocol and differs only
  in the reference response.
- `experiment/make_hh_train.py` - converts the Anthropic HH training split
  (`data/hh/train.jsonl.gz`) into the `pt` and `sft` JSONL files the pipeline
  reads. The prepared human file that upstream ships was built from the test
  split and must not be used for training.
- `experiment/collect_winrates.py` - win rates, Wilson intervals and paired
  exact McNemar tests from raw judge files, against a chosen baseline arm.
- `experiment/make_canonical.py` - recomputes every number of our method from
  the raw judge files in `experiment_results/` and writes
  `canonical_numbers.json`.
- `experiment/budget_contrasts.py` - recomputes the budget-line contrasts
  against the 98k reference and the same-purchases stage contrast, and writes
  `budget_contrasts.json`.
- `figures/plot_budget.py` - draws the cost and win-rate figure of our method
  into `../latex/figures/fig_budget.pdf` from frozen numbers.
- `experiment_results/` - raw judge output for every arm, one summary JSON and
  one raw JSONL per arm, plus the canonical number file and the results table.
  `invalid_leak/` holds an arm that was trained on the evaluation split by
  mistake. It is excluded from every table and kept only for audit.

## Environment

The pipeline needs the upstream `tuning` environment (Unsloth, TRL, PEFT) and
a separate judge environment with a recent vLLM. Set

```bash
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=<upstream-repo>:<tuning-deps>
export HF_HOME=<work>/hf-home
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

before any command. The judge must receive a `base_file` with exactly as many
rows as the generated file, 2,048 for this study, and the generated file must
come from the same prompt file as the base file.

## Data

The synthetic helpfulness pairs are the released set of the upstream study,
105,005 pairs at a per-pair price of 0.0102 dollars. The human pairs are the
Anthropic HH training split at 1.30 dollars per pair, the HelpSteer3 general
domain subset at the same price, and the HH pairs used here are the first rows
of the training split after the upstream filters. The evaluation prompts are
2,048 prompts of the HH test split, audited against every training set by exact
prompt match, with zero overlap. The data files are not redistributed here
except for the converted HH training JSONL, which the script regenerates.

Aliases such as `synthetic_helpfulness13` or `hh_train576` are symlinks to the
same files under different names. They exist only so that runs with different
training seeds or supervised sizes get distinct model directory names. The seed of
a run is the training seed, not a data draw.

## Training one arm

```bash
bin/run_arm.sh ARM SFT_DS SFT_N DPO_DS DPO_N GPU BETA NSAMP STAGES
```

with `STAGES` a comma separated subset of `sft,dpo,gen,judge`. Example, the
cross-stage arm at the published human tier on card 3

```bash
bin/run_arm.sh hs769_s42 hh_train 769 synthetic_helpfulness 9800 3 0.1 2048 sft,dpo,gen,judge
```

and the same arm at training seed 13 on card 1

```bash
SEED=13 bin/run_arm_seed.sh hs769_s13 hh_train13 769 synthetic_helpfulness13 9800 1 0.1 2048 sft,dpo,gen,judge
```

Hyperparameters are the upstream ones, LoRA rank 16 and scale 32, maximum
sequence length 1,024, supervised learning rate 5e-5 for two epochs,
preference learning rate 5e-6 for two epochs, beta 0.1 and batch size 16.
Every model is Qwen2.5-7B. Generation uses temperature 1.0, top-p 0.9,
top-k 50, a repetition penalty of 1.1 and at most 2,048 new tokens. The
judge is gpt-oss-20b with a fixed candidate order seed of 42.

## Arms and costs

| arm | supervised | preference | cost |
| --- | --- | --- | --- |
| anchor9800 | synthetic 9,800 | synthetic 9,800 | 100 |
| hs769_s42 / s13 / s7 | HH 769 | synthetic 9,800 | 1,100 |
| hs384_9800 | HH 384 | synthetic 9,800 | 600 |
| hs576_9800 | HH 576 | synthetic 9,800 | 850 |
| hh1536_9800 | HH 1,536 | synthetic 9,800 | 2,100 |
| sh_hh769 | synthetic 9,800 | HH 769 | 1,100 |
| sh_hs3769 | synthetic 9,800 | HelpSteer3 769 | 1,100 |
| hh769 | HH 769 | HH 769 | 1,000 |
| sftonly_synth9800 | synthetic 9,800 | none | 100 |
| hh_sft769_only | HH 769 | none | 1,000 |
| hs384_49k | HH 384 | synthetic 49,000 | 1,000 |
| hs640_16470 | HH 640 | synthetic 16,470 | 1,000 |
| hs640_16470_s13 / s7 | HH 640 | synthetic 16,470 | 1,000 |
| hs576_24627 | HH 576 | synthetic 24,627 | 1,000 |
| hs576_24627_s13 | HH 576 | synthetic 24,627 | 1,000 |
| hs692_9800 | HH 692 | synthetic 9,800 | 1,000 |
| hs769_49k | HH 769 | synthetic 49,000 | 1,500 |
| hs3sft769_9800 | HelpSteer3 769 | synthetic 9,800 | 1,100 |
| shedpo9800 | HH 769 | HH 9,800 | 12,700 |
| hhrep769_9800 | HH 769 | HH 769 repeated to 9,997 | 1,000 |
| sh9800 | synthetic 9,800 | HH 9,800 | 12,800 |
| sh2048_9800 | synthetic 9,800 | HH 2,048 | 2,800 |
| sh4096_9800 | synthetic 9,800 | HH 4,096 | 5,400 |
| mixsft | HH 769 + synthetic 9,800 (one set) | synthetic 9,800 | 1,099.66 |
| mixdpo | synthetic 9,800 | HH 769 + synthetic 9,031 (one set) | 1,091.82 |
| synth98k_baseline | synthetic 98,000 | synthetic 98,000 | 1,000 |

## Analysis

```bash
python experiment/collect_winrates.py experiment_results \
  --baseline anchor9800_synthetic_helpfulness9800
python experiment/make_canonical.py
python experiment/make_protocol.py

python experiment/split_and_equivalence.py
python experiment/mech_stats.py
python experiment/budget_contrasts.py
```

The first command prints win rates with Wilson intervals and the paired exact
McNemar test against the baseline for every raw file in the directory. The second
recomputes the canonical number file that the tables of our method are built from, and the
third recomputes the split, equivalence and length numbers of Sections 3.4 and
4.5 and needs scipy, and the fourth recomputes the response lengths and the
distinct-2 ratio of the response statistics table in the appendix. The others need only the Python standard
library.

## Notes on the judge

The judge prompt is the upstream helpfulness prompt. It asks a twenty billion
parameter model to pick the better of two answers with their order randomized,
and the win rate counts a tie as a loss for the trained model, following the
upstream convention. The judge prefers longer answers, so our study reports
median response length for every arm and two length controls, a logistic model
with length as a covariate and a length-quartile matched paired comparison.
