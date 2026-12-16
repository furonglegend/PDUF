# Budgeted Preference Experiments

A configuration-driven, offline-testable framework for auditing and extending **Human or Synthetic? What a Fixed Budget Buys for Post-Training**. The original repository is not modified. Large models are imported only by explicit server entrypoints, never by local CPU tests.

## Scope

Implemented and CPU-testable:

- fixed local parquet/JSONL preparation, deterministic nonoverlapping slices, split-group leakage checks, and SHA-256 manifests;
- real offline vLLM vote collection with pinned Qwen3 judges, strict AB/BA balance, raw-output retention, atomic resume, and measured GPU-hour costs;
- per-sample vote validation with AB/BA reverse mapping and fail-closed parsing;
- legacy per-judge logistic/isotonic calibration and history-aware joint logistic calibration against **isolated historical human labels**;
- local DPO update risk `q(1-q) * ||grad z||^2` and one-step risk/cost scoring;
- one shared budget loop for `uniform_hard`, `uniform_soft`, `uncertainty`, `fixed_cascade`, `sensitivity_only`, `sharp_adapted`, `w_sharp_adapted`, `update_risk`, and the adapted `active_dpo_strong_vote_adapted` baseline;
- soft-label LoRA DPO, frozen-SFT reference handling, exact/projected per-pair gradient extraction, and DPO-logit logging;
- deterministic pending-run matrices, measured-result aggregation, and nonfabricated plotting;
- SSH command planning/execution wrappers for remote SFT, DPO, generation, and judging.

The vote-collection, soft-DPO, sensitivity, generation, and judge entrypoints are implemented but require server GPU environments; local CPU tests use explicit test doubles and do not establish vLLM/GPU correctness or empirical quality. No votes, human judgments, or research results are fabricated.

## Quick check

Run from this directory with Python 3.10+, NumPy, Matplotlib, and CPU PyTorch:

```bash
python -m unittest discover -s tests -v
python -m budgeted_pref matrix configs/matrix.micro.json --output artifacts/matrix_micro
```

The matrix command creates plans marked `pending`, not experimental results.

## Commands

Every command reads JSON configuration. Example files deliberately contain placeholders and do not point to nonexistent measured results.

```bash
python -m budgeted_pref prepare-data configs/prepare.server.json
python -m budgeted_pref smoke-labels configs/smoke_labels.server.json
python -m budgeted_pref collect-votes configs/collect_votes.helpsteer3.engineering128.server.json
python -m budgeted_pref collect-votes configs/collect_votes.helpsteer3.p1_1024.server.json
python -m budgeted_pref collect-votes configs/collect_votes.synthetic.development1024.server.json
python -m budgeted_pref audit-data configs/data_audit.example.json
python -m budgeted_pref validate-votes configs/votes.example.json
python -m budgeted_pref fit-calibrator configs/calibration.example.json
python -m budgeted_pref evaluate-calibrator configs/calibration_evaluation.example.json
python -m budgeted_pref allocate configs/allocation.example.json
python -m budgeted_pref matrix configs/matrix.main.json
python -m budgeted_pref summarize configs/summary.server.json
python -m budgeted_pref plot configs/plot.server.json
python -m budgeted_pref reliability configs/reliability.server.json
python -m budgeted_pref g1 configs/g1.example.json
python -m budgeted_pref remote-plan configs/remote.server.json --output artifacts/remote_plan.jsonl
python -m budgeted_pref.soft_dpo --config configs/soft_dpo.smoke.server.json
python -m budgeted_pref.sensitivity --config configs/sensitivity.smoke.server.json
```

`remote-plan` never executes by default. `--execute` is required to invoke SSH. Replace example commands with actual server entrypoints before enabling it. The two GPU module entrypoints require the original repository on `PYTHONPATH`; model/Unsloth imports are delayed until those entrypoints run.

## Data contracts

### Fixed data preparation

`prepare-data` reads only pinned local files: parquet, JSONL, or JSONL.GZ. It writes original-format `pt-*.jsonl` and `sft-*.jsonl`, canonical pairs, per-source manifests, input/output hashes, and disjoint deterministic `smoke32` / `development1024` slices. HelpSteer3 keeps only `domain="general"` non-ties, preserves response1=A and response2=B, maps negative `overall_preference` to A=1, and isolates calibration/development/test by group.

The server config recursively scans `data/synthetic/**/*.parquet` and classifies helpfulness/summarization by the **full path**. Inspect the four actual filenames first; if neither marker matches, change the config rather than guessing. Replace the revision placeholders with immutable Hub commit IDs when available.

`smoke-labels` is exclusively an engineering gate for the 32-pair original synthetic slice. Because canonical A is the original synthetic `chosen`, it emits `training_label=1` with `engineering_only=true`. These rows are not new votes, calibrated preferences, historical human labels, or valid research labels.

### Canonical pairs

`audit-data` accepts either:

1. legacy `chosen` / `rejected` transcript strings or message lists; or
2. `pair_id`, list-valued `prompt`, `response_a`, and `response_b`.

It verifies that chosen/rejected prompts are identical. Canonical orientation is A=`response_a`, B=`response_b`; for legacy data, A=chosen and B=rejected. Optional fields are `group_id`, `split`, `source`, `revision`, and `human_label`. Word counts in the audit are explicitly **not tokenizer token counts**.

### Real votes

`collect-votes` reads canonical pairs and runs actual offline vLLM judges: cheap=`Qwen/Qwen3-8B`, strong=`Qwen/Qwen3-32B`. Both judges require full 40-character commit hashes in `revision`; placeholders and `latest` fail before model import. The prompts preserve the original helpfulness/summarization criteria and request one JSON A/B answer with optional reasoning. No random labels, synthetic outputs, or fallback votes are permitted.

`votes_per_pair_per_judge` must be positive and even. Sample 0 is AB, sample 1 BA, and so on, giving exactly equal planned AB/BA counts. Every actual generation is appended to its pair's atomically replaced shard. An exclusive collection lock prevents concurrent writers; rerunning the identical config skips existing vote IDs, while changing the input or collection config fails the signature check. `shards/` is authoritative for interrupted runs.

One valid vote has this shape, plus collection provenance:

```json
{
  "vote_id": "pair-1:cheap:1:BA",
  "pair_id": "pair-1",
  "judge_id": "cheap",
  "sample_index": 1,
  "order": "BA",
  "displayed_choice": "A",
  "canonical_choice": "B",
  "raw_response": "{\"answer\":\"A\",\"reasoning\":\"...\"}",
  "input_tokens": 1234,
  "output_tokens": 321,
  "latency_seconds": 2.5,
  "cost": 0.002,
  "cost_unit": "gpu_hour",
  "model": "Qwen/Qwen3-8B",
  "model_revision": "full-40-character-commit",
  "sampling_params": {"temperature": 0.6, "n": 1, "seed": 14}
}
```

For BA, displayed A maps to canonical B and displayed B maps to canonical A. Token counts come from vLLM's rendered prompt and completion token IDs. Each vote's GPU-hour cost is the measured batch elapsed time × tensor-parallel GPU count ÷ 3600, amortized across that batch's outputs; `latency_seconds` is explicitly batch-scoped. Model-load GPU hours are accumulated separately in `collection_manifest.json`, including interrupted runs.

Outputs are:

- `raw_votes.jsonl`: every planned generation, including parse failures with raw text, error, tokens, latency, and cost;
- `votes.jsonl`: only valid, normalized records accepted by `votes.py`;
- `shards/`: resumable per-pair raw records;
- `collection_manifest.json`: input/config hashes, model revisions, sampling parameters, run history, balance, invalid counts, output hashes, and measured generation/load/total GPU hours.

Invalid records retain `displayed_choice=null` and `canonical_choice=null` and are never emitted into `votes.jsonl`. Thus parsing failures cannot become calibration or training labels. They can make the valid panel incomplete or unbalanced: `valid_panel_ready=false` is not a successful P1 panel, and `validate-votes` must pass before allocation. No vote is synthesized to repair a failure or exhausted bank.

### Historical human calibration labels

A separate JSONL file contains `{"pair_id":"...","human_label":0}` or `1`, where 1 means canonical A is preferred. Do not derive this file from old synthetic `chosen` labels. Split calibration, allocation development, and final test prompts by source post/session before fitting.

`fit-calibrator` fits only on the calibration split. Saved calibrators include `fit_split="calibration"`, sorted `training_pair_ids`, both fit-input hashes, and in-sample Brier score, log loss, ECE, and reliability bins. These training metrics are diagnostics, **not G1 evidence**. The legacy `logistic` / `isotonic` methods and their per-judge file format remain supported.

`method="history_logistic"` instead fits one joint logistic model for the current canonical-vote history; see `configs/calibration.history.example.json`. Features include cheap/strong identity-specific A fractions, per-judge and total vote counts, and explicit presence/missing indicators, so the output is one history-dependent `q`, not an equal-weight average of judge calibrators. From each calibration pair's complete balanced panel, the fixed `fixed_balanced_ab_ba_prefix_cheap_strong_v1` rule constructs cheap-only, strong-only, and equally mixed histories at each configured total vote count (default 2, 4, 8). The 2-vote mixed state uses cheap AB plus strong BA; other states use fixed balanced per-order prefixes. Every pair receives total logistic sample weight one, so its nine default augmented states do not dominate other pairs. Schema-version-2 files record feature names, exact per-judge state coverage, training pairs, the construction rule, and hashes of both the rule and actual training states.

`evaluate-calibrator` automatically dispatches either file format. Joint evaluation uses the same fixed states on disjoint development/test pairs and reports overall metrics plus `by_judge_combination` and `by_vote_count` strata, with calibrator/fit/evaluation hashes and enforced zero pair overlap; see `configs/calibration.history_evaluation.example.json`. Calibrators without a valid training-pair manifest fail closed.

Allocation loads the joint file through the existing `calibrator_path` / `CalibratorSet.predict(pair_id, votes)` interface. A deployment history is accepted only when its exact cheap/strong vote counts occur in training coverage; empty, odd-sized, uneven mixed, unknown-judge, or otherwise uncovered states fail closed rather than reusing a fixed-8-vote model. The default 2/4/8 coverage therefore requires at least eight real balanced votes per calibration/evaluation pair and judge. Smaller panels must explicitly configure only supported counts (for example `[2]`), and deployment remains limited to those states—no votes or states are synthesized. Direct loading does not imply that every arbitrary allocation trajectory is covered.

### G1 joint evidence

```bash
python -m budgeted_pref g1 configs/g1.example.json
```

`g1` writes `g1_evidence.json` with separate `calibration`, `proxy`, `cost`, `input_hashes`, and `figures` sections. Identity/raw, per-judge logistic, and history logistic are compared on the intersection of their unseen evaluation pairs; Brier score, log loss, and ECE are recomputed on that same intersection rather than copied from differently populated evaluation summaries. Input manifests and hashes must agree, and missing sensitivity rows fail closed.

For each common pair, the proxy analysis joins calibrated `q`, human label `y`, and exact sensitivity `s`, defining true local error as `(y-q)^2*s^2` and predicted local risk as `q*(1-q)*s^2`. It reports top-decile total-error capture, overlap, Spearman correlation, and score bins for uncertainty, sensitivity-only, adapted SHARP/W-SHARP, update risk, and ActiveDPO adapted when its projection and `active_dpo_lambda` are available. These are local proxy diagnostics, **not evidence of final model quality**.

The static frontier uses only real complete eight-vote-per-judge panels to construct 2/4/8-vote cheap-only, strong-only, and balanced mixed histories. Revealed-vote GPU hours are summed from actual vote records. Legacy per-judge calibrators are evaluated only at `full_n16`; they are not applied to uncovered partial histories. Vote records and any online ledgers must use `cost_unit="gpu_hour"`.

Without complete online uniform and method ledgers, the online cost gate remains `pending` and makes no savings claim. With valid online ledgers it reports measured judging savings, savings ratio, and controller-plus-gradient overhead/savings ratio. Figures require complete real inputs including a completed online cost gate, use color without grids, and are not generated for incomplete data; if total true proxy error is zero, only the undefined proxy-capture figure is omitted.

### Adapter-only shared SFT

`python -m budgeted_pref.sft_adapter --config configs/sft_adapter.server.json` reuses the original repository's `get_train_dataset`, `load_lora_model`, chat-template functions, `LoraConfig`, `TrainingArgumentsConfig` / `TrainingArguments`, `SFTTrainer`, and `save_run_results`. It changes only final checkpoint serialization: the trained SFT adapter and tokenizer go to `<run>/adapter/`, and no merged full model is written. The original `training_config.json` and `results_summary.json` are retained.

`<run>/sft_adapter_metadata.json` records the resolved immutable `base_model_path`, full 40-character `base_model_revision`, base-config and adapter-directory SHA-256 hashes, tokenized nonpadding training tokens, measured load/training/save seconds, `gpu_count`, trainer metrics, and GPU-hour costs. Token accounting is the sum of post-tokenization `input_ids` lengths per training example times completed integer epochs; dynamic padding is excluded. Adapter hashes cover both adapter and tokenizer files.

Sensitivity and soft DPO share `model_loading.load_sft_with_dpo_lora`. With `shared_sft_adapter`, `base_model_path`, and `base_model_revision` (plus optional explicit `shared_sft_adapter_metadata`), it verifies artifact paths and hashes before heavy imports, then loads **base snapshot → SFT adapter → in-memory `merge_and_unload` → fresh DPO LoRA using the original `LoraConfig`**. Consequently, `disable_adapter()` disables only DPO LoRA and exposes the frozen merged SFT weights, never the bare base. See `configs/sensitivity.adapter.server.json` and `configs/soft_dpo.adapter.server.json`. Existing merged paths remain supported through `model_path` or `shared_sft_checkpoint`; mixing old and new fields fails closed. CPU mock tests verify control flow and metadata only—real GPU numerical equivalence, memory use, and measured costs still require server validation.

### Update sensitivity and soft DPO

One JSONL row per pair and allocation round contains `pair_id`, `sensitivity`, and `dpo_logit`. Sensitivity is `||grad_theta z_i||` for trainable LoRA parameters at the current policy, with the SFT reference fixed by disabling the adapter. `mode="exact"` stores the norm; `mode="projected"` additionally stores a deterministic Gaussian projection. Projection reduces stored gradient size, **not** forward/backward computation cost. `mode="logit"` computes only DPO logits for SHARP and never invokes autograd. Per-pair and total logit/gradient/model-load time, GPU-hour cost, response tokens, seeds, and input/output hashes are logged.

`budgeted_pref.soft_dpo` consumes `training_label` in `[0,1]`, enforces β=0.1 and the original `adamw_8bit` optimizer, starts every method from the same SFT checkpoint, and trains only LoRA parameters. It records actual response-token counts and saves adapter plus merged checkpoints. `training_metrics.json` additionally records `candidate_pair_ids_sha256` over the complete ordered candidate-pair-ID manifest, one `epoch_pair_order_sha256` per epoch over the pair IDs actually observed in DataLoader batches, and `training_response_tokens_per_epoch`; their token sum must equal `training_tokens`. These pair/order hashes are computed independently of `labels_sha256`, because methods intentionally train on different label contents. Training GPU hours include the measured training/checkpoint-save interval; model loading is separate. `run_allocation` remains one round; refresh logits/sensitivities after partial DPO as appropriate.

## Allocation and fairness

All methods use the same candidate pool, initial votes, vote bank, cost unit, and strict budget check. The bank must be valid, cover every pair × configured judge, have equal AB/BA counts, and have equal depth across groups. Before any reveal, the allocator verifies the full same-depth initialization cost for every pair and rejects an unaffordable tier without partial initialization.

`uniform_hard` and `uniform_soft` reveal exactly the same votes; only their exported training target differs. Hard targets use the raw majority. Ties are never dropped or mapped to `null`: tied pair IDs are ordered by SHA-256 under `sha256_pair_rank_alternating_a_first_v1`, then alternate A/B, giving reproducible directions whose counts differ by at most one. `tie_audit.jsonl` records every assignment. Soft targets use calibrated `q`.

`nonpositive_score_action="continue"` is the shared default for all ranked methods, so zero-score methods can consume the same nominal budget instead of giving only `update_risk` an early stop. An explicit `"stop"` applies to every ranked method. Actual spent and remaining costs remain separate measured fields.

- `uncertainty`: maximize `q(1-q) / action_cost` using the default judge.
- `fixed_cascade`: use the cheap judge up to a fixed cap, then upgrade only uncertain pairs.
- `sensitivity_only`: maximize `sensitivity^2 / action_cost` over all configured judges.
- `sharp_adapted` / `w_sharp_adapted`: maximize the two-outcome DPO-loss-gradient mean/std acquisition over action cost. With `v=grad(z)`, the norms are `sigmoid(-z)||v||` and `sigmoid(z)||v||`; unweighted SHARP simplifies to `coth(|z|/2)`, while W-SHARP uses `p=sigmoid(z)`. Their minimal implementation requires logit-only measurement, not full gradients. Embedding this score in the repeated-vote budget loop is an **adapted baseline**, not a reproduction of official SHARP subbatch selection or training.
- `update_risk`: maximize expected one-step reduction of calibrated update risk divided by vote plus selection cost. For evidence counts `a,b` from raw votes plus prior pseudo-counts, preserve `n=a+b` and construct the calibrated-mean proxy `alpha=n*q`, `beta=n*(1-q)`. The reduction is `q(1-q) - beta_expected_label_variance(alpha,beta,w)`, where `w` is the judge information weight. Calibrated `q` resets the mean without changing evidence concentration. This is a local controller proxy, not a guarantee of final model quality; information weights must be justified or ablated, not presented as measured facts. Allocation summaries record these assumptions explicitly.
- `active_dpo_strong_vote_adapted`: after the same default-judge initialization as every other method, every allocation action appends exactly one vote from the configured non-default `strong_judge`. For each pair, `phi` is the L2-normalized deterministic projection of its current LoRA gradient and remains fixed throughout the allocation round. Initialize `V=lambda*I` with positive preregistered `active_dpo_lambda`, select `sqrt(phi^T V^-1 phi)` without dividing by action cost, and apply `V += phi phi^T` after every revealed strong vote via a rank-one inverse update. The same pair may be selected repeatedly until votes or budget run out. This is a strong-vote adaptive baseline, **not** a reproduction of official ActiveDPO pair selection; no native pair-selection track is implemented. Use `configs/allocation.active_dpo_adapted.example.json` and a projected sensitivity summary whose dimension, seed, pair coverage, and input hashes match.

Outputs are `revealed_votes.jsonl`, `allocation_trace.jsonl`, `labels.jsonl`, `tie_audit.jsonl`, and `allocation_summary.json`. When `collection_manifest_path` is supplied, its valid-vote hash must match and `valid_panel_ready` must be true; otherwise invalid-output costs cannot be silently bypassed. Historical collection cost and invalid counts are linked in the allocation summary.

### Run-level cost ledger

Every allocation summary embeds a schema-versioned ledger, and every completed result must supply an inline `cost_ledger` or `cost_ledger_path`. All components use the run's `cost_unit`:

- `revealed_judging_votes`: valid votes actually revealed by the controller;
- `invalid_generation`: invalid online generations, recorded separately from valid votes;
- `model_loading`: judge/sensitivity model loading; `training_model_loading` is separate;
- `logit_sensitivity` and `gradient_sensitivity`: minimal method-specific measurement, with logit-only SHARP and gradients for sensitivity/update-risk; the active adapted baseline requires projected gradients, and its projected sensitivity summary's measured gradient cost includes projection computation;
- `controller`: measured `controller_seconds` × explicit positive `controller_cost_per_second`, never free by default; `selection` separately retains configured per-action selection cost;
- `dpo_training`: measured training/checkpoint-save cost; `final_judging`: measured evaluation judging cost;
- `common_one_time`: this run's allocated share. Its metadata must state `equal_share_across_runs`, total cost, and run count, or explicitly use `none` with zero cost.

For the active adapted baseline, measured V-update time is included in `controller_seconds`, not added twice. The ledger separately reports `v_update_seconds`, its priced `v_update_cost`, and `v_update_included_in_controller=true`; missing or inconsistent V-update measurements fail closed.

`allocation_cost` is the sum of revealed votes, invalid generation, judge/sensitivity loading, logit/gradient, controller, and selection. `judging_cost` is final judging; `training_cost` is training loading plus DPO. `total_cost` must equal every itemized component including the common-cost share. Hashed `sources` can reconcile these values automatically against collection manifests and sensitivity/allocation/training summaries. Missing fields, source mismatches, nonpositive controller rates, and omitted DPO/final-judging measurements fail closed.

A full prerecorded vote-bank manifest reports valid generation, invalid generation, model loading, and total collection cost. Offline replay instead reports only counterfactual revealed-vote cost plus its measured controller/sensitivity costs; it never reports online execution cost or wall-clock savings. Completed research results accept only `execution_mode="online"` ledgers, so replay totals cannot be presented as measured online savings.

## Run matrix and results

`matrix.main.json` deliberately retains the original 5 methods × 2 tasks × 2 models × 3 budgets × 3 seeds = **180 pending DPO runs**, with shared SFT identifiers. The additional baselines are not silently mixed into this matrix; enable them through separate, explicitly reviewed matrix configurations. `matrix.active_dpo_adapted.json` plans only the active adapted method at the same task/model/budget/seed cells, producing **36 pending runs**, and fixes `active_dpo_lambda=0.25` in both run identity and result validation. Replace placeholder pool IDs and illustrative token/cost values with measured settings before execution. The matrix fixes DPO β=0.1 explicitly.

A results JSONL row must reference a matrix `run_id`. Completed rows require measured `win_rate`, `training_tokens`, a run-level cost ledger, `candidate_pair_ids_sha256`, `epoch_pair_order_sha256`, and `training_response_tokens_per_epoch`; pending rows remain compatible without these training-evidence fields. Existing `allocation_cost`, `judging_cost`, and `total_cost` fields remain supported: they may be omitted and read from ledger totals, but if supplied they must match exactly. Machine checks enforce `allocation_cost <= budget`, `training_tokens <= training_token_budget`, exact reconciliation of training tokens with per-epoch response tokens, matching planned identity/cost units, itemized total reconciliation, and measured online DPO/final-judging costs. Missing or malformed completed evidence fails closed.

For each task/model/budget, summaries use only the intersection of completed seeds across **all planned methods**; different seed sets are never independently averaged as a paired comparison. Before aggregation, every method in a common-seed cell must have exactly equal `training_tokens`, candidate pair manifest hash, per-epoch pair-order hashes, and per-epoch response tokens. Any mismatch fails closed. `labels_sha256` is deliberately not a pairing field and cannot substitute for the candidate pair hash. `paired_results.csv` retains the common-seed rows and their training evidence. `matrix_coverage.csv` and `missing_matrix_cells.json` explicitly identify missing planned cells, while `summary_metadata.json` marks partial comparisons. Seed error bars in figures are observed min–max ranges, not confidence intervals. With no completed records, plotting writes `missing_inputs.json` and no figure.

## Test512 evaluation receipts

Initialize the independent HMAC-SHA256 trust anchor explicitly before final test512 evaluation:

```bash
python scripts/initialize_test512_evaluation_receipt_key.py --root /97/fr/human-synthetic-ext
python scripts/evaluate_test512_confirmation.py --root /97/fr/human-synthetic-ext
```

The initialization entrypoint generates 32 random bytes at `secrets/test512_confirmation/evaluation_receipt_hmac.key`, refuses to replace an existing key, and prints no secret bytes. On POSIX, the dedicated directory must be current-user-owned with mode 0700 and the regular key file must be current-user-owned with mode 0600. Evaluation never creates the key automatically. Only after the complete label-backed evaluation has been computed and serialized does it write a separate receipt binding the evaluation SHA256, experiment ID, key ID, algorithm, and signature. The online gate requires that receipt in addition to all existing unlabeled evidence; it never creates a key or receipt and does not read or hash the dedicated human-label file.

The threat model is prevention of single-file evaluation/receipt forgery or accidental approval by a caller without the key. It does not claim to resist an attacker who already possesses the key or completely controls the account.

## Server engineering smoke

Expected layout is `/97/fr/human-synthetic-ext/code` for this package and `/97/fr/human-synthetic-ext/human-or-synthetic-master` for the untouched original repository. After installing the original `tuning` and separate `judge` conda environments, run:

```bash
bash /97/fr/human-synthetic-ext/code/scripts/server_smoke.sh
```

The script lists and validates the four local synthetic parquet paths, prepares data, writes explicitly engineering-only labels, runs 32-pair SFT and exact sensitivity on GPU 0, trains soft DPO on GPU 0, reloads the merged checkpoint through original generation, and judges with `openai/gpt-oss-20b` on GPUs 2,3 in the judge environment. Set `RUN_SENSITIVITY_SMOKE=0` only to skip the optional gradient-extraction gate. It never runs development1024 or the main matrix. Its labels, responses, and win rate are engineering diagnostics, not formal experiment results.

## Recommended experimental sequence

1. Freeze immutable data/model revisions and run data/vote audits.
2. Collect a small real AB/BA panel and a separate historical-human calibration panel.
3. On 32 pairs, verify SFT→DPO, frozen reference, β=0.1, seed logging, checkpoint reload, generation, and vote parsing.
4. Measure a baseline B0 as actual cheap-judge GPU hours for eight balanced votes per pair.
5. On 1,024 pairs, compare `uniform_soft`, `uncertainty`, and `update_risk` at B0 with one model/task/seed; record controller overhead.
6. Only after the engineering gate, expand to the full matrix, paired per-prompt evaluation, ablations, and an unfiltered new candidate pool.

See `docs/code-paper-audit.md` for source-specific differences, `scripts/server_first_round.sh` for a non-GPU checklist, and `scripts/server_smoke.sh` for the GPU engineering gate.

## Fresh A100 rebuild

The rebuild entrypoint is `scripts/run_rebuild_stage.sh`. Its default root is `/home/fr/human-synthetic-ext-rebuild`. To use another absolute root, first replace the default-root prefix in every JSON file under `configs/rebuild`, then set `PYJL_ROOT` to that same root. The entrypoint rejects a custom root while any checked-in rebuild config still references the default root. Offline vote collection is restricted to physical GPUs 3, 4, 5, and 6. Online execution keeps the cheap judge on physical GPU 1 and the strong judge on physical GPUs 3, 4, 5, and 6. GPUs 0, 2, and 7 are deliberately excluded because of the documented node-specific failures. Do not substitute the legacy `server_smoke.sh` device mapping.

Install the pinned dependencies under `judge-deps` and `cpu-deps`, then download immutable model and dataset revisions through the configured Hugging Face mirror. The following stages must run in order, with each manifest checked before advancing:

```bash
bash code/scripts/run_rebuild_stage.sh smoke
bash code/scripts/run_rebuild_stage.sh calibration-votes
bash code/scripts/run_rebuild_stage.sh prepare-replacement
bash code/scripts/run_rebuild_stage.sh replacement-votes
bash code/scripts/run_rebuild_stage.sh finalize-replacement
bash code/scripts/run_rebuild_stage.sh fit-calibrator
bash code/scripts/run_rebuild_stage.sh online-cost
bash code/scripts/run_rebuild_stage.sh fit-costs
bash code/scripts/run_rebuild_stage.sh test-votes
bash code/scripts/run_rebuild_stage.sh sanitize
bash code/scripts/run_rebuild_stage.sh prepare-confirmation
bash code/scripts/run_rebuild_stage.sh run-confirmation
bash code/scripts/run_rebuild_stage.sh initialize-key
bash code/scripts/run_rebuild_stage.sh evaluate
bash code/scripts/run_rebuild_stage.sh prepare-online
```

Skip the three replacement stages when the original calibration manifest already has `valid_panel_ready=true`. The checked-in replacement policy applies only to the preserved incomplete panel with 16,383 valid votes and the recorded invalid repair for `helpsteer3_e8459d53e3400a46:cheap:4:AB`. It freezes the first group after the original 1,024-group deterministic slice, without using labels, votes, costs, or test results for selection. Finalization requires all 16 replacement votes, preserves every unrelated original attempt, and produces exactly 16,384 final votes. An incomplete replacement is terminal and never advances to another candidate. The command `bash code/scripts/replacement_calibration_followup.sh` enforces this policy after `prepare-replacement`, waits for at least 36,000 MiB free on each of GPUs 3, 4, 5, and 6, collects the frozen pair, validates it, and finalizes the panel. Calibrator and cost fitting read the finalized `final_votes.jsonl`, not the incomplete source bank.

The evaluation stage is the only stage permitted to read the independent test human labels. Prepare online allocations only when evaluation returns `complete_confirmation_replicated`. Execute the twelve online runs serially so that no two writers share a validation file:

```bash
for seed in 13 37 101; do
  for budget in 0.5B0 1B0; do
    for method in random_strong_cap2 random_strong_vote; do
      bash code/scripts/run_rebuild_stage.sh online "$seed" "$budget" "$method"
    done
  done
done
```

Every stage writes new measurements and lineage beneath the rebuild root. Legacy test results are not imported into the rebuilt ledger. DPO training must remain gated until all twelve online runs and their downstream evaluation protocol are complete.
