"""True on-demand online development allocation with resumable atomic evidence."""

from __future__ import annotations

import gc
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

from . import METHODS, RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_METHODS
from .active_dpo import StrongVoteAcquisition, load_normalized_projections
from .allocation import (
    PairState,
    TIE_BREAK_RULE,
    _load_calibrator,
    deterministic_tie_breaks,
    load_dpo_logits,
    load_sensitivities,
    random_strong_vote_priority,
)
from .cost_ledger import ACTIVE_DPO_METHOD, GRADIENT_METHODS, LOGIT_METHODS, build_run_ledger
from .data import canonicalize_pair
from .deployment_cost_model import (
    INFORMATION_WEIGHT_MODE,
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
    load_deployment_cost_model,
)
from .io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from .risk import risk_reduction_per_cost, sharp_acquisition, update_risk
from .vote_collection import (
    _default_llm_factory,
    _default_sampling_factory,
    _exclusive_run_lock,
    _vote_id,
    build_judge_messages,
)
from .votes import choice_to_canonical, normalize_vote, parse_raw_choice

ONLINE_BUDGET_SCOPE = (
    "online allocation only: valid and invalid judge generation, judge and sensitivity "
    "model loading and unloading, sensitivity, decision-loop controller, and selection; "
    "excludes training and final evaluation"
)
CONTROLLER_TIMING_SCOPE = (
    "decision_loop_wall_time_minus_engine_reported_load_generate_unload_seconds_"
    "includes_candidate_scoring_checkpoint_io_and_active_dpo_v_update"
)
ACTION_BOUND_SCOPE = "single_generation_attempt_plus_selection_only_excludes_load_retry_unload_controller"


class OnlineJudgeEngine(Protocol):
    """Minimal mockable interface; no vote bank or future outcomes are exposed."""

    def load_judge(self, judge_id: str, judge_config: dict[str, Any]) -> dict[str, Any]: ...

    def generate(
        self,
        pair: dict[str, Any],
        judge_id: str,
        judge_config: dict[str, Any],
        order: str,
        sampling_seed: int,
    ) -> dict[str, Any]: ...

    def unload_judge(self, judge_id: str) -> dict[str, Any]: ...


class RecoverableOnlineEngineError(RuntimeError):
    """Explicit engine guarantee that no external work or unmeasured cost occurred."""


class VLLMOnlineJudgeEngine:
    """Lazy, one-request-at-a-time real judge engine with measured GPU-hour costs."""

    def __init__(
        self,
        config: dict[str, Any],
        llm_factory=None,
        sampling_factory=None,
    ):
        self.config = config
        self.llm_factory = llm_factory or _default_llm_factory
        self.sampling_factory = sampling_factory or _default_sampling_factory
        self.models: dict[str, Any] = {}

    def load_judge(self, judge_id: str, judge_config: dict[str, Any]) -> dict[str, Any]:
        if judge_id in self.models:
            raise RuntimeError(f"Judge {judge_id} is already loaded")
        gpu_count = judge_config.get("tensor_parallel_size", 1)
        devices = os.environ.get(f"PYJL_ONLINE_{judge_id.upper()}_DEVICES")
        if devices is not None:
            devices = ",".join(part.strip() for part in devices.split(","))
            parts = devices.split(",")
            if (
                not devices or any(not part.isdigit() for part in parts)
                or len(set(parts)) != len(parts) or len(parts) != gpu_count
            ):
                raise ValueError(f"Runtime devices for {judge_id} must be unique and match tensor parallelism")
        previous_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        started = time.perf_counter()
        try:
            if devices is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = devices
            self.models[judge_id] = self.llm_factory(
                model=judge_config["model"], revision=judge_config["revision"],
                tensor_parallel_size=gpu_count,
                max_model_len=self.config["max_model_len"],
                max_num_seqs=1,
                gpu_memory_utilization=float(self.config.get("gpu_memory_utilization", 0.85)),
            )
        finally:
            if devices is not None:
                if previous_devices is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = previous_devices
        seconds = time.perf_counter() - started
        return {
            "judge_id": judge_id, "seconds": seconds,
            "cost": seconds * gpu_count / 3600.0, "cost_unit": "gpu_hour",
            "gpu_count": gpu_count, "model": judge_config["model"],
            "model_revision": judge_config["revision"], "operation": "load",
            "cuda_visible_devices": devices if devices is not None else previous_devices,
        }

    def generate(
        self,
        pair: dict[str, Any],
        judge_id: str,
        judge_config: dict[str, Any],
        order: str,
        sampling_seed: int,
    ) -> dict[str, Any]:
        if judge_id not in self.models:
            raise RuntimeError(f"Judge {judge_id} must be loaded before generation")
        sampling = {
            **self.config["sampling"], "n": 1, "seed": sampling_seed,
        }
        params = self.sampling_factory(**sampling)
        messages = build_judge_messages(pair, self.config["task"], order)
        started = time.perf_counter()
        results = self.models[judge_id].chat(
            [messages], sampling_params=params, use_tqdm=False,
            chat_template_kwargs=self.config.get("chat_template_kwargs", {}),
        )
        seconds = time.perf_counter() - started
        if len(results) != 1 or len(results[0].outputs) != 1 or seconds <= 0:
            raise RuntimeError("Online judge returned an invalid result count or timing")
        result = results[0]
        completion = result.outputs[0]
        gpu_count = judge_config.get("tensor_parallel_size", 1)
        return {
            "raw_response": completion.text,
            "input_tokens": len(result.prompt_token_ids),
            "output_tokens": len(completion.token_ids),
            "latency_seconds": seconds,
            "cost": seconds * gpu_count / 3600.0,
            "cost_unit": "gpu_hour",
            "gpu_count": gpu_count,
            "model": judge_config["model"],
            "model_revision": judge_config["revision"],
            "sampling_params": sampling,
        }

    def unload_judge(self, judge_id: str) -> dict[str, Any]:
        if judge_id not in self.models:
            raise RuntimeError(f"Judge {judge_id} is not loaded")
        judge_config = self.config["judges"][judge_id]
        started = time.perf_counter()
        del self.models[judge_id]
        gc.collect()
        seconds = time.perf_counter() - started
        gpu_count = judge_config.get("tensor_parallel_size", 1)
        return {
            "judge_id": judge_id, "seconds": seconds,
            "cost": seconds * gpu_count / 3600.0, "cost_unit": "gpu_hour",
            "gpu_count": gpu_count, "model": judge_config["model"],
            "model_revision": judge_config["revision"], "operation": "unload",
        }


class OnlineAllocationFailure(RuntimeError):
    """A persisted, non-resumable online allocation failure."""


def _seconds_and_cost(record: dict[str, Any], prefix: str) -> tuple[float, float]:
    seconds = float(record.get("seconds", record.get("latency_seconds", "nan")))
    cost = float(record.get("cost", "nan"))
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(cost) or cost < 0:
        raise ValueError(f"{prefix} requires positive measured seconds and nonnegative cost")
    if record.get("cost_unit") != "gpu_hour":
        raise ValueError(f"{prefix} cost_unit must be gpu_hour")
    return seconds, cost


def _load_input_tokens(
    config: dict[str, Any],
    pair_ids: set[str],
) -> dict[tuple[str, str, str], int]:
    """Bind frozen token rows to their manifest, pairs, collection, and judges."""
    path = Path(config["input_tokens_path"])
    manifest_path = config.get("input_tokens_manifest_path")
    if not manifest_path or not config.get("input_tokens_manifest_sha256"):
        raise ValueError("Online allocation requires a frozen input-token manifest path and hash")
    manifest_sha256 = sha256_file(manifest_path)
    if config["input_tokens_manifest_sha256"] != manifest_sha256:
        raise ValueError("Configured input-token manifest hash does not match")
    manifest = read_json(manifest_path)
    if manifest.get("status") != "completed":
        raise ValueError("Input-token manifest must be completed")
    if manifest.get("output_sha256") != sha256_file(path):
        raise ValueError("Input-token JSONL output hash does not match its manifest")
    if Path(manifest.get("output_path", "")).resolve() != path.resolve():
        raise ValueError("Input-token JSONL path does not match its manifest")
    pairs_sha256 = sha256_file(config["pairs_path"])
    if manifest.get("pairs_sha256") != pairs_sha256:
        raise ValueError("Input-token manifest pairs hash does not match allocation pairs")
    collection_hash = config.get("vote_collection_config_sha256")
    if not collection_hash or manifest.get("vote_collection_config_sha256") != collection_hash:
        raise ValueError("Input-token manifest collection config hash does not match online execution")
    collection_path = config.get("vote_collection_config_path")
    if not collection_path or sha256_file(collection_path) != collection_hash:
        raise ValueError("Online vote-collection config hash does not match its frozen file")
    judges = config["judges"]
    tokenizers = manifest.get("tokenizers")
    if not isinstance(tokenizers, dict) or set(tokenizers) != set(judges):
        raise ValueError("Input-token manifest tokenizer judges do not match online judges")
    for judge_id, judge in judges.items():
        tokenizer = tokenizers[judge_id]
        if (
            tokenizer.get("model") != judge.get("model")
            or tokenizer.get("revision") != judge.get("revision")
        ):
            raise ValueError(f"Input-token manifest tokenizer model/revision mismatch for {judge_id}")
    values = {}
    for row in read_jsonl(path):
        key = (str(row.get("pair_id")), str(row.get("judge_id")), str(row.get("order")))
        tokens = row.get("input_tokens")
        if key[0] not in pair_ids or key[1] not in judges or key[2] not in {"AB", "BA"}:
            raise ValueError(f"Unknown online input-token key {key}")
        if key in values or not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise ValueError(f"Invalid or duplicate online input tokens for {key}")
        if (
            row.get("model") != judges[key[1]].get("model")
            or row.get("model_revision") != judges[key[1]].get("revision")
        ):
            raise ValueError(f"Input-token row model/revision mismatch for {key}")
        values[key] = tokens
    expected = {(pair, judge, order) for pair in pair_ids for judge in judges for order in ("AB", "BA")}
    if set(values) != expected or manifest.get("row_count") != len(values):
        raise ValueError("Online input-token metadata must cover every pair, judge, and AB/BA order")
    return values


def run_online_allocation(
    config_path: str | Path,
    output_dir: str | Path,
    engine: OnlineJudgeEngine | None = None,
) -> dict[str, Any]:
    """Execute or resume a gated online allocation without reading a vote bank."""
    config_path = Path(config_path)
    output_dir = Path(output_dir)
    config = read_json(config_path)
    split = config.get("split")
    if split == "development":
        if config.get("online_validation_allowed") is not True:
            raise ValueError("Online development allocation requires online_validation_allowed")
    elif split == "test":
        # Local import avoids a module cycle; this gate runs before pairs, cost
        # models, output directories, or an engine are touched.
        from .test512_online import validate_test512_online_execution_gate

        validate_test512_online_execution_gate(config)
    else:
        raise ValueError("Online allocation requires an explicitly supported development or test split")
    if config.get("cost_mode", "non_oracle_calibrated") != "non_oracle_calibrated":
        raise ValueError("Online allocation is non-oracle only")
    for forbidden in ("votes_path", "collection_manifest_path"):
        if forbidden in config:
            raise ValueError(f"Online allocation must not read a prerecorded vote bank: {forbidden}")
    method = config.get("method")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    budget = float(config["budget"])
    controller_rate = float(config.get("controller_cost_per_second", "nan"))
    if not math.isfinite(budget) or budget <= 0 or not math.isfinite(controller_rate) or controller_rate <= 0:
        raise ValueError("Online budget and controller cost rate must be finite and positive")
    pairs = [canonicalize_pair(row, index) for index, row in enumerate(read_jsonl(config["pairs_path"]))]
    pair_ids = {pair["pair_id"] for pair in pairs}
    if len(pair_ids) != len(pairs) or not pairs:
        raise ValueError("Online allocation requires unique, nonempty development pairs")
    pair_by_id = {pair["pair_id"]: pair for pair in pairs}
    judges = config["judges"]
    default_judge = config["default_judge"]
    judge_info = {judge: float(value.get("information_weight", 1.0)) for judge, value in judges.items()}
    if default_judge not in judge_info or any(not math.isfinite(v) or v <= 0 for v in judge_info.values()):
        raise ValueError("Invalid online judges or information weights")
    cost_model_path = config.get("cost_model_path")
    if not cost_model_path:
        raise ValueError("Online allocation requires a calibration-frozen cost_model_path")
    cost_model = load_deployment_cost_model(cost_model_path)
    if (
        cost_model.payload.get("measurement_scope") != ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
        or cost_model.payload.get("batch_size") != 1
    ):
        raise ValueError(
            "Online allocation requires an online_single_request_unamortized cost model with batch_size=1"
        )
    if cost_model.payload.get("cost_unit") != config["cost_unit"]:
        raise ValueError("Online cost model and budget units differ")
    cost_model_sha256 = sha256_file(cost_model_path)
    if (
        config.get("cost_model_scope") != ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE
        or config.get("cost_model_sha256") != cost_model_sha256
    ):
        raise ValueError("Online execution requires matching frozen cost-model scope and hash")
    for field in ("b0_gpu_hours", "b0_name", "budget_fingerprint"):
        if config.get(field) in {None, ""}:
            raise ValueError(f"Online execution requires independent online lineage field {field}")
    b0 = float(config["b0_gpu_hours"])
    if not math.isfinite(b0) or b0 <= 0 or config["b0_name"] != "sum_of_per_action_marginal_95pct_admission_bounds":
        raise ValueError("Online B0 must be the positive sum of per-action marginal admission bounds")
    weight_mode = config.get("information_weight_mode", "equal")
    if weight_mode == INFORMATION_WEIGHT_MODE:
        judge_info = cost_model.calibrated_information_weights(set(judge_info))
    elif weight_mode != "equal":
        raise ValueError("Invalid online information_weight_mode")
    input_tokens = _load_input_tokens(config, pair_ids)
    initial = int(config.get("initial_votes_per_pair", 2))
    max_votes = int(config.get("max_votes_per_pair_per_judge", 8))
    max_attempts = int(config.get("max_attempts", 4))
    selection_cost = float(config.get("selection_cost_per_action", 0.0))
    prior = float(config.get("beta_prior", 1.0))
    if initial <= 0:
        raise ValueError(
            "initial_votes_per_pair must be positive; zero initialization cannot use "
            "strict history-calibrated candidate q"
        )
    if (
        max_votes <= 0 or initial > max_votes or max_attempts <= 0
        or not math.isfinite(selection_cost) or selection_cost < 0
        or not math.isfinite(prior) or prior <= 0
    ):
        raise ValueError("Invalid online vote, retry, selection, or Beta-prior configuration")
    seed = config.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed <= 0:
        raise ValueError("Online allocation requires a positive integer sampling seed")
    strong_judge = config.get("strong_judge")
    if method in {ACTIVE_DPO_METHOD, *RANDOM_STRONG_METHODS} and (
        strong_judge not in judge_info or strong_judge == default_judge
    ):
        raise ValueError(f"{method} requires a non-default strong_judge")
    random_seed = config.get("random_seed")
    if method in RANDOM_STRONG_METHODS and (
        not isinstance(random_seed, int) or isinstance(random_seed, bool)
    ):
        raise ValueError(f"{method} requires an explicit integer random_seed")
    if method == RANDOM_STRONG_CAP2_METHOD and config.get(
        "max_allocation_strong_votes_per_pair", 2,
    ) != 2:
        raise ValueError("random_strong_cap2 is frozen to two allocation strong votes per pair")
    nonpositive_action = config.get("nonpositive_score_action", "continue")
    if nonpositive_action not in {"continue", "stop"}:
        raise ValueError("Invalid nonpositive_score_action")

    sensitivities = load_sensitivities(config["sensitivities_path"]) if method in GRADIENT_METHODS and method != ACTIVE_DPO_METHOD else {}
    dpo_logits = load_dpo_logits(config["sensitivities_path"]) if method in LOGIT_METHODS else {}
    sensitivity_summary = None
    sensitivity_basis = "not_used"
    if method in LOGIT_METHODS | GRADIENT_METHODS:
        sensitivity_summary = read_json(config["sensitivity_summary_path"])
        expected_mode = "logit" if method in LOGIT_METHODS else "gradient"
        actual_mode = sensitivity_summary.get("mode")
        if sensitivity_summary.get("status") != "completed" or (
            expected_mode == "logit" and actual_mode != "logit"
        ) or (expected_mode == "gradient" and actual_mode not in {"exact", "projected"}) or (
            method == ACTIVE_DPO_METHOD and actual_mode != "projected"
        ):
            raise ValueError("Online sensitivity summary is incompatible with the method")
        if sensitivity_summary.get("pairs_sha256") != sha256_file(config["pairs_path"]):
            raise ValueError("Online sensitivity pair hash does not match")
        if sensitivity_summary.get("records_sha256") != sha256_file(config["sensitivities_path"]):
            raise ValueError("Online sensitivity records hash does not match")
        if sensitivity_summary.get("cost_unit") != config["cost_unit"]:
            raise ValueError("Online sensitivity cost unit does not match")
        sensitivity_basis = actual_mode if method in {"update_risk", "sensitivity_only"} else "not_used"
    if method in {"update_risk", "sensitivity_only"} and set(sensitivities) != pair_ids:
        raise ValueError("Online gradient methods require exactly one sensitivity per pair")
    if method in LOGIT_METHODS and set(dpo_logits) != pair_ids:
        raise ValueError("Online SHARP methods require exactly one logit per pair")
    active_acquisition = None
    if method == ACTIVE_DPO_METHOD:
        if (
            config.get("projection_dim") != sensitivity_summary.get("projection_dim")
            or config.get("projection_seed") != sensitivity_summary.get("projection_seed")
        ):
            raise ValueError("Online ActiveDPO projection parameters do not match")
        active_acquisition = StrongVoteAcquisition(
            load_normalized_projections(
                config["sensitivities_path"], pair_ids,
                config["projection_dim"], config["projection_seed"],
            ),
            config.get("active_dpo_lambda"),
        )
    calibrators = _load_calibrator(config, pair_ids)
    residency_policy = config.get("judge_residency_policy", "keep_loaded")
    if residency_policy not in {"keep_loaded", "unload_after_action"}:
        raise ValueError("judge_residency_policy must be keep_loaded or unload_after_action")
    signature_prefix = "online_development_allocation" if split == "development" else "online_test512_allocation"
    signature = stable_id(signature_prefix, {
        "config": config, "pairs_sha256": sha256_file(config["pairs_path"]),
        "input_tokens_sha256": sha256_file(config["input_tokens_path"]),
        "cost_model_sha256": cost_model_sha256,
    }, length=64)
    run_id = config.get("run_id", f"online-{method}-{signature[:16]}")
    sensitivity_components = {
        "model_loading": 0.0 if sensitivity_summary is None else float(sensitivity_summary["measured_model_load_gpu_hours"]),
        "logit_sensitivity": 0.0 if sensitivity_summary is None else float(sensitivity_summary["measured_logit_gpu_hours"]),
        "gradient_sensitivity": 0.0 if sensitivity_summary is None else float(sensitivity_summary["measured_gradient_gpu_hours"]),
    }
    base_cost = sum(sensitivity_components.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = engine or VLLMOnlineJudgeEngine(config)

    with _exclusive_run_lock(output_dir / "online_allocation.lock"):
        checkpoint_path = output_dir / "online_checkpoint.json"
        summary_path = output_dir / "allocation_summary.json"
        if summary_path.exists():
            previous_summary = read_json(summary_path)
            if previous_summary.get("config_signature") != signature:
                raise ValueError("Existing online summary belongs to another configuration")
            if previous_summary.get("status") == "completed_online":
                return previous_summary
            if str(previous_summary.get("status", "")).startswith("failed_") and previous_summary.get("resumable") is not True:
                raise OnlineAllocationFailure("A fail-closed online allocation cannot be resumed")
        if checkpoint_path.exists():
            checkpoint = read_json(checkpoint_path)
            if checkpoint.get("config_signature") != signature:
                raise ValueError("Online checkpoint configuration signature mismatch")
            if isinstance(checkpoint.get("model_loads"), dict):
                checkpoint["model_loads"] = [
                    {**record, "operation": "load"}
                    for _, record in sorted(checkpoint["model_loads"].items())
                ]
            checkpoint.setdefault("model_unloads", [])
            checkpoint.setdefault("external_intent", None)
        else:
            checkpoint = {
                "schema_version": 2, "execution_mode": "online", "status": "running",
                "config_signature": signature, "revealed_votes": [], "trace": [],
                "raw_attempts": [], "spent": base_cost, "controller_seconds": 0.0,
                "v_update_seconds": 0.0, "selection_charge_count": 0,
                "model_loads": [], "model_unloads": [], "pending_action": None,
                "external_intent": None,
            }
        states = {pair_id: PairState(pair_id) for pair_id in sorted(pair_ids)}
        for vote in checkpoint["revealed_votes"]:
            state = states[vote["pair_id"]]
            state.votes.append(vote)
            state.used_vote_ids.add(vote["vote_id"])
        if active_acquisition is not None:
            for row in checkpoint["trace"]:
                if row["phase"] == "allocation":
                    active_acquisition.update(row["pair_id"])
        trace = checkpoint["trace"]
        revealed = checkpoint["revealed_votes"]
        raw_attempts = checkpoint["raw_attempts"]
        model_loads = checkpoint["model_loads"]
        model_unloads = checkpoint["model_unloads"]
        # Residency is process-local. Historical loads never suppress a reload.
        resident_judges: set[str] = set()
        spent = float(checkpoint["spent"])
        controller_seconds = float(checkpoint["controller_seconds"])
        v_update_seconds = float(checkpoint["v_update_seconds"])
        started = time.perf_counter()
        run_engine_seconds = 0.0
        resumed_controller_seconds = controller_seconds

        def q(state: PairState) -> float:
            if not state.votes:
                raise ValueError("Strict history-calibrated q requires at least one revealed vote")
            return calibrators.predict(state.pair_id, state.votes)

        def allocation_counts() -> dict[str, int]:
            counts = Counter(row["judge_id"] for row in trace if row["phase"] == "allocation")
            return {judge: counts.get(judge, 0) for judge in sorted(judge_info)}

        calibrator_path = config.get("calibrator_path")
        calibrator_sha256 = sha256_file(calibrator_path) if calibrator_path else None
        run_metadata = {
            "pairs_sha256": sha256_file(config["pairs_path"]),
            "model": config.get("run_metadata", {}).get("model", config.get("policy_model")),
            "policy_model": config.get("run_metadata", {}).get("model", config.get("policy_model")),
            "seed": seed,
            "judge_sampling_seed": seed,
            "budget": budget,
            "online_budget_scope": ONLINE_BUDGET_SCOPE,
            "judges": {
                judge: {
                    key: judges[judge].get(key)
                    for key in ("model", "revision", "tensor_parallel_size")
                }
                for judge in sorted(judges)
            },
            "calibrator_path": None if calibrator_path is None else str(Path(calibrator_path).resolve()),
            "calibrator_sha256": calibrator_sha256,
            "cost_model_sha256": cost_model_sha256,
            "information_weight_mode": weight_mode,
            "initial_votes_per_pair": initial,
            "max_votes_per_pair_per_judge": max_votes,
            "max_attempts": max_attempts,
            "nonpositive_score_action": nonpositive_action,
            "fixed_cascade": config.get("fixed_cascade"),
            "selection_cost_per_action": selection_cost,
            "judge_residency_policy": residency_policy,
            "controller_timing_scope": CONTROLLER_TIMING_SCOPE,
            "action_bound_scope": ACTION_BOUND_SCOPE,
            "vote_collection_config_sha256": config.get("vote_collection_config_sha256"),
        }
        if split == "test":
            # Copy only frozen identity/lineage fields. Measured seeds, costs,
            # vote limits, and lifecycle evidence remain owned by this kernel.
            for field in (
                "experiment_id", "split", "formal_seeds", "b0_gpu_hours", "b0_name",
                "budget_fingerprint", "cost_model_scope", "input_tokens_sha256",
                "input_tokens_manifest_sha256", "vote_collection_config_sha256",
                "test512_prefreeze_manifest_sha256", "source_test_pairs_sha256",
                "unlabeled_pairs_sha256", "sanitization_manifest_sha256",
            ):
                run_metadata[field] = config["run_metadata"][field]
            run_metadata["test512_confirmation_evaluation_sha256"] = config[
                "test512_confirmation_evaluation_sha256"
            ]
            run_metadata["test512_generated_configs_sha256"] = config[
                "test512_generated_configs_sha256"
            ]

        def ledger() -> dict[str, Any]:
            sources = {"deployment_cost_model": {
                "path": str(Path(cost_model_path).resolve()), "sha256": cost_model_sha256,
            }}
            if calibrator_path is not None:
                sources["calibrator"] = {
                    "path": str(Path(calibrator_path).resolve()), "sha256": calibrator_sha256,
                }
            if sensitivity_summary is not None:
                sources["sensitivity_summary"] = {
                    "path": str(Path(config["sensitivity_summary_path"]).resolve()),
                    "sha256": sha256_file(config["sensitivity_summary_path"]),
                }
            components = {
                "revealed_judging_votes": sum(float(v["cost"]) for v in revealed),
                "invalid_generation": sum(
                    float(r["cost"]) for r in raw_attempts if r.get("valid") is not True
                ),
                "model_loading": sensitivity_components["model_loading"] + sum(
                    float(value["cost"]) for value in model_loads + model_unloads
                ),
                "logit_sensitivity": sensitivity_components["logit_sensitivity"],
                "gradient_sensitivity": sensitivity_components["gradient_sensitivity"],
                "selection": selection_cost * checkpoint["selection_charge_count"],
            }
            return build_run_ledger(
                run_id, method, config["cost_unit"], execution_mode="online",
                controller_seconds=controller_seconds,
                controller_cost_per_second=controller_rate,
                components=components,
                sensitivity_mode="none" if sensitivity_summary is None else sensitivity_summary["mode"],
                sources=sources,
                v_update_seconds=v_update_seconds if method == ACTIVE_DPO_METHOD else None,
                run_metadata=run_metadata,
                comparison_manifest={
                    "allocation_only": True,
                    "end_to_end_total_savings_claim": False,
                    "identity_source": "run_metadata",
                },
            )

        def persist(status: str = "running") -> None:
            checkpoint.update({
                "status": status, "spent": spent, "controller_seconds": controller_seconds,
                "v_update_seconds": v_update_seconds, "trace": trace,
                "revealed_votes": revealed, "raw_attempts": raw_attempts,
                "model_loads": model_loads, "model_unloads": model_unloads,
            })
            write_jsonl(output_dir / "online_raw_votes.jsonl", raw_attempts)
            write_jsonl(output_dir / "allocation_trace.jsonl", trace)
            write_jsonl(output_dir / "revealed_votes.jsonl", revealed)
            write_json(checkpoint_path, checkpoint)

        def summary(status: str, error: str | None = None) -> dict[str, Any]:
            run_ledger = ledger()
            value = {
                "schema_version": 1, "method": method, "status": status,
                "execution_mode": "online", "online_execution": True,
                "split": split, "config_signature": signature,
                "config_path": str(config_path.resolve()), "run_id": run_id,
                "pair_count": len(pairs), "budget": budget, "spent": spent,
                "remaining_budget": budget - spent, "cost_unit": config["cost_unit"],
                "budget_scope": ONLINE_BUDGET_SCOPE,
                "allocation_only": True, "end_to_end_total_savings_claim": False,
                "screening_role": (
                    "online_development_validation" if split == "development"
                    else config["screening_role"]
                ),
                "cost_mode": "non_oracle_calibrated",
                "cost_model_path": str(Path(cost_model_path).resolve()),
                "cost_model_sha256": cost_model_sha256,
                "information_weight_mode": weight_mode,
                "judge_information_weights": dict(sorted(judge_info.items())),
                "pairs_sha256": sha256_file(config["pairs_path"]),
                "input_tokens_sha256": sha256_file(config["input_tokens_path"]),
                "revealed_vote_count": len(revealed), "raw_attempt_count": len(raw_attempts),
                "invalid_attempt_count": sum(row.get("valid") is False for row in raw_attempts),
                "initial_votes_per_pair": initial,
                "initialization_cost": sum(
                    row["realized_action_cost"] for row in trace if row["phase"] == "initial"
                ),
                "allocation_actions_by_judge": allocation_counts(),
                "selection_charge_count": checkpoint["selection_charge_count"],
                "controller_seconds": controller_seconds,
                "controller_timing_scope": CONTROLLER_TIMING_SCOPE,
                "action_bound_scope": ACTION_BOUND_SCOPE,
                "model_loads": list(model_loads), "model_unloads": list(model_unloads),
                "cost_ledger": run_ledger,
                "resumable": False,
                "model_quality_evidence": False,
                "warning": (
                    "Measured online development allocation only; not a test-set or model-quality result."
                    if split == "development" else
                    "Measured test512 online allocation only; not downstream model-quality evidence."
                ),
            }
            if error is not None:
                value["last_error"] = error
                value["failed_action"] = checkpoint.get("pending_action")
                value["failed_external_intent"] = checkpoint.get("external_intent")
                value["realized_budget_overrun"] = max(0.0, spent - budget)
                value["unaccounted_external_cost_possible"] = status == "failed_cost_evidence_incomplete"
            return value

        def fail(status: str, message: str) -> None:
            sync_controller()
            persist(status)
            value = summary(status, message)
            write_json(output_dir / "cost_ledger.json", value["cost_ledger"])
            write_json(summary_path, value)
            raise OnlineAllocationFailure(message)

        def sync_controller() -> None:
            nonlocal spent, controller_seconds
            elapsed = time.perf_counter() - started
            measured = resumed_controller_seconds + max(0.0, elapsed - run_engine_seconds)
            controller_seconds = measured
            # Rebuild the authoritative total from itemized evidence at every
            # checkpoint; never rely on incremental controller-cost rounding.
            spent = (
                base_cost
                + sum(float(row["cost"]) for row in raw_attempts)
                + sum(float(row["cost"]) for row in model_loads + model_unloads)
                + selection_cost * checkpoint["selection_charge_count"]
                + controller_seconds * controller_rate
            )

        def check_overrun() -> None:
            if spent > budget + 1e-12:
                fail(
                    "failed_realized_budget_overrun",
                    f"Realized online cost {spent} exceeded budget {budget}; evidence preserved",
                )

        def make_action(state: PairState, judge: str, phase: str, score: float | None) -> dict[str, Any] | None:
            sample_index = state.judge_count(judge)
            if sample_index >= max_votes:
                return None
            order = "AB" if state.order_count(judge, "AB") <= state.order_count(judge, "BA") else "BA"
            tokens = input_tokens[(state.pair_id, judge, order)]
            estimate, bound = cost_model.estimate_and_bound(judge, tokens)
            if spent + bound + selection_cost > budget + 1e-12:
                return None
            use_no_vote_prior = phase == "initial" and not state.votes
            q_before = 0.5 if use_no_vote_prior else q(state)
            q_basis = "symmetric_no_vote_prior" if use_no_vote_prior else "history_calibrator"
            sensitivity_value = sensitivities.get(state.pair_id) if method in {"update_risk", "sensitivity_only"} else None
            beta_a, beta_b = state.beta_parameters(prior)
            expected_reduction = None
            reduction_per_cost = None
            if method == "update_risk":
                expected_reduction, reduction_per_cost = risk_reduction_per_cost(
                    q_before, sensitivity_value, estimate, beta_a, beta_b,
                    judge_info[judge], selection_cost,
                )
                if phase == "allocation":
                    score = reduction_per_cost
            vote_id = _vote_id(state.pair_id, judge, sample_index)
            return {
                "phase": phase, "pair_id": state.pair_id, "judge_id": judge,
                "sample_index": sample_index, "order": order, "vote_id": vote_id,
                "input_tokens": tokens, "score": score, "q": q_before, "q_before": q_before,
                "q_basis": q_basis,
                "risk_before": update_risk(q_before, sensitivities.get(state.pair_id, 0.0)),
                "sensitivity_basis": sensitivity_basis, "sensitivity_value": sensitivity_value,
                "beta_a": beta_a, "beta_b": beta_b,
                "judge_information_weight": judge_info[judge],
                "expected_absolute_reduction": expected_reduction,
                "reduction_per_cost": reduction_per_cost,
                "cost_mode": "non_oracle_calibrated",
                "single_attempt_generation_estimate": estimate,
                "single_attempt_generation_bound": bound,
                "single_attempt_action_bound": bound + selection_cost,
                "bound_scope": ACTION_BOUND_SCOPE,
                # Compatibility aliases; these are not whole-action conservative bounds.
                "cost_estimate": estimate, "cost_bound": bound,
                "estimated_action_cost": estimate + selection_cost,
                "action_cost_bound": bound + selection_cost,
                "cost_model_sha256": cost_model_sha256,
                "random_seed": random_seed if method in RANDOM_STRONG_METHODS else None,
                "random_score": score if method in RANDOM_STRONG_METHODS and phase == "allocation" else None,
                "selection_cost": selection_cost, "action_start_spent": spent,
                "selection_charged": False, "max_attempts": max_attempts,
            }

        def external_call(
            operation: str,
            details: dict[str, Any],
            callback,
        ) -> tuple[dict[str, Any], float, float, str]:
            """Persist intent before dispatch and returned evidence before validation."""
            nonlocal run_engine_seconds
            if checkpoint.get("external_intent") is not None:
                raise RuntimeError("An earlier external intent must be reconciled before dispatch")
            intent_id = stable_id("online_external_intent", {
                "run_id": run_id, "operation": operation, "details": details,
                "raw_attempt_count": len(raw_attempts),
                "model_event_count": len(model_loads) + len(model_unloads),
            }, length=64)
            checkpoint["external_intent"] = {
                "intent_id": intent_id, "operation": operation,
                "status": "in_flight", **details,
            }
            persist()
            try:
                result = callback()
            except RecoverableOnlineEngineError:
                # This exception is an explicit no-work/no-unmeasured-cost guarantee.
                checkpoint["external_intent"] = None
                raise
            seconds, cost = _seconds_and_cost(result, operation.replace("_", " "))
            checkpoint["external_intent"].update({
                "status": "returned_unvalidated", "result": dict(result),
                "measured_seconds": seconds, "measured_cost": cost,
            })
            run_engine_seconds += seconds
            return dict(result), seconds, cost, intent_id

        def load_resident(judge: str) -> None:
            result, _, _, intent_id = external_call(
                "load_judge", {"judge_id": judge},
                lambda: engine.load_judge(judge, judges[judge]),
            )
            model_loads.append({
                **result, "judge_id": judge, "operation": "load", "intent_id": intent_id,
            })
            sync_controller()
            persist()
            check_overrun()
            resident_judges.add(judge)
            checkpoint["external_intent"] = None

        def unload_resident(judge: str) -> None:
            result, _, _, intent_id = external_call(
                "unload_judge", {"judge_id": judge},
                lambda: engine.unload_judge(judge),
            )
            model_unloads.append({
                **result, "judge_id": judge, "operation": "unload", "intent_id": intent_id,
            })
            sync_controller()
            persist()
            check_overrun()
            resident_judges.remove(judge)
            checkpoint["external_intent"] = None

        def validate_returned(record: dict[str, Any], pending: dict[str, Any]) -> str | None:
            """Validate only after the complete raw result and cost are durable."""
            if record.get("input_tokens") != pending["input_tokens"]:
                fail(
                    "failed_input_token_mismatch",
                    f"Actual input tokens differ from frozen action metadata for {record['vote_id']}",
                )
            raw_response = record.get("raw_response")
            parse_error = None
            try:
                if not isinstance(raw_response, str):
                    raise ValueError("raw_response must be a string")
                displayed = parse_raw_choice(raw_response)
            except ValueError as exc:
                displayed, parse_error = None, str(exc)
            record.update({
                "displayed_choice": displayed,
                "canonical_choice": choice_to_canonical(displayed, pending["order"]) if displayed else None,
                "valid": displayed is not None,
                "parse_status": "valid" if displayed else "invalid",
                "parse_error": parse_error,
            })
            return displayed

        def complete_action(pending: dict[str, Any]) -> None:
            nonlocal v_update_seconds
            checkpoint["pending_action"] = pending
            pair_id, judge = pending["pair_id"], pending["judge_id"]
            state = states[pair_id]
            vote_id = pending["vote_id"]
            if any(row["vote_id"] == vote_id for row in trace):
                checkpoint["pending_action"] = None
                return
            if not pending.get("selection_charged", False):
                checkpoint["selection_charge_count"] += 1
                pending["selection_charged"] = True
                sync_controller()
                persist()
                check_overrun()
            while True:
                attempts = [row for row in raw_attempts if row["vote_id"] == vote_id]
                record = next((row for row in attempts if row.get("valid") is None), None)
                if record is None:
                    record = next((row for row in attempts if row.get("valid") is True), None)
                if record is None:
                    attempt = len(attempts)
                    if attempt >= max_attempts:
                        fail("failed_invalid_vote_exhausted", f"No valid judge output for {vote_id} after {max_attempts} targeted attempts")
                    if judge not in resident_judges:
                        load_resident(judge)
                    judge_index = sorted(judge_info).index(judge)
                    sampling_seed = seed + judge_index * 1_000_000 + pending["sample_index"] + attempt * 1_000_000_000
                    result, seconds, cost, intent_id = external_call(
                        "generate", {
                            "vote_id": vote_id, "attempt": attempt,
                            "pair_id": pair_id, "judge_id": judge,
                            "order": pending["order"], "sampling_seed": sampling_seed,
                        },
                        lambda: engine.generate(
                            pair_by_id[pair_id], judge, judges[judge], pending["order"], sampling_seed,
                        ),
                    )
                    record = {
                        **result, "vote_id": vote_id, "attempt": attempt,
                        "pair_id": pair_id, "judge_id": judge,
                        "sample_index": pending["sample_index"], "order": pending["order"],
                        "displayed_choice": None, "canonical_choice": None,
                        "valid": None, "parse_status": "returned_unvalidated", "parse_error": None,
                        "latency_seconds": seconds, "latency_scope": "online_single_request",
                        "cost": cost, "cost_allocation": "measured_single_request_gpu_hours",
                        "sampling_seed": sampling_seed, "intent_id": intent_id,
                        "retry_seed_rule": "seed + judge_index*1000000 + sample_index + attempt*1000000000",
                        "online_config_signature": signature, "run_id": run_id,
                    }
                    raw_attempts.append(record)
                    sync_controller()
                    # Raw output, actual tokens, latency, and cost are durable first.
                    persist()
                displayed = validate_returned(record, pending)
                checkpoint["external_intent"] = None
                if displayed is None:
                    sync_controller()
                    persist()
                    check_overrun()
                    continue
                vote = normalize_vote(record)
                if vote_id not in state.used_vote_ids:
                    state.votes.append(vote)
                    state.used_vote_ids.add(vote_id)
                    revealed.append(vote)
                sync_controller()
                if method == ACTIVE_DPO_METHOD and pending["phase"] == "allocation":
                    update_started = time.perf_counter()
                    active_acquisition.update(pair_id)
                    v_update_seconds += time.perf_counter() - update_started
                    sync_controller()
                if residency_policy == "unload_after_action" and judge in resident_judges:
                    unload_resident(judge)
                sync_controller()
                action = {
                    **pending, "step": len(trace),
                    "realized_vote_cost": float(record["cost"]),
                    "realized_generation_cost": sum(
                        float(row["cost"]) for row in raw_attempts if row["vote_id"] == vote_id
                    ),
                    "realized_action_cost": spent - pending["action_start_spent"],
                    "vote_cost": float(record["cost"]), "cost": spent - pending["action_start_spent"],
                    "cumulative_cost": spent, "attempt_count": len([
                        row for row in raw_attempts if row["vote_id"] == vote_id
                    ]),
                    "sampling_seed": record["sampling_seed"],
                }
                if method == ACTIVE_DPO_METHOD and pending["phase"] == "allocation":
                    action["active_dpo_lambda"] = active_acquisition.regularization
                    action["v_update_count"] = active_acquisition.update_count
                trace.append(action)
                checkpoint["pending_action"] = None
                persist()
                check_overrun()
                return

        def candidates() -> list[dict[str, Any]]:
            ranked = []
            for pair_id, state in states.items():
                probability = q(state)
                if method in {"uniform_hard", "uniform_soft", "uncertainty"}:
                    candidate_judges = [default_judge]
                elif method in {ACTIVE_DPO_METHOD, *RANDOM_STRONG_METHODS}:
                    candidate_judges = [strong_judge]
                elif method == "fixed_cascade":
                    cascade = config.get("fixed_cascade", {})
                    max_cheap = int(cascade.get("max_cheap_votes", 8))
                    threshold = float(cascade.get("uncertainty_threshold", 0.05))
                    if state.judge_count(default_judge) < max_cheap:
                        candidate_judges = [default_judge]
                    elif probability * (1 - probability) >= threshold:
                        candidate_judges = [j for j in judge_info if j != default_judge]
                    else:
                        candidate_judges = []
                else:
                    candidate_judges = list(judge_info)
                if method == RANDOM_STRONG_CAP2_METHOD and state.judge_count(strong_judge) >= 2:
                    continue
                for judge in candidate_judges:
                    sample_index = state.judge_count(judge)
                    order = "AB" if state.order_count(judge, "AB") <= state.order_count(judge, "BA") else "BA"
                    vote_id = _vote_id(pair_id, judge, sample_index)
                    if method.startswith("uniform"):
                        score = 0.0
                    elif method in RANDOM_STRONG_METHODS:
                        score = random_strong_vote_priority(random_seed, pair_id, vote_id)
                    elif method == ACTIVE_DPO_METHOD:
                        score = active_acquisition.acquisition(pair_id)
                    else:
                        tokens = input_tokens[(pair_id, judge, order)]
                        estimate, _ = cost_model.estimate_and_bound(judge, tokens)
                        if method in {"uncertainty", "fixed_cascade"}:
                            score = probability * (1 - probability) / (estimate + selection_cost)
                        elif method == "sensitivity_only":
                            score = sensitivities[pair_id] ** 2 / (estimate + selection_cost)
                        elif method in LOGIT_METHODS:
                            score = sharp_acquisition(
                                dpo_logits[pair_id], weighted=method == "w_sharp_adapted",
                            ) / (estimate + selection_cost)
                        else:
                            score = None
                    action = make_action(state, judge, "allocation", score)
                    if action is not None:
                        ranked.append(action)
            return ranked

        try:
            persist("running")
            checkpoint["status"] = "running"
            intent = checkpoint.get("external_intent")
            if intent is not None:
                if intent.get("status") == "in_flight":
                    fail(
                        "failed_cost_evidence_incomplete",
                        "An in-flight external call has unknown completion and cost; automatic retry is forbidden",
                    )
                if intent.get("status") != "returned_unvalidated":
                    fail("failed_cost_evidence_incomplete", "Unknown external-intent state")
                if intent.get("operation") == "generate":
                    if checkpoint.get("pending_action") is None:
                        fail("failed_cost_evidence_incomplete", "Returned generation has no pending action")
                else:
                    event_list = model_loads if intent.get("operation") == "load_judge" else model_unloads
                    if not any(row.get("intent_id") == intent.get("intent_id") for row in event_list):
                        fail("failed_cost_evidence_incomplete", "Returned engine event has no durable cost evidence")
                    checkpoint["external_intent"] = None
                    persist()
            if checkpoint.get("pending_action") is not None:
                complete_action(checkpoint["pending_action"])
            if not trace and checkpoint["pending_action"] is None:
                preflight = spent
                for pair_id in sorted(states):
                    for sample_index in range(initial):
                        order = "AB" if sample_index % 2 == 0 else "BA"
                        tokens = input_tokens[(pair_id, default_judge, order)]
                        _, bound = cost_model.estimate_and_bound(default_judge, tokens)
                        preflight += bound + selection_cost
                if preflight > budget + 1e-12:
                    fail(
                        "failed_initialization_preflight",
                        "Single-attempt generation+selection initialization bound exceeds online budget; no judge was called",
                    )
            for round_index in range(initial):
                for pair_id in sorted(states):
                    state = states[pair_id]
                    if state.judge_count(default_judge) == round_index:
                        action = make_action(state, default_judge, "initial", None)
                        if action is None:
                            fail("failed_initialization_preflight", "Initialization action became unavailable")
                        complete_action(action)
            if method.startswith("uniform"):
                while True:
                    progress = False
                    for pair_id in sorted(states):
                        action = make_action(states[pair_id], default_judge, "allocation", 0.0)
                        if action is not None:
                            complete_action(action)
                            progress = True
                    if not progress:
                        break
            else:
                while True:
                    ranked = candidates()
                    if not ranked:
                        break
                    action = max(ranked, key=lambda row: (row["score"], row["pair_id"], row["judge_id"]))
                    if method not in RANDOM_STRONG_METHODS and action["score"] <= 0 and nonpositive_action == "stop":
                        break
                    complete_action(action)
            sync_controller()
            check_overrun()
            labels = []
            tied_pair_ids = set()
            for pair_id in sorted(states):
                state = states[pair_id]
                probability = q(state)
                raw_a = sum(v["canonical_choice"] == "A" for v in state.votes)
                raw_fraction = raw_a / len(state.votes) if state.votes else 0.5
                tied = raw_fraction == 0.5
                if tied:
                    tied_pair_ids.add(pair_id)
                hard_label = 1 if raw_fraction > 0.5 else 0 if raw_fraction < 0.5 else None
                labels.append({
                    "pair_id": pair_id, "method": method, "q": probability,
                    "target_type": "hard" if method == "uniform_hard" else "soft",
                    "raw_a_votes": raw_a, "raw_a_fraction": raw_fraction,
                    "hard_label": hard_label, "soft_label": probability,
                    "training_label": hard_label if method == "uniform_hard" else probability,
                    "tie_break_applied": tied, "tie_break_rule": TIE_BREAK_RULE if tied else None,
                    "vote_count": len(state.votes),
                    "votes_by_judge": dict(Counter(v["judge_id"] for v in state.votes)),
                    "sensitivity": sensitivities.get(pair_id),
                    "dpo_logit": dpo_logits.get(pair_id),
                    "update_risk": update_risk(probability, sensitivities.get(pair_id, 0.0)),
                })
            tie_breaks = deterministic_tie_breaks(tied_pair_ids)
            tie_audit = []
            for row in labels:
                if not row["tie_break_applied"]:
                    continue
                assigned = tie_breaks[row["pair_id"]]
                row["hard_label"] = assigned
                if method == "uniform_hard":
                    row["training_label"] = assigned
                tie_audit.append({
                    "pair_id": row["pair_id"], "raw_a_fraction": row["raw_a_fraction"],
                    "assigned_label": assigned,
                    "canonical_choice": "A" if assigned == 1 else "B", "rule": TIE_BREAK_RULE,
                })
            write_jsonl(output_dir / "labels.jsonl", labels)
            write_jsonl(output_dir / "tie_audit.jsonl", tie_audit)
            value = summary("completed_online")
            if not math.isclose(
                spent, value["cost_ledger"]["totals"]["allocation_cost"],
                rel_tol=1e-9, abs_tol=1e-9,
            ):
                fail("failed_cost_reconciliation", "Online spent cost does not reconcile with the online ledger")
            write_json(output_dir / "cost_ledger.json", value["cost_ledger"])
            write_json(summary_path, value)
            persist("completed")
            return value
        except OnlineAllocationFailure:
            raise
        except RecoverableOnlineEngineError as exc:
            sync_controller()
            persist("failed_resumable")
            value = summary("failed_resumable", f"{type(exc).__name__}: {exc}")
            value["resumable"] = True
            write_json(output_dir / "cost_ledger.json", value["cost_ledger"])
            write_json(summary_path, value)
            raise
        except BaseException as exc:
            intent = checkpoint.get("external_intent")
            if intent is not None and intent.get("status") == "returned_unvalidated":
                # The evidence checkpoint was not confirmed; retain conservative in-flight semantics.
                intent["status"] = "in_flight"
                intent["evidence_checkpoint_confirmed"] = False
            fail(
                "failed_cost_evidence_incomplete",
                f"External work or cost evidence may be incomplete: {type(exc).__name__}: {exc}",
            )


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run one real online development allocation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(run_online_allocation(args.config, args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
