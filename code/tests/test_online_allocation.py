import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from budgeted_pref import RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD
from budgeted_pref.allocation import random_strong_vote_priority
from budgeted_pref.deployment_cost_model import (
    CONFORMAL_ATTEMPT_RULE,
    CONFORMAL_BOUND_RULE,
    CONFORMAL_BOUND_SCOPE,
    CONFORMAL_NOMINAL_COVERAGE,
    CONFORMAL_SPLIT_RULE,
    COST_MODEL_TYPE,
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from budgeted_pref.online_allocation import (
    OnlineAllocationFailure,
    RecoverableOnlineEngineError,
    VLLMOnlineJudgeEngine,
    run_online_allocation,
)
from budgeted_pref.risk import risk_reduction_per_cost


class MockOnlineEngine:
    def __init__(
        self, responses=None, cost=0.1, load_cost=0.05, unload_cost=0.01,
        fail_on_call=None, recoverable=False, actual_input_tokens=10,
    ):
        self.responses = {key: list(value) for key, value in (responses or {}).items()}
        self.cost = cost
        self.load_cost = load_cost
        self.unload_cost = unload_cost
        self.fail_on_call = fail_on_call
        self.recoverable = recoverable
        self.actual_input_tokens = actual_input_tokens
        self.calls = []
        self.loads = []
        self.unloads = []

    def load_judge(self, judge_id, judge_config):
        self.loads.append(judge_id)
        return {
            "judge_id": judge_id, "seconds": 0.01, "cost": self.load_cost,
            "cost_unit": "gpu_hour", "model": judge_config.get("model", "mock"),
            "model_revision": judge_config.get("revision", "mock"),
        }

    def generate(self, pair, judge_id, judge_config, order, sampling_seed):
        self.calls.append({
            "pair_id": pair["pair_id"], "judge_id": judge_id,
            "order": order, "sampling_seed": sampling_seed,
        })
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            error_type = RecoverableOnlineEngineError if self.recoverable else RuntimeError
            raise error_type("injected engine interruption")
        key = (pair["pair_id"], judge_id)
        raw = self.responses.get(key, []).pop(0) if self.responses.get(key) else '{"answer": "A"}'
        return {
            "raw_response": raw, "input_tokens": self.actual_input_tokens, "output_tokens": 2,
            "latency_seconds": 0.0001, "cost": self.cost, "cost_unit": "gpu_hour",
            "model": judge_config.get("model", "mock"),
            "model_revision": judge_config.get("revision", "mock"),
            "sampling_params": {"seed": sampling_seed},
        }

    def unload_judge(self, judge_id):
        self.unloads.append(judge_id)
        return {
            "judge_id": judge_id, "seconds": 0.01, "cost": self.unload_cost,
            "cost_unit": "gpu_hour", "operation": "unload",
        }


class OnlineAllocationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.tokens = self.root / "input_tokens.jsonl"
        self.token_manifest = self.root / "input_tokens_manifest.json"
        self.collection_config = self.root / "collection_config.json"
        self.cost_model = self.root / "cost_model.json"
        write_jsonl(self.pairs, [
            {
                "pair_id": pair, "prompt": [{"role": "user", "content": pair}],
                "response_a": "a", "response_b": "b",
            }
            for pair in ("p1", "p2")
        ])
        judges = {
            "cheap": {"model": "cheap-mock", "revision": "a" * 40},
            "strong": {"model": "strong-mock", "revision": "b" * 40},
        }
        write_json(self.collection_config, {
            "pairs_path": str(self.pairs), "judges": judges,
        })
        write_jsonl(self.tokens, [
            {
                "pair_id": pair, "judge_id": judge, "order": order, "input_tokens": 10,
                "model": judges[judge]["model"], "model_revision": judges[judge]["revision"],
            }
            for pair in ("p1", "p2") for judge in ("cheap", "strong")
            for order in ("AB", "BA")
        ])
        write_json(self.token_manifest, {
            "schema_version": 1, "status": "completed",
            "pairs_sha256": sha256_file(self.pairs),
            "vote_collection_config_sha256": sha256_file(self.collection_config),
            "tokenizers": judges, "row_count": 8,
            "output_path": str(self.tokens.resolve()), "output_sha256": sha256_file(self.tokens),
        })
        conformal = {
            "rule": CONFORMAL_BOUND_RULE, "split_rule": CONFORMAL_SPLIT_RULE,
            "attempt_selection_rule": CONFORMAL_ATTEMPT_RULE,
            "nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
            "bound_scope": CONFORMAL_BOUND_SCOPE,
        }
        write_json(self.cost_model, {
            "schema_version": 3, "status": "frozen", "fit_split": "calibration",
            "model_type": COST_MODEL_TYPE, "cost_unit": "gpu_hour",
            "measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE, "batch_size": 1,
            "calibration_votes_sha256": "mock-calibration",
            "cost_bound_rule": CONFORMAL_BOUND_RULE,
            "cost_bound_scope": CONFORMAL_BOUND_SCOPE,
            "cost_bound_nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
            "judges": {
                "cheap": {"intercept": 0.1, "input_token_slope": 0.0, "cost_bound_padding": 0.0, "conformal": conformal},
                "strong": {"intercept": 0.2, "input_token_slope": 0.0, "cost_bound_padding": 0.0, "conformal": conformal},
            },
            "development_tuning_allowed": False,
        })

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, method="uniform_soft", budget=5.0, initial=1, max_votes=2):
        return {
            "method": method, "split": "development", "online_validation_allowed": True,
            "budget": budget, "cost_unit": "gpu_hour", "seed": 13,
            "pairs_path": str(self.pairs), "input_tokens_path": str(self.tokens),
            "input_tokens_manifest_path": str(self.token_manifest),
            "input_tokens_manifest_sha256": sha256_file(self.token_manifest),
            "vote_collection_config_path": str(self.collection_config),
            "vote_collection_config_sha256": sha256_file(self.collection_config),
            "cost_model_path": str(self.cost_model), "cost_mode": "non_oracle_calibrated",
            "cost_model_sha256": sha256_file(self.cost_model),
            "cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
            "b0_gpu_hours": 5.0,
            "b0_name": "sum_of_per_action_marginal_95pct_admission_bounds",
            "budget_fingerprint": "f" * 64,
            "default_judge": "cheap",
            "judges": {
                "cheap": {"information_weight": 1.0, "model": "cheap-mock", "revision": "a" * 40},
                "strong": {"information_weight": 1.0, "model": "strong-mock", "revision": "b" * 40},
            },
            "initial_votes_per_pair": initial,
            "max_votes_per_pair_per_judge": max_votes,
            "max_attempts": 4, "selection_cost_per_action": 0.05,
            "allow_uncalibrated_for_smoke_test": True,
            "controller_cost_per_second": 0.001,
        }

    def run_case(self, name, value, engine):
        path = self.root / f"{name}.json"
        write_json(path, value)
        return run_online_allocation(path, self.root / name, engine)

    def test_legacy_batch_cost_model_is_rejected_for_online_execution(self):
        payload = read_json(self.cost_model)
        del payload["measurement_scope"]
        write_json(self.cost_model, payload)
        engine = MockOnlineEngine()
        with self.assertRaisesRegex(ValueError, "online_single_request_unamortized"):
            self.run_case("legacy_cost_model", self.config(), engine)
        self.assertEqual(engine.loads, [])
        self.assertEqual(engine.calls, [])

    def test_invalid_retry_is_targeted_and_all_online_costs_reconcile(self):
        engine = MockOnlineEngine(responses={("p1", "cheap"): ["not json", '{"answer": "A"}']})
        config = self.config()
        summary = self.run_case("retry", config, engine)
        output = self.root / "retry"
        raw = list(read_jsonl(output / "online_raw_votes.jsonl"))
        trace = list(read_jsonl(output / "allocation_trace.jsonl"))
        invalid = [row for row in raw if not row["valid"]]
        self.assertEqual(len(invalid), 1)
        self.assertEqual(invalid[0]["raw_response"], "not json")
        retried = [row for row in raw if row["vote_id"] == invalid[0]["vote_id"]]
        self.assertEqual([row["attempt"] for row in retried], [0, 1])
        self.assertEqual(retried[1]["sampling_seed"] - retried[0]["sampling_seed"], 1_000_000_000)
        self.assertEqual(len(raw), 5)
        self.assertEqual(summary["revealed_vote_count"], 4)
        self.assertEqual(summary["invalid_attempt_count"], 1)
        self.assertEqual(trace[0]["attempt_count"], 2)
        self.assertEqual(trace[0]["realized_generation_cost"], 0.2)
        ledger = summary["cost_ledger"]
        self.assertEqual(ledger["execution_mode"], "online")
        self.assertIsNone(ledger["offline_replay"])
        self.assertEqual(ledger["components"]["revealed_judging_votes"], 0.4)
        self.assertEqual(ledger["components"]["invalid_generation"], 0.1)
        self.assertEqual(ledger["components"]["model_loading"], 0.05)
        self.assertEqual(ledger["components"]["selection"], 0.2)
        self.assertGreater(ledger["components"]["controller"], 0.0)
        self.assertAlmostEqual(summary["spent"], ledger["totals"]["allocation_cost"])
        self.assertEqual(summary["status"], "completed_online")
        self.assertTrue(summary["online_execution"])

    def test_realized_overrun_preserves_online_trace_and_fails_closed(self):
        engine = MockOnlineEngine(cost=0.5, load_cost=0.0)
        config = self.config(budget=0.25, max_votes=1)
        config["selection_cost_per_action"] = 0.0
        with self.assertRaisesRegex(OnlineAllocationFailure, "exceeded budget"):
            self.run_case("overrun", config, engine)
        output = self.root / "overrun"
        summary = read_json(output / "allocation_summary.json")
        trace = list(read_jsonl(output / "allocation_trace.jsonl"))
        self.assertEqual(summary["status"], "failed_realized_budget_overrun")
        self.assertFalse(summary["resumable"])
        self.assertGreater(summary["realized_budget_overrun"], 0.0)
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["cost_estimate"], 0.1)
        self.assertEqual(trace[0]["realized_vote_cost"], 0.5)
        self.assertEqual(read_json(output / "cost_ledger.json")["execution_mode"], "online")
        with self.assertRaisesRegex(OnlineAllocationFailure, "cannot be resumed"):
            self.run_case("overrun", config, MockOnlineEngine())

    def test_resume_preserves_pending_retry_and_does_not_double_charge(self):
        config = self.config(budget=3.0, max_votes=1)
        first_engine = MockOnlineEngine(
            responses={("p1", "cheap"): ["invalid", '{"answer": "A"}']},
            fail_on_call=2, recoverable=True,
        )
        with self.assertRaisesRegex(RecoverableOnlineEngineError, "injected"):
            self.run_case("resume", config, first_engine)
        checkpoint = read_json(self.root / "resume/online_checkpoint.json")
        self.assertEqual(checkpoint["status"], "failed_resumable")
        self.assertEqual(checkpoint["selection_charge_count"], 1)
        self.assertTrue(checkpoint["pending_action"]["selection_charged"])
        self.assertEqual(len(checkpoint["raw_attempts"]), 1)
        resumed_engine = MockOnlineEngine()
        summary = self.run_case("resume", config, resumed_engine)
        self.assertEqual(summary["status"], "completed_online")
        self.assertEqual(summary["selection_charge_count"], 2)
        # A new process reloads despite historical load evidence; selection is not repeated.
        self.assertEqual(resumed_engine.loads, ["cheap"])
        self.assertEqual(len(summary["model_loads"]), 2)
        self.assertEqual(summary["cost_ledger"]["components"]["model_loading"], 0.1)
        raw = list(read_jsonl(self.root / "resume/online_raw_votes.jsonl"))
        self.assertEqual(len(raw), 3)
        self.assertEqual(raw[0]["attempt"], 0)
        self.assertEqual(raw[1]["attempt"], 1)
        self.assertEqual(raw[0]["vote_id"], raw[1]["vote_id"])
        self.assertEqual(summary["cost_ledger"]["components"]["invalid_generation"], 0.1)
        self.assertEqual(read_json(self.root / "resume/online_checkpoint.json")["status"], "completed")

    def test_ordinary_engine_interruption_fails_closed_without_regeneration(self):
        config = self.config(budget=3.0, max_votes=1)
        first = MockOnlineEngine(fail_on_call=1)
        with self.assertRaisesRegex(OnlineAllocationFailure, "unknown|incomplete"):
            self.run_case("interrupted", config, first)
        checkpoint = read_json(self.root / "interrupted/online_checkpoint.json")
        self.assertEqual(checkpoint["status"], "failed_cost_evidence_incomplete")
        self.assertEqual(checkpoint["external_intent"]["status"], "in_flight")
        second = MockOnlineEngine()
        with self.assertRaisesRegex(OnlineAllocationFailure, "cannot be resumed"):
            self.run_case("interrupted", config, second)
        self.assertEqual(second.calls, [])
        self.assertEqual(second.loads, [])

    def test_interrupt_after_return_before_evidence_checkpoint_cannot_retry(self):
        config = self.config(budget=3.0, max_votes=1)
        interrupted = False
        original_write_json = write_json

        def inject_interrupt(path, value):
            nonlocal interrupted
            intent = value.get("external_intent") if isinstance(value, dict) else None
            if (
                not interrupted and Path(path).name == "online_checkpoint.json"
                and intent and intent.get("status") == "returned_unvalidated"
                and intent.get("operation") == "generate"
            ):
                interrupted = True
                raise KeyboardInterrupt("after return before evidence checkpoint")
            original_write_json(path, value)

        with patch("budgeted_pref.online_allocation.write_json", side_effect=inject_interrupt):
            with self.assertRaises(OnlineAllocationFailure):
                self.run_case("return_interrupt", config, MockOnlineEngine())
        self.assertTrue(interrupted)
        checkpoint = read_json(self.root / "return_interrupt/online_checkpoint.json")
        self.assertEqual(checkpoint["external_intent"]["status"], "in_flight")
        summary = read_json(self.root / "return_interrupt/allocation_summary.json")
        self.assertEqual(summary["status"], "failed_cost_evidence_incomplete")
        self.assertTrue(summary["unaccounted_external_cost_possible"])
        resumed = MockOnlineEngine()
        with self.assertRaises(OnlineAllocationFailure):
            self.run_case("return_interrupt", config, resumed)
        self.assertEqual(resumed.calls, [])

    def test_token_mismatch_preserves_raw_cost_evidence_then_fails_closed(self):
        config = self.config(budget=3.0, max_votes=1)
        with self.assertRaisesRegex(OnlineAllocationFailure, "input tokens"):
            self.run_case("token_mismatch", config, MockOnlineEngine(actual_input_tokens=11))
        output = self.root / "token_mismatch"
        raw = list(read_jsonl(output / "online_raw_votes.jsonl"))
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]["raw_response"], '{"answer": "A"}')
        self.assertEqual(raw[0]["input_tokens"], 11)
        self.assertIsNone(raw[0]["valid"])
        summary = read_json(output / "allocation_summary.json")
        self.assertEqual(summary["status"], "failed_input_token_mismatch")
        self.assertEqual(summary["cost_ledger"]["components"]["invalid_generation"], 0.1)
        self.assertAlmostEqual(
            summary["spent"], summary["cost_ledger"]["totals"]["allocation_cost"],
        )

    def test_wrong_input_token_file_fails_before_any_engine_call(self):
        wrong = self.root / "wrong_tokens.jsonl"
        rows = [dict(row, input_tokens=9) for row in read_jsonl(self.tokens)]
        write_jsonl(wrong, rows)
        config = self.config()
        config["input_tokens_path"] = str(wrong)
        engine = MockOnlineEngine()
        with self.assertRaisesRegex(ValueError, "output hash|path"):
            self.run_case("wrong_token_file", config, engine)
        self.assertEqual(engine.loads, [])
        self.assertEqual(engine.calls, [])

    def test_tampered_token_manifest_and_row_revision_fail_before_engine(self):
        for case in ("frozen_manifest", "pairs", "collection", "tokenizer", "row_revision"):
            with self.subTest(case=case):
                config = self.config()
                manifest = read_json(self.token_manifest)
                if case in {"frozen_manifest", "pairs"}:
                    manifest["pairs_sha256"] = "0" * 64
                elif case == "collection":
                    manifest["vote_collection_config_sha256"] = "0" * 64
                elif case == "tokenizer":
                    manifest["tokenizers"]["strong"]["revision"] = "c" * 40
                elif case == "row_revision":
                    rows = list(read_jsonl(self.tokens))
                    rows[0]["model_revision"] = "c" * 40
                    write_jsonl(self.tokens, rows)
                    manifest["output_sha256"] = sha256_file(self.tokens)
                write_json(self.token_manifest, manifest)
                if case != "frozen_manifest":
                    config["input_tokens_manifest_sha256"] = sha256_file(self.token_manifest)
                engine = MockOnlineEngine()
                with self.assertRaises(ValueError):
                    self.run_case(f"token_tamper_{case}", config, engine)
                self.assertEqual(engine.loads, [])
                self.assertEqual(engine.calls, [])
                # Restore the shared fixture for the next independent subcase.
                if case == "row_revision":
                    rows[0]["model_revision"] = "a" * 40
                    write_jsonl(self.tokens, rows)
                original_manifest = read_json(self.token_manifest)
                if case in {"frozen_manifest", "pairs"}:
                    original_manifest["pairs_sha256"] = sha256_file(self.pairs)
                elif case == "collection":
                    original_manifest["vote_collection_config_sha256"] = sha256_file(self.collection_config)
                elif case == "tokenizer":
                    original_manifest["tokenizers"]["strong"]["revision"] = "b" * 40
                original_manifest["output_sha256"] = sha256_file(self.tokens)
                write_json(self.token_manifest, original_manifest)

    def test_calibrator_fit_is_calibration_only_and_pair_disjoint(self):
        calibrator = self.root / "calibrator.json"
        write_json(calibrator, {
            "reference_type": "historical_human", "fit_split": "calibration",
            "training_pair_ids": ["calibration-pair"],
            "models": {
                "cheap": {"type": "identity"}, "strong": {"type": "identity"},
            },
        })
        config = self.config(budget=3.0, max_votes=1)
        config.pop("allow_uncalibrated_for_smoke_test")
        config["calibrator_path"] = str(calibrator)
        summary = self.run_case("calibrated", config, MockOnlineEngine())
        metadata = summary["cost_ledger"]["run_metadata"]
        self.assertEqual(metadata["calibrator_sha256"], sha256_file(calibrator))
        self.assertEqual(metadata["judge_sampling_seed"], 13)
        self.assertTrue(summary["cost_ledger"]["comparison_manifest"]["allocation_only"])
        payload = read_json(calibrator)
        payload["training_pair_ids"] = ["p1"]
        write_json(calibrator, payload)
        with self.assertRaisesRegex(ValueError, "disjoint.*p1"):
            self.run_case("calibrator_overlap", config, MockOnlineEngine())

    def test_no_vote_bank_or_oracle_future_cost_is_accepted(self):
        for field, value in (
            ("votes_path", "future-votes.jsonl"),
            ("collection_manifest_path", "future-manifest.json"),
            ("cost_mode", "oracle_next_vote"),
        ):
            with self.subTest(field=field):
                config = self.config()
                config[field] = value
                engine = MockOnlineEngine()
                with self.assertRaises(ValueError):
                    self.run_case(f"forbidden_{field}", config, engine)
                self.assertEqual(engine.calls, [])
                self.assertEqual(engine.loads, [])

    def test_empty_history_uses_prior_and_nonempty_history_uses_calibrator(self):
        class SpyCalibrators:
            def __init__(self):
                self.calls = []

            def predict(self, pair_id, votes):
                votes = list(votes)
                if not votes:
                    raise AssertionError("empty history must not reach the calibrator")
                self.calls.append((pair_id, [vote["vote_id"] for vote in votes]))
                return {"p1": 0.2, "p2": 0.4}[pair_id]

        calibrators = SpyCalibrators()
        config = self.config(method="uncertainty", budget=2.0, initial=2, max_votes=3)
        with patch("budgeted_pref.online_allocation._load_calibrator", return_value=calibrators):
            summary = self.run_case("history_prior", config, MockOnlineEngine())

        self.assertEqual(summary["revealed_vote_count"], 6)
        trace = list(read_jsonl(self.root / "history_prior/allocation_trace.jsonl"))
        self.assertEqual(
            [row["pair_id"] for row in trace],
            ["p1", "p2", "p1", "p2", "p2", "p1"],
        )
        self.assertEqual(
            [row["q"] for row in trace],
            [0.5, 0.5, 0.2, 0.4, 0.4, 0.2],
        )
        self.assertEqual(
            [row["q_basis"] for row in trace],
            ["symmetric_no_vote_prior"] * 2 + ["history_calibrator"] * 4,
        )
        self.assertEqual([call[0] for call in calibrators.calls[:2]], ["p1", "p2"])
        self.assertTrue(all(len(vote_ids) == 1 for _, vote_ids in calibrators.calls[:2]))
        self.assertTrue(all(vote_ids for _, vote_ids in calibrators.calls))
        for row in trace:
            self.assertEqual(row["q"], row["q_before"])
            if row["phase"] == "allocation":
                self.assertAlmostEqual(
                    row["score"], row["q"] * (1.0 - row["q"]) / row["estimated_action_cost"],
                )

    def test_zero_initialization_fails_before_candidate_scoring(self):
        for method in ("uncertainty", "fixed_cascade", "update_risk"):
            with self.subTest(method=method):
                config = self.config(method=method, budget=1.0, initial=0, max_votes=1)
                engine = MockOnlineEngine()
                with patch("budgeted_pref.online_allocation._load_calibrator") as load_calibrator:
                    with self.assertRaisesRegex(ValueError, "initial_votes_per_pair must be positive"):
                        self.run_case(f"zero_{method}", config, engine)
                    load_calibrator.assert_not_called()
                self.assertEqual(engine.loads, [])
                self.assertEqual(engine.calls, [])
                self.assertFalse((self.root / f"zero_{method}").exists())

    def test_future_realized_cost_does_not_change_candidate_scores_or_order(self):
        traces = []
        for name, cost in (("future_low", 0.1), ("future_high", 0.15)):
            config = self.config(method="uncertainty", budget=2.0)
            config["selection_cost_per_action"] = 0.0
            self.run_case(name, config, MockOnlineEngine(cost=cost))
            rows = list(read_jsonl(self.root / name / "allocation_trace.jsonl"))
            traces.append([
                (row["pair_id"], row["vote_id"], row["score"], row["cost_estimate"], row["cost_bound"])
                for row in rows
            ])
        self.assertEqual(traces[0], traces[1])

    def test_random_strong_vote_uses_deterministic_ids_without_future_generation(self):
        config = self.config(method=RANDOM_STRONG_VOTE_METHOD, budget=2.0, initial=1)
        config.update({
            "strong_judge": "strong", "random_seed": 41,
            "selection_cost_per_action": 0.0,
        })
        engine = MockOnlineEngine()
        summary = self.run_case("random", config, engine)
        trace = list(read_jsonl(self.root / "random/allocation_trace.jsonl"))
        allocation = [row for row in trace if row["phase"] == "allocation"]
        self.assertEqual(len(allocation), 4)
        self.assertTrue(all(row["judge_id"] == "strong" for row in allocation))
        self.assertEqual(summary["allocation_actions_by_judge"], {"cheap": 0, "strong": 4})
        for row in allocation:
            self.assertEqual(row["score"], random_strong_vote_priority(41, row["pair_id"], row["vote_id"]))
            self.assertEqual(row["vote_id"], f"{row['pair_id']}:strong:{row['sample_index']}:{row['order']}")
        self.assertEqual(len(engine.calls), summary["revealed_vote_count"])

    def test_random_strong_cap2_limits_each_pair_to_two_random_strong_votes(self):
        config = self.config(method=RANDOM_STRONG_CAP2_METHOD, budget=2.0, initial=1, max_votes=8)
        config.update({
            "strong_judge": "strong", "random_seed": 41,
            "max_allocation_strong_votes_per_pair": 2,
            "selection_cost_per_action": 0.0, "nonpositive_score_action": "stop",
        })
        engine = MockOnlineEngine()
        summary = self.run_case("random_cap2", config, engine)
        trace = list(read_jsonl(self.root / "random_cap2/allocation_trace.jsonl"))
        allocation = [row for row in trace if row["phase"] == "allocation"]
        self.assertEqual(len(allocation), 4)
        self.assertEqual(summary["allocation_actions_by_judge"], {"cheap": 0, "strong": 4})
        for pair_id in ("p1", "p2"):
            pair_rows = [row for row in allocation if row["pair_id"] == pair_id]
            self.assertEqual(len(pair_rows), 2)
            self.assertEqual([row["sample_index"] for row in pair_rows], [0, 1])
        for row in allocation:
            self.assertEqual(row["judge_id"], "strong")
            self.assertEqual(row["random_seed"], 41)
            self.assertEqual(row["random_score"], row["score"])
            self.assertEqual(row["score"], random_strong_vote_priority(41, row["pair_id"], row["vote_id"]))
        self.assertEqual(len(engine.calls), summary["revealed_vote_count"])

        invalid = dict(config, max_allocation_strong_votes_per_pair=3)
        rejected_engine = MockOnlineEngine()
        with self.assertRaisesRegex(ValueError, "two allocation strong votes"):
            self.run_case("random_cap3", invalid, rejected_engine)
        self.assertEqual(rejected_engine.loads, [])
        self.assertEqual(rejected_engine.calls, [])

    def test_update_risk_uses_frozen_estimate_and_real_gradient_ledger(self):
        sensitivities = self.root / "sensitivities.jsonl"
        write_jsonl(sensitivities, [
            {"pair_id": "p1", "mode": "exact", "sensitivity": 0.1, "exact_norm": 0.1},
            {"pair_id": "p2", "mode": "exact", "sensitivity": 2.0, "exact_norm": 2.0},
        ])
        sensitivity_summary = self.root / "sensitivity_summary.json"
        write_json(sensitivity_summary, {
            "status": "completed", "mode": "exact", "cost_unit": "gpu_hour",
            "pairs_sha256": sha256_file(self.pairs), "records_sha256": sha256_file(sensitivities),
            "measured_model_load_gpu_hours": 0.01,
            "measured_logit_gpu_hours": 0.0,
            "measured_gradient_gpu_hours": 0.02,
        })
        config = self.config(method="update_risk", budget=2.0, initial=1)
        config.update({
            "sensitivities_path": str(sensitivities),
            "sensitivity_summary_path": str(sensitivity_summary),
            "selection_cost_per_action": 0.0,
        })
        responses = {
            ("p1", "cheap"): ['{"answer": "A"}'],
            ("p2", "cheap"): ['{"answer": "B"}'],
        }
        summary = self.run_case("risk", config, MockOnlineEngine(responses=responses))
        trace = list(read_jsonl(self.root / "risk/allocation_trace.jsonl"))
        allocation = [row for row in trace if row["phase"] == "allocation"]
        self.assertEqual(allocation[0]["pair_id"], "p2")
        for row in trace:
            expected, per_cost = risk_reduction_per_cost(
                row["q"], row["sensitivity_value"], row["cost_estimate"],
                row["beta_a"], row["beta_b"], row["judge_information_weight"], 0.0,
            )
            self.assertAlmostEqual(row["expected_absolute_reduction"], expected)
            self.assertAlmostEqual(row["reduction_per_cost"], per_cost)
            if row["phase"] == "allocation":
                self.assertAlmostEqual(row["score"], per_cost)
        self.assertEqual(summary["cost_ledger"]["execution_mode"], "online")
        self.assertEqual(summary["cost_ledger"]["components"]["gradient_sensitivity"], 0.02)
        # Both cheap and strong judges were selected and lazily loaded.
        self.assertEqual(summary["cost_ledger"]["components"]["model_loading"], 0.11)

    def test_unload_after_action_reloads_and_charges_every_action(self):
        pairs = self.root / "lifecycle_pairs.jsonl"
        tokens = self.root / "lifecycle_tokens.jsonl"
        write_jsonl(pairs, [{
            "pair_id": pair, "prompt": [{"role": "user", "content": pair}],
            "response_a": "a", "response_b": "b",
        } for pair in ("p1", "p2", "p3")])
        write_jsonl(tokens, [
            {
                "pair_id": pair, "judge_id": judge, "order": order, "input_tokens": 10,
                "model": f"{judge}-mock", "model_revision": ("a" if judge == "cheap" else "b") * 40,
            }
            for pair in ("p1", "p2", "p3")
            for judge in ("cheap", "strong") for order in ("AB", "BA")
        ])
        sensitivities = self.root / "lifecycle_sensitivities.jsonl"
        write_jsonl(sensitivities, [{
            "pair_id": pair, "mode": "exact", "sensitivity": sensitivity,
            "exact_norm": sensitivity,
        } for pair, sensitivity in (("p1", 2.0), ("p2", 1.0), ("p3", 0.8))])
        sensitivity_summary = self.root / "lifecycle_sensitivity_summary.json"
        write_json(sensitivity_summary, {
            "status": "completed", "mode": "exact", "cost_unit": "gpu_hour",
            "pairs_sha256": sha256_file(pairs), "records_sha256": sha256_file(sensitivities),
            "measured_model_load_gpu_hours": 0.01,
            "measured_logit_gpu_hours": 0.0, "measured_gradient_gpu_hours": 0.02,
        })
        config = self.config(method="update_risk", budget=5.0, initial=1, max_votes=2)
        config.update({
            "pairs_path": str(pairs), "input_tokens_path": str(tokens),
            "sensitivities_path": str(sensitivities),
            "sensitivity_summary_path": str(sensitivity_summary),
            "selection_cost_per_action": 0.0,
            "judge_residency_policy": "unload_after_action",
        })
        collection = read_json(self.collection_config)
        collection["pairs_path"] = str(pairs)
        write_json(self.collection_config, collection)
        config["vote_collection_config_sha256"] = sha256_file(self.collection_config)
        manifest = read_json(self.token_manifest)
        manifest.update({
            "pairs_sha256": sha256_file(pairs),
            "vote_collection_config_sha256": config["vote_collection_config_sha256"],
            "row_count": 12, "output_path": str(tokens.resolve()),
            "output_sha256": sha256_file(tokens),
        })
        write_json(self.token_manifest, manifest)
        config["input_tokens_manifest_sha256"] = sha256_file(self.token_manifest)
        cost_model = read_json(self.cost_model)
        cost_model["judges"]["strong"]["intercept"] = 0.2
        write_json(self.cost_model, cost_model)
        engine = MockOnlineEngine(responses={
            **{(pair, "cheap"): ['{"answer": "A"}'] * 4 for pair in ("p1", "p2", "p3")},
            **{(pair, "strong"): ['{"answer": "B"}'] * 4 for pair in ("p1", "p2", "p3")},
        })
        summary = self.run_case("lifecycle", config, engine)
        trace = list(read_jsonl(self.root / "lifecycle/allocation_trace.jsonl"))
        self.assertEqual([row["judge_id"] for row in trace[:3]], ["cheap", "cheap", "cheap"])
        self.assertEqual(engine.loads[:3], ["cheap", "cheap", "cheap"])
        self.assertEqual(engine.unloads[:3], ["cheap", "cheap", "cheap"])
        self.assertEqual(len(summary["model_loads"]), len(engine.calls))
        self.assertEqual(len(summary["model_unloads"]), len(engine.calls))
        self.assertAlmostEqual(
            summary["cost_ledger"]["components"]["model_loading"],
            0.01 + 0.06 * len(engine.calls),
        )
        self.assertIn("decision_loop", summary["controller_timing_scope"])
        self.assertIn("excludes_load_retry_unload_controller", summary["action_bound_scope"])

    def test_vllm_adapter_lazy_loads_and_generates_one_seeded_request(self):
        calls = {}
        result = SimpleNamespace(
            prompt_token_ids=list(range(10)),
            outputs=[SimpleNamespace(text='{"answer": "B"}', token_ids=[1, 2])],
        )

        class FakeLLM:
            def chat(self, messages, **kwargs):
                calls["messages"] = messages
                calls.update(kwargs)
                return [result]

        def llm_factory(**kwargs):
            calls["load"] = kwargs
            return FakeLLM()

        judge = {"model": "judge-model", "revision": "a" * 40, "tensor_parallel_size": 2}
        strong = {"model": "strong-model", "revision": "b" * 40, "tensor_parallel_size": 2}
        config = {
            "task": "helpfulness", "max_model_len": 1024,
            "sampling": {"temperature": 0.0}, "chat_template_kwargs": {},
            "judges": {"cheap": judge, "strong": strong},
        }
        engine = VLLMOnlineJudgeEngine(
            config, llm_factory=llm_factory, sampling_factory=lambda **kwargs: dict(kwargs),
        )
        load = engine.load_judge("cheap", judge)
        pair = {
            "pair_id": "p1", "prompt": [{"role": "user", "content": "question"}],
            "response_a": "a", "response_b": "b",
        }
        generated = engine.generate(pair, "cheap", judge, "BA", 123)
        self.assertEqual(calls["load"]["model"], "judge-model")
        self.assertEqual(calls["load"]["max_num_seqs"], 1)
        self.assertEqual(calls["sampling_params"], {"temperature": 0.0, "n": 1, "seed": 123})
        self.assertEqual(len(calls["messages"]), 1)
        self.assertEqual(generated["raw_response"], '{"answer": "B"}')
        self.assertEqual(generated["input_tokens"], 10)
        self.assertGreater(load["cost"], 0.0)
        self.assertGreater(generated["cost"], 0.0)
        self.assertEqual(generated["sampling_params"]["seed"], 123)
        unloaded = engine.unload_judge("cheap")
        self.assertNotIn("cheap", engine.models)
        self.assertEqual(unloaded["operation"], "unload")
        self.assertGreater(unloaded["cost"], 0.0)
        # Explicit cheap→strong→cheap residency acceptance with real adapter operations.
        engine.load_judge("strong", strong)
        engine.unload_judge("strong")
        engine.load_judge("cheap", judge)
        engine.unload_judge("cheap")
        self.assertEqual(engine.models, {})

    def test_vllm_adapter_scopes_and_restores_judge_device_mapping(self):
        seen = []

        def llm_factory(**kwargs):
            seen.append((os.environ.get("CUDA_VISIBLE_DEVICES"), kwargs["tensor_parallel_size"]))
            return SimpleNamespace()

        config = {
            "task": "helpfulness", "max_model_len": 1024,
            "sampling": {"temperature": 0.0}, "chat_template_kwargs": {},
        }
        engine = VLLMOnlineJudgeEngine(config, llm_factory=llm_factory)
        environment = {
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4",
            "PYJL_ONLINE_CHEAP_DEVICES": "0",
            "PYJL_ONLINE_STRONG_DEVICES": "1,2,3,4",
        }
        with patch.dict(os.environ, environment):
            cheap = engine.load_judge("cheap", {
                "model": "cheap", "revision": "a" * 40, "tensor_parallel_size": 1,
            })
            strong = engine.load_judge("strong", {
                "model": "strong", "revision": "b" * 40, "tensor_parallel_size": 4,
            })
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2,3,4")
            with patch.dict(os.environ, {"PYJL_ONLINE_STRONG_DEVICES": "1,2"}):
                with self.assertRaisesRegex(ValueError, "match tensor parallelism"):
                    VLLMOnlineJudgeEngine(config, llm_factory=llm_factory).load_judge("strong", {
                        "model": "strong", "revision": "b" * 40, "tensor_parallel_size": 4,
                    })
        self.assertEqual(seen, [("0", 1), ("1,2,3,4", 4)])
        self.assertEqual(cheap["cuda_visible_devices"], "0")
        self.assertEqual(strong["cuda_visible_devices"], "1,2,3,4")


if __name__ == "__main__":
    unittest.main()
