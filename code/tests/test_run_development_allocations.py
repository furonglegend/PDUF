import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.allocation_evaluation import generated_allocation_run_id
from budgeted_pref.deployment_cost_model import (
    CONFORMAL_ATTEMPT_RULE, CONFORMAL_BOUND_RULE, CONFORMAL_BOUND_SCOPE,
    CONFORMAL_NOMINAL_COVERAGE, CONFORMAL_SPLIT_RULE, COST_MODEL_TYPE,
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
)
from budgeted_pref.io_utils import read_json, sha256_file, write_json, write_jsonl


SCRIPT_PATH = Path(__file__).parents[1] / "scripts/run_development_allocations.py"
SPEC = importlib.util.spec_from_file_location("run_development_allocations_under_test", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def online_lineage(tokens, token_manifest, cost_model):
    return {
        "online_cost_model_path": str(cost_model),
        "online_cost_model_sha256": sha256_file(cost_model),
        "online_cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
        "online_budget": 2.0,
        "online_b0_gpu_hours": 4.0,
        "online_b0_name": "sum_of_per_action_marginal_95pct_admission_bounds",
        "online_budget_fingerprint": "e" * 64,
        "online_input_tokens_path": str(Path(tokens).resolve()),
        "online_input_tokens_sha256": sha256_file(tokens),
        "online_input_tokens_manifest_path": str(Path(token_manifest).resolve()),
        "online_input_tokens_manifest_sha256": sha256_file(token_manifest),
    }


class RunDevelopmentAllocationScriptTests(unittest.TestCase):
    def test_online_mode_requires_explicit_candidate_tokens_and_permission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = ["run_development_allocations.py", "--root", str(root), "--execution-mode", "online"]
            with patch.object(sys, "argv", base):
                with self.assertRaisesRegex(ValueError, "allow-online-development"):
                    MODULE.main()
            with patch.object(sys, "argv", base + ["--allow-online-development"]):
                with self.assertRaisesRegex(ValueError, "input-tokens"):
                    MODULE.main()
            with patch.object(sys, "argv", base + [
                "--allow-online-development", "--input-tokens", str(root / "tokens.jsonl"),
            ]):
                with self.assertRaisesRegex(ValueError, "input-tokens-manifest"):
                    MODULE.main()

    def test_online_lineage_is_complete_stable_and_never_falls_back(self):
        run = {
            "method": "uncertainty", "budget_id": "1B0",
            "variant_id": "non_oracle_calibrated__equal",
            "online_cost_model_path": "online.json",
            "online_cost_model_sha256": "a" * 64,
            "online_cost_model_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
            "online_budget": 2.0, "online_b0_gpu_hours": 4.0,
            "online_b0_name": "sum_of_per_action_marginal_95pct_admission_bounds",
            "online_budget_fingerprint": "b" * 64,
            "online_input_tokens_path": "tokens.jsonl",
            "online_input_tokens_sha256": "c" * 64,
            "online_input_tokens_manifest_path": "tokens_manifest.json",
            "online_input_tokens_manifest_sha256": "d" * 64,
            "budget": 1.6440323073,
        }
        run_id = generated_allocation_run_id(run, "online")
        self.assertEqual(generated_allocation_run_id({**run, "run_id": run_id}, "online"), run_id)
        self.assertIn("-costmodel-aaaaaaaaaaaaaaaa-scope-online_single_request_unamortized-b0fp-bbbbbbbbbbbbbbbb", run_id)
        changed = {**run, "online_budget_fingerprint": "f" * 64}
        self.assertNotEqual(generated_allocation_run_id(changed, "online"), run_id)
        for field in tuple(run)[3:-1]:
            with self.subTest(field=field):
                incomplete = dict(run)
                del incomplete[field]
                with self.assertRaisesRegex(ValueError, "refusing offline fallback"):
                    generated_allocation_run_id(incomplete, "online")

    def test_online_dispatch_removes_vote_bank_and_writes_separate_ledger(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original_config_path = root / "offline_config.json"
            pairs = root / "pairs.jsonl"
            write_jsonl(pairs, [{
                "pair_id": "p1", "prompt": [{"role": "user", "content": "p1"}],
                "response_a": "a", "response_b": "b",
            }])
            collection_config = root / "collection_config.json"
            write_json(collection_config, {
                "task": "helpfulness", "pairs_path": str(pairs), "seed": 13,
                "sampling": {"temperature": 0.0}, "max_model_len": 1024,
                "gpu_memory_utilization": 0.8, "chat_template_kwargs": {},
                "judges": {
                    "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                    "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 2},
                },
            })
            original = {
                "method": "uncertainty", "budget_id": "1B0", "budget": 1.0,
                "pairs_path": str(pairs),
                "votes_path": "must-not-be-used.jsonl",
                "collection_manifest_path": "must-not-be-used.json",
                "vote_collection_config_path": str(collection_config),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "judges": {"cheap": {}, "strong": {}},
                "cost_mode": "non_oracle_calibrated",
            }
            write_json(original_config_path, original)
            output_dir = root / "offline_output"
            manifest_path = root / "artifacts/g1/allocations/development512/generated_configs.json"
            write_json(manifest_path, {
                "status": "prepared_offline_replay",
                "runs": [{
                    "method": "uncertainty", "budget_id": "1B0",
                    "cost_mode": "non_oracle_calibrated", "information_weight_mode": "equal",
                    "variant_id": "non_oracle_calibrated__equal",
                    "config_path": str(original_config_path), "output_dir": str(output_dir),
                }],
            })
            tokens = root / "tokens.jsonl"
            write_jsonl(tokens, [])
            token_manifest = root / "tokens_manifest.json"
            write_json(token_manifest, {
                "status": "completed", "output_path": str(tokens.resolve()),
                "output_sha256": sha256_file(tokens), "pairs_sha256": sha256_file(pairs),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "tokenizers": read_json(collection_config)["judges"], "row_count": 0,
            })
            online_model = root / "online_model.json"
            write_json(online_model, {"fixture": "online-only"})
            lineage = online_lineage(tokens, token_manifest, online_model)
            original.update(lineage)
            write_json(original_config_path, original)
            prepared = read_json(manifest_path)
            prepared["runs"][0].update(lineage)
            write_json(manifest_path, prepared)
            calls = []

            def fake_online(config_path, online_output):
                config = read_json(config_path)
                calls.append(config)
                online_output = Path(online_output)
                write_jsonl(online_output / "labels.jsonl", [])
                write_jsonl(online_output / "allocation_trace.jsonl", [])
                write_json(online_output / "cost_ledger.json", {"execution_mode": "online"})
                summary = {
                    "method": "uncertainty", "status": "completed_online",
                    "spent": 0.1, "revealed_vote_count": 1,
                    "raw_attempt_count": 2, "invalid_attempt_count": 1,
                }
                write_json(online_output / "allocation_summary.json", summary)
                return summary

            argv = [
                "run_development_allocations.py", "--root", str(root),
                "--execution-mode", "online", "--allow-online-development",
                "--input-tokens", str(tokens), "--input-tokens-manifest", str(token_manifest),
                "--only", "uncertainty",
                "--budget-id", "1B0", "--cost-mode", "non_oracle_calibrated",
                "--information-weight-mode", "equal",
            ]
            with patch.object(MODULE, "run_online_allocation", fake_online), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                MODULE.main()
            self.assertEqual(len(calls), 1)
            self.assertNotIn("votes_path", calls[0])
            self.assertNotIn("collection_manifest_path", calls[0])
            self.assertEqual(calls[0]["split"], "development")
            self.assertTrue(calls[0]["online_validation_allowed"])
            self.assertEqual(calls[0]["budget"], 2.0)
            self.assertEqual(calls[0]["cost_model_path"], str(online_model))
            self.assertEqual(calls[0]["run_metadata"]["budget"], 2.0)
            self.assertEqual(calls[0]["run_metadata"]["budget_fingerprint"], "e" * 64)
            self.assertEqual(read_json(original_config_path), original)
            report = read_json(root / "artifacts/g1/allocations/development512/online_development_validation.json")
            self.assertEqual(report["execution_mode"], "online")
            self.assertTrue(report["online_execution"])
            self.assertFalse(report["model_quality_evidence"])
            self.assertEqual(report["runs"][0]["invalid_attempt_count"], 1)
            self.assertTrue((output_dir / "online/cost_ledger.json").is_file())
            self.assertFalse((output_dir / "action_audit.json").exists())

            def failed_online(config_path, online_output):
                failed_summary = fake_online(config_path, online_output)
                failed_summary["status"] = "failed_input_token_mismatch"
                write_json(Path(online_output) / "allocation_summary.json", failed_summary)
                return failed_summary

            with patch.object(MODULE, "run_online_allocation", failed_online), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "did not complete successfully"):
                    MODULE.main()
            failed_report = read_json(root / "artifacts/g1/allocations/development512/online_development_validation.json")
            self.assertEqual(failed_report["invocation_status"], "failed")
            self.assertEqual(failed_report["shortlist_validation_status"], "failed")
            self.assertEqual(failed_report["status"], "failed_online_development_validation")
            self.assertEqual(failed_report["completed_run_ids"], [])

    def test_real_online_config_chain_runs_controller_without_vote_bank(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pairs = root / "pairs.jsonl"
            write_jsonl(pairs, [{
                "pair_id": "p1", "prompt": [{"role": "user", "content": "question"}],
                "response_a": "a", "response_b": "b",
            }])
            collection_config = root / "development_collection_config.json"
            collection = {
                "task": "helpfulness", "pairs_path": str(pairs), "seed": 29,
                "sampling": {"temperature": 0.6, "top_p": 0.9, "max_tokens": 32},
                "max_model_len": 2048, "gpu_memory_utilization": 0.75,
                "chat_template_kwargs": {"enable_thinking": False},
                "judges": {
                    "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                    "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 2},
                },
                "votes_path": str(root / "nonexistent-collection-votes.jsonl"),
            }
            write_json(collection_config, collection)
            cost_model = root / "cost_model.json"
            conformal = {
                "rule": CONFORMAL_BOUND_RULE, "split_rule": CONFORMAL_SPLIT_RULE,
                "attempt_selection_rule": CONFORMAL_ATTEMPT_RULE,
                "nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
                "bound_scope": CONFORMAL_BOUND_SCOPE,
            }
            write_json(cost_model, {
                "schema_version": 3, "status": "frozen", "fit_split": "calibration",
                "model_type": COST_MODEL_TYPE, "cost_unit": "gpu_hour",
                "measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE, "batch_size": 1,
                "calibration_votes_sha256": "local-fixture",
                "cost_bound_rule": CONFORMAL_BOUND_RULE,
                "cost_bound_scope": CONFORMAL_BOUND_SCOPE,
                "cost_bound_nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
                "judges": {
                    "cheap": {"intercept": 0.01, "input_token_slope": 0.0, "cost_bound_padding": 0.0, "conformal": conformal},
                    "strong": {"intercept": 0.02, "input_token_slope": 0.0, "cost_bound_padding": 0.0, "conformal": conformal},
                },
                "development_tuning_allowed": False,
            })
            calibrator = root / "calibrator.json"
            write_json(calibrator, {
                "reference_type": "historical_human", "fit_split": "calibration",
                "training_pair_ids": ["calibration-only"],
                "models": {"cheap": {"type": "identity"}, "strong": {"type": "identity"}},
            })
            original_config = root / "offline.json"
            original = {
                "method": "uncertainty", "budget_id": "1B0", "budget": 1.0,
                "cost_mode": "non_oracle_calibrated", "information_weight_mode": "equal",
                "cost_unit": "gpu_hour", "pairs_path": str(pairs),
                "votes_path": str(root / "nonexistent-allocation-votes.jsonl"),
                "collection_manifest_path": str(root / "nonexistent-manifest.json"),
                "vote_collection_config_path": str(collection_config),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "cost_model_path": str(cost_model), "cost_model_sha256": sha256_file(cost_model),
                "calibrator_path": str(calibrator), "default_judge": "cheap",
                "judges": {
                    "cheap": {"information_weight": 1.0},
                    "strong": {"information_weight": 1.0},
                },
                "initial_votes_per_pair": 1, "max_votes_per_pair_per_judge": 1,
                "max_attempts": 2, "selection_cost_per_action": 0.0,
                "controller_cost_per_second": 0.001,
                "run_metadata": {"model": "local-policy", "seed": 29},
            }
            write_json(original_config, original)
            output_dir = root / "output"
            manifest = root / "artifacts/g1/allocations/development512/generated_configs.json"
            write_json(manifest, {
                "status": "prepared_offline_replay", "runs": [{
                    "method": "uncertainty", "budget_id": "1B0",
                    "cost_mode": "non_oracle_calibrated", "information_weight_mode": "equal",
                    "variant_id": "non_oracle_calibrated__equal",
                    "config_path": str(original_config), "output_dir": str(output_dir),
                }],
            })
            tokens = root / "tokens.jsonl"
            write_jsonl(tokens, [
                {
                    "pair_id": "p1", "judge_id": judge, "order": order, "input_tokens": 10,
                    "model": collection["judges"][judge]["model"],
                    "model_revision": collection["judges"][judge]["revision"],
                }
                for judge in ("cheap", "strong") for order in ("AB", "BA")
            ])
            token_manifest = root / "tokens_manifest.json"
            write_json(token_manifest, {
                "schema_version": 1, "status": "completed",
                "output_path": str(tokens.resolve()), "output_sha256": sha256_file(tokens),
                "pairs_sha256": sha256_file(pairs),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "tokenizers": {
                    judge: {
                        "model": collection["judges"][judge]["model"],
                        "revision": collection["judges"][judge]["revision"],
                    }
                    for judge in ("cheap", "strong")
                },
                "row_count": 4,
            })
            offline_model = root / "offline_model.json"
            write_json(offline_model, {"fixture": "offline-only"})
            original.update({
                "cost_model_path": str(offline_model),
                "cost_model_sha256": sha256_file(offline_model),
                **online_lineage(tokens, token_manifest, cost_model),
            })
            write_json(original_config, original)
            prepared = read_json(manifest)
            prepared["runs"][0].update(online_lineage(tokens, token_manifest, cost_model))
            write_json(manifest, prepared)
            engine_configs = []

            class FakeEngine:
                def __init__(self, config):
                    engine_configs.append(config)

                def load_judge(self, judge_id, judge_config):
                    return {
                        "judge_id": judge_id, "seconds": 0.01, "cost": 0.0,
                        "cost_unit": "gpu_hour", "model": judge_config["model"],
                        "model_revision": judge_config["revision"],
                    }

                def generate(self, pair, judge_id, judge_config, order, sampling_seed):
                    return {
                        "raw_response": '{"answer": "A"}', "input_tokens": 10,
                        "output_tokens": 2, "latency_seconds": 0.001, "cost": 0.01,
                        "cost_unit": "gpu_hour", "model": judge_config["model"],
                        "model_revision": judge_config["revision"],
                        "sampling_params": {"seed": sampling_seed},
                    }

            argv = [
                "run_development_allocations.py", "--root", str(root),
                "--execution-mode", "online", "--allow-online-development",
                "--input-tokens", str(tokens), "--input-tokens-manifest", str(token_manifest),
                "--only", "uncertainty",
                "--budget-id", "1B0", "--cost-mode", "non_oracle_calibrated",
                "--information-weight-mode", "equal",
            ]
            with patch("budgeted_pref.online_allocation.VLLMOnlineJudgeEngine", FakeEngine), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                MODULE.main()
            frozen_path = output_dir / "online/online_execution_config.json"
            frozen = read_json(frozen_path)
            self.assertEqual(frozen["task"], collection["task"])
            self.assertEqual(frozen["seed"], collection["seed"])
            self.assertEqual(frozen["sampling"], collection["sampling"])
            self.assertEqual(frozen["max_model_len"], collection["max_model_len"])
            self.assertEqual(frozen["gpu_memory_utilization"], collection["gpu_memory_utilization"])
            self.assertEqual(frozen["chat_template_kwargs"], collection["chat_template_kwargs"])
            for judge in ("cheap", "strong"):
                for field in ("model", "revision", "tensor_parallel_size"):
                    self.assertEqual(frozen["judges"][judge][field], collection["judges"][judge][field])
            self.assertEqual(frozen["vote_collection_config_sha256"], sha256_file(collection_config))
            self.assertEqual(frozen["input_tokens_manifest_path"], str(token_manifest.resolve()))
            self.assertEqual(frozen["input_tokens_manifest_sha256"], sha256_file(token_manifest))
            self.assertNotIn("votes_path", frozen)
            self.assertNotIn("collection_manifest_path", frozen)
            self.assertEqual(engine_configs, [frozen])
            summary = read_json(output_dir / "online/allocation_summary.json")
            self.assertEqual(summary["status"], "completed_online")
            self.assertEqual(summary["revealed_vote_count"], 1)
            self.assertEqual(summary["cost_ledger"]["run_metadata"]["seed"], 29)


    def test_improvement_diagnostic_does_not_gate_primary_shortlist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment_id = "development512_improvement1"
            allocation_dir = root / "artifacts/g1/allocations" / experiment_id
            runs = []
            for method, role in (
                ("strong_posterior_update_risk", "primary_development_screening"),
                ("strong_static_update_risk", "offline_diagnostic_only"),
            ):
                config_path = root / f"{method}_config.json"
                output_dir = allocation_dir / method
                run = {
                    "method": method, "budget_id": "1B0",
                    "cost_mode": "non_oracle_calibrated", "information_weight_mode": "equal",
                    "variant_id": "non_oracle_calibrated__equal", "screening_role": role,
                    "experiment_id": experiment_id,
                    "config_path": str(config_path), "output_dir": str(output_dir),
                }
                run["run_id"] = generated_allocation_run_id(run)
                write_json(config_path, {
                    "method": method, "budget_id": "1B0", "run_id": run["run_id"],
                })
                runs.append(run)
            write_json(allocation_dir / "generated_configs.json", {
                "status": "prepared_offline_replay", "experiment_id": experiment_id, "runs": runs,
            })
            fake_run, fake_audit = self._offline_fakes()
            report_path = allocation_dir / "offline_allocation_validation.json"
            for method in ("strong_posterior_update_risk", "strong_static_update_risk"):
                argv = [
                    "run_development_allocations.py", "--root", str(root),
                    "--experiment-id", experiment_id, "--only", method,
                ]
                with patch.object(MODULE, "run_allocation", fake_run), patch.object(
                    MODULE, "audit_offline_actions", fake_audit,
                ), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                    MODULE.main()
                report = read_json(report_path)
                self.assertEqual(report["shortlist_validation_status"], "validated")
                self.assertEqual(report["expected_run_count"], 1)
                self.assertEqual(report["completed_run_count"], 1)
                self.assertEqual(len(report["expected_diagnostic_run_ids"]), 1)
                self.assertTrue(all(
                    "strong_static_update_risk" not in run_id for run_id in report["expected_run_ids"]
                ))
                if method == "strong_posterior_update_risk":
                    self.assertEqual(report["completed_diagnostic_run_ids"], [])
                    self.assertEqual(len(report["missing_diagnostic_run_ids"]), 1)
                else:
                    self.assertEqual(report["completed_diagnostic_run_ids"], report["expected_diagnostic_run_ids"])
                    self.assertEqual(report["missing_diagnostic_run_ids"], [])

    def test_improvement2_six_primary_runs_gate_shortlist_without_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment_id = "development512_improvement2"
            allocation_dir = root / "artifacts/g1/allocations" / experiment_id
            runs = []
            for budget_id in ("0.5B0", "1B0"):
                for method in (
                    "posterior_first_random_second_cap2", "random_strong_cap2", "random_strong_vote",
                ):
                    config_path = root / f"{budget_id}_{method}_config.json"
                    output_dir = allocation_dir / budget_id / method
                    run = {
                        "method": method, "budget_id": budget_id,
                        "cost_mode": "non_oracle_calibrated", "information_weight_mode": "equal",
                        "variant_id": "non_oracle_calibrated__equal",
                        "screening_role": "primary_development_screening",
                        "experiment_id": experiment_id,
                        "config_path": str(config_path), "output_dir": str(output_dir),
                    }
                    run["run_id"] = generated_allocation_run_id(run)
                    write_json(config_path, {
                        "method": method, "budget_id": budget_id, "run_id": run["run_id"],
                    })
                    runs.append(run)
            write_json(allocation_dir / "generated_configs.json", {
                "status": "prepared_offline_replay", "experiment_id": experiment_id, "runs": runs,
            })
            fake_run, fake_audit = self._offline_fakes()
            argv = [
                "run_development_allocations.py", "--root", str(root),
                "--experiment-id", experiment_id,
            ]
            with patch.object(MODULE, "run_allocation", wraps=fake_run) as run_mock, patch.object(
                MODULE, "audit_offline_actions", fake_audit,
            ), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                MODULE.main()
            report = read_json(allocation_dir / "offline_allocation_validation.json")
            self.assertEqual(run_mock.call_count, 6)
            self.assertEqual(report["shortlist_validation_status"], "validated")
            self.assertEqual(report["expected_run_count"], 6)
            self.assertEqual(report["completed_run_count"], 6)
            self.assertEqual(report["missing_run_count"], 0)
            self.assertEqual(len(report["invocation_completed_run_ids"]), 6)
            self.assertEqual(report["expected_diagnostic_run_ids"], [])
            self.assertEqual(report["completed_diagnostic_run_ids"], [])
            self.assertTrue(all(experiment_id in run_id for run_id in report["expected_run_ids"]))
            self.assertFalse(any("static" in run_id for run_id in report["expected_run_ids"]))

    def _write_offline_manifest(self, root, methods, cost_model_sha256=None):
        runs = []
        for method in methods:
            config_path = root / f"{method}_config.json"
            output_dir = root / method
            config = {"method": method, "budget_id": "1B0"}
            if cost_model_sha256 is not None:
                config["cost_model_sha256"] = cost_model_sha256
            write_json(config_path, config)
            run = {
                "method": method, "budget_id": "1B0",
                "cost_mode": "non_oracle_calibrated", "information_weight_mode": "equal",
                "variant_id": "non_oracle_calibrated__equal",
                "config_path": str(config_path), "output_dir": str(output_dir),
            }
            if cost_model_sha256 is not None:
                run["cost_model_sha256"] = cost_model_sha256
            runs.append(run)
        write_json(root / "artifacts/g1/allocations/development512/generated_configs.json", {
            "status": "prepared_offline_replay", "runs": runs,
        })
        return runs

    def _offline_fakes(self, summary_statuses=None, audit_statuses=None):
        summary_statuses = summary_statuses or {}
        audit_statuses = audit_statuses or {}

        def fake_run(config_path, output_dir):
            config = read_json(config_path)
            output_dir = Path(output_dir)
            write_jsonl(output_dir / "labels.jsonl", [])
            write_jsonl(output_dir / "allocation_trace.jsonl", [])
            summary = {
                "method": config["method"],
                "status": summary_statuses.get(config["method"], "completed_offline_replay"),
                "spent": 0.1, "revealed_vote_count": 1,
            }
            write_json(output_dir / "allocation_summary.json", summary)
            return summary

        def fake_audit(config_path, summary_path, trace_path):
            method = read_json(config_path)["method"]
            return {"status": audit_statuses.get(method, "passed"), "method": method}

        return fake_run, fake_audit

    def _offline_argv(self, root, method):
        return [
            "run_development_allocations.py", "--root", str(root), "--only", method,
        ]

    def test_empty_selection_fails_and_replaces_stale_success_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_offline_manifest(root, ["uncertainty"])
            report_path = root / "artifacts/g1/allocations/development512/offline_allocation_validation.json"
            write_json(report_path, {
                "status": "completed_offline_action_validated", "execution_mode": "offline_replay",
                "runs": [],
            })
            fake_run, fake_audit = self._offline_fakes()
            with patch.object(MODULE, "run_allocation") as run_mock, patch.object(
                MODULE, "audit_offline_actions", fake_audit,
            ), patch.object(sys, "argv", self._offline_argv(root, "missing")), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "No prepared allocation runs matched"):
                    MODULE.main()
            self.assertEqual(run_mock.call_count, 0)
            report = read_json(report_path)
            self.assertEqual(report["invocation_status"], "failed")
            self.assertNotEqual(report["status"], "completed_offline_action_validated")
            self.assertNotEqual(report["shortlist_validation_status"], "validated")

    def test_cost_model_hash_separates_run_ids_and_ignores_legacy_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_run, fake_audit = self._offline_fakes()
            report_path = root / "artifacts/g1/allocations/development512/offline_allocation_validation.json"
            reports = []

            def execute(cost_model_sha256):
                self._write_offline_manifest(
                    root, ["uncertainty"], cost_model_sha256=cost_model_sha256,
                )
                with patch.object(MODULE, "run_allocation", fake_run), patch.object(
                    MODULE, "audit_offline_actions", fake_audit,
                ), patch.object(
                    sys, "argv", self._offline_argv(root, "uncertainty"),
                ), redirect_stdout(io.StringIO()):
                    MODULE.main()
                reports.append(read_json(report_path))

            execute(None)
            legacy_id = reports[0]["expected_run_ids"][0]
            execute("a" * 64)
            first_cost_id = reports[1]["expected_run_ids"][0]
            execute("b" * 64)
            second_cost_id = reports[2]["expected_run_ids"][0]

            self.assertEqual(legacy_id, "offline_replay-1B0-non_oracle_calibrated__equal-uncertainty")
            self.assertNotEqual(first_cost_id, second_cost_id)
            self.assertTrue(first_cost_id.endswith("-costmodel-aaaaaaaaaaaaaaaa"))
            self.assertTrue(second_cost_id.endswith("-costmodel-bbbbbbbbbbbbbbbb"))
            self.assertEqual(reports[1]["ignored_lineage_run_ids"], [legacy_id])
            self.assertEqual(reports[2]["ignored_lineage_run_ids"], [first_cost_id])
            for index, cost_model_sha256 in ((1, "a" * 64), (2, "b" * 64)):
                self.assertEqual(len(reports[index]["runs"]), 1)
                self.assertEqual(reports[index]["completed_run_count"], 1)
                self.assertEqual(
                    reports[index]["runs"][0]["cost_model_sha256"], cost_model_sha256,
                )

    def test_consecutive_single_runs_merge_until_shortlist_is_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = self._write_offline_manifest(root, ["uncertainty", "update_risk"])
            expected_ids = [
                f"offline_replay-1B0-non_oracle_calibrated__equal-{run['method']}" for run in runs
            ]
            fake_run, fake_audit = self._offline_fakes()
            report_path = root / "artifacts/g1/allocations/development512/offline_allocation_validation.json"
            for index, method in enumerate(("uncertainty", "update_risk")):
                with patch.object(MODULE, "run_allocation", fake_run), patch.object(
                    MODULE, "audit_offline_actions", fake_audit,
                ), patch.object(sys, "argv", self._offline_argv(root, method)), redirect_stdout(io.StringIO()):
                    MODULE.main()
                report = read_json(report_path)
                self.assertEqual(report["invocation_status"], "completed")
                self.assertEqual(report["expected_run_ids"], sorted(expected_ids))
                self.assertEqual(report["completed_run_ids"], sorted(expected_ids[:index + 1]))
                self.assertEqual(report["missing_run_ids"], sorted(expected_ids[index + 1:]))
                self.assertEqual(len(report["runs"]), index + 1)
                if index == 0:
                    self.assertEqual(report["shortlist_validation_status"], "incomplete")
                    self.assertEqual(report["status"], "completed_offline_action_not_validated")
                else:
                    self.assertEqual(report["shortlist_validation_status"], "validated")
                    self.assertEqual(report["status"], "completed_offline_action_validated")

    def test_partial_offline_audit_failure_preserves_history_but_never_validates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_offline_manifest(root, ["uncertainty", "update_risk"])
            fake_run, fake_audit = self._offline_fakes(audit_statuses={"update_risk": "failed"})
            with patch.object(MODULE, "run_allocation", fake_run), patch.object(
                MODULE, "audit_offline_actions", fake_audit,
            ), patch.object(sys, "argv", self._offline_argv(root, "uncertainty")), redirect_stdout(io.StringIO()):
                MODULE.main()
            with patch.object(MODULE, "run_allocation", fake_run), patch.object(
                MODULE, "audit_offline_actions", fake_audit,
            ), patch.object(sys, "argv", self._offline_argv(root, "update_risk")), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "action audit did not pass"):
                    MODULE.main()
            report = read_json(root / "artifacts/g1/allocations/development512/offline_allocation_validation.json")
            self.assertEqual(report["invocation_status"], "failed")
            self.assertEqual(report["shortlist_validation_status"], "failed")
            self.assertEqual(report["status"], "failed_offline_action_validation")
            self.assertEqual(report["completed_run_count"], 1)
            self.assertEqual(report["missing_run_ids"], [])
            self.assertEqual(len(report["failed_run_ids"]), 1)
            self.assertEqual(len(report["runs"]), 2)

    def test_offline_summary_and_audit_success_are_both_required(self):
        for case, summary_statuses, audit_statuses, message in (
            ("summary", {"uncertainty": "failed_realized_budget_overrun"}, {}, "did not complete successfully"),
            ("audit", {}, {"uncertainty": "failed"}, "action audit did not pass"),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self._write_offline_manifest(root, ["uncertainty"])
                fake_run, fake_audit = self._offline_fakes(summary_statuses, audit_statuses)
                with patch.object(MODULE, "run_allocation", fake_run), patch.object(
                    MODULE, "audit_offline_actions", fake_audit,
                ), patch.object(sys, "argv", self._offline_argv(root, "uncertainty")), redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, message):
                        MODULE.main()
                report = read_json(root / "artifacts/g1/allocations/development512/offline_allocation_validation.json")
                self.assertEqual(report["invocation_status"], "failed")
                self.assertNotEqual(report["shortlist_validation_status"], "validated")
                self.assertEqual(report["completed_run_ids"], [])


if __name__ == "__main__":
    unittest.main()
