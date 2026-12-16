import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.allocation_evaluation import (
    IMPROVEMENT2_SELECTION_RULE, IMPROVEMENT_SELECTION_RULE, generated_allocation_run_id,
)
from budgeted_pref.deployment_cost_model import INFORMATION_WEIGHT_MODE
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from online_cost_fixtures import make_online_cost_fixture
from test_deployment_cost_model import make_vote, write_pairs


class PrepareDevelopmentAllocationTests(unittest.TestCase):
    def test_generates_frozen_cost_and_weight_variants_without_running_allocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "artifacts/prepared/g1/helpsteer3_development512/canonical_pairs.jsonl"
            collection = root / "artifacts/vote_collection/helpsteer3_development512"
            votes_path = collection / "votes.jsonl"
            write_pairs(prepared, ("p1", "p2"))
            write_jsonl(votes_path, [
                make_vote(
                    pair, judge, index, "A" if pair == "p1" or index % 2 == 0 else "B",
                    cost=1.644032307277867 / 16 if judge == "cheap" else 1.0,
                )
                for pair in ("p1", "p2") for judge in ("cheap", "strong")
                for index in range(8)
            ])
            write_json(collection / "collection_manifest.json", {
                "status": "completed", "valid_panel_ready": True,
            })
            collection_config = collection / "collection_config.json"
            write_json(collection_config, {
                "task": "helpfulness", "pairs_path": str(prepared), "seed": 13,
                "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 64},
                "max_model_len": 4096, "gpu_memory_utilization": 0.85,
                "chat_template_kwargs": {"enable_thinking": False},
                "judges": {
                    "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                    "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 2},
                },
            })
            calibrator = root / "artifacts/g1/calibrators/helpsteer3_history_logistic.json"
            write_json(calibrator, {
                "reference_type": "historical_human",
                "models": {"cheap": {"type": "identity"}, "strong": {"type": "identity"}},
            })
            for directory in (
                root / "artifacts/g1/sensitivity/helpsteer3_development512_seed13",
                root / "artifacts/g1/sensitivity/helpsteer3_development512_logit_seed13",
            ):
                write_jsonl(directory / "sensitivities.jsonl", [])
                write_json(directory / "sensitivity_summary.json", {})

            online_fixture = make_online_cost_fixture(root)
            calibration_votes = online_fixture["information_votes_path"]
            calibration_labels = online_fixture["information_labels_path"]
            token_path = root / "development_input_tokens.jsonl"
            engines = read_json(collection_config)["judges"]
            write_jsonl(token_path, [
                {
                    "pair_id": pair, "judge_id": judge, "order": order, "input_tokens": 10,
                    "model": engines[judge]["model"], "model_revision": engines[judge]["revision"],
                }
                for pair in ("p1", "p2") for judge in ("cheap", "strong")
                for order in ("AB", "BA")
            ])
            token_manifest = root / "development_input_tokens_manifest.json"
            write_json(token_manifest, {
                "status": "completed", "output_path": str(token_path.resolve()),
                "output_sha256": sha256_file(token_path), "pairs_sha256": sha256_file(prepared),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "tokenizers": engines, "row_count": 8,
            })

            script = Path(__file__).parents[1] / "scripts/prepare_development_allocations.py"
            argv = [
                "prepare_development_allocations.py", "--root", str(root), "--scales", "0.5",
                "--online-input-tokens", str(token_path),
                "--online-input-tokens-manifest", str(token_manifest),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name="__main__")

            manifest_path = root / "artifacts/g1/allocations/development512/generated_configs.json"
            manifest = read_json(manifest_path)
            self.assertEqual(len(manifest["runs"]), 40)
            self.assertAlmostEqual(manifest["b0_gpu_hours"], 1.6440323073)
            self.assertEqual(manifest["b0_name"], "offline_batch_amortized_normalization_budget")
            self.assertEqual(
                manifest["b0_measurement_scope"], "offline_batch_amortized_valid_cheap_votes",
            )
            self.assertFalse(manifest["formal_allocation_started"])
            self.assertEqual(manifest["primary_screening_cost_mode"], "non_oracle_calibrated")
            self.assertEqual(manifest["cost_model"]["measurement_scope"], "offline_batch_amortized")
            self.assertNotEqual(manifest["cost_model"]["path"], manifest["online_cost_model"]["path"])
            self.assertNotEqual(manifest["cost_model"]["sha256"], manifest["online_cost_model"]["sha256"])
            self.assertEqual(
                manifest["online_cost_model"]["measurement_scope"], "online_single_request_unamortized",
            )
            self.assertEqual(manifest["online_cost_model"]["batch_size"], 1)
            self.assertEqual(
                manifest["online_cost_model"]["raw_votes_sha256"],
                sha256_file(online_fixture["raw_votes_path"]),
            )
            online_model = read_json(manifest["online_cost_model"]["path"])
            cheap = online_model["judges"]["cheap"]
            expected_online_b0 = 16 * (
                cheap["intercept"] + cheap["input_token_slope"] * 10 + cheap["cost_bound_padding"]
            )
            self.assertAlmostEqual(manifest["online_b0_gpu_hours"], expected_online_b0)
            self.assertEqual(manifest["online_b0_name"], "sum_of_per_action_marginal_95pct_admission_bounds")
            self.assertFalse(manifest["online_b0_is_measured_uniform_cost"])
            self.assertFalse(manifest["online_b0_full_run_coverage_claimed"])
            self.assertIn("not end-to-end", manifest["b0_budget_scope"])
            self.assertIn("training", manifest["b0_budget_scope"])
            self.assertEqual(
                {run["cost_mode"] for run in manifest["runs"]},
                {"non_oracle_calibrated", "oracle_next_vote"},
            )
            self.assertEqual(
                {run["information_weight_mode"] for run in manifest["runs"]},
                {"equal", INFORMATION_WEIGHT_MODE},
            )
            self.assertEqual(len({run["config_path"] for run in manifest["runs"]}), 40)
            for run in manifest["runs"]:
                expected_role = (
                    "primary_development_screening"
                    if run["cost_mode"] == "non_oracle_calibrated"
                    else "offline_diagnostic_only"
                )
                self.assertEqual(run["screening_role"], expected_role)
                self.assertEqual(run["status"], "pending_allocation_not_run")
                self.assertEqual(run["allocation_actions_by_judge"], {"cheap": None, "strong": None})
                self.assertEqual(run["cost_model_sha256"], manifest["cost_model"]["sha256"])
                self.assertEqual(run["online_cost_model_sha256"], manifest["online_cost_model"]["sha256"])
                expected_run_id = (
                    f"offline_replay-{run['budget_id']}-{run['variant_id']}-{run['method']}"
                    f"-costmodel-{manifest['cost_model']['sha256'][:16]}"
                    f"-scope-offline_batch_amortized-b0fp-{run['budget_fingerprint'][:16]}"
                )
                self.assertEqual(generated_allocation_run_id(run), expected_run_id)
                self.assertEqual(generated_allocation_run_id({**run, "run_id": expected_run_id}), expected_run_id)
                online_run_id = generated_allocation_run_id(run, "online")
                self.assertNotEqual(online_run_id, expected_run_id)
                self.assertIn("-scope-online_single_request_unamortized-b0fp-", online_run_id)
                config = read_json(run["config_path"])
                self.assertEqual(config["cost_model_path"], manifest["cost_model"]["path"])
                self.assertEqual(config["online_cost_model_path"], manifest["online_cost_model"]["path"])
                self.assertEqual(config["cost_model_sha256"], manifest["cost_model"]["sha256"])
                self.assertEqual(config["online_budget"], manifest["online_b0_gpu_hours"] * 0.5)
                self.assertNotEqual(config["budget"], config["online_budget"])
                self.assertEqual(config["b0_name"], manifest["b0_name"])
                self.assertEqual(config["online_b0_name"], manifest["online_b0_name"])
                self.assertNotEqual(config["budget_fingerprint"], config["online_budget_fingerprint"])
                self.assertEqual(config["b0_measurement_scope"], manifest["b0_measurement_scope"])
                self.assertEqual(config["cost_mode"], run["cost_mode"])
                self.assertEqual(config["information_weight_mode"], run["information_weight_mode"])
                self.assertEqual(config["vote_collection_config_path"], str(collection_config))
                self.assertEqual(config["vote_collection_config_sha256"], sha256_file(collection_config))
            offline_model = read_json(manifest["cost_model"]["path"])
            self.assertEqual(offline_model["status"], "frozen")
            self.assertEqual(offline_model["measurement_scope"], "offline_batch_amortized")
            self.assertEqual(offline_model["schema_version"], 3)
            self.assertEqual(online_model["invalid_attempt_count"], 1)
            self.assertEqual(offline_model["calibration_votes_sha256"], sha256_file(calibration_votes))
            self.assertEqual(online_model["information_weights"]["labels_sha256"], sha256_file(calibration_labels))
            self.assertFalse(list((root / "artifacts/g1/allocations/development512").glob("**/allocation_summary.json")))

            changed_votes = list(read_jsonl(votes_path))
            next(row for row in changed_votes if row["judge_id"] == "cheap")["cost"] += 0.01
            write_jsonl(votes_path, changed_votes)
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "does not match the frozen"):
                    runpy.run_path(str(script), run_name="__main__")


    def test_improvement_experiment_has_independent_eight_run_lineage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "artifacts/prepared/g1/helpsteer3_development512/canonical_pairs.jsonl"
            collection = root / "artifacts/vote_collection/helpsteer3_development512"
            votes_path = collection / "votes.jsonl"
            write_pairs(prepared, ("p1", "p2"))
            write_jsonl(votes_path, [
                make_vote(
                    pair, judge, index, "A" if pair == "p1" or index % 2 == 0 else "B",
                    cost=1.644032307277867 / 16 if judge == "cheap" else 1.0,
                )
                for pair in ("p1", "p2") for judge in ("cheap", "strong")
                for index in range(8)
            ])
            write_json(collection / "collection_manifest.json", {
                "status": "completed", "valid_panel_ready": True,
            })
            collection_config = collection / "collection_config.json"
            write_json(collection_config, {
                "task": "helpfulness", "pairs_path": str(prepared), "seed": 13,
                "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 64},
                "max_model_len": 4096, "gpu_memory_utilization": 0.85,
                "chat_template_kwargs": {"enable_thinking": False},
                "judges": {
                    "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                    "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 2},
                },
            })
            write_json(root / "artifacts/g1/calibrators/helpsteer3_history_logistic.json", {
                "reference_type": "historical_human",
                "models": {"cheap": {"type": "identity"}, "strong": {"type": "identity"}},
            })
            for directory in (
                root / "artifacts/g1/sensitivity/helpsteer3_development512_seed13",
                root / "artifacts/g1/sensitivity/helpsteer3_development512_logit_seed13",
            ):
                write_jsonl(directory / "sensitivities.jsonl", [])
                write_json(directory / "sensitivity_summary.json", {})
            online_fixture = make_online_cost_fixture(root)
            token_path = root / "development_input_tokens.jsonl"
            engines = read_json(collection_config)["judges"]
            write_jsonl(token_path, [
                {
                    "pair_id": pair, "judge_id": judge, "order": order, "input_tokens": 10,
                    "model": engines[judge]["model"], "model_revision": engines[judge]["revision"],
                }
                for pair in ("p1", "p2") for judge in ("cheap", "strong")
                for order in ("AB", "BA")
            ])
            token_manifest = root / "development_input_tokens_manifest.json"
            write_json(token_manifest, {
                "status": "completed", "output_path": str(token_path.resolve()),
                "output_sha256": sha256_file(token_path), "pairs_sha256": sha256_file(prepared),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "tokenizers": engines, "row_count": 8,
            })
            script = Path(__file__).parents[1] / "scripts/prepare_development_allocations.py"
            argv = [
                "prepare_development_allocations.py", "--root", str(root),
                "--experiment-id", "development512_improvement1",
                "--online-input-tokens", str(token_path),
                "--online-input-tokens-manifest", str(token_manifest),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name="__main__")

            allocation_dir = root / "artifacts/g1/allocations/development512_improvement1"
            manifest = read_json(allocation_dir / "generated_configs.json")
            self.assertEqual(len(manifest["runs"]), 8)
            self.assertEqual(manifest["experiment_id"], "development512_improvement1")
            self.assertEqual(manifest["selection_rule"], IMPROVEMENT_SELECTION_RULE)
            self.assertEqual(manifest["candidate_methods"], [
                "strong_posterior_update_risk", "random_strong_cap2",
            ])
            primary = [
                run for run in manifest["runs"]
                if run["screening_role"] == "primary_development_screening"
            ]
            diagnostic = [
                run for run in manifest["runs"]
                if run["screening_role"] == "offline_diagnostic_only"
            ]
            self.assertEqual(len(primary), 6)
            self.assertEqual(len(diagnostic), 2)
            self.assertEqual({run["method"] for run in diagnostic}, {"strong_static_update_risk"})
            expected_order = [
                "strong_posterior_update_risk", "random_strong_cap2",
                "random_strong_vote", "strong_static_update_risk",
            ]
            for budget in ("0.5B0", "1B0"):
                self.assertEqual([
                    run["method"] for run in manifest["runs"] if run["budget_id"] == budget
                ], expected_order)
            for run in manifest["runs"]:
                config = read_json(run["config_path"])
                self.assertIn("development512_improvement1", run["config_path"])
                self.assertIn("development512_improvement1", run["output_dir"])
                self.assertEqual(config["experiment_id"], "development512_improvement1")
                self.assertEqual(config["run_id"], run["run_id"])
                self.assertEqual(generated_allocation_run_id(run), run["run_id"])
                self.assertIn("-experiment-development512_improvement1-costmodel-", run["run_id"])
                self.assertEqual(config["initial_votes_per_pair"], 2)
                self.assertEqual(config["beta_prior"], 1.0)
                self.assertEqual(config["information_weight_mode"], "equal")
                self.assertEqual(config["strong_judge"], "strong")
                if run["method"] in {"strong_posterior_update_risk", "strong_static_update_risk"}:
                    self.assertEqual(config["projection_dim"], 128)
                    self.assertEqual(config["projection_seed"], 101)
                if run["method"] in {"random_strong_vote", "random_strong_cap2"}:
                    self.assertEqual(config["random_seed"], 13)
                if run["method"] == "random_strong_cap2":
                    self.assertEqual(config["max_allocation_strong_votes_per_pair"], 2)
            self.assertFalse((root / "artifacts/g1/allocations/development512").exists())
            self.assertFalse(list(allocation_dir.glob("**/allocation_summary.json")))
            self.assertTrue(online_fixture["raw_votes_path"].is_file())

    def test_improvement2_has_six_primary_runs_and_no_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "artifacts/prepared/g1/helpsteer3_development512/canonical_pairs.jsonl"
            collection = root / "artifacts/vote_collection/helpsteer3_development512"
            votes_path = collection / "votes.jsonl"
            write_pairs(prepared, ("p1", "p2"))
            write_jsonl(votes_path, [
                make_vote(
                    pair, judge, index, "A" if pair == "p1" or index % 2 == 0 else "B",
                    cost=1.644032307277867 / 16 if judge == "cheap" else 1.0,
                )
                for pair in ("p1", "p2") for judge in ("cheap", "strong")
                for index in range(8)
            ])
            write_json(collection / "collection_manifest.json", {
                "status": "completed", "valid_panel_ready": True,
            })
            collection_config = collection / "collection_config.json"
            write_json(collection_config, {
                "task": "helpfulness", "pairs_path": str(prepared), "seed": 13,
                "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 64},
                "max_model_len": 4096, "gpu_memory_utilization": 0.85,
                "chat_template_kwargs": {"enable_thinking": False},
                "judges": {
                    "cheap": {"model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1},
                    "strong": {"model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 2},
                },
            })
            write_json(root / "artifacts/g1/calibrators/helpsteer3_history_logistic.json", {
                "reference_type": "historical_human",
                "models": {"cheap": {"type": "identity"}, "strong": {"type": "identity"}},
            })
            for directory in (
                root / "artifacts/g1/sensitivity/helpsteer3_development512_seed13",
                root / "artifacts/g1/sensitivity/helpsteer3_development512_logit_seed13",
            ):
                write_jsonl(directory / "sensitivities.jsonl", [])
                write_json(directory / "sensitivity_summary.json", {})
            online_fixture = make_online_cost_fixture(root)
            token_path = root / "development_input_tokens.jsonl"
            engines = read_json(collection_config)["judges"]
            write_jsonl(token_path, [
                {
                    "pair_id": pair, "judge_id": judge, "order": order, "input_tokens": 10,
                    "model": engines[judge]["model"], "model_revision": engines[judge]["revision"],
                }
                for pair in ("p1", "p2") for judge in ("cheap", "strong")
                for order in ("AB", "BA")
            ])
            token_manifest = root / "development_input_tokens_manifest.json"
            write_json(token_manifest, {
                "status": "completed", "output_path": str(token_path.resolve()),
                "output_sha256": sha256_file(token_path), "pairs_sha256": sha256_file(prepared),
                "vote_collection_config_sha256": sha256_file(collection_config),
                "tokenizers": engines, "row_count": 8,
            })
            script = Path(__file__).parents[1] / "scripts/prepare_development_allocations.py"
            argv = [
                "prepare_development_allocations.py", "--root", str(root),
                "--experiment-id", "development512_improvement2",
                "--online-input-tokens", str(token_path),
                "--online-input-tokens-manifest", str(token_manifest),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name="__main__")

            experiment_id = "development512_improvement2"
            allocation_dir = root / "artifacts/g1/allocations" / experiment_id
            manifest = read_json(allocation_dir / "generated_configs.json")
            self.assertEqual(len(manifest["runs"]), 6)
            self.assertEqual(manifest["experiment_id"], experiment_id)
            self.assertEqual(manifest["selection_rule"], IMPROVEMENT2_SELECTION_RULE)
            self.assertEqual(manifest["candidate_methods"], ["posterior_first_random_second_cap2"])
            self.assertEqual(manifest["reference_methods"], ["random_strong_cap2", "random_strong_vote"])
            self.assertEqual(manifest["diagnostic_methods"], [])
            self.assertTrue(all(
                run["screening_role"] == "primary_development_screening"
                for run in manifest["runs"]
            ))
            expected_order = [
                "posterior_first_random_second_cap2", "random_strong_cap2", "random_strong_vote",
            ]
            for budget in ("0.5B0", "1B0"):
                self.assertEqual([
                    run["method"] for run in manifest["runs"] if run["budget_id"] == budget
                ], expected_order)
            for run in manifest["runs"]:
                config = read_json(run["config_path"])
                self.assertIn(experiment_id, run["config_path"])
                self.assertIn(experiment_id, run["output_dir"])
                self.assertEqual(run["cost_mode"], "non_oracle_calibrated")
                self.assertEqual(run["information_weight_mode"], "equal")
                self.assertEqual(config["experiment_id"], experiment_id)
                self.assertEqual(config["run_metadata"]["experiment_id"], experiment_id)
                self.assertEqual(config["run_id"], run["run_id"])
                self.assertEqual(generated_allocation_run_id(run), run["run_id"])
                self.assertIn(f"-experiment-{experiment_id}-costmodel-", run["run_id"])
                self.assertIn("-scope-offline_batch_amortized-b0fp-", run["run_id"])
                self.assertEqual(config["strong_judge"], "strong")
                self.assertEqual(config["random_seed"], 13)
                if run["method"] == "posterior_first_random_second_cap2":
                    self.assertEqual(config["projection_dim"], 128)
                    self.assertEqual(config["projection_seed"], 101)
                    self.assertEqual(config["max_allocation_strong_votes_per_pair"], 2)
                if run["method"] == "random_strong_cap2":
                    self.assertEqual(config["max_allocation_strong_votes_per_pair"], 2)
                self.assertNotIn("strong_static_update_risk", run["method"])
                self.assertNotIn("strong_posterior_update_risk", run["method"])
            self.assertFalse((root / "artifacts/g1/allocations/development512").exists())
            self.assertFalse((root / "artifacts/g1/allocations/development512_improvement1").exists())
            self.assertFalse(list(allocation_dir.glob("**/allocation_summary.json")))
            self.assertTrue(online_fixture["raw_votes_path"].is_file())


if __name__ == "__main__":
    unittest.main()
