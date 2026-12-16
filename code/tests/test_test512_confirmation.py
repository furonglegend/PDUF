import copy
import json
import math
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from budgeted_pref import RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD
from budgeted_pref.deployment_cost_model import (
    CONFORMAL_ATTEMPT_RULE,
    CONFORMAL_BOUND_RULE,
    CONFORMAL_BOUND_SCOPE,
    CONFORMAL_NOMINAL_COVERAGE,
    CONFORMAL_SPLIT_RULE,
    COST_MODEL_TYPE,
    OFFLINE_BATCH_MEASUREMENT_SCOPE,
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
    fit_deployment_cost_model,
)
from budgeted_pref.history_calibration import (
    CALIBRATOR_TYPE,
    HISTORY_RULE,
    TRAINING_HISTORY_RULE,
    HistoryAwareJointCalibrator,
    _training_state_specs,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from budgeted_pref.test512_confirmation import (
    TEST512_B0_NAME,
    TEST512_BUDGET_IDS,
    TEST512_CONFIRMATION_RULE,
    TEST512_EXPERIMENT_ID,
    TEST512_PRIMARY_METHODS,
    TEST512_SCREENING_ROLE,
    _comparisons_and_replication,
    _paths,
    _point_estimate_replication,
    _validate_posix_secret_path,
    _write_test512_evaluation_receipt,
    evaluate_test512_confirmation,
    initialize_test512_evaluation_receipt_key,
    prepare_test512_confirmation,
    run_test512_confirmation,
    sanitize_test512_pairs,
    validate_test512_inputs,
    validate_test512_confirmation_evidence,
    validate_test512_evaluation_receipt,
)
from budgeted_pref.test512_online import _online_paths, prepare_test512_online, run_test512_online


def pair_row(pair_id, split, index):
    return {
        "pair_id": pair_id,
        "prompt": [{"role": "user", "content": f"{split} prompt {index}"}],
        "response_a": f"{split} response A {index}",
        "response_b": f"{split} response B {index}",
    }


def vote_row(pair_id, judge, sample_index, choice, cost=1.0, input_tokens=10):
    order = "AB" if sample_index % 2 == 0 else "BA"
    displayed = choice if order == "AB" else ("B" if choice == "A" else "A")
    return {
        "vote_id": f"{pair_id}:{judge}:{sample_index}:{order}",
        "pair_id": pair_id,
        "judge_id": judge,
        "sample_index": sample_index,
        "order": order,
        "displayed_choice": displayed,
        "canonical_choice": choice,
        "raw_response": json.dumps({"answer": displayed}),
        "input_tokens": input_tokens,
        "output_tokens": 2,
        "cost": cost,
        "cost_unit": "gpu_hour",
    }


class SyntheticTokenizer:
    def __init__(self, model):
        self.model = model

    def apply_chat_template(self, messages, **kwargs):
        payload = json.dumps(messages, sort_keys=True, separators=(",", ":"))
        return list(range(len(payload) + (1 if self.model == "cheap" else 2)))


class Test512ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = _paths(self.root)
        self.test_ids = [f"test-{index:04d}" for index in range(512)]
        self.development_ids = [f"development-{index:04d}" for index in range(512)]
        self.calibration_ids = [f"calibration-{index:04d}" for index in range(1024)]
        write_jsonl(self.paths["source_test_pairs"], [
            {**pair_row(pair_id, "test", index), "human_label": index % 2}
            for index, pair_id in enumerate(self.test_ids)
        ])
        for path, ids, split in (
            (self.paths["development_pairs"], self.development_ids, "development"),
            (self.paths["calibration_pairs"], self.calibration_ids, "calibration"),
        ):
            write_jsonl(path, [pair_row(pair_id, split, index) for index, pair_id in enumerate(ids)])
        self.sanitization = sanitize_test512_pairs(self.root)

        self.engines = {
            "cheap": {
                "model": "Qwen/Qwen3-8B", "revision": "a" * 40, "tensor_parallel_size": 1,
            },
            "strong": {
                "model": "Qwen/Qwen3-32B", "revision": "b" * 40, "tensor_parallel_size": 4,
            },
        }
        self.collection_config = {
            "task": "helpfulness",
            "pairs_path": str(self.paths["source_test_pairs"].resolve()),
            "expected_pair_count": 512,
            "output_dir": str(self.paths["collection"].resolve()),
            "votes_per_pair_per_judge": 8,
            "max_attempts": 4,
            "judges": self.engines,
            "sampling": {
                "min_tokens": 10, "max_tokens": 4096, "temperature": 0.6,
                "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
            },
            "chat_template_kwargs": {"enable_thinking": True},
            "seed": 13,
            "batch_size": 16,
            "max_model_len": 12288,
            "gpu_memory_utilization": 0.85,
        }
        write_json(self.paths["collection_config"], self.collection_config)
        write_json(self.paths["source_collection_config"], self.collection_config)
        self.signature = stable_id("vote_collection", {
            "config": self.collection_config,
            "pairs_sha256": sha256_file(self.paths["source_test_pairs"]),
        }, length=64)
        self.cheap_costs = {
            pair_id: 0.001 + (index % 3) * 0.0001
            for index, pair_id in enumerate(self.test_ids)
        }
        votes = []
        for pair_index, pair_id in enumerate(self.test_ids):
            preferred = "A" if pair_index % 2 == 0 else "B"
            for judge in ("cheap", "strong"):
                for sample_index in range(8):
                    choice = preferred
                    if judge == "cheap" and sample_index in {1, 2}:
                        choice = "B" if preferred == "A" else "A"
                    vote = vote_row(
                        pair_id, judge, sample_index, choice,
                        cost=self.cheap_costs[pair_id] if judge == "cheap" else 0.01,
                    )
                    vote.update({
                        "valid": True,
                        "model": self.engines[judge]["model"],
                        "model_revision": self.engines[judge]["revision"],
                        "gpu_count": self.engines[judge]["tensor_parallel_size"],
                        "collection_signature": self.signature,
                        "run_id": "synthetic-test512-collection",
                    })
                    votes.append(vote)
        write_jsonl(self.paths["votes"], votes)
        self.expected_b0 = math.fsum(
            self.cheap_costs[pair_id] for pair_id in self.test_ids for _ in range(8)
        )
        total_cost = math.fsum(float(vote["cost"]) for vote in votes)
        self.collection_manifest = {
            "schema_version": 1,
            "status": "completed",
            "collection_signature": self.signature,
            "task": "helpfulness",
            "pairs_path": str(self.paths["source_test_pairs"].resolve()),
            "pairs_sha256": sha256_file(self.paths["source_test_pairs"]),
            "pair_count": 512,
            "planned_vote_count": 8192,
            "planned_distinct_vote_count": 8192,
            "raw_vote_count": 8192,
            "raw_attempt_count": 8192,
            "valid_vote_count": 8192,
            "valid_attempt_count": 8192,
            "invalid_vote_count": 0,
            "invalid_attempt_count": 0,
            "valid_all_groups_balanced": True,
            "valid_panel_ready": True,
            "max_attempts": 4,
            "votes_per_pair_per_judge": 8,
            "judges": self.engines,
            "sampling": self.collection_config["sampling"],
            "chat_template_kwargs": self.collection_config["chat_template_kwargs"],
            "cost_unit": "gpu_hour",
            "measured_valid_generation_gpu_hours": total_cost,
            "measured_invalid_generation_gpu_hours": 0.0,
            "measured_generation_gpu_hours": total_cost,
            "measured_model_load_gpu_hours": 0.0,
            "measured_total_gpu_hours": total_cost,
            "outputs": {
                "valid_votes": {
                    "path": str(self.paths["votes"].resolve()),
                    "sha256": sha256_file(self.paths["votes"]),
                },
            },
        }
        write_json(self.paths["collection_manifest"], self.collection_manifest)

        calibration_votes = [
            vote_row(
                pair_id, judge, sample_index, "A" if index % 2 == 0 else "B",
                cost=0.001 if judge == "cheap" else 0.01,
            )
            for index, pair_id in enumerate(self.calibration_ids[:40])
            for judge in ("cheap", "strong") for sample_index in range(2)
        ]
        write_jsonl(self.paths["calibration_votes"], calibration_votes)
        fit_deployment_cost_model(self.paths["calibration_votes"], self.paths["cost_model"])
        self.cost_model_sha256 = sha256_file(self.paths["cost_model"])

        history = {
            "rule": HISTORY_RULE,
            "judges": ["cheap", "strong"],
            "vote_counts": [2, 4, 8],
            "training_coverage_rule": TRAINING_HISTORY_RULE,
            "training_state_count": 80,
            "training_states_per_pair": 80,
        }
        joint_model = HistoryAwareJointCalibrator(
            [0.0] * 11, _training_state_specs(), history,
        )
        write_jsonl(self.paths["calibration_labels"], [
            {"pair_id": pair_id, "human_label": index % 2}
            for index, pair_id in enumerate(self.calibration_ids)
        ])
        write_json(self.paths["calibrator"], {
            "schema_version": 2,
            "calibrator_type": CALIBRATOR_TYPE,
            "reference_type": "historical_human",
            "joint_model": joint_model.to_dict(),
            "fit_split": "calibration",
            "training_pair_ids": sorted(self.calibration_ids),
            "votes_sha256": sha256_file(self.paths["calibration_votes"]),
            "labels_sha256": sha256_file(self.paths["calibration_labels"]),
        })
        self.calibrator_sha256 = sha256_file(self.paths["calibrator"])
        write_jsonl(self.paths["test_labels"], [
            {"pair_id": pair_id, "human_label": index % 2}
            for index, pair_id in enumerate(self.test_ids)
        ])
        self.old_experiment_marker = (
            self.root / "artifacts/g1/allocations/development512_improvement2/do_not_touch.json"
        )
        write_json(self.old_experiment_marker, {"unchanged": True})

    def tearDown(self):
        self.temporary.cleanup()

    def test_rebuild_collection_config_takes_precedence_when_present(self):
        rebuild_config = (
            self.root / "code/configs/rebuild/collect_votes.helpsteer3.test512.server.json"
        )
        write_json(rebuild_config, self.collection_config)
        self.assertEqual(_paths(self.root)["source_collection_config"], rebuild_config)

    def test_canonical_collection_config_remains_valid_when_rebuild_coexists(self):
        rebuild_config = (
            self.root / "code/configs/rebuild/collect_votes.helpsteer3.test512.server.json"
        )
        write_json(rebuild_config, {**self.collection_config, "seed": 37})
        self.assertEqual(
            _paths(self.root)["source_collection_config"],
            self.paths["source_collection_config"],
        )

    def test_complete_final_calibration_pair_takes_precedence(self):
        final_votes = self.paths["calibration_final_votes"]
        final_manifest = self.paths["calibration_final_manifest"]
        write_jsonl(final_votes, [])
        write_json(final_manifest, {"status": "completed"})
        self.assertEqual(_paths(self.root)["calibration_votes"], final_votes)

    def test_partial_final_calibration_outputs_fall_back_to_original_votes(self):
        original_votes = self.paths["calibration_votes"]
        final_votes = self.paths["calibration_final_votes"]
        final_manifest = self.paths["calibration_final_manifest"]
        for present in ("votes", "manifest"):
            with self.subTest(present=present):
                final_votes.unlink(missing_ok=True)
                final_manifest.unlink(missing_ok=True)
                if present == "votes":
                    write_jsonl(final_votes, [])
                else:
                    write_json(final_manifest, {"status": "completed"})
                self.assertEqual(_paths(self.root)["calibration_votes"], original_votes)

    def test_calibrator_requires_current_final_vote_label_hashes_and_pair_ids(self):
        baseline = read_json(self.paths["calibrator"])
        cases = (
            ("votes_sha256", "0" * 64, "votes hash does not match final"),
            ("labels_sha256", "0" * 64, "labels hash does not match replacement"),
            ("training_pair_ids", sorted(self.calibration_ids[:-1]), "fitted on calibration1024"),
        )
        for field, value, message in cases:
            with self.subTest(field=field):
                changed = copy.deepcopy(baseline)
                changed[field] = value
                write_json(self.paths["calibrator"], changed)
                with self.assertRaisesRegex(ValueError, message):
                    validate_test512_inputs(self.root)
                write_json(self.paths["calibrator"], baseline)
        validated = validate_test512_inputs(self.root)
        self.assertEqual(
            validated["calibrator"]["votes_sha256"],
            sha256_file(self.paths["calibration_votes"]),
        )
        self.assertEqual(
            validated["calibrator"]["labels_sha256"],
            sha256_file(self.paths["calibration_labels"]),
        )

    def refresh_collection_after_vote_change(self):
        votes = list(read_jsonl(self.paths["votes"]))
        total = math.fsum(float(vote["cost"]) for vote in votes)
        self.collection_manifest["measured_valid_generation_gpu_hours"] = total
        self.collection_manifest["measured_generation_gpu_hours"] = total
        self.collection_manifest["measured_total_gpu_hours"] = total
        self.collection_manifest["outputs"]["valid_votes"]["sha256"] = sha256_file(self.paths["votes"])
        write_json(self.paths["collection_manifest"], self.collection_manifest)

    def prepare_online_gate_fixture(self):
        """Add synthetic online prerequisites without running an online engine."""
        online_paths = _online_paths(self.root)
        conformal = {
            "rule": CONFORMAL_BOUND_RULE,
            "split_rule": CONFORMAL_SPLIT_RULE,
            "attempt_selection_rule": CONFORMAL_ATTEMPT_RULE,
            "nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
            "bound_scope": CONFORMAL_BOUND_SCOPE,
        }
        write_json(online_paths["cost_model"], {
            "schema_version": 3,
            "status": "frozen",
            "fit_split": "calibration",
            "model_type": COST_MODEL_TYPE,
            "cost_unit": "gpu_hour",
            "measurement_scope": ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
            "batch_size": 1,
            "calibration_votes_sha256": "synthetic-calibration-only",
            "cost_bound_rule": CONFORMAL_BOUND_RULE,
            "cost_bound_scope": CONFORMAL_BOUND_SCOPE,
            "cost_bound_nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
            "judges": {
                "cheap": {
                    "intercept": 0.001, "input_token_slope": 0.00001,
                    "cost_bound_padding": 0.0002, "conformal": conformal,
                },
                "strong": {
                    "intercept": 0.002, "input_token_slope": 0.00002,
                    "cost_bound_padding": 0.0003, "conformal": conformal,
                },
            },
            "development_tuning_allowed": False,
        })
        return prepare_test512_online(
            self.root, tokenizer_factory=lambda model, revision: SyntheticTokenizer(model),
        )

    def test_sanitizer_removes_only_human_label_and_is_idempotent(self):
        source = list(read_jsonl(self.paths["source_test_pairs"]))
        unlabeled = list(read_jsonl(self.paths["test_pairs"]))
        expected = [
            {key: value for key, value in row.items() if key != "human_label"}
            for row in source
        ]
        self.assertEqual(unlabeled, expected)
        self.assertTrue(all("human_label" in row for row in source))
        self.assertTrue(all("human_label" not in row for row in unlabeled))
        manifest = read_json(self.paths["sanitization_manifest"])
        self.assertEqual(manifest["row_count"], 512)
        self.assertEqual(manifest["removed_human_label_count"], 512)
        self.assertEqual(manifest["removed_fields"], ["human_label"])
        self.assertEqual(manifest["source_pairs_sha256"], sha256_file(self.paths["source_test_pairs"]))
        self.assertEqual(manifest["output_pairs_sha256"], sha256_file(self.paths["test_pairs"]))
        self.assertEqual(len(manifest["output_canonical_content_sha256"]), 64)
        self.assertFalse(manifest["historical_human_labels_read"])
        self.assertFalse(manifest["label_values_recorded"])
        output_hash = sha256_file(self.paths["test_pairs"])
        manifest_hash = sha256_file(self.paths["sanitization_manifest"])
        with patch(
            "budgeted_pref.test512_confirmation._load_human_labels",
            side_effect=AssertionError("sanitization must not read historical labels"),
        ):
            self.assertEqual(sanitize_test512_pairs(self.root), manifest)
        self.assertEqual(sha256_file(self.paths["test_pairs"]), output_hash)
        self.assertEqual(sha256_file(self.paths["sanitization_manifest"]), manifest_hash)

        unlabeled[0]["unexpected_field"] = "different"
        write_jsonl(self.paths["test_pairs"], unlabeled)
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite a different test512 unlabeled"):
            sanitize_test512_pairs(self.root)

    def test_sanitization_manifest_tampering_missing_and_extra_fields_fail(self):
        original = read_json(self.paths["sanitization_manifest"])
        for case in ("removed_count", "removed_fields", "missing_field", "extra_field"):
            with self.subTest(case=case):
                manifest = dict(original)
                if case == "removed_count":
                    manifest["removed_human_label_count"] = 511
                elif case == "removed_fields":
                    manifest["removed_fields"] = ["human_label", "pair_id"]
                elif case == "missing_field":
                    manifest.pop("output_canonical_content_sha256")
                else:
                    manifest["unexpected_field"] = "forbidden"
                write_json(self.paths["sanitization_manifest"], manifest)
                with self.assertRaisesRegex(ValueError, "Test512 sanitization manifest"):
                    prepare_test512_confirmation(self.root)
                self.assertFalse(self.paths["generated_configs"].exists())

    def test_source_or_unlabeled_pair_mismatch_is_rejected(self):
        for case, path in (
            ("source", self.paths["source_test_pairs"]),
            ("unlabeled", self.paths["test_pairs"]),
        ):
            with self.subTest(case=case):
                rows = list(read_jsonl(path))
                rows[0]["response_a"] += " tampered"
                write_jsonl(path, rows)
                with self.assertRaisesRegex(ValueError, "Test512 sanitization manifest mismatch"):
                    prepare_test512_confirmation(self.root)
                self.assertFalse(self.paths["generated_configs"].exists())

    def test_unlabeled_missing_or_extra_fields_are_rejected(self):
        original = list(read_jsonl(self.paths["test_pairs"]))
        for case in ("missing_field", "extra_field"):
            with self.subTest(case=case):
                rows = [dict(row) for row in original]
                if case == "missing_field":
                    rows[0].pop("response_a")
                else:
                    rows[0]["unexpected_field"] = "forbidden"
                write_jsonl(self.paths["test_pairs"], rows)
                with self.assertRaises(ValueError):
                    prepare_test512_confirmation(self.root)
                self.assertFalse(self.paths["generated_configs"].exists())

    def test_prepare_recomputes_test_b0_and_freezes_exactly_four_runs(self):
        real_read_jsonl = read_jsonl

        def reject_labeled_content(path):
            if Path(path).resolve() in {
                self.paths["source_test_pairs"].resolve(), self.paths["test_labels"].resolve(),
            }:
                raise AssertionError("prepare must not parse source pairs or historical labels")
            return real_read_jsonl(path)

        with (
            patch("budgeted_pref.test512_confirmation.read_jsonl", side_effect=reject_labeled_content),
            patch(
                "budgeted_pref.test512_confirmation._load_human_labels",
                side_effect=AssertionError("prepare must not read historical labels"),
            ),
        ):
            manifest = prepare_test512_confirmation(self.root)
        self.assertEqual(manifest["experiment_id"], TEST512_EXPERIMENT_ID)
        self.assertEqual(manifest["selection_rule"], TEST512_CONFIRMATION_RULE)
        self.assertEqual(manifest["primary_methods"], list(TEST512_PRIMARY_METHODS))
        self.assertEqual(manifest["diagnostic_methods"], [])
        self.assertEqual(len(manifest["runs"]), 4)
        self.assertEqual(manifest["b0_name"], TEST512_B0_NAME)
        self.assertAlmostEqual(manifest["b0_gpu_hours"], self.expected_b0)
        self.assertNotAlmostEqual(manifest["b0_gpu_hours"], 1.6440323073)
        self.assertFalse(manifest["development_b0_or_fingerprint_inherited"])
        self.assertFalse(manifest["test_labels_read"])
        self.assertEqual(
            manifest["sanitization"]["sha256"], sha256_file(self.paths["sanitization_manifest"]),
        )
        self.assertEqual(manifest["sanitization"]["row_count"], 512)
        self.assertEqual(manifest["sanitization"]["removed_human_label_count"], 512)
        self.assertEqual(manifest["sanitization"]["removed_fields"], ["human_label"])
        self.assertEqual(manifest["cost_model"]["sha256"], self.cost_model_sha256)
        self.assertEqual(manifest["cost_model"]["measurement_scope"], OFFLINE_BATCH_MEASUREMENT_SCOPE)
        self.assertFalse(manifest["cost_model"]["refitted_for_test"])
        self.assertEqual(manifest["calibrator"]["sha256"], self.calibrator_sha256)
        self.assertEqual(
            {(run["budget_id"], run["method"]) for run in manifest["runs"]},
            {(budget, method) for budget in TEST512_BUDGET_IDS for method in TEST512_PRIMARY_METHODS},
        )
        for run in manifest["runs"]:
            config = read_json(run["config_path"])
            scale = 0.5 if run["budget_id"] == "0.5B0" else 1.0
            self.assertAlmostEqual(config["budget"], self.expected_b0 * scale)
            self.assertEqual(config["b0_gpu_hours"], self.expected_b0)
            self.assertEqual(config["run_id"], run["run_id"])
            self.assertIn(f"-experiment-{TEST512_EXPERIMENT_ID}-costmodel-", run["run_id"])
            self.assertEqual(config["cost_model_sha256"], self.cost_model_sha256)
            self.assertEqual(config["calibrator_sha256"], self.calibrator_sha256)
            self.assertEqual(config["initial_votes_per_pair"], 2)
            self.assertEqual(config["default_judge"], "cheap")
            self.assertEqual(config["random_seed"], 13)
            self.assertEqual(config["selection_cost_per_action"], 0.0)
            self.assertEqual(config["screening_role"], TEST512_SCREENING_ROLE)
            self.assertEqual(Path(config["pairs_path"]).resolve(), self.paths["test_pairs"].resolve())
            self.assertNotEqual(Path(config["pairs_path"]).resolve(), self.paths["source_test_pairs"].resolve())
            metadata = config["run_metadata"]
            self.assertEqual(
                metadata["source_test_pairs_sha256"], sha256_file(self.paths["source_test_pairs"]),
            )
            self.assertEqual(
                metadata["unlabeled_test_pairs_sha256"], sha256_file(self.paths["test_pairs"]),
            )
            self.assertEqual(
                metadata["sanitization_manifest_sha256"], sha256_file(self.paths["sanitization_manifest"]),
            )
            self.assertNotIn("human_labels_path", config)
            self.assertNotIn("labels_path", config)
            self.assertNotIn("sensitivities_path", config)
            self.assertNotIn("online_budget", config)
            if run["method"] == RANDOM_STRONG_CAP2_METHOD:
                self.assertEqual(config["max_allocation_strong_votes_per_pair"], 2)
            else:
                self.assertNotIn("max_allocation_strong_votes_per_pair", config)
            self.assertFalse((Path(run["output_dir"]) / "allocation_summary.json").exists())
        integrity = read_json(self.paths["integrity"])
        self.assertEqual(integrity["status"], "passed")
        self.assertEqual(integrity["valid_vote_count"], 8192)
        self.assertEqual(integrity["collection"]["unique_vote_id_count"], 8192)
        self.assertEqual(integrity["collection"]["ab_votes_per_pair_judge"], 4)
        self.assertEqual(integrity["collection"]["ba_votes_per_pair_judge"], 4)
        self.assertEqual(
            integrity["input_hashes"]["source_test_pairs"], sha256_file(self.paths["source_test_pairs"]),
        )
        self.assertEqual(
            integrity["input_hashes"]["unlabeled_test_pairs"], sha256_file(self.paths["test_pairs"]),
        )
        self.assertEqual(
            integrity["input_hashes"]["sanitization_manifest"],
            sha256_file(self.paths["sanitization_manifest"]),
        )
        self.assertEqual(
            self.collection_config["pairs_path"], str(self.paths["source_test_pairs"].resolve()),
        )
        self.assertEqual(
            self.collection_manifest["pairs_sha256"], sha256_file(self.paths["source_test_pairs"]),
        )
        self.assertFalse(integrity["test_labels_read"])
        self.assertEqual(read_json(self.old_experiment_marker), {"unchanged": True})

    def test_complete_synthetic_run_audit_and_final_pair_level_evaluation(self):
        with patch(
            "budgeted_pref.test512_confirmation._load_human_labels",
            side_effect=AssertionError("prepare/run must not read test labels"),
        ):
            prepare_test512_confirmation(self.root)
            validation = run_test512_confirmation(self.root)
        self.assertEqual(validation["status"], "completed_offline_action_validated")
        self.assertEqual(validation["confirmation_status"], "ready_for_final_evaluation")
        self.assertEqual(validation["completed_run_count"], 4)
        self.assertFalse(validation["test_labels_read"])
        self.assertFalse(validation["quality_conclusion_allowed"])
        manifest = read_json(self.paths["generated_configs"])
        for run in manifest["runs"]:
            output = Path(run["output_dir"])
            ledger = read_json(output / "cost_ledger.json")
            self.assertEqual(ledger["run_id"], run["run_id"])
            self.assertEqual(ledger["run_metadata"]["experiment_id"], TEST512_EXPERIMENT_ID)
            self.assertEqual(read_json(output / "action_audit.json")["status"], "passed")

        self.assertFalse(self.paths["evaluation_receipt_key"].exists())
        key_metadata = initialize_test512_evaluation_receipt_key(self.root)
        self.assertEqual(key_metadata["key_bytes"], 32)
        self.assertEqual(len(self.paths["evaluation_receipt_key"].read_bytes()), 32)
        result = evaluate_test512_confirmation(self.root)
        self.assertEqual(result["status"], "complete_confirmation_not_replicated")
        self.assertIs(result["point_estimate_replicated"], False)
        self.assertEqual(
            result["point_estimate_replication_status"], "completed_point_estimate_not_replicated",
        )
        self.assertTrue(result["quality_conclusion_allowed"])
        self.assertFalse(result["downstream_model_quality_evidence"])
        self.assertTrue(result["test_labels_read"])
        self.assertEqual(len(result["budget_results"]), 2)
        for budget in result["budget_results"]:
            self.assertEqual(budget["pair_count"], 512)
            self.assertEqual([row["method"] for row in budget["methods"]], list(TEST512_PRIMARY_METHODS))
            self.assertTrue(all(row["mean_brier"] == 0.25 for row in budget["methods"]))
            comparison = budget["cap2_minus_random"]
            self.assertEqual(comparison["pair_count"], 512)
            self.assertEqual(comparison["resample_count"], 2000)
            self.assertEqual(comparison["seed"], 13)
            self.assertEqual(comparison["confidence_level"], 0.95)
            self.assertAlmostEqual(comparison["observed_mean_difference"], 0.0)
            self.assertFalse(comparison["used_for_selection_or_tuning"])
        primary = result["primary_contrast"]
        self.assertEqual(primary["independent_pair_count"], 512)
        self.assertEqual(primary["budget_pair_observation_count"], 1024)
        self.assertFalse(primary["budget_pair_observations_are_independent"])
        self.assertEqual(primary["pair_aggregation"], "mean_of_two_within_pair_budget_brier_values_before_resampling")
        self.assertEqual(primary["resample_count"], 2000)
        self.assertAlmostEqual(primary["observed_mean_difference"], 0.0)
        self.assertIsNone(result["selected_method"])
        self.assertFalse(result["cap_update_allowed"])
        self.assertFalse(result["method_or_cap_tuning_performed"])
        self.assertEqual(read_json(self.paths["evaluation"]), result)
        receipt = read_json(self.paths["evaluation_receipt"])
        self.assertEqual(receipt["experiment_id"], TEST512_EXPERIMENT_ID)
        self.assertEqual(receipt["key_id"], key_metadata["key_id"])
        self.assertEqual(receipt["evaluation_sha256"], sha256_file(self.paths["evaluation"]))
        self.assertEqual(receipt["algorithm"], "HMAC-SHA256")
        self.assertEqual(set(receipt), {
            "schema_version", "receipt_type", "algorithm", "experiment_id",
            "key_id", "evaluation_sha256", "signature",
        })

        real_sha256 = sha256_file

        def reject_human_label_hash(path, *args, **kwargs):
            if Path(path).resolve() == self.paths["test_labels"].resolve():
                raise AssertionError("label-free evidence validation must not hash human labels")
            return real_sha256(path, *args, **kwargs)

        with (
            patch(
                "budgeted_pref.test512_confirmation._load_human_labels",
                side_effect=AssertionError("label-free evidence must not load human labels"),
            ),
            patch(
                "budgeted_pref.test512_confirmation.sha256_file",
                side_effect=reject_human_label_hash,
            ),
        ):
            evidence = validate_test512_confirmation_evidence(
                self.root, self.paths["evaluation"],
            )
        self.assertEqual(evidence["status"], "passed")
        self.assertFalse(evidence["test_labels_read"])
        self.assertEqual(evidence["evaluation"], result)
        self.assertEqual(len(evidence["report_runs"]), 4)
        self.assertEqual(
            result["input_hashes"]["validation_report"],
            sha256_file(self.paths["validation"]),
        )
        self.assertEqual(
            result["input_hashes"]["generated_configs"],
            sha256_file(self.paths["generated_configs"]),
        )
        self.assertEqual(read_json(self.old_experiment_marker), {"unchanged": True})

    def test_receipt_forgery_missing_key_material_and_posix_permissions_fail_closed(self):
        evaluation = {
            "schema_version": 1,
            "experiment_id": TEST512_EXPERIMENT_ID,
            "status": "complete_confirmation_replicated",
        }
        write_json(self.paths["evaluation"], evaluation)
        with self.assertRaises(FileNotFoundError):
            _write_test512_evaluation_receipt(self.root)
        self.assertFalse(self.paths["evaluation_receipt_key"].exists())

        initialize_test512_evaluation_receipt_key(self.root)
        with self.assertRaises(FileExistsError):
            initialize_test512_evaluation_receipt_key(self.root)
        receipt = _write_test512_evaluation_receipt(self.root)
        real_sha256 = sha256_file

        def reject_human_label_hash(path, *args, **kwargs):
            if Path(path).resolve() == self.paths["test_labels"].resolve():
                raise AssertionError("receipt verification must not hash human labels")
            return real_sha256(path, *args, **kwargs)

        with (
            patch(
                "budgeted_pref.test512_confirmation._load_human_labels",
                side_effect=AssertionError("receipt verification must not load human labels"),
            ),
            patch(
                "budgeted_pref.test512_confirmation.sha256_file",
                side_effect=reject_human_label_hash,
            ),
        ):
            self.assertEqual(validate_test512_evaluation_receipt(self.root)["status"], "passed")

        self.paths["evaluation_receipt"].unlink()
        with self.assertRaises(FileNotFoundError):
            validate_test512_evaluation_receipt(self.root)

        write_json(self.paths["evaluation_receipt"], {**receipt, "signature": "0" * 64})
        with self.assertRaisesRegex(ValueError, "signature is invalid"):
            validate_test512_evaluation_receipt(self.root)
        write_json(self.paths["evaluation_receipt"], receipt)

        write_json(self.paths["evaluation"], {**evaluation, "status": "forged"})
        with self.assertRaisesRegex(ValueError, "evaluation_sha256"):
            validate_test512_evaluation_receipt(self.root)
        write_json(self.paths["evaluation"], evaluation)
        self.assertEqual(validate_test512_evaluation_receipt(self.root)["status"], "passed")

        key_path = self.paths["evaluation_receipt_key"]
        key = key_path.read_bytes()
        key_path.write_bytes(b"x" * 31)
        with self.assertRaisesRegex(ValueError, "at least 32"):
            validate_test512_evaluation_receipt(self.root)
        key_path.write_bytes(key)

        def check_posix_metadata(file_mode, directory_mode, file_uid=100, directory_uid=100):
            metadata = {
                key_path: SimpleNamespace(
                    st_mode=stat.S_IFREG | file_mode, st_uid=file_uid,
                ),
                key_path.parent: SimpleNamespace(
                    st_mode=stat.S_IFDIR | directory_mode, st_uid=directory_uid,
                ),
            }
            with (
                patch("budgeted_pref.test512_confirmation.os.name", "posix"),
                patch("budgeted_pref.test512_confirmation.os.geteuid", return_value=100, create=True),
                patch.object(Path, "lstat", autospec=True, side_effect=lambda path: metadata[path]),
            ):
                _validate_posix_secret_path(key_path)

        check_posix_metadata(0o600, 0o700)
        for case, file_mode, directory_mode, uid, message in (
            ("broad_key", 0o644, 0o700, 100, "0600"),
            ("broad_directory", 0o600, 0o755, 100, "0700"),
            ("wrong_owner", 0o600, 0o700, 101, "current user"),
        ):
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, message):
                    check_posix_metadata(file_mode, directory_mode, file_uid=uid)

    def test_full_offline_evidence_rejects_forged_replicated_evaluation_before_engine(self):
        initialize_test512_evaluation_receipt_key(self.root)
        with patch(
            "budgeted_pref.test512_confirmation._load_human_labels",
            side_effect=AssertionError("prepare/run must not read test labels"),
        ):
            prepare_test512_confirmation(self.root)
            validation = run_test512_confirmation(self.root)
        self.assertEqual(validation["completed_run_count"], 4)
        generated = self.prepare_online_gate_fixture()
        selected_run = next(
            run for run in generated["runs"]
            if run["seed"] == 13
            and run["method"] == RANDOM_STRONG_CAP2_METHOD
            and run["budget_id"] == "0.5B0"
        )
        execution_path = Path(selected_run["output_dir"]) / "online_execution_config.json"

        with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
            genuine = evaluate_test512_confirmation(self.root)
            self.assertEqual(genuine["status"], "complete_confirmation_not_replicated")
            genuine_receipt = read_json(self.paths["evaluation_receipt"])
            self.assertEqual(validate_test512_evaluation_receipt(self.root)["status"], "passed")
            with self.assertRaisesRegex(ValueError, "complete_confirmation_replicated"):
                run_test512_online(
                    self.root, seed=13, method=RANDOM_STRONG_CAP2_METHOD, budget_id="0.5B0",
                    allow_online_test512=True,
                )
            engine.assert_not_called()
            self.assertFalse(execution_path.exists())

            # Keep every current offline/input hash and change only the evaluation's
            # self-reported replication claims. The old signed receipt must not
            # authorize this one-file forged replacement.
            forged = copy.deepcopy(genuine)
            forged.update({
                "status": "complete_confirmation_replicated",
                "confirmation_status": "complete_replicated",
                "point_estimate_replicated": True,
                "point_estimate_replication_status": "completed_point_estimate_replicated",
            })
            forged["point_estimate_replication"].update({
                "point_estimate_replicated": True,
                "strictly_below_zero_on_two_budget_average": True,
                "both_single_budget_differences_nonpositive": True,
                "status": "completed_point_estimate_replicated",
            })
            self.assertEqual(forged["input_hashes"], genuine["input_hashes"])
            write_json(self.paths["evaluation"], forged)
            with self.assertRaisesRegex(ValueError, "receipt mismatch: evaluation_sha256"):
                run_test512_online(
                    self.root, seed=13, method=RANDOM_STRONG_CAP2_METHOD, budget_id="0.5B0",
                    allow_online_test512=True,
                )
            engine.assert_not_called()
            self.assertFalse(execution_path.exists())

            self.paths["evaluation_receipt"].unlink()
            with self.assertRaises(FileNotFoundError):
                run_test512_online(
                    self.root, seed=13, method=RANDOM_STRONG_CAP2_METHOD, budget_id="0.5B0",
                    allow_online_test512=True,
                )
            engine.assert_not_called()

            # Reuse only public metadata from the genuine receipt, bind the forged
            # evaluation hash, and supply no valid HMAC signature.
            forged_receipt = {
                **genuine_receipt,
                "evaluation_sha256": sha256_file(self.paths["evaluation"]),
                "signature": "0" * 64,
            }
            write_json(self.paths["evaluation_receipt"], forged_receipt)
            with self.assertRaisesRegex(ValueError, "signature is invalid"):
                run_test512_online(
                    self.root, seed=13, method=RANDOM_STRONG_CAP2_METHOD, budget_id="0.5B0",
                    allow_online_test512=True,
                )
            engine.assert_not_called()
            self.assertFalse(execution_path.exists())

    def test_incomplete_panel_is_rejected_before_prepare(self):
        votes = list(read_jsonl(self.paths["votes"]))
        votes.pop()
        write_jsonl(self.paths["votes"], votes)
        self.refresh_collection_after_vote_change()
        with self.assertRaisesRegex(ValueError, "requires 8192 valid votes"):
            prepare_test512_confirmation(self.root)
        self.assertFalse(self.paths["generated_configs"].exists())

    def test_pair_id_content_and_prompt_overlap_are_rejected(self):
        development = list(read_jsonl(self.paths["development_pairs"]))
        original = development[0]
        development[0] = {**original, "pair_id": self.test_ids[0]}
        write_jsonl(self.paths["development_pairs"], development)
        with self.assertRaisesRegex(ValueError, "Test/development pair overlap.*pair_id"):
            prepare_test512_confirmation(self.root)

        development[0] = {**original, **read_jsonl(self.paths["test_pairs"]).__next__()}
        development[0]["pair_id"] = self.development_ids[0]
        write_jsonl(self.paths["development_pairs"], development)
        with self.assertRaisesRegex(ValueError, "Test/development pair overlap.*content"):
            prepare_test512_confirmation(self.root)

        write_jsonl(self.paths["development_pairs"], [original] + development[1:])
        calibration = list(read_jsonl(self.paths["calibration_pairs"]))
        test_first = next(read_jsonl(self.paths["test_pairs"]))
        calibration[0] = {
            **test_first,
            "pair_id": self.calibration_ids[0],
            "response_a": test_first["response_b"],
            "response_b": test_first["response_a"],
        }
        write_jsonl(self.paths["calibration_pairs"], calibration)
        with self.assertRaisesRegex(ValueError, "Test/calibration pair overlap.*content"):
            prepare_test512_confirmation(self.root)
        self.assertFalse(self.paths["generated_configs"].exists())

    def test_internal_duplicate_content_ab_ba_swap_and_prompt_are_rejected(self):
        original = list(read_jsonl(self.paths["test_pairs"]))
        first = original[0]
        cases = (
            (
                "same_content",
                {
                    **original[1],
                    "prompt": first["prompt"],
                    "response_a": first["response_a"],
                    "response_b": first["response_b"],
                },
                "Test internal pair content duplication",
            ),
            (
                "ab_ba_swap",
                {
                    **original[1],
                    "prompt": first["prompt"],
                    "response_a": first["response_b"],
                    "response_b": first["response_a"],
                },
                "Test internal pair content duplication.*AB/BA",
            ),
            (
                "same_prompt",
                {**original[1], "prompt": first["prompt"]},
                "Test internal prompt duplication",
            ),
        )
        for name, duplicate, error in cases:
            with self.subTest(case=name):
                rows = list(original)
                rows[1] = duplicate
                write_jsonl(self.paths["test_pairs"], rows)
                with self.assertRaisesRegex(ValueError, error):
                    prepare_test512_confirmation(self.root)
                self.assertFalse(self.paths["generated_configs"].exists())

        write_jsonl(self.paths["test_pairs"], original)
        manifest = prepare_test512_confirmation(self.root)
        self.assertEqual(len(manifest["runs"]), 4)
        integrity = read_json(self.paths["integrity"])
        self.assertEqual(integrity["overlap_validation"]["test_internal"], {
            "pair_count": 512,
            "unique_pair_content_count": 512,
            "unique_prompt_count": 512,
            "independent": True,
        })

    def test_embedded_test_label_is_rejected_before_allocation(self):
        rows = list(read_jsonl(self.paths["test_pairs"]))
        rows[0]["human_label"] = 1
        write_jsonl(self.paths["test_pairs"], rows)
        with self.assertRaisesRegex(ValueError, "must not embed human labels"):
            prepare_test512_confirmation(self.root)
        self.assertFalse(self.paths["generated_configs"].exists())

    def test_audit_failure_is_incomplete_and_does_not_read_labels_or_conclude(self):
        prepare_test512_confirmation(self.root)
        with patch(
            "budgeted_pref.test512_confirmation.audit_offline_actions",
            side_effect=ValueError("synthetic audit failure"),
        ):
            with self.assertRaisesRegex(ValueError, "synthetic audit failure"):
                run_test512_confirmation(self.root)
        validation = read_json(self.paths["validation"])
        self.assertEqual(validation["confirmation_status"], "incomplete")
        self.assertEqual(validation["validation_status"], "failed")
        self.assertFalse(validation["quality_conclusion_allowed"])
        with patch(
            "budgeted_pref.test512_confirmation._load_human_labels",
            side_effect=AssertionError("incomplete confirmation must not read labels"),
        ):
            result = evaluate_test512_confirmation(self.root)
        self.assertEqual(result["status"], "incomplete_confirmation")
        self.assertIsNone(result["point_estimate_replicated"])
        self.assertEqual(
            result["point_estimate_replication_status"], "not_evaluated_incomplete_confirmation",
        )
        self.assertFalse(result["quality_conclusion_allowed"])
        self.assertFalse(result["test_labels_read"])
        self.assertNotIn("budget_results", result)
        self.assertFalse(self.paths["evaluation_receipt_key"].exists())
        self.assertFalse(self.paths["evaluation_receipt"].exists())

    def test_integrity_failure_overwrites_stale_completion_without_reading_labels(self):
        manifest = prepare_test512_confirmation(self.root)
        run_ids = sorted(run["run_id"] for run in manifest["runs"])
        write_json(self.paths["validation"], {
            "experiment_id": TEST512_EXPERIMENT_ID,
            "status": "completed_offline_action_validated",
            "validation_status": "validated",
            "confirmation_status": "ready_for_final_evaluation",
            "execution_mode": "offline_replay",
            "online_execution": False,
            "expected_run_ids": run_ids,
            "completed_run_ids": run_ids,
            "failed_run_ids": [],
            "missing_run_ids": [],
            "runs": [],
        })
        write_json(self.paths["evaluation"], {"status": "complete_confirmation_replicated"})
        votes = list(read_jsonl(self.paths["votes"]))
        votes[0]["cost"] += 0.001
        write_jsonl(self.paths["votes"], votes)
        with patch(
            "budgeted_pref.test512_confirmation._load_human_labels",
            side_effect=AssertionError("integrity failure must not read labels"),
        ):
            result = evaluate_test512_confirmation(self.root)
        self.assertEqual(result["status"], "incomplete_confirmation")
        self.assertIn("valid_votes path/hash", result["reason"])
        self.assertIsNone(result["point_estimate_replicated"])
        self.assertFalse(result["quality_conclusion_allowed"])
        self.assertFalse(result["test_labels_read"])
        self.assertNotIn("budget_results", result)
        self.assertEqual(read_json(self.paths["evaluation"]), result)

    def test_two_budget_primary_bootstrap_resamples_512_pair_averages(self):
        pair_ids = [f"pair-{index:04d}" for index in range(512)]
        differences = {
            "0.5B0": {pair_id: -0.01 - (index % 5) * 0.001 for index, pair_id in enumerate(pair_ids)},
            "1B0": {pair_id: -0.02 + (index % 7) * 0.0005 for index, pair_id in enumerate(pair_ids)},
        }
        runs = []
        for budget_id in TEST512_BUDGET_IDS:
            random_pairs = {pair_id: 0.25 for pair_id in pair_ids}
            cap2_pairs = {
                pair_id: 0.25 + differences[budget_id][pair_id] for pair_id in pair_ids
            }
            for method, values in (
                (RANDOM_STRONG_CAP2_METHOD, cap2_pairs),
                (RANDOM_STRONG_VOTE_METHOD, random_pairs),
            ):
                runs.append({
                    "budget_id": budget_id,
                    "method": method,
                    "run_id": f"{budget_id}-{method}",
                    "pair_count": 512,
                    "mean_brier": float(np.mean(list(values.values()))),
                    "_pair_brier": values,
                })
        budgets, primary, replication = _comparisons_and_replication(runs)
        expected_pair_differences = np.asarray([
            (differences["0.5B0"][pair_id] + differences["1B0"][pair_id]) / 2.0
            for pair_id in pair_ids
        ])
        expected_mean = float(expected_pair_differences.mean())
        self.assertAlmostEqual(primary["observed_mean_difference"], expected_mean)
        self.assertAlmostEqual(
            replication["average_brier_difference_cap2_minus_random"], expected_mean,
        )
        self.assertTrue(replication["point_estimate_replicated"])
        self.assertEqual(replication["status"], "completed_point_estimate_replicated")
        self.assertEqual(primary["pair_count"], 512)
        self.assertEqual(primary["independent_pair_count"], 512)
        self.assertEqual(primary["budget_pair_observation_count"], 1024)
        self.assertFalse(primary["budget_pair_observations_are_independent"])
        self.assertEqual(primary["resample_count"], 2000)
        self.assertEqual(primary["seed"], 13)
        rng = np.random.default_rng(13)
        indices = rng.integers(0, 512, size=(2000, 512))
        bootstrap_means = expected_pair_differences[indices].mean(axis=1)
        lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
        self.assertAlmostEqual(primary["ci_lower"], lower)
        self.assertAlmostEqual(primary["ci_upper"], upper)
        self.assertEqual(len(budgets), 2)

    def test_pre_frozen_replication_boolean_requires_strict_average_and_both_budgets(self):
        replicated = _point_estimate_replication({"0.5B0": -0.02, "1B0": 0.0})
        self.assertTrue(replicated["point_estimate_replicated"])
        one_budget_above = _point_estimate_replication({"0.5B0": -0.10, "1B0": 0.01})
        self.assertLess(one_budget_above["average_brier_difference_cap2_minus_random"], 0.0)
        self.assertFalse(one_budget_above["both_single_budget_differences_nonpositive"])
        self.assertFalse(one_budget_above["point_estimate_replicated"])
        zero_average = _point_estimate_replication({"0.5B0": -0.01, "1B0": 0.01})
        self.assertTrue(zero_average["both_single_budget_differences_nonpositive"] is False)
        self.assertFalse(zero_average["point_estimate_replicated"])
        all_zero = _point_estimate_replication({"0.5B0": 0.0, "1B0": 0.0})
        self.assertTrue(all_zero["both_single_budget_differences_nonpositive"])
        self.assertFalse(all_zero["strictly_below_zero_on_two_budget_average"])
        self.assertFalse(all_zero["point_estimate_replicated"])


if __name__ == "__main__":
    unittest.main()
