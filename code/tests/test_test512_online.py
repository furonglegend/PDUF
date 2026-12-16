import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref import RANDOM_STRONG_CAP2_METHOD, RANDOM_STRONG_VOTE_METHOD
from budgeted_pref.cost_ledger import build_run_ledger
from budgeted_pref.deployment_cost_model import (
    CONFORMAL_ATTEMPT_RULE,
    CONFORMAL_BOUND_RULE,
    CONFORMAL_BOUND_SCOPE,
    CONFORMAL_NOMINAL_COVERAGE,
    CONFORMAL_SPLIT_RULE,
    COST_MODEL_TYPE,
    ONLINE_SINGLE_REQUEST_MEASUREMENT_SCOPE,
)
from budgeted_pref.io_utils import read_json, read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from budgeted_pref.test512_confirmation import (
    TEST512_CONFIRMATION_RULE,
    TEST512_EXPERIMENT_ID,
    _canonical_rows_sha256,
    _write_test512_evaluation_receipt,
    initialize_test512_evaluation_receipt_key,
)
from budgeted_pref.test512_online import (
    TEST512_FORMAL_SEEDS,
    TEST512_ONLINE_EXPERIMENT_ID,
    TEST512_ONLINE_SCREENING_ROLE,
    _make_run,
    _online_paths,
    _seed_paths,
    _shared_budget_fingerprint,
    prepare_test512_online,
    run_test512_online,
    validate_test512_online_execution_gate,
)


class SyntheticTokenizer:
    def __init__(self, model):
        self.model = model

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        payload = json.dumps(messages, sort_keys=True, separators=(",", ":"))
        return list(range(len(payload) + (1 if self.model == "cheap-mock" else 2)))


class Test512OnlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = _online_paths(self.root)
        self._write_unlabeled_fixture()
        initialize_test512_evaluation_receipt_key(self.root)
        self.generated = prepare_test512_online(
            self.root, tokenizer_factory=lambda model, revision: SyntheticTokenizer(model),
        )
        # Most tests isolate online orchestration. The dedicated forged-
        # evaluation test disables this double and exercises the real chain.
        self.evidence_patcher = patch(
            "budgeted_pref.test512_online.validate_test512_confirmation_evidence",
            return_value={"status": "passed", "test_labels_read": False},
        )
        self.evidence_patcher.start()
        self.addCleanup(self.evidence_patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_unlabeled_fixture(self):
        rows = [
            {
                "pair_id": f"test-{index:04d}",
                "prompt": [{"role": "user", "content": f"synthetic question {index}"}],
                "response_a": f"synthetic response A {index}",
                "response_b": f"synthetic response B {index} with different length",
            }
            for index in range(512)
        ]
        write_jsonl(self.paths["unlabeled_pairs"], rows)
        write_json(self.paths["sanitization_manifest"], {
            "schema_version": 1,
            "status": "completed",
            "experiment_id": TEST512_EXPERIMENT_ID,
            "split": "test",
            "source_pairs_path": str((self.root / "unused-source.jsonl").resolve()),
            "source_pairs_sha256": "a" * 64,
            "output_pairs_path": str(self.paths["unlabeled_pairs"].resolve()),
            "output_pairs_sha256": sha256_file(self.paths["unlabeled_pairs"]),
            "row_count": 512,
            "removed_fields": ["human_label"],
            "output_canonical_content_sha256": _canonical_rows_sha256(rows),
            "historical_human_labels_read": False,
            "label_values_recorded": False,
        })
        write_json(self.paths["source_collection_config"], {
            "task": "helpfulness",
            "sampling": {"temperature": 0.0, "max_tokens": 8},
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.8,
            "chat_template_kwargs": {},
            "max_attempts": 4,
            "judges": {
                "cheap": {"model": "cheap-mock", "revision": "a" * 40},
                "strong": {"model": "strong-mock", "revision": "b" * 40},
            },
        })
        conformal = {
            "rule": CONFORMAL_BOUND_RULE,
            "split_rule": CONFORMAL_SPLIT_RULE,
            "attempt_selection_rule": CONFORMAL_ATTEMPT_RULE,
            "nominal_coverage": CONFORMAL_NOMINAL_COVERAGE,
            "bound_scope": CONFORMAL_BOUND_SCOPE,
        }
        write_json(self.paths["cost_model"], {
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
        write_json(self.paths["calibrator"], {
            "reference_type": "historical_human",
            "fit_split": "calibration",
            "training_pair_ids": ["synthetic-calibration-pair"],
            "models": {
                "cheap": {"type": "identity"},
                "strong": {"type": "identity"},
            },
        })
        self.assertFalse((self.paths["unlabeled_pairs"].parent / "canonical_pairs.jsonl").exists())
        self.assertFalse((self.root / "artifacts/vote_collection/helpsteer3_test512/votes.jsonl").exists())
        self.assertFalse(self.paths["confirmation_evaluation"].exists())

    def _write_confirmation(
        self, status="complete_confirmation_replicated", replicated=True, unlabeled_sha256=None,
    ):
        payload = {
            "schema_version": 1,
            "status": status,
            "experiment_id": TEST512_EXPERIMENT_ID,
            "split": "test",
            "selection_rule": TEST512_CONFIRMATION_RULE,
            "point_estimate_replicated": replicated,
            "selected_method": None,
            "cap_update_allowed": False,
            "method_or_cap_tuning_performed": False,
            "input_hashes": {
                "unlabeled_test_pairs": (
                    unlabeled_sha256 or sha256_file(self.paths["unlabeled_pairs"])
                ),
                "sanitization_manifest": sha256_file(self.paths["sanitization_manifest"]),
            },
        }
        write_json(self.paths["confirmation_evaluation"], payload)
        # Isolated orchestration fixtures sign their synthetic evaluation with
        # the explicitly initialized temporary key; the full attack test uses
        # the real offline evidence and never relies on this shortcut.
        _write_test512_evaluation_receipt(self.root, self.paths["confirmation_evaluation"])
        return payload

    def _execution(self, run_index=0):
        run = self.generated["runs"][run_index]
        prepared = read_json(run["config_path"])
        return {
            **prepared,
            "online_test512_allowed": True,
            "test512_confirmation_evaluation_sha256": sha256_file(
                self.paths["confirmation_evaluation"]
            ),
            "test512_generated_configs_sha256": sha256_file(self.paths["generated_configs"]),
        }

    def _run_one(self):
        return run_test512_online(
            self.root, seed=13, method=RANDOM_STRONG_CAP2_METHOD, budget_id="0.5B0",
            allow_online_test512=True,
        )

    def test_prepare_freezes_twelve_seed_configs_and_independent_token_b0(self):
        self.assertEqual(self.generated["status"], "prepared_test512_online")
        self.assertEqual(len(self.generated["runs"]), 12)
        self.assertEqual(self.generated["formal_seeds"], list(TEST512_FORMAL_SEEDS))
        self.assertFalse(self.generated["test_labels_read"])
        prefreeze = read_json(self.paths["prefreeze"])
        token_hashes = {row["input_tokens_sha256"] for row in prefreeze["seed_lineages"]}
        self.assertEqual(len(token_hashes), 1)

        independently_computed = []
        for seed in TEST512_FORMAL_SEEDS:
            artifacts = _seed_paths(self.paths, seed)
            manifest = read_json(artifacts["input_tokens_manifest"])
            self.assertFalse(manifest["vote_bank_required"])
            self.assertFalse(manifest["consistency_check"]["performed"])
            tokens = {
                (row["pair_id"], row["judge_id"], row["order"]): row["input_tokens"]
                for row in read_jsonl(artifacts["input_tokens"])
            }
            self.assertEqual(len(tokens), 512 * 2 * 2)
            model = read_json(self.paths["cost_model"])["judges"]["cheap"]
            bounds = []
            for pair_index in range(512):
                pair_id = f"test-{pair_index:04d}"
                for sample_index in range(8):
                    order = "AB" if sample_index % 2 == 0 else "BA"
                    count = tokens[(pair_id, "cheap", order)]
                    estimate = max(
                        1e-12, model["intercept"] + model["input_token_slope"] * count,
                    )
                    bounds.append(estimate + model["cost_bound_padding"])
            independently_computed.append(math.fsum(bounds))
        self.assertTrue(all(
            math.isclose(value, independently_computed[0], rel_tol=1e-12, abs_tol=1e-12)
            for value in independently_computed
        ))
        self.assertTrue(math.isclose(
            prefreeze["b0_gpu_hours"], independently_computed[0], rel_tol=1e-12, abs_tol=1e-12,
        ))

        for run in self.generated["runs"]:
            config = read_json(run["config_path"])
            self.assertEqual(config["seed"], run["seed"])
            self.assertIn(f"seed-{run['seed']}", run["run_id"])
            self.assertIn(f"experiment-{TEST512_ONLINE_EXPERIMENT_ID}", run["run_id"])
            self.assertNotIn("votes_path", config)
            self.assertNotIn("collection_manifest_path", config)
            self.assertNotIn("human_labels_path", config)
            if run["method"] == RANDOM_STRONG_CAP2_METHOD:
                self.assertEqual(config["max_allocation_strong_votes_per_pair"], 2)
            else:
                self.assertEqual(run["method"], RANDOM_STRONG_VOTE_METHOD)
                self.assertNotIn("max_allocation_strong_votes_per_pair", config)

    def test_calibrator_only_lineage_changes_shared_fingerprint_and_every_run_id(self):
        baseline = read_json(self.paths["prefreeze"])
        for field, value in (
            ("path", str((self.root / "alternate-calibrator.json").resolve())),
            ("sha256", "c" * 64),
            ("refitted_for_test", True),
        ):
            with self.subTest(field=field):
                changed = copy.deepcopy(baseline)
                changed["calibrator"][field] = value
                changed["budget_fingerprint"] = _shared_budget_fingerprint(changed)
                self.assertNotEqual(
                    changed["budget_fingerprint"], baseline["budget_fingerprint"],
                )
                changed_run_ids = []
                for run in self.generated["runs"]:
                    changed_run = _make_run(
                        self.paths, changed, run["seed"], run["budget_id"],
                        run["budget_scale"], run["method"],
                    )
                    changed_run_ids.append(changed_run["run_id"])
                    self.assertNotEqual(changed_run["run_id"], run["run_id"])
                    self.assertNotEqual(
                        changed_run["online_budget_fingerprint"],
                        run["online_budget_fingerprint"],
                    )
                self.assertEqual(len(changed_run_ids), 12)
                self.assertEqual(len(set(changed_run_ids)), 12)

    def test_single_forged_replicated_evaluation_fails_before_engine(self):
        self._write_confirmation()
        self.evidence_patcher.stop()
        try:
            with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
                with self.assertRaises(FileNotFoundError):
                    self._run_one()
                engine.assert_not_called()
        finally:
            self.evidence_patcher.start()

    def test_confirmation_status_and_evaluation_lineage_fail_before_engine(self):
        with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
            with self.assertRaises(FileNotFoundError):
                self._run_one()
            engine.assert_not_called()

        for status, replicated in (
            ("incomplete_confirmation", False),
            ("complete_confirmation_not_replicated", False),
        ):
            with self.subTest(status=status):
                self._write_confirmation(status=status, replicated=replicated)
                with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
                    with self.assertRaisesRegex(ValueError, "complete_confirmation_replicated"):
                        self._run_one()
                    engine.assert_not_called()

        self._write_confirmation()
        gate = validate_test512_online_execution_gate(self._execution())
        self.assertEqual(gate["status"], "passed")
        self.assertEqual(gate["seed"], 13)
        self.assertFalse(gate["test_labels_read"])

        self._write_confirmation(unlabeled_sha256="0" * 64)
        with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
            with self.assertRaisesRegex(ValueError, "matching frozen lineage"):
                self._run_one()
            engine.assert_not_called()

    def test_frozen_artifact_tampering_fails_before_engine(self):
        self._write_confirmation()
        run = self.generated["runs"][0]
        targets = {
            "tokens": Path(run["online_input_tokens_path"]),
            "token_manifest": Path(run["online_input_tokens_manifest_path"]),
            "cost_model": self.paths["cost_model"],
            "calibrator": self.paths["calibrator"],
            "prepared_config": Path(run["config_path"]),
            "generated_manifest": self.paths["generated_configs"],
        }
        for case, target in targets.items():
            with self.subTest(case=case):
                original = target.read_bytes()
                try:
                    if case == "tokens":
                        rows = list(read_jsonl(target))
                        rows[0]["input_tokens"] += 1
                        write_jsonl(target, rows)
                    elif case == "token_manifest":
                        payload = read_json(target)
                        payload["row_count"] += 1
                        write_json(target, payload)
                    elif case == "cost_model":
                        payload = read_json(target)
                        payload["judges"]["cheap"]["intercept"] += 0.01
                        write_json(target, payload)
                    elif case == "calibrator":
                        payload = read_json(target)
                        payload["training_pair_ids"] = ["different-synthetic-calibration-pair"]
                        write_json(target, payload)
                    elif case == "prepared_config":
                        payload = read_json(target)
                        payload["budget"] += 1.0
                        write_json(target, payload)
                    else:
                        payload = read_json(target)
                        payload["expected_run_count"] = 11
                        write_json(target, payload)
                    with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
                        with self.assertRaises(ValueError):
                            self._run_one()
                        engine.assert_not_called()
                finally:
                    target.write_bytes(original)

    def test_execution_seed_and_run_id_cannot_be_changed(self):
        self._write_confirmation()
        for field in ("seed", "run_id"):
            with self.subTest(field=field):
                execution = self._execution()
                execution[field] = 37 if field == "seed" else execution[field] + "-tampered"
                with self.assertRaises(ValueError):
                    validate_test512_online_execution_gate(execution)

    def test_runner_requires_explicit_permission(self):
        with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
            with self.assertRaisesRegex(ValueError, "allow-online-test512"):
                run_test512_online(
                    self.root, seed=13, method=RANDOM_STRONG_CAP2_METHOD, budget_id="0.5B0",
                )
            engine.assert_not_called()

    def _fake_online_run(self, config_path, output_dir, engine=None):
        """Create complete synthetic artifacts accepted by history revalidation."""
        config_path = Path(config_path)
        output_dir = Path(output_dir)
        config = read_json(config_path)
        metadata = {
            **config["run_metadata"],
            "pairs_sha256": sha256_file(config["pairs_path"]),
            "model": config["run_metadata"]["model"],
            "policy_model": config["run_metadata"]["model"],
            "seed": config["seed"],
            "judge_sampling_seed": config["seed"],
            "calibrator_path": config["calibrator_path"],
            "calibrator_sha256": config["calibrator_sha256"],
            "test512_confirmation_evaluation_sha256": config[
                "test512_confirmation_evaluation_sha256"
            ],
            "test512_generated_configs_sha256": config["test512_generated_configs_sha256"],
        }
        sources = {
            "deployment_cost_model": {
                "path": str(Path(config["cost_model_path"]).resolve()),
                "sha256": sha256_file(config["cost_model_path"]),
            },
            "calibrator": {
                "path": str(Path(config["calibrator_path"]).resolve()),
                "sha256": sha256_file(config["calibrator_path"]),
            },
        }
        ledger = build_run_ledger(
            config["run_id"], config["method"], "gpu_hour", execution_mode="online",
            controller_seconds=0.01,
            controller_cost_per_second=config["controller_cost_per_second"],
            components={"revealed_judging_votes": 0.2},
            sources=sources, run_metadata=metadata,
            comparison_manifest={
                "allocation_only": True, "end_to_end_total_savings_claim": False,
            },
        )
        signature = stable_id("online_test512_allocation", {
            "config": config,
            "pairs_sha256": sha256_file(config["pairs_path"]),
            "input_tokens_sha256": sha256_file(config["input_tokens_path"]),
            "cost_model_sha256": config["cost_model_sha256"],
        }, length=64)
        pair_ids = [row["pair_id"] for row in read_jsonl(config["pairs_path"])]
        write_jsonl(output_dir / "labels.jsonl", [
            {"pair_id": pair_id, "method": config["method"], "soft_label": 0.5}
            for pair_id in pair_ids
        ])
        write_jsonl(output_dir / "allocation_trace.jsonl", [
            {"pair_id": pair_id, "method": config["method"]} for pair_id in pair_ids[:4]
        ])
        summary = {
            "schema_version": 1,
            "method": config["method"],
            "status": "completed_online",
            "execution_mode": "online",
            "online_execution": True,
            "split": "test",
            "config_signature": signature,
            "config_path": str(config_path.resolve()),
            "run_id": config["run_id"],
            "pair_count": 512,
            "budget": config["budget"],
            "spent": ledger["totals"]["allocation_cost"],
            "remaining_budget": config["budget"] - ledger["totals"]["allocation_cost"],
            "cost_unit": "gpu_hour",
            "allocation_only": True,
            "screening_role": TEST512_ONLINE_SCREENING_ROLE,
            "cost_mode": "non_oracle_calibrated",
            "cost_model_path": config["cost_model_path"],
            "cost_model_sha256": config["cost_model_sha256"],
            "information_weight_mode": "equal",
            "pairs_sha256": sha256_file(config["pairs_path"]),
            "input_tokens_sha256": config["online_input_tokens_sha256"],
            "revealed_vote_count": 4,
            "model_quality_evidence": False,
            "cost_ledger": ledger,
        }
        write_json(output_dir / "allocation_summary.json", summary)
        write_json(output_dir / "cost_ledger.json", ledger)
        return summary

    def test_mocked_success_and_valid_history_survive_full_revalidation(self):
        self._write_confirmation()
        with patch(
            "budgeted_pref.test512_online.run_online_allocation",
            side_effect=self._fake_online_run,
        ) as engine:
            report = self._run_one()
            resumed = self._run_one()
        self.assertEqual(engine.call_count, 2)
        for current in (report, resumed):
            self.assertEqual(current["invocation_status"], "completed")
            self.assertEqual(current["status"], "completed_online_test512_not_validated")
            self.assertEqual(current["completed_run_count"], 1)
            self.assertEqual(current["expected_run_count"], 12)
            self.assertFalse(current["model_quality_evidence"])
            self.assertFalse(current["test_labels_read"])
        run = self.generated["runs"][0]
        execution_path = Path(run["output_dir"]) / "online_execution_config.json"
        self.assertTrue(read_json(execution_path)["online_test512_allowed"])
        row = resumed["runs"][0]
        for field in ("summary_path", "cost_ledger_path", "labels_path", "trace_path"):
            self.assertTrue(Path(row[field]).is_file())
        self.assertEqual(
            row["confirmation_evaluation_sha256"],
            sha256_file(self.paths["confirmation_evaluation"]),
        )

    def test_tampered_completed_history_artifact_fails_before_engine(self):
        self._write_confirmation()
        with patch(
            "budgeted_pref.test512_online.run_online_allocation",
            side_effect=self._fake_online_run,
        ):
            report = self._run_one()
        summary_path = Path(report["runs"][0]["summary_path"])
        summary = read_json(summary_path)
        summary["run_id"] = "forged-history-run"
        write_json(summary_path, summary)
        with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
            with self.assertRaisesRegex(ValueError, "history summary hash mismatch"):
                self._run_one()
            engine.assert_not_called()

    def test_eleven_forged_passed_history_rows_never_complete_the_protocol(self):
        self._write_confirmation()
        evaluation_hash = sha256_file(self.paths["confirmation_evaluation"])
        generated_hash = sha256_file(self.paths["generated_configs"])
        forged_rows = []
        for run in self.generated["runs"][1:]:
            output = Path(run["output_dir"])
            forged_rows.append({
                "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
                "split": "test",
                "run_id": run["run_id"],
                "seed": run["seed"],
                "method": run["method"],
                "budget_id": run["budget_id"],
                "variant_id": run["variant_id"],
                "cost_mode": run["cost_mode"],
                "information_weight_mode": run["information_weight_mode"],
                "screening_role": run["screening_role"],
                "execution_mode": "online",
                "budget": run["online_budget"],
                "b0_gpu_hours": run["online_b0_gpu_hours"],
                "budget_fingerprint": run["online_budget_fingerprint"],
                "config_path": str(Path(run["config_path"]).resolve()),
                "output_dir": str(output.resolve()),
                "status": "completed_online",
                "validation_status": "passed",
                "spent": 0.0,
                "revealed_vote_count": 0,
                "summary_path": str((output / "allocation_summary.json").resolve()),
                "cost_ledger_path": str((output / "cost_ledger.json").resolve()),
                "labels_path": str((output / "labels.jsonl").resolve()),
                "trace_path": str((output / "allocation_trace.jsonl").resolve()),
                "summary_sha256": "0" * 64,
                "cost_ledger_sha256": "0" * 64,
                "labels_sha256": "0" * 64,
                "trace_sha256": "0" * 64,
                "confirmation_evaluation_sha256": evaluation_hash,
                "generated_configs_sha256": generated_hash,
            })
        forged_ids = sorted(row["run_id"] for row in forged_rows)
        write_json(self.paths["validation"], {
            "schema_version": 1,
            "status": "completed_online_test512_not_validated",
            "experiment_id": TEST512_ONLINE_EXPERIMENT_ID,
            "split": "test",
            "execution_mode": "online",
            "online_execution": True,
            "formal_seeds": list(TEST512_FORMAL_SEEDS),
            "expected_run_ids": sorted(run["run_id"] for run in self.generated["runs"]),
            "completed_run_ids": forged_ids,
            "expected_run_count": 12,
            "completed_run_count": 11,
            "runs": forged_rows,
            "confirmation_evaluation_sha256": evaluation_hash,
        })
        with patch("budgeted_pref.test512_online.run_online_allocation") as engine:
            with self.assertRaises(FileNotFoundError):
                self._run_one()
            engine.assert_not_called()
        current_execution = (
            Path(self.generated["runs"][0]["output_dir"]) / "online_execution_config.json"
        )
        self.assertFalse(current_execution.exists())


if __name__ == "__main__":
    unittest.main()
