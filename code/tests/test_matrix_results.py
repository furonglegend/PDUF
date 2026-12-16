import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.cost_ledger import build_run_ledger
from budgeted_pref.io_utils import read_json, sha256_file, write_json, write_jsonl
from budgeted_pref.matrix import (
    FORMAL_LINEAGE_FIELDS,
    FORMAL_RESULT_IDENTITY_FIELDS,
    FORMAL_SEEDS,
    build_matrix,
    formal_run_id,
    formal_shared_sft_id,
)
from budgeted_pref.model_loading import directory_sha256
from budgeted_pref.plotting import plot_cost_quality
from budgeted_pref.results import FORMAL_EXPLICIT_RESULT_FIELDS, summarize_results
from budgeted_pref.soft_dpo import write_training_pair_manifests


def pair_hash(pair_ids):
    payload = json.dumps(pair_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def matrix_row(run_id, seed, method="uniform_soft"):
    return {
        "run_id": run_id, "task": "h", "model": "m", "budget_id": "b", "seed": seed,
        "method": method, "budget": 1.0, "cost_unit": "gpu_hour", "training_token_budget": 100,
    }


def result_row(run_id, win_rate, allocation=0.5, tokens=100, method="uniform_soft", execution_mode="online"):
    gradient_method = method in {"sensitivity_only", "update_risk"}
    logit = 0.01 if gradient_method else 0.0
    gradient = 0.02 if gradient_method else 0.0
    ledger = build_run_ledger(
        run_id, method, "gpu_hour", execution_mode=execution_mode,
        controller_seconds=1.0, controller_cost_per_second=0.1,
        components={
            "revealed_judging_votes": allocation - 0.1 - logit - gradient,
            "logit_sensitivity": logit, "gradient_sensitivity": gradient,
            "training_model_loading": 0.05, "dpo_training": 0.1, "final_judging": 0.25,
        },
        sensitivity_mode="exact" if gradient_method else "none",
        common_one_time={"total_cost": 0.2, "amortization_rule": "equal_share_across_runs", "run_count": 2},
    )
    return {
        "run_id": run_id, "status": "completed", "win_rate": win_rate,
        "allocation_cost": ledger["totals"]["allocation_cost"],
        "judging_cost": ledger["totals"]["judging_cost"],
        "total_cost": ledger["totals"]["total_cost"],
        "training_tokens": tokens, "cost_ledger": ledger,
        "candidate_pair_ids_sha256": pair_hash(["pair-a", "pair-b"]),
        "epoch_pair_order_sha256": [pair_hash(["pair-b", "pair-a"])],
        "training_response_tokens_per_epoch": [tokens],
        "labels_sha256": hashlib.sha256(b"synthetic-training-labels").hexdigest(),
    }


class MatrixResultTests(unittest.TestCase):
    def test_matrix_counts_and_shared_sft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "candidate_pool_id": "pool", "tasks": ["h", "s"], "models": ["m"],
                "budgets": [{"id": "b", "value": 1, "unit": "gpu_hour"}], "seeds": [13, 37],
                "methods": ["uniform_soft", "update_risk"], "training_token_budget": 100,
                "nonpositive_score_action": "continue",
            }
            path = root / "config.json"
            write_json(path, config)
            rows = build_matrix(path, root / "matrix")
            self.assertEqual(len(rows), 8)
            self.assertEqual(len({r["run_id"] for r in rows}), 8)
            self.assertEqual(len({r["shared_sft_id"] for r in rows}), 4)
            self.assertTrue(all(r["status"] == "pending" and r["dpo_beta"] == 0.1 for r in rows))
            self.assertTrue(all(r["nonpositive_score_action"] == "continue" for r in rows))

    def test_real_result_summary_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_path = root / "matrix.jsonl"
            write_jsonl(matrix_path, [matrix_row("r1", 13)])
            result_path = root / "results.jsonl"
            write_jsonl(result_path, [result_row("r1", 0.6)])
            summary = summarize_results(result_path, matrix_path, root / "summary")
            self.assertEqual(summary[0]["win_rate_mean"], 0.6)
            self.assertEqual(summary[0]["comparison_status"], "complete_paired")
            self.assertTrue((root / "summary/paired_results.csv").exists())
            created = plot_cost_quality(root / "summary/summary.csv", root / "figures")
            self.assertEqual(len(created), 1)
            self.assertTrue(Path(created[0]).exists())
            self.assertTrue((root / "figures/cost_quality_h_m_total_cost.pdf").exists())
            self.assertIn("not confidence intervals", (root / "figures/total_cost_captions.txt").read_text())

    def test_no_completed_results_means_no_research_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix_path = root / "matrix.jsonl"
            result_path = root / "results.jsonl"
            write_jsonl(matrix_path, [matrix_row("r", 1)])
            write_jsonl(result_path, [{"run_id": "r", "status": "pending"}])
            summary = summarize_results(result_path, matrix_path, root / "summary")
            self.assertEqual(summary, [])
            metadata = read_json(root / "summary/summary_metadata.json")
            self.assertFalse(metadata["matrix_complete"])
            self.assertTrue((root / "summary/missing_matrix_cells.json").exists())
            created = plot_cost_quality(root / "summary/summary.csv", root / "figures")
            self.assertEqual(created, [])
            self.assertFalse(list((root / "figures").glob("*.png")))

    def test_common_seed_intersection_and_missing_cells_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            matrix = [
                matrix_row("u1", 1), matrix_row("u2", 2), matrix_row("u3", 3),
                matrix_row("r1", 1, "update_risk"), matrix_row("r2", 2, "update_risk"), matrix_row("r3", 3, "update_risk"),
            ]
            write_jsonl(root / "matrix.jsonl", matrix)
            # Independent means would misleadingly average uniform seeds 1,2 and
            # update-risk seeds 2,3. Only common seed 2 may enter the summary.
            write_jsonl(root / "results.jsonl", [
                result_row("u1", 0.5), result_row("u2", 0.7),
                result_row("r2", 0.4, method="update_risk"), result_row("r3", 0.8, method="update_risk"),
            ])
            summary = summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "summary")
            values = {row["method"]: row for row in summary}
            self.assertEqual(values["uniform_soft"]["win_rate_mean"], 0.7)
            self.assertEqual(values["update_risk"]["win_rate_mean"], 0.4)
            self.assertTrue(all(row["n_seeds"] == 1 and row["seeds"] == "2" for row in summary))
            self.assertTrue(all(row["comparison_status"] == "partial_common_seed_intersection" for row in summary))
            metadata = read_json(root / "summary/summary_metadata.json")
            self.assertFalse(metadata["matrix_complete"])
            self.assertEqual(metadata["missing_matrix_cell_count"], 2)
            self.assertEqual(metadata["paired_result_count"], 2)
            self.assertTrue((root / "summary/missing_matrix_cells.json").exists())

    def test_budget_and_training_token_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "matrix.jsonl", [matrix_row("r", 1)])
            write_jsonl(root / "results.jsonl", [result_row("r", 0.5, allocation=1.1)])
            with self.assertRaisesRegex(ValueError, "allocation_cost exceeds"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")
            write_jsonl(root / "results.jsonl", [result_row("r", 0.5, tokens=101)])
            with self.assertRaisesRegex(ValueError, "training_tokens exceeds"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

    def test_total_cost_cannot_omit_allocation_or_judging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "matrix.jsonl", [matrix_row("r", 1)])
            row = result_row("r", 0.5)
            row["total_cost"] = 0.5
            write_jsonl(root / "results.jsonl", [row])
            with self.assertRaisesRegex(ValueError, "total_cost"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

    def test_results_read_costs_from_external_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "matrix.jsonl", [matrix_row("r", 1)])
            row = result_row("r", 0.5)
            ledger = row.pop("cost_ledger")
            for field in ("allocation_cost", "judging_cost", "total_cost"):
                row.pop(field)
            write_json(root / "ledger.json", ledger)
            row["cost_ledger_path"] = str(root / "ledger.json")
            write_jsonl(root / "results.jsonl", [row])
            summary = summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")
            self.assertEqual(summary[0]["allocation_cost_mean"], ledger["totals"]["allocation_cost"])
            self.assertEqual(summary[0]["total_cost_mean"], ledger["totals"]["total_cost"])

    def test_missing_or_offline_ledger_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "matrix.jsonl", [matrix_row("r", 1)])
            row = result_row("r", 0.5)
            del row["cost_ledger"]
            write_jsonl(root / "results.jsonl", [row])
            with self.assertRaisesRegex(ValueError, "cost ledger"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")
            write_jsonl(root / "results.jsonl", [result_row("r", 0.5, execution_mode="offline_replay")])
            with self.assertRaisesRegex(ValueError, "offline replay"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

    def test_completed_training_evidence_is_required_and_pending_is_exempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "matrix.jsonl", [matrix_row("r", 1)])
            for field in (
                "candidate_pair_ids_sha256", "epoch_pair_order_sha256",
                "training_response_tokens_per_epoch",
            ):
                with self.subTest(missing=field):
                    row = result_row("r", 0.5)
                    del row[field]
                    write_jsonl(root / "results.jsonl", [row])
                    with self.assertRaisesRegex(ValueError, f"lacks {field}"):
                        summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

            row = result_row("r", 0.5)
            row["training_response_tokens_per_epoch"] = [99]
            write_jsonl(root / "results.jsonl", [row])
            with self.assertRaisesRegex(ValueError, "does not equal per-epoch response tokens"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

            row = result_row("r", 0.5)
            row["epoch_pair_order_sha256"] = ["b" * 64, "d" * 64]
            write_jsonl(root / "results.jsonl", [row])
            with self.assertRaisesRegex(ValueError, "invalid training_response_tokens_per_epoch"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

            write_jsonl(root / "results.jsonl", [{"run_id": "r", "status": "pending"}])
            self.assertEqual(summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "pending"), [])

    def test_common_seed_training_evidence_matches_exactly_but_labels_may_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "matrix.jsonl", [
                matrix_row("u", 1), matrix_row("r", 1, "update_risk"),
            ])
            uniform = result_row("u", 0.5)
            update = result_row("r", 0.6, method="update_risk")
            update["labels_sha256"] = "d" * 64
            write_jsonl(root / "results.jsonl", [uniform, update])
            summary = summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")
            self.assertEqual(len(summary), 2)
            metadata = read_json(root / "out/summary_metadata.json")
            self.assertIn("labels_sha256 is not a pairing field", metadata["paired_training_rule"])

            for field, value in (
                ("candidate_pair_ids_sha256", "e" * 64),
                ("epoch_pair_order_sha256", ["f" * 64]),
            ):
                with self.subTest(mismatched=field):
                    changed = result_row("r", 0.6, method="update_risk")
                    changed[field] = value
                    write_jsonl(root / "results.jsonl", [uniform, changed])
                    with self.assertRaisesRegex(ValueError, f"inconsistent {field}"):
                        summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

            changed = result_row("r", 0.6, tokens=99, method="update_risk")
            write_jsonl(root / "results.jsonl", [uniform, changed])
            with self.assertRaisesRegex(ValueError, "inconsistent training_tokens"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")

            uniform["epoch_pair_order_sha256"] = ["b" * 64, "d" * 64]
            uniform["training_response_tokens_per_epoch"] = [40, 60]
            changed = result_row("r", 0.6, method="update_risk")
            changed["epoch_pair_order_sha256"] = ["b" * 64, "d" * 64]
            changed["training_response_tokens_per_epoch"] = [50, 50]
            write_jsonl(root / "results.jsonl", [uniform, changed])
            with self.assertRaisesRegex(ValueError, "inconsistent training_response_tokens_per_epoch"):
                summarize_results(root / "results.jsonl", root / "matrix.jsonl", root / "out")


class FormalFreezeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.candidate_path = self.root / "candidate_pool_manifest.json"
        self.evaluation_path = self.root / "evaluation_manifest.json"
        write_json(self.candidate_path, {
            "schema_version": 1, "synthetic_pairs": ["pair-a", "pair-b"],
        })
        write_json(self.evaluation_path, {
            "schema_version": 1, "evaluation": "fixed-synthetic-formal-evaluation",
        })
        self.sft_entries = []
        self.sft_artifacts = {}
        for seed in FORMAL_SEEDS:
            self._make_sft(seed)
        self.config_path = self.root / "matrix_config.json"
        self.config = {
            "formal_freeze": {
                "candidate_pool_manifest": {
                    "path": str(self.candidate_path),
                    "sha256": sha256_file(self.candidate_path),
                },
                "evaluation_manifest": {
                    "path": str(self.evaluation_path),
                    "sha256": sha256_file(self.evaluation_path),
                },
                "shared_sft_manifests": self.sft_entries,
            },
            "tasks": ["h"],
            "models": ["m"],
            "budgets": [{"id": "b", "value": 1.0, "unit": "gpu_hour"}],
            "seeds": list(FORMAL_SEEDS),
            "methods": ["uniform_soft", "update_risk"],
            "active_dpo_lambda": 0.25,
            "training_token_budget": 100,
            "nonpositive_score_action": "continue",
            "dpo_beta": 0.1,
        }

    def tearDown(self):
        self.temporary.cleanup()

    def _make_sft(self, seed):
        base = self.root / "sft" / f"seed{seed}"
        adapter = base / "adapter"
        write_json(adapter / "adapter_config.json", {"synthetic_seed": seed})
        (adapter / "weights.bin").write_bytes(f"synthetic-adapter-{seed}".encode("utf-8"))
        adapter_hash = directory_sha256(adapter)
        metadata = base / "sft_adapter_metadata.json"
        write_json(metadata, {
            "status": "completed",
            "checkpoint_type": "sft_adapter_only",
            "merged_checkpoint_written": False,
            "adapter_path": str(adapter.resolve()),
            "sft_adapter_sha256": adapter_hash,
            "training_tokens": 100,
        })
        manifest = base / "shared_sft_manifest.json"
        write_json(manifest, {
            "task": "h",
            "model": "m",
            "seed": seed,
            "adapter": {"path": str(adapter.resolve()), "sha256": adapter_hash},
            "metadata": {"path": str(metadata.resolve()), "sha256": sha256_file(metadata)},
        })
        entry = {
            "task": "h", "model": "m", "seed": seed,
            "path": str(manifest.resolve()), "sha256": sha256_file(manifest),
        }
        self.sft_entries.append(entry)
        self.sft_artifacts[seed] = {
            "adapter": adapter,
            "weights": adapter / "weights.bin",
            "metadata": metadata,
            "manifest": manifest,
            "entry": entry,
        }

    def _build(self, output_name="formal_matrix"):
        write_json(self.config_path, self.config)
        return build_matrix(self.config_path, self.root / output_name)

    def _formal_results(self, rows):
        results = []
        outcome_values = {
            13: [1, 0, 0.5, 0.5],
            37: [1, 1, 0.5, 0.5],
            101: [1, 1, 1, 0.5],
        }
        for planned in rows:
            run_dir = self.root / "formal_run_artifacts" / planned["run_id"]
            identity = {
                "run_id": planned["run_id"], "task": planned["task"],
                "model": planned["model"], "budget_id": planned["budget_id"],
                "seed": planned["seed"], "method": planned["method"],
            }
            references = write_training_pair_manifests(
                run_dir, ["pair-a", "pair-b"],
                [["pair-b", "pair-a"], ["pair-a", "pair-b"]], [40, 60],
                run_identity=identity,
            )
            candidate = read_json(references["candidate_pair_manifest"]["path"])
            epochs = read_json(references["epoch_pair_order_manifest"]["path"])
            metrics_path = run_dir / "training_metrics.json"
            metrics = {
                **identity, "schema_version": 1, "status": "completed",
                "method": "soft_label_dpo", "matrix_method": planned["method"],
                "beta": planned["dpo_beta"], "active_dpo_lambda": planned["active_dpo_lambda"],
                "candidate_pool_manifest": {
                    "path": planned["candidate_pool_manifest_path"],
                    "sha256": planned["candidate_pool_manifest_sha256"],
                },
                "shared_sft_manifest": {
                    "path": planned["shared_sft_manifest_path"],
                    "sha256": planned["shared_sft_manifest_sha256"],
                },
                "shared_sft_metadata": {
                    "path": planned["shared_sft_metadata_path"],
                    "sha256": planned["shared_sft_metadata_sha256"],
                },
                "shared_sft_adapter": planned["shared_sft_adapter_path"],
                "sft_adapter_sha256": planned["shared_sft_adapter_sha256"],
                "model_initialization": {
                    "adapter_metadata_path": planned["shared_sft_metadata_path"],
                    "sft_adapter_sha256": planned["shared_sft_adapter_sha256"],
                },
                "lora_random_state": planned["seed"], "unique_pairs": 2,
                "pair_forward_count": 4, "training_tokens": 100,
                "training_response_tokens": 100,
                "candidate_pair_ids_sha256": candidate["candidate_pair_ids_sha256"],
                "epoch_pair_order_sha256": epochs["epoch_pair_order_sha256"],
                "training_response_tokens_per_epoch": epochs["training_response_tokens_per_epoch"],
                **references, "measured_training_gpu_hours": 0.1,
                "measured_model_load_gpu_hours": 0.05, "cost_unit": "gpu_hour",
            }
            write_json(metrics_path, metrics)
            training_reference = {"path": str(metrics_path.resolve()), "sha256": sha256_file(metrics_path)}
            gradient_method = planned["method"] in {"sensitivity_only", "update_risk"}
            logit = 0.01 if gradient_method else 0.0
            gradient = 0.02 if gradient_method else 0.0
            allocation_components = {
                "revealed_judging_votes": 0.4 - logit - gradient,
                "logit_sensitivity": logit, "gradient_sensitivity": gradient,
            }
            allocation_ledger = build_run_ledger(
                planned["run_id"], planned["method"], "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.1,
                components=allocation_components,
                sensitivity_mode="exact" if gradient_method else "none",
                run_metadata={"seed": planned["seed"], "model": planned["model"]},
            )
            allocation_path = run_dir / "allocation_summary.json"
            write_json(allocation_path, {
                "schema_version": 1, "method": planned["method"], "status": "completed_online",
                "execution_mode": "online", "online_execution": True,
                "run_id": planned["run_id"], "pair_count": 2,
                "budget": planned["budget"], "spent": allocation_ledger["totals"]["allocation_cost"],
                "cost_unit": "gpu_hour", "cost_ledger": allocation_ledger,
            })
            evaluation_path = run_dir / "final_evaluation.json"
            values = outcome_values[planned["seed"]]
            write_json(evaluation_path, {
                **identity, "schema_version": 1, "status": "completed",
                "execution_mode": "online", "cost_unit": "gpu_hour",
                "evaluation_manifest": {
                    "path": planned["evaluation_manifest_path"],
                    "sha256": planned["evaluation_manifest_sha256"],
                },
                "pair_outcomes": [
                    {"pair_id": f"evaluation-{index}", "outcome": value, "judging_cost": 0.0625}
                    for index, value in enumerate(values)
                ],
                "pair_count": len(values), "win_rate": sum(values) / len(values),
                "measured_final_judging_gpu_hours": 0.25,
            })
            evaluation_reference = {
                "path": str(evaluation_path.resolve()), "sha256": sha256_file(evaluation_path),
            }
            ledger = build_run_ledger(
                planned["run_id"], planned["method"], "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.1,
                components={
                    **allocation_components, "training_model_loading": 0.05,
                    "dpo_training": 0.1, "final_judging": 0.25,
                },
                sensitivity_mode="exact" if gradient_method else "none",
                common_one_time={
                    "total_cost": 0.2, "amortization_rule": "equal_share_across_runs", "run_count": 2,
                },
                sources={
                    "training_metrics": training_reference,
                    "allocation_summary": {
                        "path": str(allocation_path.resolve()), "sha256": sha256_file(allocation_path),
                    },
                    "final_evaluation": evaluation_reference,
                },
            )
            ledger_path = run_dir / "cost_ledger.json"
            write_json(ledger_path, ledger)
            results.append({
                **identity, "status": "completed", "budget": planned["budget"],
                "cost_unit": planned["cost_unit"],
                "training_token_budget": planned["training_token_budget"],
                "dpo_beta": planned["dpo_beta"],
                **{field: planned[field] for field in FORMAL_RESULT_IDENTITY_FIELDS},
                "win_rate": sum(values) / len(values),
                "allocation_cost": ledger["totals"]["allocation_cost"],
                "judging_cost": ledger["totals"]["judging_cost"],
                "total_cost": ledger["totals"]["total_cost"], "training_tokens": 100,
                "candidate_pair_ids_sha256": candidate["candidate_pair_ids_sha256"],
                "epoch_pair_order_sha256": epochs["epoch_pair_order_sha256"],
                "training_response_tokens_per_epoch": epochs["training_response_tokens_per_epoch"],
                "labels_sha256": hashlib.sha256(b"synthetic-training-labels").hexdigest(),
                "training_metrics": training_reference, **references,
                "final_evaluation": evaluation_reference,
                "cost_ledger_path": str(ledger_path.resolve()),
                "cost_ledger_sha256": sha256_file(ledger_path),
            })
        return results

    def test_formal_plan_binds_real_lineage_config_and_active_lambda(self):
        rows = self._build()
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({row["run_id"] for row in rows}), 6)
        self.assertEqual(len({row["shared_sft_id"] for row in rows}), 3)
        self.assertEqual({row["seed"] for row in rows}, set(FORMAL_SEEDS))
        self.assertTrue(all(row["status"] == "pending" for row in rows))
        self.assertTrue(all(row["active_dpo_lambda"] == 0.25 for row in rows))
        self.assertTrue(all("candidate_pool_id" not in row for row in rows))
        for row in rows:
            self.assertEqual(
                row["candidate_pool_manifest_sha256"], sha256_file(self.candidate_path),
            )
            self.assertEqual(
                row["evaluation_manifest_sha256"], sha256_file(self.evaluation_path),
            )
            self.assertEqual(
                row["shared_sft_adapter_sha256"],
                directory_sha256(row["shared_sft_adapter_path"]),
            )
            self.assertEqual(
                row["shared_sft_metadata_sha256"],
                sha256_file(row["shared_sft_metadata_path"]),
            )
            self.assertEqual(
                row["resolved_matrix_config_sha256"],
                sha256_file(row["resolved_matrix_config_path"]),
            )
        original = {(row["seed"], row["method"]): row for row in rows}
        self.config["active_dpo_lambda"] = 0.5
        changed = self._build()
        for row in changed:
            previous = original[(row["seed"], row["method"])]
            self.assertNotEqual(row["run_id"], previous["run_id"])
            self.assertNotEqual(row["shared_sft_id"], previous["shared_sft_id"])

    def test_every_formal_lineage_field_changes_deterministic_identity(self):
        row = self._build()[0]
        for field in FORMAL_LINEAGE_FIELDS:
            with self.subTest(lineage=field):
                changed = copy.deepcopy(row)
                changed[field] = f"{row[field]}-changed"
                self.assertNotEqual(formal_run_id(changed), row["run_id"])
                self.assertNotEqual(formal_shared_sft_id(changed), row["shared_sft_id"])
        for field in ("task", "model", "seed", "active_dpo_lambda"):
            with self.subTest(shared_identity=field):
                changed = copy.deepcopy(row)
                increment = (
                    1 if field == "seed"
                    else 0.5 if field == "active_dpo_lambda"
                    else "-changed"
                )
                changed[field] = row[field] + increment
                self.assertNotEqual(formal_run_id(changed), row["run_id"])
                self.assertNotEqual(formal_shared_sft_id(changed), row["shared_sft_id"])
        for field in ("budget_id", "method"):
            with self.subTest(run_only_identity=field):
                changed = copy.deepcopy(row)
                changed[field] = f"{row[field]}-changed"
                self.assertNotEqual(formal_run_id(changed), row["run_id"])
                self.assertEqual(formal_shared_sft_id(changed), row["shared_sft_id"])

    def test_formal_plan_requires_exact_seeds_sft_coverage_and_adapter_only(self):
        self.config["seeds"] = [13, 37]
        with self.assertRaisesRegex(ValueError, r"exactly \[13, 37, 101\]"):
            self._build("invalid_seeds")
        self.config["seeds"] = list(FORMAL_SEEDS)

        removed = self.config["formal_freeze"]["shared_sft_manifests"].pop()
        with self.assertRaisesRegex(ValueError, "exactly one shared SFT manifest"):
            self._build("missing_sft")
        self.config["formal_freeze"]["shared_sft_manifests"].append(removed)

        self.config["candidate_pool_id"] = "REPLACE_WITH_MANIFEST_SHA256"
        with self.assertRaisesRegex(ValueError, "forbids candidate_pool_id"):
            self._build("placeholder")
        del self.config["candidate_pool_id"]

        artifacts = self.sft_artifacts[13]
        metadata = read_json(artifacts["metadata"])
        metadata["merged_checkpoint_written"] = True
        write_json(artifacts["metadata"], metadata)
        manifest = read_json(artifacts["manifest"])
        manifest["metadata"]["sha256"] = sha256_file(artifacts["metadata"])
        write_json(artifacts["manifest"], manifest)
        artifacts["entry"]["sha256"] = sha256_file(artifacts["manifest"])
        with self.assertRaisesRegex(ValueError, "adapter-only SFT metadata"):
            self._build("merged_sft")

    def test_formal_completed_results_validate_every_artifact_hash(self):
        rows = self._build()
        matrix_path = self.root / "formal_matrix/experiment_matrix.jsonl"
        results_path = self.root / "formal_results.jsonl"
        write_jsonl(results_path, self._formal_results(rows))
        summary = summarize_results(results_path, matrix_path, self.root / "complete_summary")
        self.assertEqual(len(summary), 2)
        self.assertTrue(all(row["matrix_complete"] for row in summary))
        self.assertTrue(all(row["n_seeds"] == 3 for row in summary))
        self.assertTrue(all(row["comparison_status"] == "complete_paired" for row in summary))
        metadata = read_json(self.root / "complete_summary/summary_metadata.json")
        self.assertEqual(metadata["comparison_status"], "complete_paired")
        self.assertEqual(metadata["paired_result_count"], 6)
        self.assertFalse(metadata["partial_means_suppressed"])

        targets = {
            "candidate": self.candidate_path,
            "evaluation": self.evaluation_path,
            "resolved_config": self.root / "formal_matrix/resolved_matrix_config.json",
            "sft_manifest": self.sft_artifacts[13]["manifest"],
            "sft_metadata": self.sft_artifacts[13]["metadata"],
            "adapter": self.sft_artifacts[13]["weights"],
        }
        for case, path in targets.items():
            with self.subTest(tampered=case):
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b" ")
                    with self.assertRaises(ValueError):
                        summarize_results(
                            results_path, matrix_path, self.root / f"tampered_{case}",
                        )
                finally:
                    path.write_bytes(original)

    def test_formal_incomplete_matrix_suppresses_all_partial_means(self):
        rows = self._build()
        results = self._formal_results(rows)
        results = [
            row for row in results
            if not (row["method"] == "update_risk" and row["seed"] == 101)
        ]
        matrix_path = self.root / "formal_matrix/experiment_matrix.jsonl"
        results_path = self.root / "incomplete_results.jsonl"
        write_jsonl(results_path, results)
        summary = summarize_results(results_path, matrix_path, self.root / "incomplete_summary")
        self.assertEqual(summary, [])
        metadata = read_json(self.root / "incomplete_summary/summary_metadata.json")
        self.assertFalse(metadata["matrix_complete"])
        self.assertEqual(metadata["comparison_status"], "incomplete")
        self.assertTrue(metadata["partial_means_suppressed"])
        self.assertEqual(metadata["completed_result_count"], 5)
        self.assertEqual(metadata["paired_result_count"], 0)
        self.assertEqual(metadata["summary_row_count"], 0)
        self.assertNotIn(
            "partial_common_seed_intersection",
            (self.root / "incomplete_summary/summary.csv").read_text(),
        )
        self.assertTrue((self.root / "incomplete_summary/missing_inputs.json").exists())

    def test_gpt_oss_protocol_integrates_and_incomplete_matrix_stays_suppressed(self):
        from unittest import mock
        from tests.test_formal_gpt_oss_evaluation import (
            FakeTokenizer,
            adapter_reference,
            execute_synthetic,
            freeze_synthetic_manifest,
            make_run_config,
        )

        _, manifest_reference = freeze_synthetic_manifest(self.root / "gpt_oss_freeze")
        self.evaluation_path = Path(manifest_reference["path"])
        self.config["formal_freeze"]["evaluation_manifest"] = manifest_reference
        self.config["tasks"] = ["helpfulness"]
        for seed, artifacts in self.sft_artifacts.items():
            base_dir = self.root / "gpt_oss_base" / f"seed{seed}"
            write_json(base_dir / "config.json", {"synthetic_base": seed})
            metadata = read_json(artifacts["metadata"])
            metadata["base_model_path"] = str(base_dir.resolve())
            metadata["base_model_revision"] = "b" * 40
            write_json(artifacts["metadata"], metadata)
            manifest = read_json(artifacts["manifest"])
            manifest["task"] = "helpfulness"
            manifest["metadata"]["sha256"] = sha256_file(artifacts["metadata"])
            write_json(artifacts["manifest"], manifest)
            artifacts["entry"]["task"] = "helpfulness"
            artifacts["entry"]["sha256"] = sha256_file(artifacts["manifest"])
        rows = self._build("gpt_oss_matrix")
        results = self._formal_results(rows)
        planned_by_run = {row["run_id"]: row for row in rows}
        for result in results:
            planned = planned_by_run[result["run_id"]]
            run_root = self.root / "gpt_oss_runs" / planned["run_id"]
            dpo_adapter = adapter_reference(run_root, "dpo_adapter")
            sft_adapter = {
                "path": planned["shared_sft_adapter_path"],
                "sha256": planned["shared_sft_adapter_sha256"],
            }
            metrics_path = Path(result["training_metrics"]["path"])
            metrics = read_json(metrics_path)
            metadata = read_json(planned["shared_sft_metadata_path"])
            metrics["dpo_adapter"] = dpo_adapter
            metrics["base_model_path"] = metadata["base_model_path"]
            metrics["base_model_revision"] = metadata["base_model_revision"]
            write_json(metrics_path, metrics)
            training_reference = {
                "path": str(metrics_path.resolve()), "sha256": sha256_file(metrics_path),
            }
            result["training_metrics"] = training_reference
            metadata_reference = {
                "path": planned["shared_sft_metadata_path"],
                "sha256": planned["shared_sft_metadata_sha256"],
            }
            config_path = make_run_config(
                run_root, manifest_reference, sft_adapter, dpo_adapter,
                run_id=planned["run_id"], method=planned["method"], matrix_seed=planned["seed"],
                training_metrics_reference=training_reference,
                shared_sft_metadata_reference=metadata_reference,
            )
            evaluation, _, _ = execute_synthetic(config_path)
            evaluation_path = Path(result["final_evaluation"]["path"])
            write_json(evaluation_path, evaluation)
            evaluation_reference = {
                "path": str(evaluation_path.resolve()), "sha256": sha256_file(evaluation_path),
            }

            ledger_path = Path(result["cost_ledger_path"])
            ledger = read_json(ledger_path)
            previous_cost = ledger["components"]["final_judging"]
            measured_cost = evaluation["measured_final_judging_gpu_hours"]
            ledger["components"]["final_judging"] = measured_cost
            ledger["totals"]["judging_cost"] = measured_cost
            response_components = {
                "response_model_loading": "model_load_gpu_hours",
                "response_generation": "generation_gpu_hours",
                "response_model_unloading": "model_unload_gpu_hours",
            }
            for component, cost_field in response_components.items():
                ledger["components"][component] = sum(
                    evaluation[f"{side}_response_generation"]["generation_costs"][cost_field]
                    for side in ("trained", "base")
                )
            response_cost = sum(ledger["components"][component] for component in response_components)
            ledger["totals"]["response_generation_cost"] = response_cost
            ledger["totals"]["total_cost"] += measured_cost - previous_cost + response_cost
            ledger["sources"]["training_metrics"] = training_reference
            ledger["sources"]["final_evaluation"] = evaluation_reference
            for side in ("trained", "base"):
                ledger["sources"][f"{side}_response_generation"] = evaluation[f"{side}_response_generation_evidence"]
            write_json(ledger_path, ledger)
            result.update({
                "training_metrics": training_reference,
                "final_evaluation": evaluation_reference,
                "win_rate": evaluation["win_rate"],
                "judging_cost": ledger["totals"]["judging_cost"],
                "total_cost": ledger["totals"]["total_cost"],
                "cost_ledger_sha256": sha256_file(ledger_path),
            })

        matrix_path = self.root / "gpt_oss_matrix/experiment_matrix.jsonl"
        results_path = self.root / "gpt_oss_results.jsonl"
        write_jsonl(results_path, results)
        with mock.patch(
            "budgeted_pref.formal_gpt_oss_evaluation._default_tokenizer_factory",
            side_effect=lambda model, revision: FakeTokenizer(),
        ):
            summary = summarize_results(results_path, matrix_path, self.root / "gpt_oss_complete")
            self.assertEqual(len(summary), 2)
            self.assertTrue(all(row["comparison_status"] == "complete_paired" for row in summary))
            metadata = read_json(self.root / "gpt_oss_complete/summary_metadata.json")
            self.assertEqual(metadata["completed_result_count"], 6)
            self.assertEqual(metadata["paired_result_count"], 6)
            self.assertFalse(metadata["partial_means_suppressed"])

            incomplete = [
                row for row in results
                if not (row["method"] == "update_risk" and row["seed"] == 101)
            ]
            write_jsonl(results_path, incomplete)
            partial = summarize_results(results_path, matrix_path, self.root / "gpt_oss_incomplete")
            self.assertEqual(partial, [])
            metadata = read_json(self.root / "gpt_oss_incomplete/summary_metadata.json")
            self.assertEqual(metadata["completed_result_count"], 5)
            self.assertEqual(metadata["paired_result_count"], 0)
            self.assertTrue(metadata["partial_means_suppressed"])

    def test_formal_completed_identity_and_same_cell_training_are_mandatory(self):
        rows = self._build()
        matrix_path = self.root / "formal_matrix/experiment_matrix.jsonl"
        results_path = self.root / "identity_results.jsonl"
        baseline = self._formal_results(rows)
        for field in FORMAL_EXPLICIT_RESULT_FIELDS:
            if field in {"run_id", "status"}:
                continue
            with self.subTest(missing=field):
                results = copy.deepcopy(baseline)
                del results[0][field]
                write_jsonl(results_path, results)
                with self.assertRaisesRegex(ValueError, f"lacks explicit {field}"):
                    summarize_results(results_path, matrix_path, self.root / "missing_identity")

        results = copy.deepcopy(baseline)
        changed = next(
            row for row in results if row["method"] == "update_risk" and row["seed"] == 13
        )
        epoch_path = Path(changed["epoch_pair_order_manifest"]["path"])
        epochs = read_json(epoch_path)
        epochs["epochs"][0]["training_response_tokens"] = 39
        epochs["training_response_tokens_per_epoch"] = [39, 60]
        write_json(epoch_path, epochs)
        changed["epoch_pair_order_manifest"]["sha256"] = sha256_file(epoch_path)
        metrics_path = Path(changed["training_metrics"]["path"])
        metrics = read_json(metrics_path)
        metrics["epoch_pair_order_manifest"] = changed["epoch_pair_order_manifest"]
        metrics["training_response_tokens_per_epoch"] = [39, 60]
        metrics["training_tokens"] = 99
        metrics["training_response_tokens"] = 99
        write_json(metrics_path, metrics)
        changed["training_metrics"]["sha256"] = sha256_file(metrics_path)
        ledger_path = Path(changed["cost_ledger_path"])
        ledger = read_json(ledger_path)
        ledger["sources"]["training_metrics"] = changed["training_metrics"]
        write_json(ledger_path, ledger)
        changed["cost_ledger_sha256"] = sha256_file(ledger_path)
        changed["training_tokens"] = 99
        changed["training_response_tokens_per_epoch"] = [39, 60]
        write_jsonl(results_path, results)
        with self.assertRaisesRegex(ValueError, "inconsistent training_tokens"):
            summarize_results(results_path, matrix_path, self.root / "mismatched_training")

    def test_formal_completed_recomputes_self_reported_measurements(self):
        rows = self._build()
        matrix_path = self.root / "formal_matrix/experiment_matrix.jsonl"
        results_path = self.root / "recomputed_results.jsonl"
        baseline = self._formal_results(rows)
        for field, value in (
            ("win_rate", 0.99),
            ("candidate_pair_ids_sha256", pair_hash(["different-pair"])),
            ("epoch_pair_order_sha256", [pair_hash(["pair-a"]), pair_hash(["pair-b"])]),
            ("training_response_tokens_per_epoch", [50, 50]),
        ):
            with self.subTest(self_reported=field):
                results = copy.deepcopy(baseline)
                results[0][field] = value
                write_jsonl(results_path, results)
                with self.assertRaises(ValueError):
                    summarize_results(results_path, matrix_path, self.root / "recomputed_summary")
        results = copy.deepcopy(baseline)
        results[0]["training_tokens"] = 99
        results[0]["training_response_tokens_per_epoch"] = [39, 60]
        write_jsonl(results_path, results)
        with self.assertRaises(ValueError):
            summarize_results(results_path, matrix_path, self.root / "recomputed_tokens")

    def test_formal_ledger_requires_real_sources_and_reconciles_costs(self):
        rows = self._build()
        matrix_path = self.root / "formal_matrix/experiment_matrix.jsonl"
        results_path = self.root / "ledger_source_results.jsonl"
        baseline = self._formal_results(rows)
        original_ledger_path = Path(baseline[0]["cost_ledger_path"])
        for source in ("training_metrics", "allocation_summary", "final_evaluation"):
            with self.subTest(missing_source=source):
                results = copy.deepcopy(baseline)
                ledger_path = original_ledger_path.with_name(f"cost_ledger_missing_{source}.json")
                ledger = read_json(original_ledger_path)
                del ledger["sources"][source]
                write_json(ledger_path, ledger)
                results[0]["cost_ledger_path"] = str(ledger_path.resolve())
                results[0]["cost_ledger_sha256"] = sha256_file(ledger_path)
                write_jsonl(results_path, results)
                with self.assertRaisesRegex(ValueError, f"lacks {source} source"):
                    summarize_results(results_path, matrix_path, self.root / "missing_ledger_source")

        results = copy.deepcopy(baseline)
        original_evaluation_path = Path(results[0]["final_evaluation"]["path"])
        evaluation_path = original_evaluation_path.with_name("final_evaluation_bad_cost.json")
        shutil.copy(original_evaluation_path, evaluation_path)
        evaluation = read_json(evaluation_path)
        evaluation["pair_outcomes"][0]["judging_cost"] = 0.125
        evaluation["measured_final_judging_gpu_hours"] = 0.3125
        write_json(evaluation_path, evaluation)
        results[0]["final_evaluation"] = {
            "path": str(evaluation_path.resolve()), "sha256": sha256_file(evaluation_path),
        }
        ledger_path = original_ledger_path.with_name("cost_ledger_bad_final.json")
        ledger = read_json(original_ledger_path)
        ledger["sources"]["final_evaluation"] = results[0]["final_evaluation"]
        write_json(ledger_path, ledger)
        results[0]["cost_ledger_path"] = str(ledger_path.resolve())
        results[0]["cost_ledger_sha256"] = sha256_file(ledger_path)
        write_jsonl(results_path, results)
        with self.assertRaisesRegex(ValueError, "final judging cost does not recompute"):
            summarize_results(results_path, matrix_path, self.root / "bad_final_cost")

        results = copy.deepcopy(baseline)
        ledger_path = original_ledger_path.with_name("cost_ledger_bad_training.json")
        ledger = read_json(original_ledger_path)
        ledger["components"]["dpo_training"] = 0.2
        ledger["totals"]["training_cost"] += 0.1
        ledger["totals"]["total_cost"] += 0.1
        write_json(ledger_path, ledger)
        results[0]["cost_ledger_path"] = str(ledger_path.resolve())
        results[0]["cost_ledger_sha256"] = sha256_file(ledger_path)
        results[0]["total_cost"] = ledger["totals"]["total_cost"]
        write_jsonl(results_path, results)
        with self.assertRaisesRegex(ValueError, "DPO training cost does not reconcile"):
            summarize_results(results_path, matrix_path, self.root / "bad_training_cost")

    def test_formal_matrix_rejects_resolved_config_lineage_substitution(self):
        rows = self._build()
        resolved_path = self.root / "formal_matrix/resolved_matrix_config.json"
        resolved_hash = sha256_file(resolved_path)
        results_path = self.root / "substituted_results.jsonl"
        write_jsonl(results_path, [])
        for prefix in ("candidate_pool_manifest", "evaluation_manifest"):
            with self.subTest(substituted=prefix):
                changed = copy.deepcopy(rows)
                alternate = self.root / f"alternate_{prefix}.json"
                write_json(alternate, {"synthetic_alternate": prefix})
                for row in changed:
                    row[f"{prefix}_path"] = str(alternate.resolve())
                    row[f"{prefix}_sha256"] = sha256_file(alternate)
                    row["shared_sft_id"] = formal_shared_sft_id(row)
                    row["run_id"] = formal_run_id(row)
                self.assertNotEqual(changed[0]["run_id"], rows[0]["run_id"])
                matrix_path = self.root / f"substituted_{prefix}.jsonl"
                write_jsonl(matrix_path, changed)
                with self.assertRaisesRegex(ValueError, f"{prefix} does not match its resolved config"):
                    summarize_results(results_path, matrix_path, self.root / "substituted_common")
                self.assertEqual(sha256_file(resolved_path), resolved_hash)

        changed = copy.deepcopy(rows)
        alternate = self.root / "sft/seed13-alternate"
        shutil.copytree(self.root / "sft/seed13", alternate)
        adapter = alternate / "adapter"
        (adapter / "weights.bin").write_bytes(b"different-synthetic-adapter")
        adapter_hash = directory_sha256(adapter)
        metadata_path = alternate / "sft_adapter_metadata.json"
        metadata = read_json(metadata_path)
        metadata["adapter_path"] = str(adapter.resolve())
        metadata["sft_adapter_sha256"] = adapter_hash
        write_json(metadata_path, metadata)
        manifest_path = alternate / "shared_sft_manifest.json"
        manifest = read_json(manifest_path)
        manifest["adapter"] = {"path": str(adapter.resolve()), "sha256": adapter_hash}
        manifest["metadata"] = {
            "path": str(metadata_path.resolve()), "sha256": sha256_file(metadata_path),
        }
        write_json(manifest_path, manifest)
        lineage = {
            "shared_sft_manifest_path": str(manifest_path.resolve()),
            "shared_sft_manifest_sha256": sha256_file(manifest_path),
            "shared_sft_adapter_path": str(adapter.resolve()),
            "shared_sft_adapter_sha256": adapter_hash,
            "shared_sft_metadata_path": str(metadata_path.resolve()),
            "shared_sft_metadata_sha256": sha256_file(metadata_path),
        }
        for row in changed:
            if row["seed"] == 13:
                row.update(lineage)
                row["shared_sft_id"] = formal_shared_sft_id(row)
                row["run_id"] = formal_run_id(row)
        matrix_path = self.root / "substituted_sft.jsonl"
        write_jsonl(matrix_path, changed)
        with self.assertRaisesRegex(ValueError, "shared SFT lineage does not match its resolved config"):
            summarize_results(results_path, matrix_path, self.root / "substituted_sft_summary")
        self.assertEqual(sha256_file(resolved_path), resolved_hash)

    def test_formal_planned_rows_forbid_measured_and_training_evidence(self):
        rows = self._build()
        rows[0]["win_rate"] = 0.5
        rows[0]["training_tokens"] = 100
        rows[0]["candidate_pair_ids_sha256"] = pair_hash(["pair-a", "pair-b"])
        matrix_path = self.root / "invalid_planned.jsonl"
        results_path = self.root / "invalid_planned_results.jsonl"
        write_jsonl(matrix_path, rows)
        write_jsonl(results_path, [])
        with self.assertRaisesRegex(ValueError, "planned run.*measured/training evidence"):
            summarize_results(results_path, matrix_path, self.root / "invalid_planned_summary")

    def test_formal_results_reject_a_reduced_matrix_cartesian_product(self):
        rows = self._build()
        reduced = rows[1:]
        matrix_path = self.root / "reduced_matrix.jsonl"
        results_path = self.root / "reduced_results.jsonl"
        write_jsonl(matrix_path, reduced)
        write_jsonl(results_path, self._formal_results(reduced))
        with self.assertRaisesRegex(ValueError, "full resolved Cartesian product"):
            summarize_results(results_path, matrix_path, self.root / "reduced_summary")


if __name__ == "__main__":
    unittest.main()
