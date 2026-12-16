import copy
import tempfile
import unittest
from pathlib import Path

from budgeted_pref.cost_ledger import build_run_ledger, collection_costs, validate_run_ledger
from budgeted_pref.io_utils import sha256_file, write_json


class CostLedgerTests(unittest.TestCase):
    def test_itemized_total_and_common_amortization(self):
        ledger = build_run_ledger(
            "r", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=2.0, controller_cost_per_second=0.05,
            components={
                "revealed_judging_votes": 2.0, "invalid_generation": 0.2,
                "model_loading": 0.3, "selection": 0.04,
                "training_model_loading": 0.4, "dpo_training": 3.0,
                "final_judging": 1.0,
            },
            common_one_time={
                "total_cost": 0.6, "amortization_rule": "equal_share_across_runs", "run_count": 3,
            },
        )
        self.assertAlmostEqual(ledger["totals"]["allocation_cost"], 2.64)
        self.assertAlmostEqual(ledger["totals"]["training_cost"], 3.4)
        self.assertAlmostEqual(ledger["components"]["common_one_time"], 0.2)
        self.assertAlmostEqual(ledger["totals"]["total_cost"], sum(ledger["components"].values()))
        self.assertEqual(ledger["common_one_time"]["amortization_rule"], "equal_share_across_runs")
        broken = copy.deepcopy(ledger)
        broken["totals"]["total_cost"] -= 0.1
        with self.assertRaisesRegex(ValueError, "itemized components"):
            validate_run_ledger(broken)

    def test_missing_measurements_and_free_controller_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "not free"):
            build_run_ledger(
                "r", "uniform_soft", "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.0,
            )
        ledger = build_run_ledger(
            "r", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.1,
            components={"invalid_generation": 0.2},
        )
        del ledger["components"]["invalid_generation"]
        with self.assertRaisesRegex(ValueError, "legacy set or include all"):
            validate_run_ledger(ledger)

    def test_sharp_is_logit_only_and_gradient_methods_require_gradients(self):
        sharp = build_run_ledger(
            "s", "sharp_adapted", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.1,
            components={"logit_sensitivity": 0.2}, sensitivity_mode="logit",
        )
        self.assertEqual(sharp["components"]["gradient_sensitivity"], 0.0)
        with self.assertRaisesRegex(ValueError, "logit-only"):
            build_run_ledger(
                "s", "sharp_adapted", "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.1,
                components={"logit_sensitivity": 0.2, "gradient_sensitivity": 0.1}, sensitivity_mode="logit",
            )
        with self.assertRaisesRegex(ValueError, "require measured gradient"):
            build_run_ledger(
                "u", "update_risk", "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.1,
                components={"logit_sensitivity": 0.2}, sensitivity_mode="exact",
            )

    def test_active_adapted_requires_projected_costs_and_measured_v_updates(self):
        ledger = build_run_ledger(
            "a", "active_dpo_strong_vote_adapted", "gpu_hour", execution_mode="online",
            controller_seconds=2.0, controller_cost_per_second=0.1,
            components={"gradient_sensitivity": 0.3},
            sensitivity_mode="projected", v_update_seconds=0.4,
        )
        measurement = ledger["controller_measurement"]
        self.assertAlmostEqual(measurement["v_update_cost"], 0.04)
        self.assertTrue(measurement["v_update_included_in_controller"])
        self.assertAlmostEqual(ledger["components"]["controller"], 0.2)
        with self.assertRaisesRegex(ValueError, "V-update seconds"):
            build_run_ledger(
                "a", "active_dpo_strong_vote_adapted", "gpu_hour", execution_mode="online",
                controller_seconds=2.0, controller_cost_per_second=0.1,
                components={"gradient_sensitivity": 0.3}, sensitivity_mode="projected",
            )
        with self.assertRaisesRegex(ValueError, "projected gradients"):
            build_run_ledger(
                "a", "active_dpo_strong_vote_adapted", "gpu_hour", execution_mode="online",
                controller_seconds=2.0, controller_cost_per_second=0.1,
                components={"gradient_sensitivity": 0.3},
                sensitivity_mode="exact", v_update_seconds=0.4,
            )
        with self.assertRaisesRegex(ValueError, "applies only"):
            build_run_ledger(
                "u", "uniform_soft", "gpu_hour", execution_mode="online",
                controller_seconds=2.0, controller_cost_per_second=0.1,
                v_update_seconds=0.4,
            )

    def test_replay_is_not_online_execution_or_wall_clock_savings(self):
        replay = build_run_ledger(
            "r", "uniform_soft", "gpu_hour", execution_mode="offline_replay",
            controller_seconds=1.0, controller_cost_per_second=0.1,
            components={"revealed_judging_votes": 2.0},
            offline_replay={
                "full_vote_bank_collection_cost": 10.0,
                "full_vote_bank_invalid_generation_cost": 0.3,
            },
        )
        self.assertEqual(replay["totals"]["total_cost"], 2.1)
        self.assertEqual(replay["offline_replay"]["full_vote_bank_collection_cost"], 10.0)
        self.assertEqual(replay["offline_replay"]["counterfactual_revealed_vote_cost"], 2.0)
        self.assertIsNone(replay["offline_replay"]["online_execution_cost"])
        broken = copy.deepcopy(replay)
        broken["offline_replay"]["wall_clock_savings_claim"] = True
        with self.assertRaisesRegex(ValueError, "wall-clock savings"):
            validate_run_ledger(broken)

    def test_collection_manifest_requires_invalid_generation_cost(self):
        manifest = {
            "status": "completed", "measured_valid_generation_gpu_hours": 2.0,
            "measured_invalid_generation_gpu_hours": 0.5,
            "measured_generation_gpu_hours": 2.5,
            "measured_model_load_gpu_hours": 1.0, "measured_total_gpu_hours": 3.5,
        }
        self.assertEqual(collection_costs(manifest)["invalid_generation"], 0.5)
        del manifest["measured_invalid_generation_gpu_hours"]
        with self.assertRaisesRegex(ValueError, "measured_invalid_generation_gpu_hours"):
            collection_costs(manifest)

    def test_hashed_stage_summaries_reconcile(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sensitivity = root / "sensitivity.json"
            training = root / "training.json"
            write_json(sensitivity, {
                "status": "completed", "mode": "exact", "cost_unit": "gpu_hour",
                "measured_logit_gpu_hours": 0.1, "measured_gradient_gpu_hours": 0.2,
                "measured_model_load_gpu_hours": 0.03,
            })
            write_json(training, {
                "status": "completed", "cost_unit": "gpu_hour", "measured_training_gpu_hours": 0.4,
                "measured_model_load_gpu_hours": 0.05,
            })
            ledger = build_run_ledger(
                "r", "update_risk", "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.1,
                components={
                    "logit_sensitivity": 0.1, "gradient_sensitivity": 0.2, "model_loading": 0.03,
                    "dpo_training": 0.4, "training_model_loading": 0.05,
                },
                sensitivity_mode="exact",
                sources={
                    "sensitivity_summary": {"path": str(sensitivity), "sha256": sha256_file(sensitivity)},
                    "training_metrics": {"path": str(training), "sha256": sha256_file(training)},
                },
            )
            validate_run_ledger(ledger)
            training.write_text(training.read_text().replace("0.4", "0.9"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source hash"):
                validate_run_ledger(ledger)

    def test_response_generation_is_optional_itemized_and_reconciled(self):
        legacy = build_run_ledger(
            "r", "uniform_soft", "gpu_hour", execution_mode="online",
            controller_seconds=1.0, controller_cost_per_second=0.1,
            components={
                "training_model_loading": 0.05, "dpo_training": 0.4, "final_judging": 0.25,
            },
        )
        self.assertNotIn("response_generation_cost", legacy["totals"])
        self.assertFalse(any(name.startswith("response_") for name in legacy["components"]))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = {}
            for side in ("trained", "base"):
                path = root / f"{side}_response_generation.json"
                write_json(path, {
                    "generation_costs": {
                        "model_load_gpu_hours": 0.01,
                        "generation_gpu_hours": 0.64,
                        "model_unload_gpu_hours": 0.01,
                        "total_gpu_hours": 0.66,
                    },
                })
                sources[f"{side}_response_generation"] = {
                    "path": str(path.resolve()), "sha256": sha256_file(path),
                }
            ledger = build_run_ledger(
                "r", "uniform_soft", "gpu_hour", execution_mode="online",
                controller_seconds=1.0, controller_cost_per_second=0.1,
                components={
                    "training_model_loading": 0.05, "dpo_training": 0.4, "final_judging": 0.25,
                    "response_model_loading": 0.02, "response_generation": 1.28,
                    "response_model_unloading": 0.02,
                },
                sources=sources,
            )
            validate_run_ledger(ledger)
            self.assertAlmostEqual(ledger["totals"]["response_generation_cost"], 1.32)
            self.assertEqual(ledger["totals"]["allocation_cost"], legacy["totals"]["allocation_cost"])
            self.assertEqual(ledger["totals"]["training_cost"], legacy["totals"]["training_cost"])
            self.assertEqual(ledger["totals"]["judging_cost"], legacy["totals"]["judging_cost"])
            self.assertAlmostEqual(ledger["totals"]["total_cost"], legacy["totals"]["total_cost"] + 1.32)

            broken = copy.deepcopy(ledger)
            del broken["components"]["response_generation"]
            with self.assertRaisesRegex(ValueError, "legacy set or include all"):
                validate_run_ledger(broken)
            broken = copy.deepcopy(ledger)
            del broken["sources"]["base_response_generation"]
            with self.assertRaisesRegex(ValueError, "Both trained/base"):
                validate_run_ledger(broken)
            broken = copy.deepcopy(ledger)
            del broken["sources"]["trained_response_generation"]
            del broken["sources"]["base_response_generation"]
            with self.assertRaisesRegex(ValueError, "Both trained/base"):
                validate_run_ledger(broken)
            broken = copy.deepcopy(ledger)
            broken["sources"]["base_response_generation"] = copy.deepcopy(
                broken["sources"]["trained_response_generation"]
            )
            with self.assertRaisesRegex(ValueError, "distinct references"):
                validate_run_ledger(broken)
            broken = copy.deepcopy(ledger)
            trained_path = root / "trained_response_generation.json"
            evidence = {"generation_costs": {
                "model_load_gpu_hours": 0.01, "generation_gpu_hours": 0.65,
                "model_unload_gpu_hours": 0.01, "total_gpu_hours": 0.67,
            }}
            write_json(trained_path, evidence)
            broken["sources"]["trained_response_generation"]["sha256"] = sha256_file(trained_path)
            with self.assertRaisesRegex(ValueError, "response_generation does not reconcile"):
                validate_run_ledger(broken)


if __name__ == "__main__":
    unittest.main()
