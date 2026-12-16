import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from budgeted_pref.infrastructure_recovery import (
    PREFLIGHT_MANIFEST_TYPE,
    run_gpu_preflight,
    run_infrastructure_replacement,
    validate_infrastructure_replacement,
)
from budgeted_pref.io_utils import read_json, sha256_file, write_json, write_jsonl
from budgeted_pref.model_loading import directory_sha256
from budgeted_pref.test512_online import _online_paths


class FakeProbeProcess:
    def __init__(self, device, outcome):
        self.device = device
        self.outcome = outcome
        self.pid = 1000 + device
        self.returncode = None
        self.killed = False
        self.calls = 0

    def communicate(self, timeout=None):
        self.calls += 1
        if self.outcome == "timeout" and not self.killed:
            raise subprocess.TimeoutExpired("gpu-probe", timeout)
        if self.outcome == "healthy":
            self.returncode = 0
            return json.dumps({"status": "healthy", "physical_device": self.device}) + "\n", ""
        if self.outcome == "malformed":
            self.returncode = 0
            return "{}\n", ""
        self.returncode = 1 if not self.killed else -9
        return "", "synthetic probe failure"

    def kill(self):
        self.killed = True
        self.returncode = -9


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.processes = []

    def tearDown(self):
        self.temporary.cleanup()

    def factory(self, outcomes):
        def create(command, **kwargs):
            device = int(kwargs["env"]["PYJL_GPU_PROBE_PHYSICAL_DEVICE"])
            process = FakeProbeProcess(device, outcomes.get(device, "healthy"))
            self.processes.append((process, command, kwargs))
            return process
        return create

    def test_default_excludes_gpu0_and_continues_after_failure_and_timeout(self):
        def mark_process_group_killed(pid, _signal):
            for process, _, _ in self.processes:
                if process.pid == pid:
                    process.killed = True
                    process.returncode = -9

        with patch(
            "budgeted_pref.infrastructure_recovery.os.killpg",
            side_effect=mark_process_group_killed,
            create=True,
        ):
            result = run_gpu_preflight(
                "0,1,2,3,4", self.root / "preflight.json", timeout_seconds=2,
                popen_factory=self.factory({2: "failed", 3: "timeout"}),
            )
        self.assertEqual(result["requested_devices"], [0, 1, 2, 3, 4])
        self.assertEqual(result["excluded_devices"], [0])
        self.assertEqual(result["checked_devices"], [1, 2, 3, 4])
        self.assertEqual([row["status"] for row in result["checks"]], ["healthy", "failed", "timeout", "healthy"])
        self.assertFalse(result["healthy"])
        self.assertEqual(len(self.processes), 4)
        self.assertTrue(self.processes[2][0].killed)
        for process, command, kwargs in self.processes:
            self.assertEqual(command[-2:], ["-m", "budgeted_pref.gpu_card_probe"])
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(process.device))
            self.assertNotIn("PYJL_ONLINE_CHEAP_DEVICES", kwargs["env"])
            self.assertNotIn("PYJL_ONLINE_STRONG_DEVICES", kwargs["env"])

    def test_all_healthy_manifest_is_written_with_per_card_evidence(self):
        path = self.root / "healthy.json"
        result = run_gpu_preflight("3,4,5,6,7", path, popen_factory=self.factory({}))
        stored = read_json(path)
        self.assertTrue(result["healthy"])
        self.assertEqual(stored["status"], "completed_all_healthy")
        self.assertEqual(result["sha256"], sha256_file(path))
        self.assertEqual([row["physical_device"] for row in stored["checks"]], [3, 4, 5, 6, 7])

    def test_zero_exit_with_wrong_evidence_is_a_failure(self):
        result = run_gpu_preflight("3", self.root / "bad.json", popen_factory=self.factory({3: "malformed"}))
        self.assertFalse(result["healthy"])
        self.assertEqual(result["checks"][0]["status"], "failed")
        self.assertIn("Invalid healthy-probe evidence", result["checks"][0]["error"])

    def test_timeout_cleanup_error_still_continues_with_remaining_cards(self):
        base_factory = self.factory({3: "timeout"})
        def factory(command, **kwargs):
            process = base_factory(command, **kwargs)
            if process.device == 3:
                def fail_kill():
                    raise OSError("synthetic cleanup failure")
                process.kill = fail_kill
            return process
        with patch("budgeted_pref.infrastructure_recovery.os.killpg", side_effect=OSError("synthetic cleanup failure"), create=True):
            result = run_gpu_preflight("3,4", self.root / "cleanup.json", popen_factory=factory)
        self.assertEqual([row["status"] for row in result["checks"]], ["timeout", "healthy"])
        self.assertEqual(len(self.processes), 2)

    def test_invalid_device_lists_never_spawn_a_probe(self):
        factory = self.factory({})
        for devices in ("0", "3,3", "3,-1", "not-a-gpu"):
            with self.subTest(devices=devices):
                with self.assertRaises(ValueError):
                    run_gpu_preflight(devices, self.root / "invalid.json", popen_factory=factory)
        self.assertEqual(self.processes, [])

    def test_nonpositive_timeout_never_spawns_a_probe(self):
        factory = self.factory({})
        with self.assertRaises(ValueError):
            run_gpu_preflight("3", self.root / "invalid.json", timeout_seconds=0, popen_factory=factory)
        self.assertEqual(self.processes, [])


class FakeReplacementProcess:
    def __init__(self, returncode=0, on_wait=None):
        self.pid = 43210
        self.returncode = returncode
        self.on_wait = on_wait

    def wait(self):
        if self.on_wait:
            self.on_wait()
        return self.returncode


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = _online_paths(self.root)
        self.incident_dir = self.paths["allocation"] / "incidents/20261126T132956Z_seed13_0.5B0_random_strong_cap2_attempt1"
        self.incident_dir.mkdir(parents=True)
        self.original_output = self.paths["allocation"] / "runs/seed13/0.5B0/random_strong_cap2"
        self.config_path = self.root / "code/configs/generated/test512_online/seed13/0.5B0/non_oracle_calibrated__equal/random_strong_cap2.json"
        self.script_path = self.root / "code/scripts/run_test512_online.py"
        self.script_path.parent.mkdir(parents=True, exist_ok=True)
        self.script_path.write_text("# test double; never executed\n", encoding="utf-8")
        self.run = {
            "experiment_id": "test512_online",
            "run_id": "online-seed13-random-strong-cap2",
            "seed": 13, "method": "random_strong_cap2", "budget_id": "0.5B0",
            "variant_id": "non_oracle_calibrated__equal",
            "online_budget": 10.0, "online_budget_fingerprint": "frozen-budget",
            "config_path": str(self.config_path.resolve()),
            "output_dir": str(self.original_output.resolve()),
        }
        self.prepared = {
            "experiment_id": "test512_online", "split": "test",
            "run_id": self.run["run_id"], "seed": 13,
            "method": "random_strong_cap2", "budget_id": "0.5B0",
            "test512_root": str(self.root.resolve()),
            "test512_generated_configs_path": str(self.paths["generated_configs"].resolve()),
            "test512_confirmation_evaluation_path": str(self.paths["confirmation_evaluation"].resolve()),
            "judges": {
                "cheap": {"tensor_parallel_size": 1},
                "strong": {"tensor_parallel_size": 4},
            },
        }
        write_json(self.config_path, self.prepared)
        self.run["config_sha256"] = sha256_file(self.config_path)
        write_json(self.paths["generated_configs"], {"runs": [self.run]})
        write_json(self.paths["confirmation_evaluation"], {"status": "synthetic-gate-double"})
        self.execution = {
            **self.prepared, "online_test512_allowed": True,
            "test512_generated_configs_sha256": sha256_file(self.paths["generated_configs"]),
            "test512_confirmation_evaluation_sha256": sha256_file(self.paths["confirmation_evaluation"]),
        }
        archive = self.incident_dir / "original_output"
        write_json(archive / "online_execution_config.json", self.execution)
        write_json(archive / "online_checkpoint.json", {"spent": 0.25, "status": "running"})
        write_jsonl(archive / "allocation_trace.jsonl", [{"index": index} for index in range(42)])
        shutil.copytree(archive, self.incident_dir / "isolated_live_output")
        self.original_ref = self.reference(archive)
        self.isolated_ref = self.reference(self.incident_dir / "isolated_live_output")
        self.generated_ref = self.reference(self.paths["generated_configs"])
        self.confirmation_ref = self.reference(self.paths["confirmation_evaluation"])
        self.incident = {
            "schema_version": 1, "status": "isolated_infrastructure_failure",
            "incident_id": self.incident_dir.name,
            "run": {key: self.run[key] for key in ("run_id", "seed", "method", "budget_id")},
            "original_output_dir": str(self.original_output.resolve()),
            "original_output": self.original_ref, "isolated_live_output": self.isolated_ref,
            "generated_configs": self.generated_ref, "confirmation_evaluation": self.confirmation_ref,
            "original_cost_lower_bound_gpu_hours": 0.25,
        }
        self._write_incident_and_isolation()
        self.preflight_path = self.incident_dir / "preflight.json"
        self._write_preflight()
        self.gate_calls = []

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def reference(path):
        if path.is_dir():
            return {"path": str(path.resolve()), "sha256": directory_sha256(path)}
        return {"path": str(path.resolve()), "sha256": sha256_file(path)}

    def _write_incident_and_isolation(self, incident=None, isolation_changes=None):
        incident = incident or self.incident
        incident_path = self.incident_dir / "incident_manifest.json"
        write_json(incident_path, incident)
        isolation = {
            "schema_version": 1, "status": "isolated", "incident_id": incident["incident_id"],
            "incident_manifest_sha256": sha256_file(incident_path),
            "original_output_dir": incident["original_output_dir"],
            "original_output": incident["original_output"],
            "isolated_live_output": incident["isolated_live_output"],
        }
        isolation.update(isolation_changes or {})
        write_json(self.incident_dir / "isolation_record.json", isolation)

    def _use_legacy_v1_schema(self):
        """Minimal fixture with the exact field shape of the real v1 evidence."""
        archive = self.incident_dir / "original_output"
        isolated = self.incident_dir / "isolated_live_output"
        files, checks = [], []
        for path in sorted(item for item in archive.rglob("*") if item.is_file()):
            relative = path.relative_to(archive).as_posix()
            file_hash = sha256_file(path)
            files.append({
                "source_path": str((self.original_output / relative).resolve()),
                "archived_path": str(path.resolve()), "size_bytes": path.stat().st_size,
                "sha256": file_hash, "archive_sha256": file_hash, "archive_matches": True,
            })
            checks.append({
                "relative_path": relative, "isolated_exists": True, "sha256_matches": True,
            })
        self.legacy_incident = {
            "schema_version": 1, "incident_id": self.incident_dir.name,
            "incident_status": "observed_process_not_yet_terminated",
            "incident_type": "gpu_driver_or_engine_uninterruptible_hang",
            "scientific_run_id": self.run["run_id"], "seed": 13,
            "method": "random_strong_cap2", "budget_id": "0.5B0",
            "original_pid": 1690335, "engine_pid": 1690891,
            "original_output_dir": str(self.original_output.resolve()),
            "archived_output_dir": str(archive.resolve()),
            "config_path": str(self.config_path.resolve()),
            "config_sha256": sha256_file(self.config_path),
            "generated_configs_sha256": sha256_file(self.paths["generated_configs"]),
            "confirmation_evaluation_sha256": sha256_file(self.paths["confirmation_evaluation"]),
            "known_spent_gpu_hours": 0.25, "known_cost_is_lower_bound_only": True,
            "unaccounted_external_cost_possible": True, "files": files,
        }
        self.legacy_isolation = {
            "schema_version": 1, "original_parent_pid": 1690335,
            "original_parent_running": False, "orphaned_engine_pid": 1690891,
            "original_output_moved_to": str(isolated.resolve()),
            "replacement_status": "blocked_until_cuda_driver_recovers",
            "archive_and_isolated_files_match": True,
            "frozen_config_change_allowed": False, "checks": checks,
        }
        write_json(self.incident_dir / "incident_manifest.json", self.legacy_incident)
        write_json(self.incident_dir / "isolation_record.json", self.legacy_isolation)

    def _write_preflight(self, healthy=True):
        checks = [{
            "physical_device": device, "status": "healthy" if healthy or device != 4 else "timeout",
        } for device in (3, 4, 5, 6, 7)]
        write_json(self.preflight_path, {
            "schema_version": 1, "manifest_type": PREFLIGHT_MANIFEST_TYPE,
            "status": "completed_all_healthy" if healthy else "completed_with_failures",
            "healthy": healthy, "excluded_devices": [0], "checks": checks,
        })

    def gate(self, execution):
        self.gate_calls.append(execution)
        return {"status": "passed", "run_id": execution["run_id"], "test_labels_read": False}

    def validate(self, **kwargs):
        options = {
            "allow_infrastructure_replacement": True, "replacement_id": "replacement_test",
            "gate_validator": self.gate,
        }
        options.update(kwargs)
        return validate_infrastructure_replacement(
            self.root, self.incident_dir, self.preflight_path, "3", "4,5,6,7", **options,
        )

    def run_replacement(self, **kwargs):
        options = {
            "allow_infrastructure_replacement": True, "replacement_id": "replacement_test",
            "gate_validator": self.gate,
        }
        options.update(kwargs)
        return run_infrastructure_replacement(
            self.root, self.incident_dir, self.preflight_path, "3", "4,5,6,7", **options,
        )

    def test_valid_incident_builds_fresh_replacement_without_merging_cost_or_trace(self):
        manifest = self.validate()
        self.assertEqual(manifest["status"], "validated_not_started")
        self.assertEqual(manifest["execution_mode"], "infrastructure_replacement")
        self.assertFalse(manifest["is_resume"])
        self.assertFalse(manifest["fresh_execution"]["inherits_original_trace"])
        self.assertEqual(manifest["fresh_execution"]["inherited_trace_count"], 0)
        self.assertEqual(manifest["original_incident_cost"]["lower_bound_gpu_hours"], 0.25)
        self.assertFalse(manifest["original_incident_cost"]["included_in_replacement_ledger"])
        self.assertEqual(manifest["replacement_ledger"]["initial_cost_gpu_hours"], 0.0)
        self.assertEqual(manifest["device_mapping"]["CUDA_VISIBLE_DEVICES"], "3,4,5,6,7")
        self.assertEqual(manifest["device_mapping"]["PYJL_ONLINE_CHEAP_DEVICES"], "3")
        self.assertEqual(manifest["device_mapping"]["PYJL_ONLINE_STRONG_DEVICES"], "4,5,6,7")
        self.assertFalse(manifest["device_mapping"]["physical_gpu0_used"])
        self.assertEqual(self.gate_calls, [self.execution])
        self.assertFalse(self.original_output.exists())

    def test_explicit_replacement_permission_is_mandatory(self):
        with self.assertRaisesRegex(ValueError, "allow-infrastructure-replacement"):
            self.validate(allow_infrastructure_replacement=False)
        self.assertEqual(self.gate_calls, [])

    def test_failed_or_incomplete_health_checks_block_validation(self):
        self._write_preflight(healthy=False)
        with self.assertRaisesRegex(ValueError, "all-healthy"):
            self.validate()
        self._write_preflight()
        preflight = read_json(self.preflight_path)
        preflight["checks"] = preflight["checks"][:-1]
        write_json(self.preflight_path, preflight)
        with self.assertRaisesRegex(ValueError, "does not cover"):
            self.validate()

    def test_invalid_device_mappings_are_rejected(self):
        cases = (("0", "4,5,6,7"), ("3", "0,4,5,6"), ("3", "3,4,5,6"),
                 ("3,2", "4,5,6,7"), ("3", "4,5,6"), ("3", "4,4,5,6"))
        for cheap, strong in cases:
            with self.subTest(cheap=cheap, strong=strong):
                with self.assertRaises(ValueError):
                    validate_infrastructure_replacement(
                        self.root, self.incident_dir, self.preflight_path, cheap, strong,
                        allow_infrastructure_replacement=True, gate_validator=self.gate,
                    )

    def test_device_count_must_match_frozen_tensor_parallelism(self):
        self.prepared["judges"]["strong"]["tensor_parallel_size"] = 2
        write_json(self.config_path, self.prepared)
        self.execution["judges"]["strong"]["tensor_parallel_size"] = 2
        write_json(self.incident_dir / "original_output/online_execution_config.json", self.execution)
        shutil.copy2(
            self.incident_dir / "original_output/online_execution_config.json",
            self.incident_dir / "isolated_live_output/online_execution_config.json",
        )
        self.incident["original_output"] = self.reference(self.incident_dir / "original_output")
        self.incident["isolated_live_output"] = self.reference(self.incident_dir / "isolated_live_output")
        self._write_incident_and_isolation()
        with self.assertRaisesRegex(ValueError, "tensor parallelism"):
            self.validate()

    def test_existing_original_output_blocks_resume_like_launch(self):
        self.original_output.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "would look like a resume"):
            self.validate()
        self.assertEqual(self.gate_calls, [])

    def test_archive_tampering_and_archive_divergence_are_rejected(self):
        with (self.incident_dir / "original_output/allocation_trace.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"index": 43}\n')
        with self.assertRaises(ValueError):
            self.validate()
        self.incident["original_output"] = self.reference(self.incident_dir / "original_output")
        self._write_incident_and_isolation()
        with self.assertRaisesRegex(ValueError, "hashes differ"):
            self.validate()

    def test_incident_isolation_cross_binding_is_required(self):
        self._write_incident_and_isolation(isolation_changes={"incident_manifest_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "incident manifest hash mismatch"):
            self.validate()

    def test_scientific_identity_must_match_frozen_run(self):
        incident = copy.deepcopy(self.incident)
        incident["run"]["seed"] = 37
        self._write_incident_and_isolation(incident=incident)
        with self.assertRaisesRegex(ValueError, "not uniquely present"):
            self.validate()

    def test_generated_and_confirmation_hashes_are_current_and_frozen(self):
        originals = {key: self.paths[key].read_bytes() for key in ("generated_configs", "confirmation_evaluation")}
        for key in ("generated_configs", "confirmation_evaluation"):
            with self.subTest(key=key):
                path = self.paths[key]
                write_json(path, {"tampered": True})
                with self.assertRaisesRegex(ValueError, "path/hash differs"):
                    self.validate()
                path.write_bytes(originals[key])

    def test_legacy_v1_real_schema_validates_and_records_current_cross_proof(self):
        self._use_legacy_v1_schema()
        incident_path = self.incident_dir / "incident_manifest.json"
        isolation_path = self.incident_dir / "isolation_record.json"
        before = sha256_file(incident_path), sha256_file(isolation_path)
        manifest = self.validate()
        self.assertEqual(manifest["status"], "validated_not_started")
        self.assertEqual(manifest["incident"]["evidence_schema"], "legacy_pathless_hash_v1")
        self.assertEqual(manifest["incident"]["current_file_cross_proof"], {
            "incident_manifest_sha256": before[0], "isolation_record_sha256": before[1],
            "rule": "current_file_sha256_at_validation_no_original_json_modified",
        })
        self.assertEqual(before, (sha256_file(incident_path), sha256_file(isolation_path)))
        self.assertEqual(manifest["incident"]["legacy_v1"]["verified_output_file_count"], 3)
        self.assertEqual(manifest["incident"]["legacy_v1"]["pid_binding"], {
            "original_parent_pid": 1690335, "orphaned_engine_pid": 1690891,
            "original_parent_running": False,
        })
        self.assertEqual(manifest["original_incident_cost"]["lower_bound_gpu_hours"], 0.25)
        self.assertEqual(manifest["frozen_lineage"]["prepared_config"]["sha256"], sha256_file(self.config_path))
        self.assertEqual(self.gate_calls, [self.execution])

    def test_legacy_v1_rejects_running_parent_and_pid_mismatch(self):
        for case in ("parent_running", "parent_pid", "incident_pid", "engine_pid"):
            with self.subTest(case=case):
                self._use_legacy_v1_schema()
                if case == "parent_running":
                    self.legacy_isolation["original_parent_running"] = True
                elif case == "parent_pid":
                    self.legacy_isolation["original_parent_pid"] += 1
                elif case == "incident_pid":
                    self.legacy_incident["original_pid"] += 1
                else:
                    self.legacy_isolation["orphaned_engine_pid"] += 1
                write_json(self.incident_dir / "incident_manifest.json", self.legacy_incident)
                write_json(self.incident_dir / "isolation_record.json", self.legacy_isolation)
                with self.assertRaisesRegex(ValueError, "PID binding|termination"):
                    self.validate()
                self.assertEqual(self.gate_calls, [])

    def test_legacy_v1_rejects_existing_original_output(self):
        self._use_legacy_v1_schema()
        self.original_output.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "would look like a resume"):
            self.validate()
        self.assertEqual(self.gate_calls, [])

    def test_legacy_v1_rejects_wrong_frozen_hashes(self):
        for field in ("config_sha256", "generated_configs_sha256", "confirmation_evaluation_sha256"):
            with self.subTest(field=field):
                self._use_legacy_v1_schema()
                self.legacy_incident[field] = "0" * 64
                write_json(self.incident_dir / "incident_manifest.json", self.legacy_incident)
                with self.assertRaises(ValueError):
                    self.validate()
                self.assertEqual(self.gate_calls, [])

    def test_legacy_v1_rejects_missing_archived_or_isolated_files(self):
        self._use_legacy_v1_schema()
        isolated_checkpoint = self.incident_dir / "isolated_live_output/online_checkpoint.json"
        isolated_checkpoint.unlink()
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            self.validate()
        shutil.copy2(self.incident_dir / "original_output/online_checkpoint.json", isolated_checkpoint)
        (self.incident_dir / "original_output/allocation_trace.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "missing or does not match"):
            self.validate()

    def test_legacy_v1_rejects_file_hash_mismatch_and_unlisted_files(self):
        self._use_legacy_v1_schema()
        original_trace = self.incident_dir / "original_output/allocation_trace.jsonl"
        with original_trace.open("a", encoding="utf-8") as handle:
            handle.write('{"index": 43}\n')
        with self.assertRaisesRegex(ValueError, "missing or does not match"):
            self.validate()
        shutil.copy2(self.incident_dir / "isolated_live_output/allocation_trace.jsonl", original_trace)
        for directory in ("original_output", "isolated_live_output"):
            (self.incident_dir / directory / "unlisted.json").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            self.validate()
        for directory in ("original_output", "isolated_live_output"):
            (self.incident_dir / directory / "unlisted.json").unlink()
        self.legacy_isolation["checks"][0]["sha256_matches"] = False
        write_json(self.incident_dir / "isolation_record.json", self.legacy_isolation)
        with self.assertRaisesRegex(ValueError, "existence and hash equality"):
            self.validate()

    def test_legacy_v1_rejects_current_directory_divergence_with_updated_entry(self):
        self._use_legacy_v1_schema()
        original_trace = self.incident_dir / "original_output/allocation_trace.jsonl"
        with original_trace.open("a", encoding="utf-8") as handle:
            handle.write('{"index": 43}\n')
        entry = next(row for row in self.legacy_incident["files"] if Path(row["archived_path"]) == original_trace)
        entry.update({
            "sha256": sha256_file(original_trace), "archive_sha256": sha256_file(original_trace),
            "size_bytes": original_trace.stat().st_size,
        })
        write_json(self.incident_dir / "incident_manifest.json", self.legacy_incident)
        with self.assertRaisesRegex(ValueError, "original/isolated file hash mismatch"):
            self.validate()
        self.assertEqual(self.gate_calls, [])

    def test_legacy_v1_rejects_path_and_check_binding_mismatch(self):
        for case in ("incident_id", "archive_path", "isolated_path", "source_path", "missing_check"):
            with self.subTest(case=case):
                self._use_legacy_v1_schema()
                if case == "incident_id":
                    self.legacy_incident["incident_id"] = "another-incident"
                elif case == "archive_path":
                    self.legacy_incident["archived_output_dir"] = str((self.incident_dir / "isolated_live_output").resolve())
                elif case == "isolated_path":
                    self.legacy_isolation["original_output_moved_to"] = str((self.incident_dir / "original_output").resolve())
                elif case == "source_path":
                    self.legacy_incident["files"][0]["source_path"] = str((self.root / "wrong").resolve())
                else:
                    self.legacy_isolation["checks"].pop()
                write_json(self.incident_dir / "incident_manifest.json", self.legacy_incident)
                write_json(self.incident_dir / "isolation_record.json", self.legacy_isolation)
                with self.assertRaises(ValueError):
                    self.validate()
                self.assertEqual(self.gate_calls, [])

    def test_legacy_v1_validation_failure_never_launches(self):
        self._use_legacy_v1_schema()
        self.legacy_isolation["original_parent_running"] = True
        write_json(self.incident_dir / "isolation_record.json", self.legacy_isolation)
        calls = []
        with self.assertRaises(ValueError):
            self.run_replacement(execute=True, popen_factory=lambda *args, **kwargs: calls.append(args))
        self.assertEqual(calls, [])
        self.assertFalse((self.incident_dir / "replacements/replacement_test.json").exists())

    def test_validation_only_writes_manifest_but_never_launches(self):
        calls = []
        manifest = self.run_replacement(execute=False, popen_factory=lambda *args, **kwargs: calls.append(args))
        self.assertEqual(manifest["status"], "validated_not_started")
        self.assertEqual(calls, [])
        self.assertTrue(Path(manifest["manifest_path"]).is_file())
        self.assertFalse(self.original_output.exists())
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_replacement(execute=False)

    def test_execute_invokes_existing_script_once_with_frozen_identity_and_devices(self):
        calls = []
        def launch(command, **kwargs):
            calls.append((command, kwargs))
            return FakeReplacementProcess(returncode=0)
        manifest = self.run_replacement(execute=True, popen_factory=launch)
        self.assertEqual(manifest["status"], "replacement_process_completed")
        self.assertEqual(manifest["returncode"], 0)
        self.assertEqual(len(calls), 1)
        command, kwargs = calls[0]
        self.assertEqual(Path(command[1]).name, "run_test512_online.py")
        self.assertIn("--allow-online-test512", command)
        self.assertNotIn("--resume", command)
        self.assertEqual(command[command.index("--seed") + 1], "13")
        self.assertEqual(command[command.index("--only") + 1], "random_strong_cap2")
        self.assertEqual(command[command.index("--budget-id") + 1], "0.5B0")
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3,4,5,6,7")
        self.assertEqual(kwargs["env"]["PYJL_ONLINE_CHEAP_DEVICES"], "3")
        self.assertEqual(kwargs["env"]["PYJL_ONLINE_STRONG_DEVICES"], "4,5,6,7")
        self.assertEqual(kwargs["env"]["PYJL_INFRASTRUCTURE_REPLACEMENT_ID"], "replacement_test")
        self.assertFalse(kwargs["shell"])
        self.assertEqual(sha256_file(self.config_path), manifest["frozen_lineage"]["prepared_config"]["sha256"])
        self.assertFalse(self.original_output.exists())

    def test_validation_failure_never_calls_launcher(self):
        calls = []
        self.original_output.mkdir(parents=True)
        with self.assertRaises(ValueError):
            self.run_replacement(execute=True, popen_factory=lambda *args, **kwargs: calls.append(args))
        self.assertEqual(calls, [])
        self.assertFalse((self.incident_dir / "replacements/replacement_test.json").exists())

    def test_process_failure_is_not_reported_as_scientific_success(self):
        manifest = self.run_replacement(
            execute=True, popen_factory=lambda *args, **kwargs: FakeReplacementProcess(returncode=7),
        )
        self.assertEqual(manifest["status"], "replacement_process_failed")
        self.assertEqual(manifest["returncode"], 7)
        self.assertNotIn("completed_run_count", manifest)

    def test_launch_exception_is_attested(self):
        def fail(*args, **kwargs):
            raise OSError("synthetic launch failure")
        with self.assertRaises(OSError):
            self.run_replacement(execute=True, popen_factory=fail)
        stored = read_json(self.incident_dir / "replacements/replacement_test.json")
        self.assertEqual(stored["status"], "launch_failed")
        self.assertIn("synthetic launch failure", stored["launch_error"])


if __name__ == "__main__":
    unittest.main()
