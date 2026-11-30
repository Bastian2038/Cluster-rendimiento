"""Small CPU integration fixtures for the offline orchestration boundaries."""

from contextlib import ExitStack, nullcontext
import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from infraestructura import inference as inf, inference_runtime as runtime, manifest
from infraestructura import inference_offline_protocol as protocol
from infraestructura import inference_offline_runner as runner
from infraestructura import inference_offline_runtime as offline
from tests.test_inference import command_result, ready_probe


GIT = {"commit": "a" * 40, "dirty": False}


class OfflineRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config, self.inventory, self.cluster_path = protocol.load_config()
        self.config = copy.deepcopy(self.config)
        self.config["paths"]["workspace"] = str(self.root / "workspace")
        self.config_path = self.root / "config.json"
        inf.write_new(self.config_path, self.config)
        self.check = {"status": "ready_for_smoke", "errors": [], "execution_mode": "offline",
                      "nodes": [ready_probe(self.config, self.inventory, node) for node in self.inventory["nodes"]],
                      "weights": {node["node_id"]: {"verified": True} for node in self.inventory["nodes"]}}

    def boundaries(self, *, ready=True):
        stack = ExitStack()
        stack.enter_context(mock.patch.object(manifest, "capture_git", return_value=GIT))
        stack.enter_context(mock.patch.object(manifest, "capture_packages", return_value={}))
        stack.enter_context(mock.patch.object(manifest, "capture_nvidia", return_value={}))
        stack.enter_context(mock.patch.object(manifest, "capture_system", return_value={"hostname": "fixture"}))
        stack.enter_context(mock.patch("infraestructura.sft_runner._verify_tracked"))
        stack.enter_context(mock.patch.object(runner, "_unchanged"))
        stack.enter_context(mock.patch.object(runner, "reservation", return_value=nullcontext()))
        stack.enter_context(mock.patch.object(offline, "clock_samples", return_value={}))
        if ready:
            stack.enter_context(mock.patch.object(offline, "wait_engine_ready", return_value={}))
        return stack

    def ranks(self, job):
        by_id = {probe["node_id"]: probe for probe in self.check["nodes"]}
        nodes = inf.TOPOLOGIES[job["group"]]
        model_path = runtime.model_path(job["model"])
        return [{"stage": "load_model", "node_id": name, "hostname": by_id[name]["hostname"],
                 "rank": rank, "world_size": len(nodes), "effective_tp": len(nodes), "effective_pp": 1,
                 "gpu_uuid": by_id[name]["gpu"]["stdout"].split(",")[0], "dtype": "torch.bfloat16",
                 "model_path": model_path, "tokenizer_path": model_path,
                 "versions": {key: json.loads(by_id[name]["container_probe"]["stdout"])["packages"][key]
                              for key in ("vllm", "torch", "ray")}}
                for rank, name in enumerate(nodes)]

    def campaign_inputs(self):
        directory = self.root / "campaign"
        files = {"requested_config": self.config_path.read_bytes(), "cluster.json": self.cluster_path.read_bytes(),
                 "code/infraestructura/inference_offline_engine.py": b"# fixture\n",
                 "workload/llama31-70b/source.json": b"{}\n"}
        for name, contents in files.items():
            runner._bytes_new(directory / "inputs" / name, contents)
        return directory, runner._hashes(files)

    def test_shell_uses_normal_engine_and_real_host_identity_without_http(self):
        job = protocol.jobs(self.config, "pilot")[0]
        node = self.inventory["nodes"][0]
        with mock.patch.object(runtime, "remote", side_effect=AssertionError("remote during preparation")):
            shell = offline.job_shell(self.config, job, node, "pilot", 100)
            argv = offline.container_command(node, self.config, self.check["nodes"][0], "/tmp/work", "own",
                                             shell, detached=True, seconds=100)
        self.assertIn("--uts=host", argv)
        self.assertNotIn("--hostname", argv)
        self.assertIn("infraestructura.inference_offline_engine run", shell[-1])
        self.assertIn("ray start", shell[-1])
        self.assertIn("ray-membership.json", shell[-1])
        self.assertIn("rdma-link-layers.log", shell[-1])
        self.assertIn("NCCL_DEBUG_FILE=/work/logs/nccl-%h.%p.log", argv)
        self.assertNotIn("vllm serve", shell[-1])
        self.assertNotIn("bench serve", shell[-1])
        self.assertNotIn("http", shell[-1])

    def test_cleanup_continues_after_log_failure_but_rejects_foreign_label(self):
        node = self.inventory["nodes"][0]
        own = "b" * 64
        responses = [command_result(own + " own"), command_result(stderr="log failure", returncode=1),
                     command_result(), command_result(), command_result(stderr="No such object", returncode=1)]
        with mock.patch.object(runtime, "remote", side_effect=responses) as remote:
            receipt = offline.cleanup(node, "own", self.root, time.monotonic() + 20)
        self.assertTrue(receipt["absence_confirmed"])
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual([call.args[1][1] for call in remote.call_args_list],
                         ["inspect", "logs", "stop", "rm", "inspect"])
        with mock.patch.object(runtime, "remote", return_value=command_result(own + " other")) as remote:
            receipt = offline.cleanup(node, "own", self.root, time.monotonic() + 20)
        self.assertFalse(receipt["absence_confirmed"])
        self.assertEqual(remote.call_count, 1)

    def test_preflight_requires_weight_receipts_and_omits_http_port(self):
        with (mock.patch.object(runtime, "preflight", return_value=copy.deepcopy(self.check)) as probe,
              mock.patch("infraestructura.inference_offline_assets.read_receipts", side_effect=ValueError("changed shard"))):
            result = offline.preflight(self.inventory, self.config, time.monotonic() + 20)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("changed shard", result["errors"][0])
        self.assertNotIn("api_port", probe.call_args.args[1]["runtime"])
        self.assertLessEqual(probe.call_args.kwargs["node_timeout_seconds"], 20)

    def test_inherited_preflight_optional_timeout_preserves_historical_default(self):
        by_id = {row["node_id"]: row for row in self.check["nodes"]}
        def remote(node, command, **kwargs):
            return command_result(json.dumps(by_id[node["node_id"]]))
        with mock.patch.object(runtime, "remote", side_effect=remote) as execute:
            result = runtime.preflight(self.inventory, self.config, container_probe=True, node_timeout_seconds=12.5)
            self.assertEqual(result["status"], "ready_for_smoke")
            self.assertEqual({call.kwargs["timeout"] for call in execute.call_args_list}, {12.5})
            execute.reset_mock()
            runtime.preflight(self.inventory, self.config, container_probe=True)
            self.assertEqual({call.kwargs["timeout"] for call in execute.call_args_list}, {90})
        for value in (True, 0, -1, 91, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runtime.preflight(self.inventory, self.config, node_timeout_seconds=value)

    def test_clock_probe_records_observed_hostname_and_offset_bounds(self):
        node = self.inventory["nodes"][0]
        def remote(*args, **kwargs):
            return command_result(json.dumps({"hostname": node["expected_hostname"],
                "remote_utc_ns": time.time_ns(), "remote_monotonic_ns": time.monotonic_ns()}))
        with mock.patch.object(runtime, "remote", side_effect=remote):
            receipt = offline.clock_samples([node], time.monotonic() + 20)[node["node_id"]]
        self.assertEqual(receipt["hostname"], node["expected_hostname"])
        self.assertLessEqual(receipt["offset_lower_ns"], 0)
        self.assertGreaterEqual(receipt["offset_upper_ns"], 0)
        self.assertGreater(receipt["round_trip_ns"], 0)

    def test_engine_ready_receipt_requires_current_job_stage_and_workload(self):
        node = self.inventory["nodes"][0]
        workspace = self.root / "ready-workspace"
        started_at = manifest.utc_now()
        receipt = {"schema_version": 1, "stage": "pilot", "job": "the-job", "workload_sha256": "b" * 64,
                   "engine_ready_at": manifest.utc_now()}
        inf.write_new(workspace / "metrics/offline/ready.json", receipt)
        with mock.patch.object(offline, "state", side_effect=AssertionError("ready receipt should suffice")):
            result = offline.wait_engine_ready(node, "own", workspace, "pilot", "the-job", "b" * 64,
                                               started_at, time.monotonic() + 5)
            self.assertEqual(result, receipt)
            with self.assertRaisesRegex(ValueError, "identidad"):
                offline.wait_engine_ready(node, "own", workspace, "pilot", "other-job", "b" * 64,
                                          started_at, time.monotonic() + 5)

    def test_loaded_ranks_without_effective_ready_do_not_enter_global_wait(self):
        campaign, hashes = self.campaign_inputs()
        job = protocol.jobs(self.config, "pilot")[1]
        actual_wait = offline.wait_engine_ready
        global_deadline = time.monotonic() + 4000
        def short_startup(*args):
            self.assertLess(args[-1], global_deadline - 1000)
            return actual_wait(*args[:-1], time.monotonic() + .02)
        with (self.boundaries(ready=False), mock.patch.object(inf, "stage"), mock.patch.object(inf, "wait_ray_head"),
              mock.patch.object(inf, "_rank_records", return_value=self.ranks(job)),
              mock.patch.object(runtime, "remote", return_value=command_result("container-id")),
              mock.patch.object(offline, "state", return_value={"Running": True}),
              mock.patch.object(offline, "wait_engine_ready", side_effect=short_startup),
              mock.patch.object(offline, "wait_finished", side_effect=AssertionError("global wait")) as finished,
              mock.patch.object(offline, "cleanup", side_effect=lambda node, *args:
                  {"node_id": node["node_id"], "absence_confirmed": True, "status": "confirmed_absent", "errors": []}),
              mock.patch.object(offline, "collect"),
              mock.patch("infraestructura.inference_offline_report.validate_job",
                         return_value={"valid": False, "errors": ["missing ready"], "cells": []})):
            reference = runner._job(self.config, self.inventory, self.check, campaign, job, "pilot", "fixture-id",
                                    hashes, global_deadline, global_deadline + 300, self.root / "results")
        finished.assert_not_called()
        run = manifest.load_run(reference["run_dir"])
        self.assertEqual(len(run["participants"]), 2)
        self.assertEqual(run["status"], "failed")
        self.assertTrue(any("plazo de arranque" in error for error in reference["errors"]))

    def test_partial_campaign_is_sealed_on_blocked_preflight_without_preparing(self):
        check = {"status": "blocked", "errors": ["GPU occupied"], "nodes": []}
        with (self.boundaries(), mock.patch.object(offline, "preflight", return_value=check),
              mock.patch.object(runner, "_prepare", side_effect=AssertionError("must not prepare"))):
            directory = runner.run_campaign(self.config_path, "pilot", 600, results_root=self.root / "results")
        self.assertTrue((directory / "PARTIAL").is_file())
        self.assertFalse((directory / "COMPLETE").exists())
        campaign = inf.read_json(directory / "campaign.json")
        marker = inf.read_json(directory / "PARTIAL")
        self.assertEqual(campaign["runs"], [])
        self.assertEqual(len(campaign["pending_jobs"]), 2)
        self.assertIn("GPU occupied", campaign["errors"])
        self.assertEqual(marker["campaign_sha256"], manifest.sha256_file(directory / "campaign.json"))
        publication = inf.read_json(directory / "publication.json")
        self.assertEqual(publication["marker_sha256"], manifest.sha256_file(directory / "PARTIAL"))
        from infraestructura.inference_offline_report import build_report
        report = build_report(directory)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["pending_jobs"], campaign["pending_jobs"])

    def test_campaign_timeout_after_preflight_keeps_pending_jobs(self):
        with (self.boundaries(), mock.patch.object(offline, "preflight", return_value=self.check),
              mock.patch.object(runner, "_prepare", side_effect=TimeoutError("preparation deadline"))):
            directory = runner.run_campaign(self.config_path, "pilot", 600, results_root=self.root / "results")
        campaign = inf.read_json(directory / "campaign.json")
        self.assertEqual(campaign["status"], "partial")
        self.assertIn("preparation deadline", campaign["errors"][0])
        self.assertEqual(len(campaign["pending_jobs"]), 2)

    def test_real_job_lifecycle_registers_workers_retires_and_seals(self):
        campaign, hashes = self.campaign_inputs()
        job = protocol.jobs(self.config, "pilot")[1]
        cleanup_calls = []
        def cleanup(node, name, directory, deadline):
            cleanup_calls.append(node["node_id"])
            return {"node_id": node["node_id"], "name": name, "status": "confirmed_absent",
                    "absence_confirmed": True, "errors": []}
        def collect(node, workspace, directory, deadline):
            runner._bytes_new(Path(directory) / node["node_id"] / "logs/fixture.log", b"captured\n")
        def validate(directory, config, selected_job, check, stage):
            self.assertEqual(set(cleanup_calls), {"pegasus", "octopus"})
            self.assertTrue((directory / "raw/engine-terminal.json").is_file())
            self.assertTrue((directory / "raw/nodes/pegasus/logs/fixture.log").is_file())
            run = manifest.load_run(directory)
            self.assertEqual(run["status"], "running")
            self.assertEqual(len(run["participants"]), 2)
            return {"valid": True, "errors": [], "cells": [{**cell, "eligible": True, "exclusion_reasons": []}
                                                            for cell in selected_job["cells"]]}
        with (self.boundaries(), mock.patch.object(inf, "stage"), mock.patch.object(inf, "wait_ray_head"),
              mock.patch.object(inf, "_rank_records", return_value=self.ranks(job)),
              mock.patch.object(runtime, "remote", return_value=command_result("container-id")) as remote,
              mock.patch.object(offline, "wait_finished", return_value={"Running": False, "ExitCode": 0, "OOMKilled": False}),
              mock.patch.object(offline, "cleanup", side_effect=cleanup),
              mock.patch.object(offline, "collect", side_effect=collect),
              mock.patch("infraestructura.inference_offline_report.validate_job", side_effect=validate)):
            reference = runner._job(self.config, self.inventory, self.check, campaign, job, "pilot", "fixture-id",
                                    hashes, time.monotonic() + 20, time.monotonic() + 30, self.root / "results")
        directory = Path(reference["run_dir"])
        self.assertEqual(reference["status"], "complete")
        self.assertEqual(remote.call_count, 2)
        run = manifest.load_run(directory)
        self.assertEqual(run["status"], "complete")
        manifest.verify_artifacts(directory)
        self.assertEqual(len([row for row in run["inputs"] if row["name"] == "requested_config"]), 0)
        self.assertEqual(run["requested_config_file"]["name"], "requested_config")

    def test_job_launch_timeout_still_retires_intended_container_and_fails_manifest(self):
        campaign, hashes = self.campaign_inputs()
        job = protocol.jobs(self.config, "pilot")[0]
        with (self.boundaries(), mock.patch.object(inf, "stage"),
              mock.patch.object(runtime, "remote", side_effect=TimeoutError("lost SSH response")),
              mock.patch.object(offline, "cleanup", return_value={"node_id": "pegasus", "absence_confirmed": True,
                  "status": "confirmed_absent", "errors": []}) as cleanup,
              mock.patch.object(offline, "collect"),
              mock.patch("infraestructura.inference_offline_report.validate_job",
                         return_value={"valid": False, "errors": ["missing terminal"], "cells": []})):
            reference = runner._job(self.config, self.inventory, self.check, campaign, job, "pilot", "fixture-id",
                                    hashes, time.monotonic() + 20, time.monotonic() + 30, self.root / "results")
        self.assertEqual(cleanup.call_count, 1)
        self.assertEqual(reference["status"], "failed")
        self.assertTrue((Path(reference["run_dir"]) / "FAILED").is_file())
        self.assertIn("lost SSH response", reference["errors"][0])

    def test_complete_campaign_runs_both_topologies_through_manifest_lifecycle(self):
        def prepare(config, inventory, check, campaign_id, files, directory, deadline, hard_deadline):
            inf.write_new(directory / "preparation-closure.json", {"status": "complete", "errors": [],
                "cleanup": {"removal_confirmed": True, "nodes": []}})
            return {"workload/llama31-70b/source.json": b"{}\n"}
        def cleanup(node, name, directory, deadline):
            return {"node_id": node["node_id"], "name": name, "status": "confirmed_absent",
                    "absence_confirmed": True, "errors": []}
        def rank_records(nodes, workspace, deadline):
            job = protocol.jobs(self.config, "pilot")[0 if len(nodes) == 4 else 1]
            return self.ranks(job)
        with (self.boundaries(), mock.patch.object(offline, "preflight", return_value=self.check),
              mock.patch.object(runner, "_prepare", side_effect=prepare),
              mock.patch.object(inf, "stage"), mock.patch.object(inf, "wait_ray_head"),
              mock.patch.object(inf, "_rank_records", side_effect=rank_records),
              mock.patch.object(runtime, "remote", return_value=command_result("container-id")),
              mock.patch.object(offline, "wait_finished", return_value={"Running": False, "ExitCode": 0, "OOMKilled": False}),
              mock.patch.object(offline, "cleanup", side_effect=cleanup), mock.patch.object(offline, "collect"),
              mock.patch("infraestructura.inference_offline_report.validate_job",
                         side_effect=lambda directory, config, job, check, stage:
                             {"valid": True, "errors": [], "cells": [{**cell, "eligible": True, "exclusion_reasons": []}
                                                                      for cell in job["cells"]]})):
            directory = runner.run_campaign(self.config_path, "pilot", 600, results_root=self.root / "results")
        campaign = inf.read_json(directory / "campaign.json")
        self.assertEqual(campaign["status"], "complete")
        self.assertEqual(campaign["qualified_groups"], ["four", "pair"])
        self.assertEqual(campaign["pending_jobs"], [])
        self.assertTrue((directory / "COMPLETE").is_file())
        for ref, expected in zip(campaign["runs"], (4, 2)):
            run = manifest.load_run(ref["run_dir"])
            self.assertEqual(len(run["participants"]), expected)
            manifest.verify_artifacts(ref["run_dir"])

    def test_matrix_finishes_acquisition_but_seals_partial_when_one_pair_is_excluded(self):
        profiles = {"workload/llama31-70b/source.json": b"{}\n"}
        check = copy.deepcopy(self.check)
        for receipt in check["weights"].values():
            receipt["fingerprint_sha256"] = "d" * 64
        def qualify(pilot_dir, results_root, hashes, limit, reserve, **kwargs):
            return {"campaign_id": "pilot", "input_hashes": {**hashes, **runner._hashes(profiles)},
                    "estimated_jobs_seconds": 10, "weights_fingerprint_sha256": "d" * 64}
        def prepare(config, inventory, check, campaign_id, files, directory, deadline, hard_deadline):
            inf.write_new(directory / "preparation-closure.json", {"status": "complete", "errors": [],
                "cleanup": {"removal_confirmed": True, "nodes": []}})
            return profiles
        def validate(directory, config, job, check, stage):
            cells = []
            for cell in job["cells"]:
                eligible = not (job["block"] == 1 and job["group"] == "four" and
                                cell["input_tokens"] == 512 and cell["concurrency"] == 1)
                cells.append({**cell, "eligible": eligible,
                              "exclusion_reasons": [] if eligible else ["measured telemetry gap"]})
            return {"valid": True, "errors": [], "cells": cells}
        with (self.boundaries(), mock.patch.object(runner, "_qualify", side_effect=qualify),
              mock.patch.object(offline, "preflight", return_value=check),
              mock.patch.object(runner, "_prepare", side_effect=prepare),
              mock.patch.object(inf, "stage"), mock.patch.object(inf, "wait_ray_head"),
              mock.patch.object(inf, "_rank_records", side_effect=lambda nodes, *args:
                  self.ranks(protocol.jobs(self.config, "pilot")[0 if len(nodes) == 4 else 1])),
              mock.patch.object(runtime, "remote", return_value=command_result("container-id")),
              mock.patch.object(offline, "wait_finished", return_value={"Running": False, "ExitCode": 0, "OOMKilled": False}),
              mock.patch.object(offline, "cleanup", side_effect=lambda node, *args:
                  {"node_id": node["node_id"], "absence_confirmed": True, "status": "confirmed_absent", "errors": []}),
              mock.patch.object(offline, "collect"),
              mock.patch("infraestructura.inference_offline_report.validate_job", side_effect=validate)):
            directory = runner.run_campaign(self.config_path, "matrix", 900, pilot_dir=self.root / "pilot",
                                            results_root=self.root / "results")
        campaign = inf.read_json(directory / "campaign.json")
        self.assertEqual(campaign["status"], "partial")
        self.assertEqual(len(campaign["runs"]), 6)
        self.assertEqual(campaign["pending_jobs"], [])
        self.assertEqual(campaign["eligible_pair_count"], 17)
        self.assertEqual(campaign["runs"][0]["eligible_cell_count"], 5)
        self.assertEqual(campaign["runs"][0]["excluded_cells"][0]["errors"], ["measured telemetry gap"])
        self.assertTrue(all(ref["status"] == "complete" for ref in campaign["runs"]))
        self.assertTrue((directory / "PARTIAL").is_file())
        self.assertFalse((directory / "COMPLETE").exists())

    def test_worker_identity_mismatch_and_unconfirmed_retirement_fail_closed(self):
        campaign, hashes = self.campaign_inputs()
        job = protocol.jobs(self.config, "pilot")[1]
        ranks = self.ranks(job)
        ranks[0]["hostname"] = "different-physical-host"
        with (self.boundaries(), mock.patch.object(inf, "stage"), mock.patch.object(inf, "wait_ray_head"),
              mock.patch.object(inf, "_rank_records", return_value=ranks),
              mock.patch.object(runtime, "remote", return_value=command_result("container-id")),
              mock.patch.object(offline, "cleanup", return_value={"node_id": "fixture", "absence_confirmed": False,
                  "status": "failed", "errors": ["unreachable"]}), mock.patch.object(offline, "collect"),
              mock.patch("infraestructura.inference_offline_report.validate_job",
                         return_value={"valid": False, "errors": ["missing ranks"], "cells": []})):
            reference = runner._job(self.config, self.inventory, self.check, campaign, job, "pilot", "fixture-id",
                                    hashes, time.monotonic() + 20, time.monotonic() + 30, self.root / "results")
        self.assertEqual(reference["status"], "failed")
        self.assertFalse(reference["removal_confirmed"])
        self.assertTrue(any("hostname" in error for error in reference["errors"]))
        run = manifest.load_run(reference["run_dir"])
        self.assertEqual(run["participants"], [])
        self.assertEqual(run["status"], "failed")

    def test_matrix_rejects_incompatible_pilot_and_insufficient_projection_before_operations(self):
        results = self.root / "results"
        pilot = results / runner.CAMPAIGN_KIND / "pilot"
        report = {"status": "complete", "stage": "pilot", "qualified_groups": ["four", "pair"],
                  "input_hashes": {"requested_config": "a"}, "estimated_matrix_seconds": 800,
                  "projection": {"estimated_jobs_seconds": 400}, "weights_fingerprint_sha256": "d" * 64,
                  "git": GIT, "campaign_id": "pilot", "campaign_sha256": "b" * 64}
        with mock.patch("infraestructura.inference_offline_report.build_report", return_value=report):
            with self.assertRaisesRegex(ValueError, "distintos"):
                runner._qualify(pilot, results, {"requested_config": "different"}, 900, 300, git_commit=GIT["commit"])
            with self.assertRaisesRegex(ValueError, "no cabe"):
                runner._qualify(pilot, results, {"requested_config": "a"}, 600, 300, git_commit=GIT["commit"])
            reference = runner._qualify(pilot, results, {"requested_config": "a"}, 900, 300, git_commit=GIT["commit"])
            runner._qualify(pilot, results, {"requested_config": "a"}, 800, 300, git_commit=GIT["commit"])
        self.assertEqual(reference["estimated_matrix_seconds"], 800)

    def test_documentation_only_commit_change_rejects_matrix_before_reservation_or_remote(self):
        results = self.root / "results"
        pilot = results / runner.CAMPAIGN_KIND / "pilot"
        _, files = runner._inputs(self.config_path, self.cluster_path)
        report = {"status": "complete", "stage": "pilot", "qualified_groups": ["four", "pair"],
                  "input_hashes": runner._hashes(files), "estimated_matrix_seconds": 800,
                  "projection": {"estimated_jobs_seconds": 400}, "weights_fingerprint_sha256": "d" * 64,
                  "git": {"commit": "e" * 40, "dirty": False},
                  "campaign_id": "pilot", "campaign_sha256": "b" * 64}
        with (self.boundaries(), mock.patch("infraestructura.inference_offline_report.build_report", return_value=report),
              mock.patch.object(runner, "reservation", side_effect=AssertionError("reservation")),
              mock.patch.object(runtime, "remote", side_effect=AssertionError("remote")),
              mock.patch.object(offline, "preflight", side_effect=AssertionError("preflight"))):
            with self.assertRaisesRegex(ValueError, "commit de ejecución"):
                runner.run_campaign(self.config_path, "matrix", 900, pilot_dir=pilot, results_root=results)

    def test_invalid_stage_and_pilot_limit_are_rejected_without_remote_calls(self):
        with mock.patch.object(runtime, "remote", side_effect=AssertionError("remote")):
            for stage, limit in (("unknown", 600), ("pilot", 7201), ("pilot", 300), ("pilot", True)):
                with self.subTest(stage=stage, limit=limit), self.assertRaises(ValueError):
                    runner.run_campaign(self.config_path, stage, limit, results_root=self.root / "results")


if __name__ == "__main__":
    unittest.main()
