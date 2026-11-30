"""Archived offline pilot and matrix fixtures. No host executes a workload."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from infraestructura import cluster, inference_offline_assets as assets, inference_offline_engine as engine
from infraestructura import inference_offline_protocol as protocol, inference_offline_report as report
from infraestructura import inference_offline_runner as runner, inference_offline_runtime as runtime
from infraestructura import inference_runtime, manifest


COMMIT = "a" * 40
EPOCH = 1_800_000_000
PACKAGES = {"vllm": "0.24.0", "ray": "2.48.0", "torch": "fixture", "transformers": "fixture",
            "apache-tvm-ffi": "0.1.9", "pandas": "2.3.3"}


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def _command(stdout="", returncode=0, stderr=""):
    return {"stdout": stdout, "stderr": stderr, "returncode": returncode}


class _Tokenizer:
    chat_template = "fixture template"

    def apply_chat_template(self, messages, **kwargs):
        return "<user> " + messages[0]["content"] + " <assistant>"

    def __call__(self, prompt):
        return SimpleNamespace(input_ids=[sum(ord(char) for char in word) for word in prompt.split()])


class _Archive:
    def __init__(self, directory):
        self.root = directory
        self.config, self.inventory, _ = protocol.load_config()
        self.model = self.config["models"][0]
        self.git = {"commit": COMMIT, "dirty": False, "branch": "fixture"}
        self.input_files = {
            "cluster.json": json.dumps(self.inventory).encode(),
            "requested_config": json.dumps(self.config).encode(),
        }
        _, files = runner._inputs(protocol.DEFAULT_CONFIG, protocol.DEFAULT_CONFIG.parent / "cluster.json")
        self.input_files.update({name: contents for name, contents in files.items() if name.startswith("code/")})
        workload = directory / "source" / self.model["key"]
        engine.prepare_source(workload, self.model["revision"], _Tokenizer(), tokenizer_version=PACKAGES["transformers"])
        self.workload_sha256, self.profiles = engine.load_source(workload, self.model["revision"])
        self.input_files.update({f"workload/{item.relative_to(workload.parent)}": item.read_bytes()
                                 for item in workload.rglob("*") if item.is_file()})
        self.input_hashes = runner._hashes(self.input_files)

    def _preflight(self, start):
        model = self.model
        snapshot = str(Path(self.config["paths"]["hf_hub"]) / inference_runtime.snapshot_subdir(model))
        identity = {"model_id": model["id"], "revision": model["revision"],
                    "tokenizer_id": model["tokenizer_id"], "tokenizer_revision": model["tokenizer_revision"]}
        files = {name: {"size_bytes": 1, "sha256": "b" * 64, "hub_algorithm": "lfs-sha256", "hub_oid": "b" * 64}
                 for name in assets.FILES}
        checkpoint = report._sha(json.dumps({**identity, "files": files}, sort_keys=True, separators=(",", ":")).encode())
        probes, receipts = [], {}
        for node in cluster.selected_nodes(self.inventory, "four"):
            node_id, hostname = node["node_id"], node["expected_hostname"]
            probes.append({"node_id": node_id, "hostname": hostname, "architecture": "aarch64", "uid": 1000,
                "gid": 1000, "groups": [1000], "user": "fixture", "gpu": _command(f"GPU-{node_id}, chip, driver"),
                "image": _command(f"{self.config['image']['id']} arm64"),
                "container_probe": _command(json.dumps({"packages": PACKAGES})),
                "models": {model["key"]: {"complete": True, "snapshot": snapshot,
                    "metadata_sha256": {name: files[name]["sha256"] for name in assets.METADATA},
                    "shards": [{"name": name, "present": True, "size_bytes": 1} for name in assets.SHARDS]}}})
            receipts[node_id] = {"schema_version": 1, "hostname": hostname, "node_id": node_id, "snapshot": snapshot,
                **identity, "verified_utc": _stamp(start - 5), "fingerprint_sha256": checkpoint, "files": files}
        return {"status": "ready_for_smoke", "execution_mode": "offline", "errors": [], "nodes": probes,
                "weights": receipts, "started_at": _stamp(start), "ended_at": _stamp(start + 2)}

    @staticmethod
    def _cleanup(name_by_node, end):
        return {"removal_confirmed": True, "ended_at": _stamp(end), "nodes": [
            {"node_id": node, "name": name, "status": "confirmed_absent", "absence_confirmed": True,
             "errors": [], "inspection": _command(returncode=1, stderr="No such container")}
            for node, name in name_by_node.items()]}

    def _phase(self, job, length, concurrency, phase, count, wall, ns, duration_ns):
        requests = []
        interval = duration_ns // (count // concurrency)
        tokens = [1] * 128
        for index, row in enumerate(self.profiles[length][phase][:count]):
            delta = interval * (index // concurrency)
            end = duration_ns if index // concurrency == (count // concurrency) - 1 else delta + interval
            requests.append({"request_id": f"{job['name']}-{length}-c{concurrency}-{phase}-{row['id']}",
                "prompt_id": row["id"], "prompt_sha256": row["prompt_sha256"],
                "prompt_token_ids_sha256": row["token_ids_sha256"], "admitted_ns": ns + delta,
                "finished_ns": ns + end, "admitted_at": _stamp(wall + delta / 1e9),
                "finished_at": _stamp(wall + end / 1e9), "output_token_ids": tokens,
                "output_token_ids_sha256": engine._token_hash(tokens), "finished": True, "finish_reason": "length"})
        record = {"schema_version": 1, "job": job["name"], "clock": "time.monotonic_ns", "phase": phase,
                  "input_tokens": length, "output_tokens": 128, "concurrency": concurrency,
                  "request_count": count, "started_ns": ns, "ended_ns": ns + duration_ns,
                  "duration_ns": duration_ns, "started_at": requests[0]["admitted_at"],
                  "ended_at": requests[-1]["finished_at"], "requests": requests}
        if phase == "measured" and count == 32:
            record["t32_ns"] = duration_ns
        return record

    def _run(self, directory, stage, job, preflight, start, gap=None):
        request = {"protocol": self.config, "job": job, "stage": stage, "campaign_id": directory.name,
                   "execution_mode": "offline"}
        inputs = {name: directory / "inputs" / name for name in self.input_hashes}
        with (patch.object(manifest, "capture_git", return_value=self.git),
              patch.object(manifest, "capture_system", return_value={"hostname": "fixture"}),
              patch.object(manifest, "capture_packages", return_value={}),
              patch.object(manifest, "capture_nvidia", return_value={}),
              patch.object(manifest, "utc_now", return_value=_stamp(start))):
            run = manifest.start_run(kind="inference-serving", model_id=self.model["id"],
                model_revision=self.model["revision"], tokenizer_id=self.model["tokenizer_id"],
                tokenizer_revision=self.model["tokenizer_revision"], requested_config=request,
                requested_config_path=inputs["requested_config"],
                inputs={name: item for name, item in inputs.items() if name != "requested_config"},
                results_root=self.root, run_id=f"{directory.name}-{job['name']}")
        for name, data in self.input_files.items():
            runner._bytes_new(run / "raw/inputs" / name, data)
        nodes = cluster.selected_nodes(self.inventory, job["group"])
        probes = {p["node_id"]: p for p in preflight["nodes"]}
        world = len(nodes)
        path = inference_runtime.model_path(self.model)
        engine_args = engine._engine_args(argparse.Namespace(model_path=path, revision=self.model["revision"], tp=world,
            max_model_len=4096, max_num_seqs=8, max_num_batched_tokens=4096, gpu_memory_utilization=.7))
        names = []
        for position, cell in enumerate(job["cells"]):
            length, concurrence = cell["input_tokens"], cell["concurrency"]
            for offset, (phase, count) in enumerate(zip(engine.PHASES, engine.STAGE_COUNTS[stage])):
                name = f"{length}-c{concurrence}-{phase}.json"
                seconds = 2 if phase == "warmup" or job["group"] == "four" else 2 * {
                    (512, 1): 2, (512, 4): 1.75, (512, 8): 1.25,
                    (2048, 1): 1.5, (2048, 4): 1, (2048, 8): .9,
                }[length, concurrence]
                phase_start = start + 10 + 10 * position + 5 * offset
                record = self._phase(job, length, concurrence, phase, count, phase_start,
                                     int((phase_start - EPOCH) * 1e9), int(seconds * 1e9))
                _write(run, f"{report._OFFLINE_PATH}/{name}", record)
                names.append(name)
        effective = {key: engine_args[key] for key in report._EFFECTIVE_FIELDS} | {"dtype": "torch.bfloat16"}
        _write(run, f"{report._OFFLINE_PATH}/engine.json", {"schema_version": 1, "job": job, "stage": stage,
            **engine._identity(self.model["revision"]), "status": "complete", "hostname": nodes[0]["expected_hostname"],
            "workload_sha256": self.workload_sha256, "engine_args": engine_args, "effective_engine": effective,
            "started_at": _stamp(start + 4), "engine_ready_at": _stamp(start + 9), "ended_at": _stamp(start + 70),
            "package_versions": {k: PACKAGES[k] for k in ("ray", "vllm", "torch", "transformers")},
            "sampling_params": {"n": 1, "temperature": 0.0, "ignore_eos": True, "max_tokens": 128,
                "min_tokens": 0, "seed": self.config["workload"]["seed"], "detokenize": False, "output_kind": "FINAL_ONLY"},
            "completed_phases": names})
        _write(run, f"{report._OFFLINE_PATH}/ready.json", {"schema_version": 1, "stage": stage,
               "job": job["name"], "workload_sha256": self.workload_sha256, "engine_ready_at": _stamp(start + 9)})
        ranks, participants, launch = [], [], []
        host_names = {}
        clocks = {"schema_version": 1, "reference": "pegasus-controller", "before": {}, "after": {}}
        lost_times = None
        if gap is not None:
            phase = _read(run, f"{report._OFFLINE_PATH}/{gap[0]}-c{gap[1]}-measured.json")
            lost_times = [datetime.fromisoformat(phase[field]).timestamp() for field in ("started_at", "ended_at")]
        for rank, node in enumerate(nodes):
            node_id, hostname = node["node_id"], node["expected_hostname"]
            name = f"ipre-offline-{directory.name[-8:]}-{job['name']}-{node_id}"
            host_names[node_id] = name
            record = {"node_id": node_id, "stage": "load_model", "hostname": hostname, "gpu_uuid": f"GPU-{node_id}",
                "rank": rank, "world_size": world, "effective_tp": world, "effective_pp": 1, "dtype": "torch.bfloat16",
                "model_path": path, "tokenizer_path": path, "versions": {key: PACKAGES[key] for key in ("vllm", "torch", "ray")}}
            ranks.append(record)
            evidence = f"raw/participants/rank-{rank}.json"
            _write(run, evidence, record)
            _write(run, f"raw/nodes/{node_id}/evidence/load_model-rank{rank:02d}.json", record)
            participants.append({key: record[key] for key in ("node_id", "hostname", "gpu_uuid", "rank")} |
                                {"evidence_path": evidence})
            logs = run / "raw/nodes" / node_id / "logs"
            logs.mkdir(parents=True)
            for item in (f"worker-rank{rank:02d}.log", "ray-start.log"):
                (logs / item).write_text("IPRE_WORKER_LOG_READY\n", encoding="utf-8")
            if node_id == "pegasus":
                (logs / "engine.log").write_text("IPRE_OFFLINE_ENGINE_READY\n", encoding="utf-8")
            (logs / "rdma-link-layers.log").write_text(
                "IPRE_RDMA_LINK=/sys/class/infiniband/rocep1s0f0/ports/1|Ethernet\n"
                "IPRE_RDMA_LINK=/sys/class/infiniband/roceP2p1s0f0/ports/1|Ethernet\n", encoding="utf-8")
            (logs / f"nccl-{hostname}.501.log").write_text(
                "NCCL INFO NET/IB : Using [0]rocep1s0f0:1/RoCE\n"
                "NCCL INFO NET/IB : Made virtual device [0] name=rocep1s0f0\n"
                "NCCL INFO Using network IB\nNCCL INFO Channel 00 : 0 -> 1 via NET/IB/0/GDRDMA\n", encoding="utf-8")
            clock_shift = rank * 17
            for phase, offset in (("before", 2), ("after", 77)):
                controller_utc = (start + offset) * 10**9
                controller_mono = offset * 10**9
                clocks[phase][node_id] = {"node_id": node_id, "hostname": hostname,
                    "controller_started_utc_ns": controller_utc - 2_000_000,
                    "controller_ended_utc_ns": controller_utc + 2_000_000,
                    "controller_started_monotonic_ns": controller_mono - 2_000_000,
                    "controller_ended_monotonic_ns": controller_mono + 2_000_000,
                    "remote_utc_ns": controller_utc + clock_shift * 10**9,
                    "remote_monotonic_ns": (rank * 1000 + offset) * 10**9,
                    "offset_lower_ns": clock_shift * 10**9 - 2_000_000,
                    "offset_upper_ns": clock_shift * 10**9 + 2_000_000, "round_trip_ns": 4_000_000}
            with (logs / "telemetry.jsonl").open("w", encoding="utf-8") as stream:
                for sample in range(0, 74):
                    if lost_times and node_id == "octopus" and lost_times[0] <= start + sample <= lost_times[1]:
                        continue
                    stream.write(json.dumps({"hostname": hostname, "monotonic_ns": (rank * 1000 + sample) * 10**9,
                        "timestamp_utc": _stamp(start + sample + clock_shift),
                        "gpus": [{"uuid": record["gpu_uuid"]}]}) + "\n")
            workspace = str(Path(self.config["paths"]["workspace"]) / directory.name / job["name"])
            inner = runtime.job_shell(self.config, job, node, stage, 550)
            command = runtime.container_command(node, self.config, probes[node_id], workspace, name, inner,
                                                seconds=550, detached=True)
            launch.append({"node_id": node_id, "name": name, "command": command})
        manifest.register_participants(run, participants)
        _write(run, "raw/nodes/pegasus/logs/ray-membership.json", [
            {"Alive": True, "NodeID": node["node_id"], "Resources": {"GPU": 1},
             "NodeManagerAddress": self.config["network"]["node_ips"][node["node_id"]]} for node in nodes])
        _write(run, "raw/preflight.json", preflight)
        _write(run, "raw/requested-job.json", request)
        _write(run, "raw/launch.json", launch)
        _write(run, "raw/engine-terminal.json", {"Running": False, "ExitCode": 0, "OOMKilled": False})
        _write(run, "raw/startup.json", {"seconds": 8, "ranks": ranks,
               "engine_ready": _read(run, f"{report._OFFLINE_PATH}/ready.json")})
        _write(run, "raw/cleanup.json", self._cleanup(host_names, start + 76))
        _write(run, "raw/clock-offsets.json", clocks)
        _write(run, "raw/occupation.json", {"started_at": _stamp(start + 1), "ended_at": _stamp(start + 76),
            "observed_until_at": _stamp(start + 76), "started_monotonic_s": 4.0, "observed_until_monotonic_s": 79.0,
            "duration_seconds": 75.0, "removal_confirmed": True, "limit_exceeded": False})
        assessment = report.validate_job(run, self.config, job, preflight, stage)
        assert assessment["valid"], assessment["errors"]
        _write(run, "metrics/assessment.json", assessment)
        with patch.object(manifest, "utc_now", return_value=_stamp(start + 77)):
            manifest.finalize_run(run, status="complete")
        def cell_coordinates(cell):
            return {key: cell[key] for key in ("input_tokens", "concurrency")}

        eligible_cells = [cell_coordinates(cell) for cell in assessment["cells"] if cell["eligible"]]
        return {"job": job["name"], "group": job["group"], "block": job["block"], "model_key": self.model["key"],
                "run_dir": str(run), "status": "complete", "manifest_sha256": manifest.sha256_file(run / "manifest.json"),
                "errors": [], "duration_seconds": 78.0, "removal_confirmed": True,
                "eligible_cells": eligible_cells, "eligible_cell_count": len(eligible_cells),
                "excluded_cells": [cell_coordinates(cell) | {"errors": cell["exclusion_reasons"]}
                                   for cell in assessment["cells"] if not cell["eligible"]]}

    def build(self, stage, *, count=None, pilot=None, gap_job=None):
        start = EPOCH if stage == "pilot" else EPOCH + 10_000
        directory = self.root / runner.CAMPAIGN_KIND / f"fixture-{stage}"
        reference = None if pilot is None else runner._qualify(pilot, self.root, {
            name: digest for name, digest in self.input_hashes.items() if not name.startswith("workload/")
        }, 43200, 300, git_commit=COMMIT)
        plan = protocol.make_plan(self.config, self.inventory, stage)
        _write(directory, "plan.json", plan)
        preflight = self._preflight(start)
        _write(directory, "preflight.json", preflight)
        runner._bytes_new(directory / "config.json", self.input_files["requested_config"])
        runner._bytes_new(directory / "cluster.json", self.input_files["cluster.json"])
        for name, data in self.input_files.items():
            runner._bytes_new(directory / "inputs" / name, data)
        planned = protocol.jobs(self.config, stage)
        refs = [self._run(directory, stage, job, preflight, start + 10 + 85 * index,
                          gap=gap_job[1:] if gap_job and gap_job[0] == job["name"] else None)
                for index, job in enumerate(planned[:count])]
        pending = [job["name"] for job in planned[len(refs):]]
        end = start + 30 + 85 * len(refs)
        prep = {"status": "complete", "errors": [], "cleanup": self._cleanup({"pegasus": "prepare"}, start + 5)}
        _write(directory, "preparation-closure.json", prep)
        cleanup = {"preparation": prep, "ended_at": _stamp(end - 1), "removal_confirmed": True,
                   "runs": [{"job": row["job"], "removal_confirmed": True} for row in refs]}
        _write(directory, "cleanup.json", cleanup)
        status = "partial" if pending or gap_job else "complete"
        campaign = {"campaign_id": directory.name, "stage": stage, "status": status, "pilot_reference": reference,
            "git": self.git, "started_at": _stamp(start), "ended_at": _stamp(end), "duration_seconds": end - start,
            "limit_seconds": 7200 if stage == "pilot" else 43200, "protocol_id": self.config["protocol_id"],
            "input_hashes": self.input_hashes, "runs": refs,
            "errors": ["fixture truncado"] if pending else ["una ventana medida excluida"] if gap_job else [],
            "qualified_groups": list(report.GROUPS) if stage == "matrix" else [row["group"] for row in refs],
            "pending_jobs": pending, "removal_confirmed": True,
            "eligible_pair_count": (len(refs) // 2) * 6 - (1 if gap_job else 0) if stage == "matrix" else None}
        _write(directory, "campaign.json", campaign)
        marker = _write(directory, status.upper(), {f"{name}_sha256": manifest.sha256_file(directory / f"{name}.json")
            for name in report._CAMPAIGN_FILES} | {"sealed_at": _stamp(end + 1), "duration_seconds": end + 1 - start})
        _write(directory, "publication.json", {"campaign_id": directory.name, "status": status,
            "marker_sha256": manifest.sha256_file(marker), "observed_at": _stamp(end + 1), "duration_seconds": end + 1 - start})
        return directory


class OfflineReportTests(unittest.TestCase):
    def test_rebuilds_pilot_and_matrix_from_real_manifest_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = _Archive(root)
            pilot = archive.build("pilot")
            qualified = report.build_report(pilot)
            self.assertEqual(qualified["status"], "complete")
            self.assertEqual(qualified["qualified_groups"], ["four", "pair"])
            self.assertEqual(len(qualified["cells"]), 12)
            self.assertFalse(qualified["paired_comparisons"])
            self.assertFalse(qualified["sufficient_matrix_evidence"])
            self.assertAlmostEqual(qualified["estimated_matrix_seconds"], 941.6)
            self.assertEqual(qualified["projection"]["campaign_overhead_seconds"], 44)
            pilot_paths = report.write_report(root / "reports/pilot", qualified)
            self.assertEqual([path.suffix for path in pilot_paths], [".json", ".md"])
            self.assertNotIn("## Brecha", pilot_paths[1].read_text())

            matrix = archive.build("matrix", pilot=pilot)
            result = report.build_report(matrix)
            self.assertEqual(result["status"], "complete")
            self.assertEqual((len(result["cells"]), len(result["paired_comparisons"])), (36, 18))
            pair = result["paired_comparisons"][0]
            self.assertEqual((pair["s4_2"], pair["e4_2"], pair["gap_percent"], pair["t2_minus_t4_seconds"]),
                             (2, 1, 100, 2))
            self.assertEqual((pair["four_output_tokens_per_second"], pair["pair_output_tokens_per_second"]),
                             (2048, 1024))
            length_512, length_2048 = result["gap_by_length"]
            self.assertEqual(length_512["g1_minus_g8_median_pp"], 75)
            self.assertEqual(length_512["g1_minus_g8_range_pp"], [75, 75])
            self.assertEqual(length_2048["gap_direction"], "menor")
            self.assertEqual(length_2048["blocks"][0]["gap_monotonicity"], "mixto")
            self.assertTrue(length_2048["blocks"][0]["crosses_speedup_one"])
            self.assertEqual(result["runs"][0]["transport"]["pegasus"]["transport"], "NET/IB")
            telemetry = result["runs"][0]["telemetry"]["octopus"]
            self.assertEqual(telemetry["clock_offset"]["offset_lower_ns"], 17 * 10**9 - 2_000_000)
            self.assertTrue(all(window["supported"] for window in telemetry["windows"]))

            destinations = report.write_report(root / "reports/matrix", result)
            self.assertEqual([path.name for path in destinations],
                             ["matrix.json", "matrix.md", "matrix-512.svg", "matrix-2048.svg"])
            for chart in destinations[2:]:
                self.assertTrue(ElementTree.parse(chart).getroot().tag.endswith("svg"))
            self.assertIn("# Informe de campaña de inferencia offline de Llama 3.1 70B", destinations[1].read_text())
            with self.assertRaises(FileExistsError):
                report.write_report(root / "reports/matrix", result)
            with self.assertRaisesRegex(ValueError, "fuera de raw"):
                report.write_report(root / "raw/reporte", result)

            run = Path(result["runs"][-1]["run_dir"])
            file = run / report._OFFLINE_PATH / "512-c1-measured.json"
            file.write_text("{}\n", encoding="utf-8")
            degraded = report.build_report(matrix)
            self.assertEqual(degraded["published_status"], "complete")
            self.assertEqual(degraded["status"], "partial")
            self.assertFalse(degraded["sufficient_matrix_evidence"])
            self.assertEqual(len(degraded["paired_comparisons"]), 12)
            self.assertEqual(len(degraded["excluded_pairs"]), 6)
            self.assertTrue(any("integridad de artefacto" in row for row in degraded["errors"]))

    def test_partial_keeps_only_same_block_pairs_and_has_no_conclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = _Archive(root)
            pilot = archive.build("pilot")
            matrix = archive.build("matrix", count=3, pilot=pilot)
            data = report.build_report(matrix)
            self.assertEqual(data["status"], "partial")
            self.assertFalse(data["sufficient_matrix_evidence"])
            self.assertEqual({row["block"] for row in data["paired_comparisons"]}, {1})
            self.assertEqual([row["gap_direction"] for row in data["gap_by_length"]], ["faltante", "faltante"])
            self.assertIn("La conclusión por longitud queda pendiente", report._markdown(data, {512: "a", 2048: "b"}))

    def test_event_rebuild_rejects_forged_end_timestamp_and_output_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = _Archive(root)
            job = protocol.jobs(archive.config, "matrix")[0]
            prompts = archive.profiles[512]["measured"]
            record = archive._phase(job, 512, 8, "measured", 32, EPOCH, 10**9, 2 * 10**9)
            for field, value, error in (("output_token_ids_sha256", "0" * 64, "output_token_ids_sha256"),
                                        ("finished_ns", record["ended_ns"] + 10**8, "ended_ns")):
                with self.subTest(field=field):
                    edited = record | {"requests": [*record["requests"][:-1], record["requests"][-1] | {field: value}]}
                    path = _write(root, "phase.json", edited)
                    with self.assertRaisesRegex(ValueError, error):
                        report._phase_events(path, job["name"], 512, 8, "measured", prompts)

    def test_telemetry_only_during_warmup_cannot_qualify_measured_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = _Archive(root)
            pilot = archive.build("pilot")
            ref = _read(pilot, "campaign.json")["runs"][0]
            run = Path(ref["run_dir"])
            job = protocol.jobs(archive.config, "pilot")[0]
            preflight = _read(pilot, "preflight.json")
            path = run / "raw/nodes/octopus/logs/telemetry.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            # Octopus UTC is 17 s ahead of Pegasus. Keep only a sample in each warmup.
            warmup_samples = {_stamp(EPOCH + 10 + 10 + 10 * index + 1 + 17) for index in range(6)}
            path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["timestamp_utc"] in warmup_samples))
            assessment = report.validate_job(run, archive.config, job, preflight, "pilot")
            self.assertFalse(assessment["valid"])
            self.assertEqual(len(assessment["cells"]), 6)
            self.assertTrue(all(cell["unsupported_measurement_nodes"] == ["octopus"]
                                for cell in assessment["cells"]))
            self.assertTrue(any(row["supported"] for row in assessment["telemetry"]["octopus"]["windows"]
                                if row["phase"] == "warmup"))

    def test_matrix_retains_and_excludes_cells_with_distinct_telemetry_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = _Archive(root)
            pilot = archive.build("pilot")
            matrix = archive.build("matrix", pilot=pilot, gap_job=("b2-llama31-70b-pair", 512, 4))
            data = report.build_report(matrix)
            cells = data["cells"]
            denied = next(row for row in cells if row["group"] == "pair" and row["input_tokens"] == 512
                          and row["concurrency"] == 4 and row["block"] == 2)
            self.assertEqual(data["status"], "partial")
            self.assertEqual(data["published_status"], "partial")
            self.assertEqual(len(data["paired_comparisons"]), 17)
            self.assertEqual(denied["unsupported_measurement_nodes"], ["octopus"])
            self.assertGreater(denied["t32_seconds"], 0)
            self.assertEqual(data["excluded_pairs"], [{"block": 2, "input_tokens": 512, "concurrency": 4,
                             "reason": "telemetría medida insuficiente en pair (octopus)"}])

    def test_direction_distinguishes_mixed_ties_expansion_and_missing(self):
        def contrasts(first, last):
            return [{"input_tokens": 512, "block": block, "concurrency": concurrence,
                     "gap_percent": percent, "winner": "tie"}
                    for block, (a, b) in enumerate(zip(first, last), 1)
                    for concurrence, percent in ((1, a), (8, b))]

        for first, last, expected in (((1, 2, 3), (4, 5, 6), "agranda"),
                                       ((9, 2, 3), (4, 5, 6), "mixto"),
                                       ((4, 5, 6), (4, 5, 6), "igual"),
                                       ((9, 2), (4, 5), "faltante")):
            with self.subTest(expected=expected):
                summary = report._direction_by_length(contrasts(first, last))[0]
                self.assertEqual(summary["gap_direction"], expected)


if __name__ == "__main__":
    unittest.main()
