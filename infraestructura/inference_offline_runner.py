"""Authorized offline inference campaigns; imports and plans have no effects.

The runner uses the historical inference lifecycle for Ray, observations and
manifests. It never starts an HTTP server or a serving benchmark client.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import re
import time

from infraestructura import cluster, inference as inf, inference_runtime as runtime, manifest
from infraestructura import inference_offline_runtime as offline
from infraestructura.inference_observation import validate_worker_records
from infraestructura.rutas import REPO_ROOT
from infraestructura.serving_capacity_runner import reservation


RESULTS_ROOT = REPO_ROOT / "resultados/raw"
CAMPAIGN_KIND = "inference-offline-campaign"
SOURCE_MODULES = (
    "cluster", "rutas", "manifest", "inference", "inference_runtime", "inference_evidence",
    "inference_metrics", "inference_observation", "inference_worker", "inference_workload",
    "inference_telemetry_report", "inference_diag_quality", "nccl", "serving_capacity_runner", "sft_runner",
    "inference_offline", "inference_offline_protocol", "inference_offline_engine",
    "inference_offline_runner", "inference_offline_runtime", "inference_offline_assets",
    "inference_offline_report",
)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _bytes_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def _inputs(config_path, cluster_path):
    paths = {"requested_config": Path(config_path), "cluster.json": Path(cluster_path)}
    paths.update({f"code/infraestructura/{name}.py": REPO_ROOT / "infraestructura" / f"{name}.py"
                  for name in SOURCE_MODULES})
    files = {name: path.read_bytes() for name, path in paths.items()}
    return paths, files


def _hashes(files):
    return {name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()}


def _unchanged(git, paths, hashes):
    current = manifest.capture_git(REPO_ROOT)
    if current.get("commit") != git["commit"] or current.get("dirty") is not False:
        raise ValueError("commit o estado Git cambió durante la campaña")
    if any(manifest.sha256_file(path) != hashes[name] for name, path in paths.items()):
        raise ValueError("una entrada de la campaña cambió")


def _archive_valid(directory, hashes):
    if any(manifest.sha256_file(directory / "inputs" / name) != digest for name, digest in hashes.items()):
        raise ValueError("hash de entrada archivada distinto del fijado")


def _cell_eligibility(assessment):
    eligible, excluded = [], []
    for cell in assessment.get("cells", []):
        coordinate = {key: cell[key] for key in ("input_tokens", "concurrency")}
        if cell.get("eligible") is True and not cell.get("unsupported_measurement_nodes"):
            eligible.append(coordinate)
        else:
            excluded.append({**coordinate, "errors": cell.get("exclusion_reasons") or ["eligibilidad medida sin acreditar"]})
    return eligible, excluded


def _eligible_pairs(records):
    blocks = {}
    for row in records:
        if row["status"] != "complete":
            continue
        blocks.setdefault(row["block"], {})[row["group"]] = {
            (cell["input_tokens"], cell["concurrency"]) for cell in row["eligible_cells"]}
    return sum(len(groups.get("four", set()) & groups.get("pair", set())) for groups in blocks.values())


def _qualify(pilot_dir, results_root, identity_hashes, limit, reserve, *, git_commit):
    from infraestructura import inference_offline_report as report
    directory = Path(pilot_dir).resolve()
    if directory.parent != results_root / CAMPAIGN_KIND:
        raise ValueError("el piloto debe pertenecer al archivo de campañas de la matriz")
    pilot = report.build_report(directory)
    if pilot.get("status") != "complete" or pilot.get("stage") != "pilot":
        raise ValueError("se requiere un piloto completo y verificado")
    if pilot.get("qualified_groups") != ["four", "pair"]:
        raise ValueError("el piloto debe calificar cuatro y dos nodos")
    hashes = pilot.get("input_hashes", {})
    if {name: hashes.get(name) for name in identity_hashes} != identity_hashes:
        raise ValueError("código, configuración o inventario distintos del piloto")
    if set(hashes) - set(identity_hashes) != {name for name in hashes if name.startswith("workload/")}:
        raise ValueError("entradas inesperadas en el piloto")
    estimate = pilot.get("estimated_matrix_seconds")
    if (type(estimate) not in (int, float) or not math.isfinite(estimate)
            or not 0 < estimate <= limit):
        raise ValueError("la proyección del piloto no cabe en el presupuesto de la matriz")
    jobs_seconds = pilot.get("projection", {}).get("estimated_jobs_seconds")
    if (type(jobs_seconds) not in (int, float) or not math.isfinite(jobs_seconds)
            or not 0 < jobs_seconds <= estimate - reserve):
        raise ValueError("la proyección no identifica el tiempo operativo de los trabajos")
    fingerprint = pilot.get("weights_fingerprint_sha256")
    pilot_commit = pilot.get("git", {}).get("commit")
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
        raise ValueError("el piloto no acredita la huella del contenido de pesos")
    if not isinstance(pilot_commit, str) or not inf.SHA40.fullmatch(pilot_commit):
        raise ValueError("el piloto no identifica su commit")
    if pilot_commit != git_commit:
        raise ValueError("el commit de ejecución difiere del piloto")
    return {"campaign_id": pilot["campaign_id"], "campaign_sha256": pilot["campaign_sha256"],
            "estimated_matrix_seconds": estimate, "input_hashes": hashes,
            "estimated_jobs_seconds": jobs_seconds, "weights_fingerprint_sha256": fingerprint,
            "git_commit": pilot_commit, "directory": str(directory)}


def live_preflight(config_path):
    """Run the explicitly authorized CPU/passive probes, without starting Ray."""
    from infraestructura import inference_offline_protocol as protocol
    config, inventory, _ = protocol.load_config(config_path)
    deadline = time.monotonic() + min(300, config["measurement"]["pilot_limit_seconds"] -
                                    config["measurement"]["cleanup_reserve_seconds"])
    with reservation(inventory):
        return offline.preflight(inventory, config, deadline)


def _retire(created, directory, deadline):
    if not created:
        return {"removal_confirmed": True, "nodes": [], "ended_at": manifest.utc_now()}
    # Independent hosts retire in parallel so one lost connection cannot use
    # the entire reserve before another host receives its own stop command.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(offline.cleanup, node, name, directory, deadline)
                   for node, name in created]
        receipts = []
        for future in futures:
            try:
                receipts.append(future.result())
            except (Exception, KeyboardInterrupt) as exc:
                receipts.append({"status": "failed", "absence_confirmed": False,
                                 "errors": [f"{type(exc).__name__}: {exc}"]})
    return {"removal_confirmed": all(row.get("absence_confirmed") is True for row in receipts),
            "nodes": receipts, "ended_at": manifest.utc_now()}


def _prepare(config, inventory, check, campaign_id, files, directory, deadline, hard_deadline):
    head = cluster.selected_nodes(inventory, "single")[0]
    probe = next(row for row in check["nodes"] if row["node_id"] == head["node_id"])
    workspace = str(Path(config["paths"]["workspace"]) / campaign_id / "prepare")
    model = config["models"][0]
    name = f"ipre-offline-prep-{campaign_id[-8:]}"
    command = ["python3", "-B", "-m", "infraestructura.inference_offline_engine", "prepare",
               "--model-path", runtime.model_path(model), "--revision", model["revision"],
               "--output", f"/work/workloads/{model['key']}"]
    lifetime = int(inf.remaining(deadline, 600))
    argv = offline.container_command(head, config, probe, workspace, name, command,
                                 gpu=False, seconds=lifetime)
    inf.write_new(directory / "preparation-intent.json", {"gpu": False, "node_id": head["node_id"],
        "workspace": workspace, "command": argv, "timeout_seconds": lifetime})
    created, errors, results = [], [], []
    try:
        inf.stage(head, workspace, {name: data for name, data in files.items() if name.startswith("code/")},
                  timeout=inf.remaining(deadline, 60))
        created.append((head, name))
        result = runtime.remote(head, argv, timeout=inf.remaining(deadline, lifetime))
        results.append(result)
        runtime.checked(result, "preparación offline con tokenizer local")
    except (Exception, KeyboardInterrupt) as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        cleanup = _retire(created, directory / "logs", hard_deadline)
        if not cleanup["removal_confirmed"] or any(row.get("errors") for row in cleanup["nodes"]):
            errors.append("retirada o logs de preparación sin confirmar")
        inf.write_new(directory / "preparation-closure.json", {"results": results, "cleanup": cleanup,
            "errors": errors, "status": "failed" if errors else "complete"})
    if errors:
        raise RuntimeError("; ".join(errors))
    root = Path(workspace) / "workloads"
    profiles = {f"workload/{path.relative_to(root).as_posix()}": path.read_bytes()
                for path in sorted(root.rglob("*")) if path.is_file() and not path.is_symlink()}
    required = {f"workload/{model['key']}/source.json"}
    required.update(f"workload/{model['key']}/{length}/{filename}"
                    for length in config["workload"]["input_tokens"]
                    for filename in ("metadata.json", "warmup.jsonl", "measured.jsonl"))
    if not required.issubset(profiles):
        raise ValueError("la preparación offline no conservó todos los perfiles y source.json")
    return profiles


def _workers(config, nodes, check, workspace, deadline, head_name):
    probes = {row["node_id"]: row for row in check["nodes"]}
    while True:
        try:
            records = inf._rank_records(nodes, workspace, deadline)
        except RuntimeError as exc:
            # Worker files are immutable but appear just before their writer
            # has finished flushing JSON. Retry only that startup race.
            if "JSONDecodeError" not in str(exc):
                raise
            records = []
        if len(records) == len(nodes):
            ranks = validate_worker_records(records, {row["node_id"]: row for row in nodes},
                                           len(nodes), runtime.model_path(config["models"][0]))
            for rank in ranks:
                probe = probes[rank["node_id"]]
                if rank["gpu_uuid"] != probe["gpu"]["stdout"].split(",")[0].strip():
                    raise ValueError("UUID del worker distinto del preflight")
                versions = json.loads(probe["container_probe"]["stdout"].splitlines()[-1])["packages"]
                if any(rank["versions"].get(key) != versions[key] for key in ("vllm", "torch", "ray")):
                    raise ValueError("versiones del worker distintas del preflight")
            return ranks
        if records and len(records) > len(nodes):
            raise ValueError("ranks adicionales no esperados")
        state = offline.state(nodes[0], head_name, deadline)
        if not state["Running"]:
            raise RuntimeError("motor terminó antes de acreditar todos los workers")
        time.sleep(min(.5, inf.remaining(deadline, .5)))


def _job(config, inventory, check, campaign_dir, job, stage, campaign_id,
         input_hashes, deadline, hard_deadline, results_root):
    model = job["model"]
    inputs = {name: campaign_dir / "inputs" / name for name in input_hashes}
    request = {"protocol": config, "job": job, "stage": stage, "campaign_id": campaign_id,
               "execution_mode": "offline"}
    directory = manifest.start_run(kind="inference-serving", model_id=model["id"],
        model_revision=model["revision"], tokenizer_id=model["tokenizer_id"],
        tokenizer_revision=model["tokenizer_revision"], requested_config=request,
        requested_config_path=inputs["requested_config"],
        inputs={name: path for name, path in inputs.items() if name != "requested_config"},
        repo_path=REPO_ROOT, results_root=results_root)
    started, started_at = time.monotonic(), manifest.utc_now()
    nodes = cluster.selected_nodes(inventory, job["group"])
    workspace = str(Path(config["paths"]["workspace"]) / campaign_id / job["name"])
    probes = {row["node_id"]: row for row in check["nodes"]}
    created, errors, launch, ranks, assessment = [], [], [], [], {"valid": False, "errors": [], "cells": []}
    clocks = {"schema_version": 1, "reference": "pegasus-controller", "before": {}, "after": {}}
    startup_deadline = min(deadline, started + config["measurement"]["startup_limit_seconds"])
    try:
        files = {"config.json": _json_bytes(config), "job.json": _json_bytes(job)}
        for name, path in inputs.items():
            contents = path.read_bytes()
            if hashlib.sha256(contents).hexdigest() != input_hashes[name]:
                raise ValueError(f"entrada archivada alterada: {name}")
            _bytes_new(directory / "raw/inputs" / name, contents)
            if name.startswith("code/"):
                files[name] = contents
            elif name.startswith("workload/"):
                files["workloads/" + name.removeprefix("workload/")] = contents
        inf.write_new(directory / "raw/preflight.json", check)
        inf.write_new(directory / "raw/requested-job.json", request)
        clocks["before"] = offline.clock_samples(nodes, startup_deadline)
        for node in nodes:
            inf.stage(node, workspace, files, timeout=inf.remaining(startup_deadline, 60))
            name = f"ipre-offline-{campaign_id[-8:]}-{job['name']}-{node['node_id']}"
            lifetime = int(inf.remaining(deadline, deadline - time.monotonic()))
            argv = offline.container_command(node, config, probes[node["node_id"]], workspace, name,
                offline.job_shell(config, job, node, stage, lifetime), seconds=lifetime, detached=True)
            created.append((node, name))
            launch.append({"node_id": node["node_id"], "name": name, "command": argv})
            runtime.checked(runtime.remote(node, argv, timeout=inf.remaining(startup_deadline, 45)),
                            "arranque Ray/motor offline")
            if node["node_id"] == "pegasus":
                head_name = name
                inf.wait_ray_head(config, startup_deadline,
                    lambda: inf.ensure_running(node, head_name, startup_deadline))
        ranks = _workers(config, nodes, check, workspace, startup_deadline, head_name)
        participants = []
        for rank in ranks:
            relative = f"raw/participants/rank-{rank['rank']}.json"
            inf.write_new(directory / relative, rank)
            participants.append({key: rank[key] for key in ("node_id", "hostname", "gpu_uuid", "rank")} |
                                {"evidence_path": relative})
        manifest.register_participants(directory, participants)
        ready = offline.wait_engine_ready(nodes[0], head_name, workspace, stage, job["name"],
            input_hashes[f"workload/{model['key']}/source.json"], started_at, startup_deadline)
        inf.write_new(directory / "raw/startup.json", {"seconds": time.monotonic() - started,
            "ranks": ranks, "engine_ready": ready})
        terminal = offline.wait_finished(nodes[0], head_name, deadline)
        inf.write_new(directory / "raw/engine-terminal.json", terminal)
    except (Exception, KeyboardInterrupt) as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        cleanup = _retire(created, directory / "logs", hard_deadline)
        observed_at, observed = manifest.utc_now(), time.monotonic()
        if not cleanup["removal_confirmed"]:
            errors.append("retirada de contenedores propios sin confirmar")
        errors.extend(f"cleanup: {issue}" for row in cleanup["nodes"] for issue in row.get("errors", []))
        inf.write_new(directory / "raw/launch.json", launch)
        inf.write_new(directory / "raw/cleanup.json", cleanup)
        inf.write_new(directory / "raw/occupation.json", {"started_at": started_at,
            "ended_at": observed_at if cleanup["removal_confirmed"] else None,
            "observed_until_at": observed_at, "duration_seconds": observed - started,
            "started_monotonic_s": started, "observed_until_monotonic_s": observed,
            "ended_monotonic_s": observed if cleanup["removal_confirmed"] else None,
            "removal_confirmed": cleanup["removal_confirmed"], "limit_exceeded": observed > hard_deadline})
        try:
            clocks["after"] = offline.clock_samples(nodes, hard_deadline)
        except (Exception, KeyboardInterrupt) as exc:
            errors.append(f"clock: {type(exc).__name__}: {exc}")
        inf.write_new(directory / "raw/clock-offsets.json", clocks)
        for node, _ in created:
            try:
                inf.remaining(hard_deadline, 1)
                offline.collect(node, workspace, directory / "raw/nodes", hard_deadline)
            except (Exception, KeyboardInterrupt) as exc:
                errors.append(f"collect {node['node_id']}: {type(exc).__name__}: {exc}")
        try:
            from infraestructura import inference_offline_report as report
            assessment = report.validate_job(directory, config, job, check, stage)
            if not isinstance(assessment, dict):
                raise ValueError("el validador no devolvió una evaluación JSON")
            if assessment.get("valid") is not True or assessment.get("errors"):
                errors.extend(assessment.get("errors", []))
                errors.append("evidencia offline inválida o incompleta")
            elif (not isinstance(assessment.get("cells"), list) or
                  [(cell.get("input_tokens"), cell.get("concurrency")) for cell in assessment["cells"]] !=
                  [(cell["input_tokens"], cell["concurrency"]) for cell in job["cells"]]):
                errors.append("la evaluación no acredita la matriz completa de celdas")
        except (Exception, KeyboardInterrupt) as exc:
            errors.append(f"assessment: {type(exc).__name__}: {exc}")
            assessment = {"valid": False, "errors": [], "cells": []}
        if time.monotonic() > hard_deadline:
            errors.append("presupuesto total agotado al cerrar la corrida")
        assessment = {**assessment, "valid": not errors, "errors": list(dict.fromkeys(errors))}
        inf.write_new(directory / "metrics/assessment.json", assessment)
        try:
            manifest.finalize_run(directory, status="failed" if errors else "complete", errors=errors)
        except (Exception, KeyboardInterrupt) as exc:
            errors.append(f"finalize: {type(exc).__name__}: {exc}")
            if (directory / "FAILED").is_file():
                closed = manifest.load_run(directory)
                errors.extend(str(row) for row in closed.get("errors", []))
    eligible, excluded = _cell_eligibility(assessment)
    return {"job": job["name"], "group": job["group"], "block": job["block"], "model_key": model["key"],
            "run_dir": str(directory), "status": "failed" if errors else "complete", "errors": errors,
            "manifest_sha256": manifest.sha256_file(directory / "manifest.json"),
            "duration_seconds": time.monotonic() - started, "removal_confirmed": cleanup["removal_confirmed"],
            "eligible_cell_count": len(eligible), "eligible_cells": eligible, "excluded_cells": excluded}


def run_campaign(config_path, stage, session_limit_seconds, pilot_dir=None, *, results_root=RESULTS_ROOT):
    """Run a new pilot or its hash-matched matrix under the Pegasus lock."""
    from infraestructura import inference_offline_protocol as protocol
    from infraestructura.sft_runner import _seal_campaign, _verify_tracked
    started, started_at = time.monotonic(), manifest.utc_now()
    config_path, results_root = Path(config_path).resolve(), Path(results_root).resolve()
    config, inventory, cluster_path = protocol.load_config(config_path)
    if stage not in ("pilot", "matrix") or (stage == "matrix") != (pilot_dir is not None):
        raise ValueError("usar piloto previo exclusivamente en la etapa matrix")
    reserve = config["measurement"]["cleanup_reserve_seconds"]
    maximum = config["measurement"]["pilot_limit_seconds" if stage == "pilot" else "session_limit_seconds"]
    if (type(session_limit_seconds) is not int or session_limit_seconds <= reserve
            or (stage == "pilot" and session_limit_seconds > maximum)):
        raise ValueError("presupuesto de sesión fuera del protocolo o sin reserva de cierre")
    workspace = Path(config["paths"]["workspace"]).resolve()
    if any(workspace.is_relative_to(root) or root.is_relative_to(workspace)
           for root in (results_root, RESULTS_ROOT, REPO_ROOT / "datos")):
        raise ValueError("workspace debe quedar fuera de raw y datos")
    git = manifest.capture_git(REPO_ROOT)
    if not git.get("commit") or git.get("dirty") is not False:
        raise ValueError("la campaña requiere commit identificable y árbol limpio")
    paths, files = _inputs(config_path, cluster_path)
    if json.loads(files["requested_config"]) != config or json.loads(files["cluster.json"]) != inventory:
        raise ValueError("configuración o inventario cambiaron durante la captura")
    _verify_tracked(paths, files, git["commit"])
    identity_hashes = _hashes(files)
    pilot_reference = _qualify(pilot_dir, results_root, identity_hashes, session_limit_seconds, reserve,
                               git_commit=git["commit"]) if pilot_dir else None
    planned = protocol.make_plan(config, inventory, stage)
    planned_jobs = list(protocol.jobs(config, stage))
    deadline, hard_deadline = started + session_limit_seconds - reserve, started + session_limit_seconds
    with reservation(inventory):
        campaign_id = manifest.generate_run_id()
        directory = results_root / CAMPAIGN_KIND / campaign_id
        directory.mkdir(parents=True, exist_ok=False)
        records, errors, check, preparation = [], [], None, None
        input_hashes = dict(identity_hashes)
        try:
            inf.write_new(directory / "plan.json", planned)
            _bytes_new(directory / "config.json", files["requested_config"])
            _bytes_new(directory / "cluster.json", files["cluster.json"])
            for name, contents in files.items():
                _bytes_new(directory / "inputs" / name, contents)
            _unchanged(git, paths, identity_hashes)
            check = offline.preflight(inventory, config, deadline)
            inf.write_new(directory / "preflight.json", check)
            if check.get("errors") or check.get("status") != "ready_for_smoke":
                errors.extend(check.get("errors", []))
                errors.append("preflight offline bloqueado")
            else:
                if pilot_reference and {row.get("fingerprint_sha256") for row in check.get("weights", {}).values()} != {
                    pilot_reference["weights_fingerprint_sha256"]
                }:
                    raise ValueError("el contenido de pesos difiere del piloto")
                workloads = _prepare(config, inventory, check, campaign_id, files, directory, deadline, hard_deadline)
                preparation = inf.read_json(directory / "preparation-closure.json")
                for name, contents in workloads.items():
                    _bytes_new(directory / "inputs" / name, contents)
                input_hashes.update(_hashes(workloads))
                if pilot_reference:
                    if input_hashes != pilot_reference["input_hashes"]:
                        raise ValueError("las cargas regeneradas difieren del piloto")
                    if pilot_reference["estimated_jobs_seconds"] > deadline - time.monotonic():
                        raise TimeoutError("la matriz ya no cabe después del preflight y preparación")
                for job in planned_jobs:
                    inf.remaining(deadline, 1)
                    _unchanged(git, paths, identity_hashes)
                    _archive_valid(directory, input_hashes)
                    record = _job(config, inventory, check, directory, job, stage, campaign_id,
                                  input_hashes, deadline, hard_deadline, results_root)
                    records.append(record)
                    if record["status"] != "complete":
                        errors.append(f"{job['name']}: sesión detenida tras fallo; sin reintento")
                        break
        except (Exception, KeyboardInterrupt) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            if check is None:
                check = {"status": "blocked", "nodes": [], "errors": errors}
            if not (directory / "preflight.json").exists():
                inf.write_new(directory / "preflight.json", check)
            if preparation is None and (directory / "preparation-closure.json").is_file():
                preparation = inf.read_json(directory / "preparation-closure.json")
            cleanup = {"removal_confirmed": all(row.get("removal_confirmed") is True for row in records),
                       "runs": [{"job": row["job"], "removal_confirmed": row.get("removal_confirmed")} for row in records],
                       "preparation": preparation, "ended_at": manifest.utc_now()}
            if preparation and preparation.get("cleanup", {}).get("removal_confirmed") is not True:
                cleanup["removal_confirmed"] = False
            inf.write_new(directory / "cleanup.json", cleanup)
        try:
            _unchanged(git, paths, identity_hashes)
            _archive_valid(directory, input_hashes)
        except (Exception, KeyboardInterrupt) as exc:
            errors.append(f"integrity: {type(exc).__name__}: {exc}")
        qualified = [row["group"] for row in records if row["status"] == "complete"
                     and row["eligible_cell_count"] == 6] if stage == "pilot" else ["four", "pair"]
        eligible_pairs = _eligible_pairs(records)
        if stage == "matrix" and eligible_pairs != 18:
            errors.append(f"matriz sin todos los pares medidos elegibles ({eligible_pairs}/18)")
        if stage == "pilot" and qualified != ["four", "pair"] and not errors:
            errors.append("el piloto no calificó las seis celdas de ambas topologías")
        complete = (len(records) == len(planned_jobs) and bool(planned_jobs) and not errors
                    and cleanup["removal_confirmed"] and all(row["status"] == "complete" for row in records))
        campaign = {"campaign_id": campaign_id, "protocol_id": config["protocol_id"], "stage": stage,
            "git": git, "started_at": started_at, "limit_seconds": session_limit_seconds, "runs": records,
            "errors": errors, "input_hashes": input_hashes, "pilot_reference": pilot_reference,
            "pending_jobs": [job["name"] for job in planned_jobs[len(records):]],
            "qualified_groups": qualified, "removal_confirmed": cleanup["removal_confirmed"],
            "eligible_pair_count": eligible_pairs}
        _seal_campaign(directory, campaign, started, complete)
        return directory
