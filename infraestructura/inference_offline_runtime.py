"""Offline execution adapters for the existing bounded inference runtime.

Importing this module does not access a host or allocate a device. Only commands
for the campaign's own named and labelled containers are ever stopped.
"""

from __future__ import annotations

import base64
import concurrent.futures
from datetime import datetime
import json
import re
import shlex
import time
from pathlib import Path

from infraestructura import inference as inf, inference_runtime as runtime, manifest


def container_command(*args, **kwargs):
    argv = inf.container_command(*args, **kwargs)
    # Observe the physical host's UTS namespace, rather than supplying an
    # inventory hostname that would merely echo the requested configuration.
    position = argv.index("--hostname")
    del argv[position:position + 2]
    argv.insert(2, "--uts=host")
    position = argv.index("--entrypoint")
    argv[position:position] = ["--env", "NCCL_DEBUG_FILE=/work/logs/nccl-%h.%p.log"]
    return argv


def clock_samples(nodes, deadline):
    """Bracket each remote clock reading with the Pegasus controller clocks."""
    code = ("import json,socket,time;print(json.dumps({'hostname':socket.gethostname(),"
            "'remote_utc_ns':time.time_ns(),'remote_monotonic_ns':time.monotonic_ns()}))")
    def one(node):
        before_utc, before_mono = time.time_ns(), time.monotonic_ns()
        response = runtime.checked(runtime.remote(node, ["python3", "-c", code],
            timeout=inf.remaining(deadline, 10)), "observar reloj remoto")
        after_mono, after_utc = time.monotonic_ns(), time.time_ns()
        record = json.loads(response["stdout"])
        if record.get("hostname") != node["expected_hostname"]:
            raise ValueError("hostname de reloj distinto del inventario")
        if any(type(record.get(key)) is not int or record[key] <= 0
               for key in ("remote_utc_ns", "remote_monotonic_ns")):
            raise ValueError("lectura remota de reloj inválida")
        return node["node_id"], {**record, "node_id": node["node_id"],
            "controller_started_utc_ns": before_utc, "controller_ended_utc_ns": after_utc,
            "controller_started_monotonic_ns": before_mono, "controller_ended_monotonic_ns": after_mono,
            "offset_lower_ns": record["remote_utc_ns"] - after_utc,
            "offset_upper_ns": record["remote_utc_ns"] - before_utc,
            "round_trip_ns": after_mono - before_mono}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(one, nodes))


def collect(node, workspace, directory, deadline):
    result = runtime.checked(runtime.remote(node, ["python3", "-c", inf.COLLECT, workspace],
        timeout=inf.remaining(deadline, 45)), "recoger evidencia offline")
    for relative, encoded in json.loads(result["stdout"]).items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("ruta de evidencia externa inválida")
        target = Path(directory) / node["node_id"] / path
        target.parent.mkdir(parents=True, exist_ok=True)
        contents = base64.b64decode(encoded, validate=True)
        if target.exists():
            if target.read_bytes() != contents:
                raise ValueError("evidencia cambió antes de archivarse")
        else:
            with target.open("xb") as stream:
                stream.write(contents)


def preflight(inventory, config, deadline):
    timeout = inf.remaining(deadline, 90)
    result = runtime.preflight(inventory, config, container_probe=True, node_timeout_seconds=timeout)
    result["execution_mode"] = "offline"
    result["http_port_checked"] = False
    if not result["errors"]:
        from infraestructura.inference_offline_assets import read_receipts
        try:
            result["weights"] = read_receipts(inventory, config, deadline)
        except (Exception, KeyboardInterrupt) as exc:
            result["errors"].append(f"weights: {type(exc).__name__}: {exc}")
            result["status"] = "blocked"
    if time.monotonic() >= deadline:
        result["errors"].append("plazo de preflight agotado")
        result["status"] = "blocked"
    return result


def job_shell(config, job, node, stage, lifetime):
    from infraestructura import inference_offline_engine as engine
    ray = shlex.join(runtime.ray_command(node, config))
    telemetry = shlex.join(["python3", "-B", "-m", "infraestructura.inference_observation",
        "telemetry", "--seconds", str(lifetime), "--interval",
        str(config["measurement"].get("telemetry_interval_seconds", 1))])
    link_probe = ("from pathlib import Path\n"
        "for name in ('rocep1s0f0','roceP2p1s0f0'):\n"
        " port=Path('/sys/class/infiniband')/name/'ports'/'1'\n"
        " print('IPRE_RDMA_LINK='+str(port)+'|'+(port/'link_layer').read_text().strip())")
    steps = ["set -eu", f"{telemetry} > /work/logs/telemetry.jsonl 2> /work/logs/telemetry.stderr &",
             shlex.join(["python3", "-B", "-c", link_probe]) + " > /work/logs/rdma-link-layers.log 2>&1",
             f"{ray} > /work/logs/ray-start.log 2>&1"]
    if node["node_id"] == "pegasus":
        roster = inf.TOPOLOGIES[job["group"]]
        expected = [config["network"]["node_ips"][key] for key in roster]
        address = f"{config['network']['node_ips']['pegasus']}:{config['runtime']['ray_port']}"
        barrier = ("import json,ray,time;ray.init(address=" + repr(address) + ");"
            "end=time.monotonic()+" + str(config["measurement"]["startup_limit_seconds"]) + ";"
            "expected=set(" + repr(expected) + ");\nwhile time.monotonic()<end:\n"
            " nodes=[n for n in ray.nodes() if n['Alive']];ids={n.get('NodeID') for n in nodes};\n"
            " if (len(nodes)==len(expected)==len(ids) and all(ids) and "
            "{n['NodeManagerAddress'] for n in nodes}==expected and "
            "all(n['Resources'].get('GPU')==1 for n in nodes)):break\n"
            " time.sleep(.5)\nelse:raise TimeoutError('membresia Ray incompleta')\n"
            "print(json.dumps(nodes));ray.shutdown()")
        steps.append(shlex.join(["python3", "-B", "-c", barrier]) +
                     " > /work/logs/ray-membership.json 2> /work/logs/ray-membership.stderr")
        steps.append("exec " + shlex.join(engine.command(config, job["model"], len(roster), job, stage)) +
                     " > /work/logs/engine.log 2>&1")
    else:
        steps.append(f"sleep {int(lifetime)}")
    return ["/bin/sh", "-c", "\n".join(steps)]


def state(node, name, deadline):
    result = runtime.checked(runtime.remote(node, ["docker", "inspect", "--type", "container", name,
        "--format", "{{json .State}}"], timeout=inf.remaining(deadline, 10)), "estado del motor propio")
    value = json.loads(result["stdout"])
    if not isinstance(value.get("Running"), bool) or type(value.get("ExitCode")) is not int:
        raise ValueError("estado del motor inválido")
    return value


def wait_finished(node, name, deadline):
    while True:
        observed = state(node, name, deadline)
        if not observed["Running"]:
            if observed["ExitCode"] != 0 or observed.get("OOMKilled"):
                raise RuntimeError(f"motor terminó con estado {observed}")
            return observed
        time.sleep(min(.5, inf.remaining(deadline, .5)))


def wait_engine_ready(node, name, workspace, stage, job_name, workload_sha256, started_at, deadline):
    """Require the effective engine receipt within the startup budget."""
    path = Path(workspace) / "metrics/offline/ready.json"
    while time.monotonic() < deadline:
        if path.is_symlink():
            raise ValueError("recibo de motor listo no puede ser un enlace")
        if path.is_file():
            receipt = inf.read_json(path)
            expected = {"schema_version": 1, "stage": stage, "job": job_name,
                        "workload_sha256": workload_sha256}
            if (not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
                    or any(receipt.get(key) != value for key, value in expected.items())):
                raise ValueError("identidad del recibo de motor listo distinta de la corrida")
            stamp = datetime.fromisoformat(receipt["engine_ready_at"])
            if (stamp.utcoffset() is None or not datetime.fromisoformat(started_at) <= stamp <=
                    datetime.fromisoformat(manifest.utc_now())):
                raise ValueError("cronología del recibo de motor listo inválida")
            if time.monotonic() >= deadline:
                break
            return receipt
        observed = state(node, name, deadline)
        if not observed["Running"]:
            raise RuntimeError("motor terminó antes de acreditar el final del arranque")
        time.sleep(min(.5, max(0, deadline - time.monotonic())))
    raise TimeoutError("motor offline no estuvo listo dentro del plazo de arranque")


def cleanup(node, name, directory, deadline):
    """Bound every cleanup step by the shared retirement deadline."""
    receipt = {"node_id": node["node_id"], "name": name, "started_at": manifest.utc_now(),
               "status": "failed", "absence_confirmed": False, "errors": []}
    container_id = None
    try:
        check = runtime.remote(node, ["docker", "inspect", "--type", "container", name, "--format",
            '{{.Id}} {{index .Config.Labels "io.ipre.inference"}}'],
            timeout=inf.remaining(deadline, 15))
        receipt["inspection"] = check
        if check["returncode"] != 0:
            if "No such container" in check["stderr"] or "No such object" in check["stderr"]:
                receipt.update(status="confirmed_absent", absence_confirmed=True)
                return receipt
            raise ValueError("no se pudo observar el contenedor propio")
        parts = check["stdout"].strip().split()
        if len(parts) != 2 or parts[1] != name or not re.fullmatch("[0-9a-f]{64}", parts[0]):
            raise ValueError("identidad propia no verificada; retirada rechazada")
        container_id = parts[0]
        receipt["id"] = container_id
        for label, command, seconds in (
            ("logs", ["docker", "logs", container_id], 20),
            ("stop", ["docker", "stop", "--time", "5", container_id], 12),
            ("remove", ["docker", "rm", container_id], 10),
            ("absence", ["docker", "inspect", "--type", "container", container_id, "--format", "{{.Id}}"], 10),
        ):
            try:
                result = runtime.remote(node, command, timeout=inf.remaining(deadline, seconds))
                receipt[label] = result
                if label == "absence":
                    if result["returncode"] == 0 or not any(
                        token in result["stderr"] for token in ("No such object", "No such container")
                    ):
                        raise ValueError("ausencia del ID propio sin confirmar")
                    receipt["absence_confirmed"] = True
                else:
                    runtime.checked(result, label)
            except (Exception, KeyboardInterrupt) as exc:
                receipt["errors"].append(f"{label}: {type(exc).__name__}: {exc}")
        # Evidence writes happen after all attempts at retiring the container.
        if "logs" in receipt:
            try:
                inf.write_new(Path(directory) / f"{name}-container-log.json", receipt["logs"])
            except (Exception, KeyboardInterrupt) as exc:
                receipt["errors"].append(f"archive logs: {type(exc).__name__}: {exc}")
    except (Exception, KeyboardInterrupt) as exc:
        receipt["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        receipt["ended_at"] = manifest.utc_now()
        if receipt["absence_confirmed"] and not receipt["errors"]:
            receipt["status"] = "confirmed_absent"
    return receipt
