"""Derivados verificables del piloto y la matriz de inferencia offline de 70B."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from xml.sax.saxutils import escape

from . import inference, inference_offline_assets as assets, inference_offline_engine as engine
from . import inference_offline_protocol as protocol
from .inference_offline_protocol import CONCURRENCIES, GROUPS, INPUT_LENGTHS as LENGTHS, OUTPUT_TOKENS
from . import inference_offline_runtime as offline_runtime, inference_runtime, manifest, nccl
from .inference_telemetry_report import load_telemetry
from .rutas import REPO_ROOT


BLOCKS = (1, 2, 3)
TITLE = "Informe de campaña de inferencia offline de Llama 3.1 70B"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _equal(observed, expected):
    return (json.dumps(observed, allow_nan=False, sort_keys=True) ==
            json.dumps(expected, allow_nan=False, sort_keys=True))


def _expect(record, expected, location):
    for field, value in expected.items():
        _require(field in record and _equal(record[field], value), f"{location}: {field} incompatible")


def _object(value):
    _require(isinstance(value, dict), "se esperaba un objeto JSON")
    return value


def _read(path):
    return _object(json.loads(path.read_text(encoding="utf-8")))


def _file(root, relative):
    path = root / relative
    _require(path.is_relative_to(root) and path == path.resolve() and path.is_file(),
             f"archivo ausente o ruta no canónica: {relative}")
    return path


def _checked(root, relative, sha256):
    path = _file(root, relative)
    _require(manifest.sha256_file(path) == sha256, f"{relative}: SHA-256 incompatible")
    return path


def _stamp(value):
    timestamp = datetime.fromisoformat(value)
    _require(timestamp.utcoffset() is not None, "marca temporal sin zona horaria")
    return timestamp


def _winner(speedup):
    return "four" if speedup > 1 else "pair" if speedup < 1 else "tie"


def _pair(four, pair):
    t4, t2 = four["t32_seconds"], pair["t32_seconds"]
    speedup = t2 / t4
    return {
        "block": four["block"], "input_tokens": four["input_tokens"], "concurrency": four["concurrency"],
        "four_run_id": four["run_id"], "pair_run_id": pair["run_id"], "t4_seconds": t4, "t2_seconds": t2,
        "t2_minus_t4_seconds": t2 - t4, "s4_2": speedup, "e4_2": speedup / 2,
        "gap_percent": 100 * (max(t2, t4) / min(t2, t4) - 1), "winner": _winner(speedup),
        "four_output_tokens_per_second": 32 * OUTPUT_TOKENS / t4,
        "pair_output_tokens_per_second": 32 * OUTPUT_TOKENS / t2,
    }


def _monotonic(values):
    if any(value is None for value in values):
        return "faltante"
    if values[0] == values[1] == values[2]:
        return "igual"
    if values[0] >= values[1] >= values[2]:
        return "decreciente"
    if values[0] <= values[1] <= values[2]:
        return "creciente"
    return "mixto"


def _direction_by_length(pairs):
    indexed = {(row["input_tokens"], row["block"], row["concurrency"]): row for row in pairs}
    summaries = []
    for length in LENGTHS:
        blocks = []
        for block in BLOCKS:
            points = [indexed.get((length, block, concurrency)) for concurrency in CONCURRENCIES]
            gaps = [point["gap_percent"] if point else None for point in points]
            change = gaps[0] - gaps[-1] if gaps[0] is not None and gaps[-1] is not None else None
            winners = [point["winner"] if point else None for point in points]
            known = set(winners) - {None, "tie"}
            # Una igualdad en S=1 se registra sin convertirla en un cambio de ganador.
            crossing = (True if len(known) == 2 else
                        None if None in winners else False)
            blocks.append({
                "block": block, "g1_minus_g8_percentage_points": change,
                "gap_monotonicity": _monotonic(gaps), "winners": dict(zip(CONCURRENCIES, winners)),
                "crosses_speedup_one": crossing,
            })
        changes = [row["g1_minus_g8_percentage_points"] for row in blocks]
        if None in changes:
            direction = "faltante"
        elif all(value > 0 for value in changes):
            direction = "menor"
        elif all(value < 0 for value in changes):
            direction = "agranda"
        elif all(value == 0 for value in changes):
            direction = "igual"
        else:
            direction = "mixto"
        observed = [value for value in changes if value is not None]
        summaries.append({"input_tokens": length, "gap_direction": direction, "blocks": blocks,
                          "g1_minus_g8_median_pp": median(observed) if observed else None,
                          "g1_minus_g8_range_pp": [min(observed), max(observed)] if observed else None,
                          "observed_contrasts": len(observed)})
    return summaries


def _summarize_pairs(pairs):
    summaries = []
    for length in LENGTHS:
        for concurrency in CONCURRENCIES:
            found = [row for row in pairs if row["input_tokens"] == length and row["concurrency"] == concurrency]
            summary = {"input_tokens": length, "concurrency": concurrency,
                       "paired_blocks": [row["block"] for row in found]}
            for name in ("s4_2", "e4_2", "gap_percent", "t2_minus_t4_seconds"):
                values = [row[name] for row in found]
                summary[name] = {"median": median(values), "range": [min(values), max(values)]} if values else None
            summaries.append(summary)
    return summaries


def _plot_svg(length, pairs):
    """Muestra cada observación y deja un espacio cuando falta el par de un bloque."""
    colors = ("#2166ac", "#a04b0e", "#1b7769")
    width, height = 900, 385
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">Llama 3.1 70B BF16 · entrada de {length} tokens</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g fill="#20262e" font-family="sans-serif" font-size="13">',
        f'<text x="450" y="28" text-anchor="middle" font-size="19" font-weight="bold">'
        f'Llama 3.1 70B BF16 · entrada de {length} tokens</text>',
    ]
    panels = ((80, "gap_percent", "Brecha G (%)", 0), (510, "s4_2", "Speedup S4/2 (T₂/T₄)", 1))
    for left, field, title, reference in panels:
        right, top, bottom = left + 330, 76, 293
        values = [reference, *(row[field] for row in pairs)]
        start, stop = min(values), max(values)
        padding = (stop - start) * 0.12 or (0.1 if reference else 1)
        start = max(0, start - padding) if reference else 0
        stop += padding

        def x(concurrency):
            return left + 30 + (right - left - 60) * CONCURRENCIES.index(concurrency) / 2

        def y(value):
            return bottom - (bottom - top) * (value - start) / (stop - start)

        lines.append(f'<text x="{left}" y="56" font-weight="bold">{escape(title)}</text>')
        for step in range(5):
            value = start + (stop - start) * step / 4
            ordinate = y(value)
            lines.extend((
                f'<path d="M {left} {ordinate:.2f} H {right}" stroke="#dce1e5"/>',
                f'<text x="{left - 8}" y="{ordinate + 4:.2f}" text-anchor="end">{value:.3g}</text>',
            ))
        reference_y = y(reference)
        lines.append(f'<path d="M {left} {reference_y:.2f} H {right}" stroke="#606873" stroke-dasharray="4 4"/>')
        for concurrency in CONCURRENCIES:
            lines.append(f'<text x="{x(concurrency):.2f}" y="314" text-anchor="middle">{concurrency}</text>')
        lines.append(f'<text x="{(left + right) / 2}" y="334" text-anchor="middle">Concurrencia</text>')
        for block, color in zip(BLOCKS, colors):
            points = {row["concurrency"]: row[field] for row in pairs if row["block"] == block}
            offset = 4 * (block - 2)
            for low, high in zip(CONCURRENCIES, CONCURRENCIES[1:]):
                if low in points and high in points:
                    lines.append(f'<path d="M {x(low) + offset:.2f} {y(points[low]):.2f} '
                                 f'L {x(high) + offset:.2f} {y(points[high]):.2f}" stroke="{color}"/>')
            for concurrency, value in points.items():
                lines.append(f'<circle cx="{x(concurrency) + offset:.2f}" cy="{y(value):.2f}" r="4" fill="{color}">'
                             f'<title>Bloque {block} · C{concurrency} · {value:.6g}</title></circle>')
    for block, color in zip(BLOCKS, colors):
        if any(row["block"] == block for row in pairs):
            offset = 223 + (block - 1) * 165
            lines.extend((f'<circle cx="{offset}" cy="362" r="4" fill="{color}"/>',
                          f'<text x="{offset + 11}" y="367">Bloque {block}</text>'))
    if not pairs:
        lines.append('<text x="450" y="362" text-anchor="middle">Sin pares observados</text>')
    lines.extend(("</g>", "</svg>"))
    return "\n".join(lines) + "\n"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _ids_digest(ids, count):
    _require(isinstance(ids, list) and len(ids) == count
             and all(type(token) is int and token >= 0 for token in ids), "IDs de token inválidos")
    return _sha(json.dumps(ids, separators=(",", ":")).encode())


def _seconds(value, label, *, positive=False):
    _require(type(value) in (int, float) and math.isfinite(value)
             and (value > 0 if positive else value >= 0), f"{label}: duración inválida")
    return value


def _phase_events(path, job_name, length, concurrency, phase, prompts):
    window = _read(path)
    _expect(window, {"schema_version": 1, "job": job_name, "clock": "time.monotonic_ns",
                     "input_tokens": length, "output_tokens": OUTPUT_TOKENS,
                     "concurrency": concurrency, "phase": phase, "request_count": len(prompts)}, path.name)
    events = window["requests"]
    _require(isinstance(events, list) and len(events) == len(prompts), f"{path.name}: solicitudes incompletas")
    clock = []
    earliest, latest = (_utc_ns(window[field]) for field in ("started_at", "ended_at"))
    anchor = window["started_ns"]
    previous_admitted = 0
    for event, prompt in zip(events, prompts):
        _expect(event, {"request_id": f"{job_name}-{length}-c{concurrency}-{phase}-{prompt['id']}",
                        "prompt_id": prompt["id"], "prompt_sha256": prompt["prompt_sha256"],
                        "prompt_token_ids_sha256": prompt["token_ids_sha256"],
                        "finished": True, "finish_reason": "length",
                        "output_token_ids_sha256": _ids_digest(event["output_token_ids"], OUTPUT_TOKENS)}, path.name)
        admit, finish = event["admitted_ns"], event["finished_ns"]
        _require(type(admit) is int and type(finish) is int and 0 < admit < finish
                 and previous_admitted <= admit, f"{path.name}: tiempos de solicitudes inválidos")
        admit_utc, finish_utc = (_utc_ns(event[field]) for field in ("admitted_at", "finished_at"))
        _require(earliest <= admit_utc <= finish_utc <= latest
                 and abs((admit_utc - earliest) - (admit - anchor)) <= 2 * 10**9
                 and abs((finish_utc - earliest) - (finish - anchor)) <= 2 * 10**9,
                 f"{path.name}: relojes de la solicitud incompatibles")
        clock.extend(((admit, 1), (finish, -1)))
        previous_admitted = admit
    first, last = events[0], max(events, key=lambda event: event["finished_ns"])
    start, end = first["admitted_ns"], last["finished_ns"]
    _expect(window, {"started_ns": start, "ended_ns": end, "duration_ns": end - start,
                     "started_at": first["admitted_at"], "ended_at": last["finished_at"]}, path.name)
    if phase == "measured" and len(prompts) == 32:
        _expect(window, {"t32_ns": end - start}, path.name)
    else:
        _require("t32_ns" not in window, f"{path.name}: T32 fuera de la medición principal")
    active = peak = 0
    for _, delta in sorted(clock):
        active += delta
        peak = max(peak, active)
        _require(0 <= active <= concurrency, f"{path.name}: concurrencia fuera de rango")
    _require(active == 0 and peak == concurrency, f"{path.name}: concurrencia objetivo ausente")
    start_utc, end_utc = (_stamp(window[field]) for field in ("started_at", "ended_at"))
    seconds = (end - start) / 1e9
    _require(start_utc <= end_utc and abs((end_utc - start_utc).total_seconds() - seconds) <= 2,
             f"{path.name}: relojes de la ventana incompatibles")
    return {"started_ns": start, "ended_ns": end, "started_at": window["started_at"],
            "ended_at": window["ended_at"], "duration_seconds": seconds, "request_count": len(events),
            "sha256": manifest.sha256_file(path)}


_OFFLINE_PATH = "raw/nodes/pegasus/metrics/offline"
_PHASES = ("warmup", "measured")
_EFFECTIVE_FIELDS = (
    "dtype", "quantization", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
    "enable_chunked_prefill", "enable_prefix_caching", "kv_cache_dtype", "gpu_memory_utilization",
    "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size", "distributed_executor_backend",
    "worker_cls", "speculative_config",
)
_EVIDENCE_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
                    OverflowError, manifest.ManifestError)


def _model(config, job):
    model, = config["models"]
    _require(_equal(job["model"], model) and model["id"] == model["tokenizer_id"] == engine.MODEL_ID
             and model["revision"] == model["tokenizer_revision"], "modelo/tokenizer distinto del protocolo")
    manifest._validate_revision(model["revision"], "model_revision")
    return model


def _load_inputs(directory, run, model):
    indexed = {}
    records = [*run["inputs"], run["requested_config_file"]]
    for row in records:
        name = row["name"]
        _require(name not in indexed, f"entrada duplicada: {name}")
        path = _checked(directory, f"raw/inputs/{name}", row["sha256"])
        _require(row["size_bytes"] == path.stat().st_size, f"tamaño de entrada incompatible: {name}")
        indexed[name] = row["sha256"]
    workload_prefix = f"workload/{model['key']}"
    needed = {"cluster.json", "requested_config", "code/infraestructura/inference_workload.py",
              "code/infraestructura/inference_offline_engine.py", f"{workload_prefix}/source.json"}
    needed.update(f"{workload_prefix}/{length}/{name}" for length in LENGTHS
                  for name in ("metadata.json", "warmup.jsonl", "measured.jsonl"))
    _require(needed <= indexed.keys(), "faltan entradas archivadas del experimento offline")
    if run["status"] != "running":
        verified = {row["name"]: row for row in run["input_verification"]}
        _require(len(verified) == len(run["input_verification"]) and set(verified) == set(indexed),
                 "verificación de entradas incompleta")
        for name, digest in indexed.items():
            _expect(verified[name], {"matches": True, "expected_sha256": digest, "observed_sha256": digest}, name)
    return indexed


def _check_cleanup(cleanup, nodes):
    _expect(cleanup, {"removal_confirmed": True}, "retirada")
    records = cleanup["nodes"]
    _require(isinstance(records, list) and len(records) == len(nodes)
             and {row["node_id"] for row in records} == set(nodes), "retirada sin cobertura por nodo")
    for row in records:
        _expect(row, {"status": "confirmed_absent", "absence_confirmed": True, "errors": []},
                f"retirada de {row['node_id']}")
        observed_absence = row["absence"] if "id" in row else row["inspection"]
        _require(observed_absence["returncode"] != 0 and any(
            term in observed_absence["stderr"] for term in ("No such object", "No such container")),
            f"retirada de {row['node_id']}: ausencia sin observación")


def _weights(preflight, config, model):
    nodes = set(inference.TOPOLOGIES["four"])
    probes = {row["node_id"]: row for row in preflight["nodes"]}
    receipts = preflight["weights"]
    _require(set(probes) == set(receipts) == nodes and len(preflight["nodes"]) == len(nodes),
             "preflight de pesos sin cobertura de cuatro nodos")
    identity = {"model_id": model["id"], "revision": model["revision"],
                "tokenizer_id": model["tokenizer_id"], "tokenizer_revision": model["tokenizer_revision"]}
    snapshot = str(Path(config["paths"]["hf_hub"]) / inference_runtime.snapshot_subdir(model))
    fingerprints = set()
    for node, receipt in receipts.items():
        probe = probes[node]
        _expect(receipt, {"schema_version": 1, "node_id": node, "hostname": probe["hostname"],
                          "snapshot": snapshot, **identity}, "recibo de pesos")
        _require(_stamp(receipt["verified_utc"]) <= _stamp(preflight["ended_at"]),
                 "recibo de pesos posterior al preflight")
        files = receipt["files"]
        _require(set(files) == set(assets.FILES), "archivos del recibo de pesos incompletos")
        snapshot_probe = probe["models"][model["key"]]
        _expect(snapshot_probe, {"snapshot": snapshot, "complete": True}, "snapshot de la sonda")
        for name, digest in snapshot_probe["metadata_sha256"].items():
            _require(files[name]["sha256"] == digest, f"{node}: metadato de snapshot incompatible")
        shards = {row["name"]: row for row in snapshot_probe["shards"]}
        _require(set(shards) == set(assets.SHARDS) and len(shards) == len(snapshot_probe["shards"]),
                 f"{node}: shards de la sonda incompletos")
        compact = {}
        for name, item in files.items():
            fields = {field: item[field] for field in ("size_bytes", "sha256", "hub_algorithm", "hub_oid")}
            lfs = fields["hub_algorithm"] == "lfs-sha256"
            _require((lfs or fields["hub_algorithm"] == "git-sha1")
                     and type(fields["size_bytes"]) is int and fields["size_bytes"] > 0
                     and re.fullmatch("[0-9a-f]{64}", fields["sha256"])
                     and re.fullmatch("[0-9a-f]{%d}" % (64 if lfs else 40), fields["hub_oid"])
                     and (not lfs or fields["hub_oid"] == fields["sha256"]), f"huella de archivo inválida: {name}")
            if name in shards:
                _require(lfs and shards[name]["present"] is True and shards[name]["size_bytes"] == fields["size_bytes"],
                         f"shard incompatible con la sonda: {name}")
            compact[name] = fields
        fingerprint = _sha(json.dumps({**identity, "files": compact}, sort_keys=True, separators=(",", ":")).encode())
        _expect(receipt, {"fingerprint_sha256": fingerprint}, "recibo de pesos")
        fingerprints.add(fingerprint)
    _require(len(fingerprints) == 1, "pesos distintos entre nodos")
    return fingerprints.pop()


def _utc_ns(value):
    day = _stamp(value).astimezone(timezone.utc)
    whole = int(day.replace(microsecond=0).timestamp()) * 10**9
    fractional = re.search(r"[T ]\d{2}:\d{2}:\d{2}\.(\d+)", value)
    return whole + (int(fractional[1][:9].ljust(9, "0")) if fractional else 0)


def _clock_offsets(directory, observed):
    clocks = _read(_file(directory, "raw/clock-offsets.json"))
    _expect(clocks, {"schema_version": 1, "reference": "pegasus-controller"}, "referencia de relojes")
    _require(set(clocks["before"]) == set(clocks["after"]) == set(observed), "sondas de reloj incompletas")
    offsets = {}
    for node, identity in observed.items():
        intervals = []
        for stage in ("before", "after"):
            row = clocks[stage][node]
            _expect(row, {"node_id": node, "hostname": identity["hostname"]}, "sonda de reloj")
            start_utc, end_utc, start_mono, end_mono, remote, remote_mono = (
                row[key] for key in ("controller_started_utc_ns", "controller_ended_utc_ns",
                                     "controller_started_monotonic_ns", "controller_ended_monotonic_ns",
                                     "remote_utc_ns", "remote_monotonic_ns"))
            _require(all(type(value) is int and value > 0
                         for value in (start_utc, end_utc, start_mono, end_mono, remote, remote_mono))
                     and end_utc >= start_utc and end_mono >= start_mono
                     and abs((end_utc - start_utc) - (end_mono - start_mono)) < 10**9,
                     "intervalo de sonda de reloj inválido")
            lower, upper = remote - end_utc, remote - start_utc
            _expect(row, {"offset_lower_ns": lower, "offset_upper_ns": upper,
                          "round_trip_ns": end_mono - start_mono}, "sonda de reloj")
            intervals.append((lower, upper, start_utc, end_utc, remote, remote_mono))
        before, after = intervals
        _require(before[3] <= after[2] and before[5] < after[5], "cronología de sondas de reloj incompatible")
        offsets[node] = {"offset_lower_ns": min(before[0], after[0]),
                         "offset_upper_ns": max(before[1], after[1]),
                         "before_completed_utc_ns": before[3], "after_started_utc_ns": after[2],
                         "remote_clock_change_ns": (after[4] - before[4]) - (after[5] - before[5])}
    return offsets


def _telemetry_coverage(directory, observed, cells, config, offsets):
    coverage = {}
    cadence = config["measurement"]["telemetry_interval_seconds"]
    # Allow one configured sample period plus two seconds of collection jitter at the edges.
    edge_slack = (cadence + 2) * 10**9
    for node, identity in observed.items():
        path = _file(directory, f"raw/nodes/{node}/logs/telemetry.jsonl")
        samples = load_telemetry(path, identity["hostname"])
        offset = offsets[node]
        lower, upper = offset["offset_lower_ns"], offset["offset_upper_ns"]
        usable = [(_utc_ns(sample["timestamp_utc"]) - upper, _utc_ns(sample["timestamp_utc"]) - lower)
                  for sample in samples if [gpu.get("uuid") for gpu in sample["gpus"]] == [identity["gpu_uuid"]]]
        windows = []
        for cell in cells:
            for phase in _PHASES:
                start, end = (_utc_ns(cell[phase][key]) for key in ("started_at", "ended_at"))
                _require(offset["before_completed_utc_ns"] <= start <= end <= offset["after_started_utc_ns"],
                         f"sondas de reloj sin encuadrar la ventana en {node}")
                possible = [(lo, hi) for lo, hi in usable if hi >= start and lo <= end]
                certain = [(lo, hi) for lo, hi in possible if lo >= start and hi <= end]
                supported = (bool(certain) and certain[0][1] <= start + edge_slack
                             and certain[-1][0] >= end - edge_slack
                             and abs(offset["remote_clock_change_ns"]) <= edge_slack
                             and all(b[1] - a[0] <= 10**10 for a, b in zip(certain, certain[1:])))
                windows.append({"input_tokens": cell["input_tokens"], "concurrency": cell["concurrency"],
                                "phase": phase, "certain_samples": len(certain),
                                "possible_samples": len(possible), "supported": supported})
        coverage[node] = {"samples": len(samples), "clock_offset": offset, "windows": windows,
                          "first_timestamp_utc": samples[0]["timestamp_utc"] if samples else None,
                          "last_timestamp_utc": samples[-1]["timestamp_utc"] if samples else None}
    return coverage


def _assess_measurement_coverage(stage, cells, telemetry):
    unsupported = {}
    for node, samples in telemetry.items():
        for window in samples["windows"]:
            if window["phase"] == "measured" and not window["supported"]:
                coordinate = (window["input_tokens"], window["concurrency"])
                unsupported.setdefault(coordinate, []).append(node)
    for cell in cells:
        coordinate = (cell["input_tokens"], cell["concurrency"])
        nodes = sorted(unsupported.get(coordinate, []))
        cell["unsupported_measurement_nodes"] = nodes
        cell["eligible"] = not nodes
        cell["exclusion_reasons"] = [f"telemetría medida insuficiente en {node}" for node in nodes]
    if (stage == "pilot" and unsupported) or len(unsupported) == len(cells):
        return ["telemetría insuficiente en las ventanas medidas para calificar la corrida"]
    return []


def _nonempty(path):
    content = path.read_text(encoding="utf-8", errors="replace")
    _require(content.strip(), f"log vacío: {path.name}")
    return content


def _transport(directory, node, identity):
    root = directory / f"raw/nodes/{node}/logs"
    interface = _nonempty(_file(root, "rdma-link-layers.log"))
    logs = sorted(root.glob(f"nccl-{identity['hostname']}.*.log"))
    _require(logs, f"{node}: faltan logs nativos de NCCL")
    text = "\n".join(_nonempty(_file(root, log.name)) for log in logs)
    permitted = {"rocep1s0f0", "roceP2p1s0f0"}
    physical = set(re.findall(r"\[\d+\]([A-Za-z0-9_]+):\d+(?:[:\d]*)/(?:Ethernet|RoCE|InfiniBand)", text))
    _require(physical and physical <= permitted and nccl._rank_rdma_verified(text, interface),
             f"{node}: transporte de datos NCCL RoCE sobre f0 sin verificar")
    return {"transport": "NET/IB", "link_layer": "Ethernet", "hcas": sorted(physical),
            "logs": {log.name: manifest.sha256_file(log) for log in logs}}


def _job_controls(directory, run, job, config, preflight):
    nodes = inference.TOPOLOGIES[job["group"]]
    _expect(preflight, {"status": "ready_for_smoke", "errors": [], "execution_mode": "offline"}, "preflight")
    observed, _, comparable = inference._observed_topology(directory, run, job, preflight, config, None)
    _require(comparable, "entorno o snapshot incompatible entre participantes")
    for participant in run["participants"]:
        _expect(participant, {"evidence_path": f"raw/participants/rank-{participant['rank']}.json"},
                "evidencia de participante")
    startup = _read(_file(directory, "raw/startup.json"))
    startup_seconds = _seconds(startup["seconds"], "arranque", positive=True)
    ranks = [_read(_file(directory, participant["evidence_path"]))
             for participant in sorted(run["participants"], key=lambda item: item["rank"])]
    _expect(startup, {"ranks": ranks}, "arranque")
    _require(startup_seconds <= config["measurement"]["startup_limit_seconds"], "arranque fuera de presupuesto")
    terminal = _read(_file(directory, "raw/engine-terminal.json"))
    _expect(terminal, {"Running": False, "ExitCode": 0, "OOMKilled": False}, "estado final del motor")
    cleanup = _read(_file(directory, "raw/cleanup.json"))
    _check_cleanup(cleanup, nodes)
    launch = json.loads(_file(directory, "raw/launch.json").read_text(encoding="utf-8"))
    _require(isinstance(launch, list) and [row["node_id"] for row in launch] == list(nodes),
             "lanzamientos fuera de orden o sin cobertura de nodos")
    request = run["requested_config"]
    campaign_id = request["campaign_id"]
    workspace = str(Path(config["paths"]["workspace"]) / campaign_id / job["name"])
    probes = {row["node_id"]: row for row in preflight["nodes"]}
    for row in launch:
        node_id = row["node_id"]
        probe = probes[node_id]
        name = f"ipre-offline-{campaign_id[-8:]}-{job['name']}-{node_id}"
        argv = row["command"]
        timeout_index = argv.index("--kill-after=10s")
        timeout_value = argv[timeout_index + 1]
        _require(re.fullmatch("[1-9][0-9]*s", timeout_value), f"lanzamiento en {node_id} sin plazo")
        lifetime = int(timeout_value[:-1])
        node = {"node_id": node_id, "expected_hostname": observed[node_id]["hostname"]}
        command = offline_runtime.container_command(node, config, probe, workspace, name,
            offline_runtime.job_shell(config, job, node, request["stage"], lifetime), seconds=lifetime, detached=True)
        _expect(row, {"name": name, "command": command}, f"lanzamiento en {node_id}")
        receipt = next(record for record in cleanup["nodes"] if record["node_id"] == node_id)
        _expect(receipt, {"name": name}, f"retirada en {node_id}")
    occupation = _read(_file(directory, "raw/occupation.json"))
    _expect(occupation, {"removal_confirmed": True, "limit_exceeded": False}, "ocupación")
    seconds = _seconds(occupation["duration_seconds"], "ocupación", positive=True)
    started, ended = (_stamp(occupation[field]) for field in ("started_at", "ended_at"))
    _expect(occupation, {"observed_until_at": occupation["ended_at"]}, "ocupación")
    start_mono = _seconds(occupation["started_monotonic_s"], "inicio monotónico de ocupación")
    end_mono = _seconds(occupation["observed_until_monotonic_s"], "fin monotónico de ocupación")
    _require(end_mono - start_mono == seconds, "duración de ocupación monotónica incompatible")
    _require(_stamp(run["started_at"]) <= started <= ended
             and (run["ended_at"] is None or ended <= _stamp(run["ended_at"]))
             and abs((ended - started).total_seconds() - seconds) <= 2, "cronología de ocupación incompatible")
    logs = "raw/nodes/pegasus/logs"
    engine_log = _nonempty(_file(directory, f"{logs}/engine.log"))
    _require("IPRE_OFFLINE_ENGINE_READY" in engine_log, "log del motor sin confirmación de arranque")
    membership = json.loads(_file(directory, f"{logs}/ray-membership.json").read_text(encoding="utf-8"))
    addresses = {config["network"]["node_ips"][node] for node in nodes}
    _require(isinstance(membership, list) and len(membership) == len(nodes)
             and {row["NodeManagerAddress"] for row in membership} == addresses
             and len({row["NodeID"] for row in membership}) == len(nodes)
             and all(row["NodeID"] and row["Alive"] is True and row["Resources"]["GPU"] == 1
                     for row in membership), "membresía Ray incompatible con la topología")
    transport = {}
    for participant in run["participants"]:
        node, rank = participant["node_id"], participant["rank"]
        node_logs = f"raw/nodes/{node}/logs"
        _nonempty(_file(directory, f"{node_logs}/ray-start.log"))
        worker_log = _nonempty(_file(directory, f"{node_logs}/worker-rank{rank:02d}.log"))
        _require("IPRE_WORKER_LOG_READY" in worker_log, f"log de worker sin inicio verificado en {node}")
        collected = _read(_file(directory, f"raw/nodes/{node}/evidence/load_model-rank{rank:02d}.json"))
        _require(_equal(collected, ranks[rank]), f"evidencia recogida de rank incompatible en {node}")
        transport[node] = _transport(directory, node, observed[node])
    return occupation, observed, transport


def _engine_and_cells(directory, run, job, config, stage, model, observed, occupation, hashes):
    workload_root = directory / "raw/inputs/workload" / model["key"]
    source_path = _file(workload_root, "source.json")
    source = _read(source_path)
    _expect(source, {"generator_sha256": hashes["code/infraestructura/inference_workload.py"],
                     "seed": config["workload"]["seed"]}, "origen de la carga")
    workload_digest, profiles = engine.load_source(workload_root, model["revision"])
    coordinator = observed["pegasus"]
    engine_path = _file(directory, f"{_OFFLINE_PATH}/engine.json")
    record = _read(engine_path)
    version_fields = ("vllm", "ray", "torch", "transformers")
    versions = {key: coordinator["environment"]["packages"][key] for key in version_fields}
    runtime = config["runtime"]
    arguments = engine._engine_args(argparse.Namespace(
        model_path=inference_runtime.model_path(model), revision=model["revision"], tp=len(observed),
        **{field: runtime[field] for field in
           ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization")}))
    effective = {field: arguments[field] for field in _EFFECTIVE_FIELDS}
    effective["dtype"] = "torch.bfloat16"
    _expect(record, {"schema_version": 1, "stage": stage, "job": job, "status": "complete",
                     **engine._identity(model["revision"]), "hostname": coordinator["hostname"],
                     "workload_sha256": workload_digest, "package_versions": versions, "engine_args": arguments,
                     "effective_engine": effective,
                     "sampling_params": {"n": 1, "temperature": 0.0, "ignore_eos": True,
                                         "max_tokens": OUTPUT_TOKENS, "min_tokens": 0,
                                         "seed": source["seed"], "detokenize": False, "output_kind": "FINAL_ONLY"}},
            "motor offline")
    _require(source["transformers_version"] == versions["transformers"],
             "versión del tokenizer distinta de la usada al preparar la carga")
    _require(re.fullmatch("[0-9a-f]{64}", source["chat_template_sha256"]) is not None,
             "huella de plantilla inválida")
    root = directory / _OFFLINE_PATH
    ready_path = _file(root, "ready.json")
    readiness = {"schema_version": 1, "stage": stage, "job": job["name"],
                 "workload_sha256": workload_digest, "engine_ready_at": record["engine_ready_at"]}
    _require(_equal(_read(ready_path), readiness), "recibo de arranque incompatible con el motor")
    _expect(_read(_file(directory, "raw/startup.json")), {"engine_ready": readiness}, "observación del arranque")
    schedule = [(cell["input_tokens"], cell["concurrency"]) for cell in job["cells"]]
    _require(len(schedule) == 6 and set(schedule) == {(length, c) for length in LENGTHS for c in CONCURRENCIES},
             "perfiles incompletos o duplicados en el trabajo")
    names = [f"{length}-c{c}-{phase}.json" for length, c in schedule for phase in _PHASES]
    _expect(record, {"completed_phases": names}, "motor offline")
    _require("active_phase" not in record and {path.name for path in root.iterdir()} == {"engine.json", "ready.json", *names},
             "archivos de fases incompatibles con el cierre del motor")
    started, ready, ended = (_stamp(record[field]) for field in ("started_at", "engine_ready_at", "ended_at"))
    occupation_start = _stamp(occupation["started_at"])
    _require(occupation_start <= started <= ready <= ended <= _stamp(occupation["ended_at"]),
             "cronología del motor fuera de la ocupación")
    _require((ready - occupation_start).total_seconds() <= config["measurement"]["startup_limit_seconds"] + 2,
             "recibo de arranque fuera del límite de tiempo")
    previous_end, previous_end_ns = ready, 0
    cells = []
    for length, concurrency in schedule:
        phases = {}
        for phase, count in zip(_PHASES, engine.STAGE_COUNTS[stage], strict=True):
            path = _file(root, f"{length}-c{concurrency}-{phase}.json")
            events = _phase_events(path, job["name"], length, concurrency, phase, profiles[length][phase][:count])
            start, end = (_stamp(events[field]) for field in ("started_at", "ended_at"))
            _require(previous_end <= start <= end <= ended and previous_end_ns <= events["started_ns"],
                     f"ventanas solapadas, invertidas o fuera del motor: {path.name}")
            previous_end, previous_end_ns = end, events["ended_ns"]
            phases[phase] = events
        cell = {"block": job["block"], "group": job["group"], "run_id": run["run_id"],
                "input_tokens": length, "concurrency": concurrency, **phases}
        if stage == "matrix":
            cell["t32_seconds"] = phases["measured"]["duration_seconds"]
            cell["output_tokens_per_second"] = 32 * OUTPUT_TOKENS / cell["t32_seconds"]
        cells.append(cell)
    timing = {field: record[field] for field in ("started_at", "engine_ready_at", "ended_at")}
    timing.update(initialization_seconds=(ready - started).total_seconds(),
                  engine_sha256=manifest.sha256_file(engine_path), readiness_sha256=manifest.sha256_file(ready_path))
    return cells, timing, versions


def validate_job(directory, config, job, preflight, stage):
    """Vuelve a derivar la elegibilidad desde la evidencia de una corrida local."""
    directory = Path(directory).resolve()
    try:
        run = manifest.load_run(directory)
        model = _model(config, job)
        run_model = {"id": model["id"], "revision": model["revision"],
                     "tokenizer": {"id": model["tokenizer_id"], "revision": model["tokenizer_revision"]}}
        _expect(run, {"kind": "inference-serving", "run_id": directory.name, "model": run_model, "errors": []},
                "manifiesto de corrida")
        _require(run["status"] in ("running", "complete") and run["policy"]["strict"] is True
                 and run["git"]["dirty"] is False, "estado o política Git incompatible con una corrida elegible")
        _expect(run["requested_config"], {"protocol": config, "job": job, "stage": stage,
                                         "execution_mode": "offline"}, "solicitud de corrida")
        hashes = _load_inputs(directory, run, model)
        _require(_equal(_read(_file(directory, "raw/inputs/requested_config")), config),
                 "configuración de entrada incompatible")
        _require(_equal(_read(_file(directory, "raw/preflight.json")), preflight), "preflight de corrida incompatible")
        _require(_equal(_read(_file(directory, "raw/requested-job.json")), run["requested_config"]),
                 "solicitud archivada incompatible")
        fingerprint = _weights(preflight, config, model)
        occupation, observed, transport = _job_controls(directory, run, job, config, preflight)
        cells, engine_timing, versions = _engine_and_cells(directory, run, job, config, stage, model,
                                                           observed, occupation, hashes)
        offsets = _clock_offsets(directory, observed)
        telemetry = _telemetry_coverage(directory, observed, cells, config, offsets)
        errors = _assess_measurement_coverage(stage, cells, telemetry)
        return {"valid": not errors, "errors": errors, "cells": cells, "occupation": occupation, "observed": observed,
                "input_hashes": hashes, "telemetry": telemetry, "engine_timing": engine_timing,
                "package_versions": versions, "weights_fingerprint_sha256": fingerprint, "transport": transport}
    except _EVIDENCE_ERRORS as exc:
        return {"valid": False, "errors": [f"{type(exc).__name__}: {exc}"], "cells": []}


_CAMPAIGN_FILES = ("plan", "config", "cluster", "preflight", "cleanup", "campaign")


def _campaign_documents(directory):
    markers = [name for name in ("COMPLETE", "PARTIAL") if (directory / name).exists()]
    _require(len(markers) == 1, "se requiere un marcador de cierre exclusivo")
    marker_path = _file(directory, markers[0])
    marker = _read(marker_path)
    status = markers[0].lower()
    marker_sha256 = manifest.sha256_file(marker_path)
    publication_path = _file(directory, "publication.json")
    publication = _read(publication_path)
    _expect(publication, {"campaign_id": directory.name, "status": status, "marker_sha256": marker_sha256},
            "publicación de campaña")
    documents = {name: _read(_checked(directory, f"{name}.json", marker[f"{name}_sha256"]))
                 for name in _CAMPAIGN_FILES}
    documents["hashes"] = {name: marker[f"{name}_sha256"] for name in _CAMPAIGN_FILES} | {
        "marker": marker_sha256, "publication": manifest.sha256_file(publication_path)}
    campaign = documents["campaign"]
    _expect(campaign, {"campaign_id": directory.name, "status": status}, "cierre de campaña")
    start = _stamp(campaign["started_at"])
    limits = documents["config"]["measurement"]
    maximum = limits["pilot_limit_seconds" if campaign["stage"] == "pilot" else "session_limit_seconds"]
    limit = campaign["limit_seconds"]
    _require(type(limit) is int and limits["cleanup_reserve_seconds"] < limit
             and (campaign["stage"] != "pilot" or limit <= maximum),
             "límite de campaña incompatible con el protocolo")
    previous_utc, previous_elapsed = start, 0
    clock_errors = []
    for stamp, duration in ((campaign["ended_at"], campaign["duration_seconds"]),
                            (marker["sealed_at"], marker["duration_seconds"]),
                            (publication["observed_at"], publication["duration_seconds"])):
        instant = _stamp(stamp)
        elapsed = _seconds(duration, "duración de campaña")
        if (instant < previous_utc or elapsed < previous_elapsed
                or abs((instant - start).total_seconds() - elapsed) > 2
                or abs((instant - previous_utc).total_seconds() - (elapsed - previous_elapsed)) > 2):
            clock_errors.append("relojes del índice, el sello o la publicación incompatibles")
        if max(elapsed, (instant - start).total_seconds()) > limit:
            clock_errors.append("publicación de campaña fuera de presupuesto")
        previous_utc, previous_elapsed = instant, elapsed
    return documents, list(dict.fromkeys(clock_errors))


def _campaign_inputs(directory, documents):
    hashes = _object(documents["campaign"]["input_hashes"])
    _expect(hashes, {"requested_config": documents["hashes"]["config"],
                     "cluster.json": documents["hashes"]["cluster"]}, "entradas de campaña")
    for name, digest in hashes.items():
        _require(name in {"requested_config", "cluster.json"} or name.startswith(("code/", "workload/")),
                 f"entrada de campaña inesperada: {name}")
        _checked(directory, f"inputs/{name}", digest)
    return hashes


def _campaign_cleanup(directory, documents):
    campaign, cleanup = documents["campaign"], documents["cleanup"]
    refs = campaign["runs"]
    _expect(cleanup, {"runs": [{"job": ref["job"], "removal_confirmed": ref["removal_confirmed"]} for ref in refs]},
            "retirada global")
    preparation = cleanup["preparation"]
    if preparation is not None:
        _require(_equal(preparation, _read(_file(directory, "preparation-closure.json"))),
                 "retirada de preparación incompatible")
    removal = all(ref["removal_confirmed"] is True for ref in refs) and (
        preparation is None or preparation["cleanup"]["removal_confirmed"] is True)
    _expect(cleanup, {"removal_confirmed": removal}, "retirada global")
    _expect(campaign, {"removal_confirmed": removal}, "índice de campaña")
    _require(_stamp(campaign["started_at"]) <= _stamp(cleanup["ended_at"]) <= _stamp(campaign["ended_at"]),
             "retirada global fuera de la cronología")
    if any(ref["status"] == "complete" for ref in refs):
        _expect(preparation, {"status": "complete", "errors": []}, "preparación")
        _check_cleanup(preparation["cleanup"], ("pegasus",))
    return removal


def _run_reference(directory, ref, campaign, job, documents, hashes):
    path = Path(ref["run_dir"])
    _require(path.is_absolute() and path.parent == directory.parent.parent / "inference-serving"
             and path == path.resolve(), "ruta de corrida exterior a la campaña o no canónica")
    _checked(path, "manifest.json", ref["manifest_sha256"])
    run = manifest.load_run(path)
    manifest.verify_artifacts(path, run)
    _expect(run, {"kind": "inference-serving", "run_id": path.name, "status": ref["status"]}, "corrida indexada")
    _expect(run["git"], {"commit": campaign["git"]["commit"], "dirty": False}, "Git de corrida")
    _expect(run["requested_config"], {"campaign_id": campaign["campaign_id"], "stage": campaign["stage"],
                                     "job": job, "protocol": documents["config"], "execution_mode": "offline"},
            "solicitud de corrida indexada")
    run_start, run_end = (_stamp(run[field]) for field in ("started_at", "ended_at"))
    _require(_stamp(campaign["started_at"]) <= run_start <= run_end <= _stamp(campaign["ended_at"]),
             "cronología de corrida incompatible con la campaña")
    duration = _seconds(ref["duration_seconds"], "duración de corrida", positive=True)
    _require(duration <= campaign["duration_seconds"], "duración de corrida superior a la campaña")
    summary = {**ref, "run_id": path.name, "started_at": run["started_at"], "ended_at": run["ended_at"],
               "eligible": False}
    if ref["status"] != "complete":
        return summary, []
    _expect(ref, {"errors": [], "removal_confirmed": True}, "referencia de corrida")
    assessment = validate_job(path, documents["config"], job, documents["preflight"], campaign["stage"])
    _require(assessment["valid"], " | ".join(assessment["errors"]))
    _require(_equal(assessment, _read(_file(path, "metrics/assessment.json"))),
             "assessment archivado contradice la reconstrucción independiente")
    _expect(assessment, {"input_hashes": hashes}, "entradas de corrida frente a la campaña")
    def coordinate(cell):
        return {field: cell[field] for field in ("input_tokens", "concurrency")}

    eligible_cells = [coordinate(cell) for cell in assessment["cells"] if cell["eligible"]]
    _expect(ref, {"eligible_cell_count": len(eligible_cells), "eligible_cells": eligible_cells,
                  "excluded_cells": [coordinate(cell) | {"errors": cell["exclusion_reasons"]}
                                     for cell in assessment["cells"] if not cell["eligible"]]},
            "cobertura publicada de corrida")
    occupation = assessment["occupation"]
    _require(duration >= occupation["duration_seconds"], "duración bruta inferior al tiempo de ocupación")
    summary.update({key: assessment[key] for key in ("occupation", "observed", "telemetry", "engine_timing", "transport",
                                                     "package_versions", "weights_fingerprint_sha256")}, eligible=True)
    return summary, assessment["cells"]


def _matrix_estimate(runs, cells, duration, reserve):
    if [run["group"] for run in runs if run["eligible"]] != list(GROUPS) or len(cells) != 12:
        return None
    gross = sum(run["duration_seconds"] for run in runs)
    warmup = sum(cell["warmup"]["duration_seconds"] for cell in cells)
    measured = sum(cell["measured"]["duration_seconds"] for cell in cells)
    overhead = gross - warmup - measured
    _require(overhead >= 0, "las ventanas del piloto superan la duración bruta de los trabajos")
    campaign_overhead = max(0, duration - gross)
    jobs_seconds = 3 * (overhead + warmup + 2.5 * measured)
    return {"gross_job_seconds": gross, "warmup_seconds": warmup, "measured_seconds": measured,
            "job_overhead_seconds": overhead, "hot_work_multiplier": 2.5, "blocks": 3,
            "campaign_overhead_seconds": campaign_overhead, "estimated_jobs_seconds": jobs_seconds,
            "closure_reserve_seconds": reserve, "estimated_matrix_seconds": jobs_seconds + campaign_overhead + reserve}


def _verify_pilot(directory, campaign, hashes, fingerprint):
    reference = _object(campaign["pilot_reference"])
    pilot_root = Path(reference["directory"])
    _require(pilot_root.parent == directory.parent and pilot_root == pilot_root.resolve() and pilot_root != directory,
             "ruta de piloto fuera del archivo de campañas")
    # Comprobar antes de recursar que la referencia apunta a la etapa piloto.
    pilot_documents, _ = _campaign_documents(pilot_root)
    _expect(pilot_documents["campaign"], {"stage": "pilot"}, "referencia de piloto")
    pilot = build_report(pilot_root)
    _expect(pilot, {"stage": "pilot", "status": "complete", "qualified_groups": list(GROUPS)}, "piloto verificado")
    identity = {key: pilot[key] for key in ("campaign_id", "campaign_sha256", "estimated_matrix_seconds", "input_hashes",
                                           "weights_fingerprint_sha256")}
    identity.update(git_commit=pilot["git"]["commit"],
                    estimated_jobs_seconds=pilot["projection"]["estimated_jobs_seconds"])
    _expect(reference, identity, "referencia de piloto")
    _expect(pilot["git"], {"commit": campaign["git"]["commit"], "dirty": False}, "Git del piloto")
    estimated = _seconds(pilot["estimated_matrix_seconds"], "proyección del piloto", positive=True)
    _require(estimated <= campaign["limit_seconds"], "proyección del piloto superior al presupuesto")
    if fingerprint is not None:
        _expect(pilot, {"weights_fingerprint_sha256": fingerprint}, "huella de pesos del piloto y matriz")
    if campaign["runs"] or campaign["status"] == "complete":
        _expect(pilot, {"input_hashes": hashes}, "entradas de piloto y matriz")
    return pilot["qualified_groups"]


def _matrix_pairs(cells, runs):
    indexed_runs = {run["run_id"]: run for run in runs if run["eligible"]}
    by_cell = {(row["block"], row["input_tokens"], row["concurrency"], row["group"]): row for row in cells}
    _require(len(by_cell) == len(cells), "celdas duplicadas en la matriz")
    pairs, excluded = [], []
    for block in BLOCKS:
        for length in LENGTHS:
            for concurrence in CONCURRENCIES:
                coordinates = (block, length, concurrence)
                four, pair = (by_cell.get((*coordinates, group)) for group in GROUPS)
                reason = None
                if four is None or pair is None:
                    reason = "falta una corrida elegible del bloque"
                elif not four["eligible"] or not pair["eligible"]:
                    details = [f"{row['group']} ({', '.join(row['unsupported_measurement_nodes'])})" for row in (four, pair)
                               if row["unsupported_measurement_nodes"]]
                    reason = f"telemetría medida insuficiente en {' y '.join(details)}"
                else:
                    larger, smaller = [indexed_runs[row["run_id"]] for row in (four, pair)]
                    if (not smaller["observed"].keys() < larger["observed"].keys()
                            or any(not _equal(identity, larger["observed"][node])
                                   for node, identity in smaller["observed"].items())
                            or not _equal(smaller["package_versions"], larger["package_versions"])
                            or smaller["weights_fingerprint_sha256"] != larger["weights_fingerprint_sha256"]):
                        reason = "identidad o versiones distintas entre topologías"
                if reason:
                    excluded.append({"block": block, "input_tokens": length, "concurrency": concurrence,
                                     "reason": reason})
                else:
                    pairs.append(_pair(four, pair))
    return pairs, excluded


def build_report(campaign_dir):
    """Lee una campaña sellada y reconstruye calificación, tiempos y pares 4/2."""
    directory = Path(campaign_dir).resolve()
    _require(directory.parent.name == "inference-offline-campaign", "ruta de campaña offline inválida")
    documents, verification_errors = _campaign_documents(directory)
    campaign, config = documents["campaign"], documents["config"]
    stage = campaign["stage"]
    protocol.validate_config(config)
    _expect(campaign, {"protocol_id": config["protocol_id"]}, "índice de campaña")
    _expect(campaign["git"], {"dirty": False}, "Git de campaña")
    manifest._validate_revision(campaign["git"]["commit"], "commit")
    _require(_equal(documents["plan"], protocol.make_plan(config, documents["cluster"], stage)),
             "plan archivado contradice el protocolo")
    hashes = _campaign_inputs(directory, documents)
    removal = _campaign_cleanup(directory, documents)
    fingerprint = None
    if documents["preflight"]["status"] == "ready_for_smoke":
        fingerprint = _weights(documents["preflight"], config, config["models"][0])
    planned = protocol.jobs(config, stage)
    refs = campaign["runs"]
    _require([ref["job"] for ref in refs] == [job["name"] for job in planned[:len(refs)]]
             and campaign["pending_jobs"] == [job["name"] for job in planned[len(refs):]],
             "orden de corridas o trabajos pendientes incompatible con el plan")
    _require(len({ref["run_dir"] for ref in refs}) == len(refs), "corrida indexada más de una vez")
    _require(all(ref["status"] == "complete" for ref in refs[:-1]), "corridas declaradas después de un fallo")
    runs, cells = [], []
    previous_end = _stamp(campaign["started_at"])
    for ref, job in zip(refs, planned):
        _expect(ref, {"job": job["name"], "block": job["block"], "group": job["group"],
                      "model_key": job["model"]["key"]}, "referencia de corrida")
        try:
            summary, evidence = _run_reference(directory, ref, campaign, job, documents, hashes)
            _require(previous_end <= _stamp(summary["started_at"]), "corridas con ventanas de pared solapadas")
            previous_end = _stamp(summary["ended_at"])
        except _EVIDENCE_ERRORS as exc:
            verification_errors.append(f"{job['name']}: {exc}")
            runs.append({**ref, "eligible": False, "verification_error": str(exc)})
        else:
            runs.append(summary)
            cells.extend(evidence)
    reserve = config["measurement"]["cleanup_reserve_seconds"]
    qualified = ([run["group"] for run in runs if run["eligible"]] if stage == "pilot" else
                 _verify_pilot(directory, campaign, hashes, fingerprint))
    if qualified != campaign["qualified_groups"]:
        verification_errors.append("la calificación publicada difiere de la evidencia verificada")
    pairs, excluded = _matrix_pairs(cells, runs) if stage == "matrix" else ([], [])
    if stage == "matrix" and len(pairs) != campaign["eligible_pair_count"]:
        verification_errors.append("el conteo de pares publicado difiere de los pares verificados")
    if campaign["status"] == "complete":
        if campaign["errors"] or not removal or len(runs) != len(planned) or any(not run["eligible"] for run in runs):
            verification_errors.append("el marcador COMPLETE no acredita todos los trabajos y la retirada")
        if stage == "matrix" and len(pairs) != 18:
            verification_errors.append("faltan pares comparables de la matriz completa")
    status = "partial" if verification_errors else campaign["status"]
    projection = (_matrix_estimate(runs, cells, campaign["duration_seconds"], reserve)
                  if stage == "pilot" and status == "complete" else None)
    return {
        "title": TITLE, "campaign_id": campaign["campaign_id"], "campaign_sha256": documents["hashes"]["campaign"],
        "stage": stage, "status": status, "published_status": campaign["status"], "git": campaign["git"],
        "source_hashes": documents["hashes"] | {"analyzer": manifest.sha256_file(Path(__file__))},
        "input_hashes": hashes, "model": config["models"][0], "runtime": config["runtime"], "image": config["image"],
        "weights_fingerprint_sha256": fingerprint,
        "duration_seconds": campaign["duration_seconds"], "limit_seconds": campaign["limit_seconds"],
        "removal_confirmed": removal, "pending_jobs": campaign["pending_jobs"], "qualified_groups": qualified,
        "pilot_reference": campaign["pilot_reference"], "projection": projection,
        "estimated_matrix_seconds": projection["estimated_matrix_seconds"] if projection else None,
        "runs": runs, "cells": cells, "paired_comparisons": pairs, "excluded_pairs": excluded,
        "profiles": _summarize_pairs(pairs) if stage == "matrix" else [],
        "gap_by_length": _direction_by_length(pairs) if stage == "matrix" else [],
        "sufficient_matrix_evidence": stage == "matrix" and status == "complete" and len(pairs) == 18,
        "errors": [*campaign["errors"], *verification_errors],
    }


def _display(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _markdown(report, figures):
    stage = "Piloto" if report["stage"] == "pilot" else "Matriz"
    lines = [f"# {TITLE}", "",
             "Componente del informe definitivo NCCL → 70B.", "",
             f"{stage} `{report['campaign_id']}` · estado verificado `{report['status']}` · "
             f"marcador publicado `{report['published_status']}`", "",
             f"Modelo y tokenizer fijados a `{report['model']['revision']}` · BF16 sin cuantización · "
             "paralelismo tensorial vLLM/Ray en cuatro y dos nodos.", "",
             f"Índice `SHA-256 {report['campaign_sha256']}` · commit `{report['git']['commit']}`.", ""]
    if report["weights_fingerprint_sha256"]:
        lines.extend([f"Huella común de pesos `SHA-256 {report['weights_fingerprint_sha256']}`.", ""])
    lines.extend([f"Duración hasta el índice {_display(report['duration_seconds'], 1)} s · "
                  f"presupuesto {report['limit_seconds']} s · retirada "
                  f"{'confirmada' if report['removal_confirmed'] else 'sin confirmar'}.", ""])
    if report["stage"] == "pilot":
        qualified = {"four": "cuatro nodos", "pair": "dos nodos"}
        groups = ", ".join(qualified[group] for group in report["qualified_groups"]) or "ninguna"
        lines.extend(["## Calificación del piloto", "", f"Topologías calificadas · {groups}.", "",
                      "Cada celda del piloto usa ocho solicitudes de calentamiento y dieciséis medidas.", ""])
        if projection := report["projection"]:
            lines.extend([
                "| H · trabajo fuera de ventanas (s) | W · calentamiento (s) | M · medición (s) | "
                "Sobrecarga global (s) | Reserva (s) | Proyección (s) |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                "| " + " | ".join(_display(projection[key], 1) for key in
                                  ("job_overhead_seconds", "warmup_seconds", "measured_seconds",
                                   "campaign_overhead_seconds", "closure_reserve_seconds", "estimated_matrix_seconds")) + " |",
                "", "La proyección suma `3 × (H + W + 2,5 × M)`, la sobrecarga global observada una vez y 300 s "
                "de reserva. Supone igual coste por solicitud caliente para las 40 solicitudes adicionales del "
                "lote principal por perfil y topología. Las otras ocho corresponden al primer calentamiento, que "
                "puede incluir compilación.", "",
            ])
    else:
        lines.extend(["## Pares observados", "",
                      f"{len(report['paired_comparisons'])} de 18 pares verificables. T32 abarca desde la primera "
                      "admisión hasta la última finalización de las 32 solicitudes medidas. El throughput usa "
                      "4096 tokens de salida por lote, `S = T2/T4`, `E = S/2` y `G = 100 × (máx(T2,T4) / mín(T2,T4) − 1)`.",
                      "", "Las ventanas de telemetría se alinean con cotas de reloj antes y después de cada trabajo. "
                      "El JSON conserva las muestras atribuibles y posibles por fase y nodo. Los tiempos de las fases "
                      "con cobertura insuficiente siguen disponibles cuando hay otra celda apta en el trabajo. "
                      "Los logs de NCCL acreditan RoCE en f0. El caudal RDMA y los cuellos de botella requieren "
                      "mediciones específicas.",
                      "", "La inicialización del motor y las ventanas de calentamiento se registran por separado. "
                      "Una compilación iniciada en una solicitud forma parte de su ventana. El desglose de "
                      "compilación por solicitud queda indeterminado.",
                      "", "| Bloque | Entrada | C | T₄ (s) | T₂ (s) | T₂ − T₄ (s) | S | E | G (%) | 4 tokens/s | 2 tokens/s |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in report["paired_comparisons"]:
            values = [_display(row[key]) for key in ("t4_seconds", "t2_seconds", "t2_minus_t4_seconds", "s4_2",
                                                    "e4_2", "gap_percent", "four_output_tokens_per_second",
                                                    "pair_output_tokens_per_second")]
            lines.append(f"| {row['block']} | {row['input_tokens']} | {row['concurrency']} | " + " | ".join(values) + " |")
        lines.extend(["", "## Brecha por longitud", "",
                      "El criterio requiere `G(C1) − G(C8)` estrictamente positivo en los tres bloques para una "
                      "brecha menor y estrictamente negativo en los tres para una mayor. La monotonía permite empates. "
                      "Hay cruce de S=1 cuando se observan pares por encima y por debajo de 1.", ""])
        if not report["sufficient_matrix_evidence"]:
            lines.extend(["La matriz parcial conserva las observaciones de los pares verificables. "
                          "La conclusión por longitud queda pendiente.", ""])
        winners = {"four": "4", "pair": "2", "tie": "empate", None: "—"}
        for row in report["gap_by_length"]:
            length = row["input_tokens"]
            direction = row["gap_direction"] if report["sufficient_matrix_evidence"] else "pendiente"
            spread = row["g1_minus_g8_range_pp"]
            spread_text = f"[{_display(spread[0])}, {_display(spread[1])}]" if spread else "—"
            lines.extend([f"### Entrada de {length} tokens", "", f"Brecha al pasar de C1 a C8 · {direction}.", "",
                          f"Contraste G(C1) − G(C8) · mediana {_display(row['g1_minus_g8_median_pp'])} pp · "
                          f"rango {spread_text} pp en {row['observed_contrasts']} de 3 bloques.", "",
                          f"![Brecha y speedup por concurrencia y bloque para {length} tokens](<{figures[length]}>)", "",
                          "| Bloque | G(C1) − G(C8) (pp) | Monotonía de G | Ganador C1 / C4 / C8 | Cruce de S=1 |",
                          "| ---: | ---: | --- | --- | --- |"])
            for block in row["blocks"]:
                crossing = {True: "sí", False: "no", None: "—"}[block["crosses_speedup_one"]]
                order = " / ".join(winners[block["winners"][c]] for c in CONCURRENCIES)
                lines.append(f"| {block['block']} | {_display(block['g1_minus_g8_percentage_points'])} | "
                             f"{block['gap_monotonicity']} | {order} | {crossing} |")
            lines.append("")
    lines.extend(["## Ejecuciones", "", "| Trabajo | Corrida | Estado | Elegible | Duración bruta (s) |",
                  "| --- | --- | --- | --- | ---: |"])
    for run in report["runs"]:
        lines.append(f"| `{run['job']}` | `{Path(run['run_dir']).name}` | `{run['status']}` | "
                     f"{'sí' if run['eligible'] else 'no'} | {_display(run['duration_seconds'], 1)} |")
    for job in report["pending_jobs"]:
        lines.append(f"| `{job}` | — | pendiente | — | — |")
    if report["errors"] or report["excluded_pairs"]:
        lines.extend(["", "## Incidencias y exclusiones", ""])
        lines.extend(f"- {error}" for error in report["errors"])
        lines.extend(f"- Bloque {row['block']}, {row['input_tokens']} tokens, C{row['concurrency']}. {row['reason']}."
                     for row in report["excluded_pairs"])
    return "\n".join(lines) + "\n"


def write_report(path, report):
    """Publica un JSON, Markdown y las figuras de matriz en rutas nuevas fuera de raw."""
    base = Path(path)
    if base.suffix in (".json", ".md"):
        base = base.with_suffix("")
    prefix = base.name
    figures = {length: f"{prefix}-{length}.svg" for length in LENGTHS} if report["stage"] == "matrix" else {}
    payloads = {
        f"{prefix}.json": json.dumps(report | {"figures": figures}, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        f"{prefix}.md": _markdown(report, figures),
        **{name: _plot_svg(length, [row for row in report["paired_comparisons"] if row["input_tokens"] == length])
           for length, name in figures.items()},
    }
    destinations = [base.with_name(name) for name in payloads]
    for destination in destinations:
        resolved = destination.resolve()
        protected_names = {"raw", "datos", "inference-offline-campaign", "inference-serving"}
        _require(not (protected_names & set(resolved.parts))
                 and not any(resolved.is_relative_to((REPO_ROOT / root).resolve()) for root in ("datos", "resultados/raw")),
                 "los derivados se escriben fuera de raw y datos")
    base.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with ExitStack() as stack:
            for destination, content in zip(destinations, payloads.values()):
                stream = stack.enter_context(destination.open("x", encoding="utf-8"))
                created.append(destination)
                stream.write(content)
    except BaseException:
        for destination in created:
            destination.unlink()
        raise
    return destinations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_report(args.output, build_report(args.campaign_dir))
    except _EVIDENCE_ERRORS as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
