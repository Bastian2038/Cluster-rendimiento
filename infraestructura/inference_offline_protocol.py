"""Diseño del experimento de lotes cerrados de Llama 3.1 70B en BF16."""

import json
from pathlib import Path

from infraestructura import cluster, inference_runtime
from infraestructura.rutas import REPO_ROOT


DEFAULT_CONFIG = REPO_ROOT / "experimentos/configs/inferencia-offline-llama31-70b.json"
PROTOCOL = "llama31-70b-bf16-offline-v1"
MODEL_ID = "meta-llama/Llama-3.1-70B-Instruct"
REVISION = "1605565b47bb9346c5515c34102e054115b4f98b"
IMAGE_ID = "sha256:4df9ac0696275f800e4c70fa2d459a2b77473014d3654f98c2714ae3954c42ac"
PARAMETERS = 70_553_706_496
GROUPS = ("four", "pair")
INPUT_LENGTHS = (512, 2048)
CONCURRENCIES = (1, 4, 8)
OUTPUT_TOKENS = 128
PHASE_COUNTS = {"pilot": (8, 16), "matrix": (16, 32)}


def phase_counts(stage):
    if stage not in PHASE_COUNTS:
        raise ValueError("etapa desconocida")
    warmup, measured = PHASE_COUNTS[stage]
    return {"warmup": warmup, "measured": measured}


def validate_config(config):
    if config.get("protocol_id") != PROTOCOL or config.get("schema_version") != "1.0":
        raise ValueError("protocolo offline desconocido")
    model = {"key": "llama31-70b", "id": MODEL_ID, "revision": REVISION,
             "tokenizer_id": MODEL_ID, "tokenizer_revision": REVISION,
             "enable_thinking": False, "language_model_only": False}
    if config.get("models") != [model]:
        raise ValueError("el modelo y el tokenizer deben coincidir con la revisión de Llama 70B")
    workload = {"seed": 20261106, "input_tokens": list(INPUT_LENGTHS), "output_tokens": OUTPUT_TOKENS,
                "concurrencies": list(CONCURRENCIES), "temperature": 0, "ignore_eos": True}
    if config["workload"] != workload:
        raise ValueError("carga de inferencia distinta del protocolo")
    fixed = {"dtype": "bfloat16", "quantization": None, "max_model_len": 4096,
             "max_num_seqs": 8, "max_num_batched_tokens": 4096, "gpu_memory_utilization": .70,
             "pipeline_parallel_size": 1, "data_parallel_size": 1, "chunked_prefill": True,
             "prefix_caching": False, "speculative_decoding": False, "kv_cache_dtype": "auto"}
    for key, value in fixed.items():
        if key not in config["runtime"] or config["runtime"][key] != value:
            raise ValueError(f"configuración del motor divergente: {key}")
    if "api_port" in config["runtime"]:
        raise ValueError("este protocolo solo usa el motor offline")
    measurement = config["measurement"]
    design = {"blocks": 3, "campaign_order": list(GROUPS), "pilot_limit_seconds": 7200,
              "cleanup_reserve_seconds": 300, "telemetry_interval_seconds": 1}
    for stage in PHASE_COUNTS:
        prefix = "pilot_" if stage == "pilot" else ""
        for phase, count in phase_counts(stage).items():
            design[f"{prefix}{phase}_requests"] = count
    if any(measurement.get(key) != value for key, value in design.items()):
        raise ValueError("matriz, presupuesto del piloto o conteos fuera del protocolo")
    image = config["image"]
    if (image["id"] != IMAGE_ID
            or image["architecture"] != "arm64" or image["ray_version"] != "2.48.0"
            or image["vllm_version_prefix"] != "0.24.0"):
        raise ValueError("imagen ARM64 o versiones de Ray/vLLM incompatibles")
    f0 = config["network"]["environment"]
    if (f0.get("NCCL_SOCKET_IFNAME") != "=enp1s0f0np0"
            or f0.get("NCCL_IB_HCA") != "=rocep1s0f0:1,roceP2p1s0f0:1"
            or f0.get("GLOO_SOCKET_IFNAME") != "enp1s0f0np0"):
        raise ValueError("selección de interfaces f0 divergente")
    for key in ("hf_hub", "workspace"):
        if not Path(config["paths"][key]).is_absolute():
            raise ValueError(f"se necesita una ruta absoluta para {key}")


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    cluster_path = REPO_ROOT / config["cluster_config"]
    inventory = cluster.load_config(cluster_path)
    return config, inventory, cluster_path


def jobs(config, stage):
    phase_counts(stage)
    total_blocks = 1 if stage == "pilot" else config["measurement"]["blocks"]
    model = config["models"][0]
    result = []
    for block in range(1, total_blocks + 1):
        levels = config["workload"]["concurrencies"]
        offset = (block - 1) % len(levels)
        levels = levels[offset:] + levels[:offset]
        lengths = config["workload"]["input_tokens"]
        if block % 2 == 0:
            lengths = list(reversed(lengths))
        for group in GROUPS:
            result.append({
                "name": f"b{block}-{model['key']}-{group}", "block": block,
                "model": model, "group": group,
                "cells": [{"input_tokens": length, "concurrency": c}
                          for length in lengths for c in levels],
            })
    return result


def make_plan(config, cluster_config, stage):
    from infraestructura import inference_offline_engine as engine
    counts = phase_counts(stage)
    preview = []
    for job in jobs(config, stage):
        nodes = cluster.selected_nodes(cluster_config, job["group"])
        preview.append({
            **job, "nodes": [n["node_id"] for n in nodes],
            "ray_commands": {n["node_id"]: inference_runtime.ray_command(n, config) for n in nodes},
            "engine_command": engine.command(config, job["model"], len(nodes), job, stage),
        })
    cell_count = sum(len(job["cells"]) for job in preview)
    return {
        "status": "planned_only", "protocol_id": PROTOCOL, "stage": stage, "jobs": preview,
        "job_count": len(preview), "cell_count": cell_count, "resources_max": {"nodes": 4, "gpus": 4},
        "warmup_requests": cell_count * counts["warmup"],
        "measured_requests": cell_count * counts["measured"],
        "session_limit_seconds": config["measurement"]["pilot_limit_seconds" if stage == "pilot"
                                                       else "session_limit_seconds"],
        "cleanup_reserve_seconds": config["measurement"]["cleanup_reserve_seconds"],
        "single": {"status": "excluded_by_calculated_memory_bound", "weights_bytes": 2 * PARAMETERS,
                   "pegasus_memtotal_gib": 121.69},
    }
