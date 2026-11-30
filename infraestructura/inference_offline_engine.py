"""Carga offline de Llama 3.1 70B con un AsyncLLM V1 por trabajo."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import aclosing
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import socket
from tempfile import TemporaryDirectory
import time
from typing import Any

from infraestructura import inference_workload as workload
from infraestructura.inference_offline_protocol import (
    CONCURRENCIES, INPUT_LENGTHS, MODEL_ID, OUTPUT_TOKENS, PHASE_COUNTS as STAGE_COUNTS, REVISION,
)
from infraestructura.inference_runtime import model_path

PHASES = ("warmup", "measured")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _token_hash(ids: list[int]) -> str:
    return _sha(json.dumps(ids, separators=(",", ":")).encode())


def _valid_ids(ids: Any, count: int) -> bool:
    return (isinstance(ids, (list, tuple)) and len(ids) == count
            and all(type(token) is int and token >= 0 for token in ids))


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def _publish_ready(path: Path, data: dict) -> None:
    """Expone el recibo completo de forma atómica y sin sobrescribir."""
    with TemporaryDirectory(dir=path.parent, prefix=".ready-") as staging_dir:
        staged = Path(staging_dir) / path.name
        _write_json(staged, data)
        os.link(staged, path)


def _identity(revision: str) -> dict:
    if revision != REVISION:
        raise ValueError(f"se requiere la revisión fijada {REVISION}")
    return {
        "model_id": MODEL_ID, "model_revision": revision,
        "tokenizer_id": MODEL_ID, "tokenizer_revision": revision,
        "seed": workload.SEED,
    }


def _check_snapshot(path: Path, revision: str) -> None:
    _identity(revision)
    if path.name != revision or not path.is_dir():
        raise ValueError(f"se requiere el snapshot local {revision}: {path}")


def prepare_source(output: Path, revision: str, tokenizer: Any, *, tokenizer_version: str) -> dict:
    """Genera una fuente de 16+32 solicitudes por longitud, común a cada trabajo."""
    identity = _identity(revision)
    chat_template = getattr(tokenizer, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template:
        raise ValueError("el tokenizer debe suministrar una plantilla de chat auditable")
    output.mkdir(parents=True, exist_ok=False)
    warmup, measured = STAGE_COUNTS["matrix"]
    profiles = {}
    for size in INPUT_LENGTHS:
        profile = workload.generate_workload(
            tokenizer, **identity, input_tokens=size, count=warmup + measured,
            warmup_count=warmup, output_tokens=OUTPUT_TOKENS,
        )
        for row in profile["rows"]:
            if workload._ids(tokenizer, row["prompt"]) != row["token_ids"]:
                raise ValueError(f"tokenización inestable en {row['id']}")
        paths = workload.write_workload(profile, output / str(size))
        profiles[str(size)] = {
            f"{key}_sha256": _sha(Path(path).read_bytes()) for key, path in paths.items()
        }
    source = {
        "schema_version": 1, **identity, "profiles": profiles,
        "chat_template_sha256": _sha(chat_template.encode()),
        "generator_sha256": _sha(Path(workload.__file__).read_bytes()),
        "transformers_version": tokenizer_version,
    }
    _write_json(output / "source.json", source)
    return source


def load_source(directory: Path, revision: str) -> tuple[str, dict]:
    """Comprueba los bytes y los IDs de entrada antes de iniciar el motor."""
    raw_source = (directory / "source.json").read_bytes()
    source = json.loads(raw_source)
    identity = _identity(revision)
    if source["schema_version"] != 1 or any(source.get(k) != v for k, v in identity.items()):
        raise ValueError("identidad incompatible en source.json")
    result = {}
    for size in INPUT_LENGTHS:
        hashes = source["profiles"][str(size)]
        data = {}
        for key, filename in (("metadata", "metadata.json"),
                              ("warmup", "warmup.jsonl"), ("measured", "measured.jsonl")):
            raw = (directory / str(size) / filename).read_bytes()
            if _sha(raw) != hashes[f"{key}_sha256"]:
                raise ValueError(f"huella incorrecta en {size}/{filename}")
            data[key] = raw
        metadata = json.loads(data["metadata"])
        if (any(metadata.get(k) != v for k, v in identity.items())
                or metadata["input_tokens"] != size or metadata["output_tokens"] != OUTPUT_TOKENS
                or metadata["schema_version"] != 1
                or metadata["template_mode"] != "pre_rendered_user_generation_prompt"
                or metadata["thinking_enabled"] is not False):
            raise ValueError(f"metadatos incompatibles en el perfil {size}")
        rows = metadata["rows"]
        if len(rows) != sum(STAGE_COUNTS["matrix"]):
            raise ValueError(f"cantidad incorrecta de filas en {size}")
        result[size] = {}
        offset = 0
        for phase, count in zip(PHASES, STAGE_COUNTS["matrix"], strict=True):
            prompts = [json.loads(line) for line in data[phase].splitlines()]
            if len(prompts) != count or metadata["files_sha256"][phase] != hashes[f"{phase}_sha256"]:
                raise ValueError(f"JSONL incompatible en {size}/{phase}")
            selected = rows[offset:offset + count]
            for index, (row, item) in enumerate(zip(selected, prompts, strict=True), offset):
                ids = row["token_ids"]
                prompt = item["prompt"]
                if (row["id"] != f"{size}-{index:03d}" or row["phase"] != phase
                        or row["prompt_tokens"] != size or row["output_tokens"] != OUTPUT_TOKENS
                        or item["output_tokens"] != OUTPUT_TOKENS or not isinstance(prompt, str)
                        or not prompt or not _valid_ids(ids, size)
                        or row["prompt_sha256"] != _sha(prompt.encode())
                        or row["token_ids_sha256"] != _token_hash(ids)):
                    raise ValueError(f"entrada o huella incompatible en {size}/{phase}/{index}")
            result[size][phase] = selected
            offset += count
        for key in ("prompt_sha256", "token_ids_sha256"):
            if len({row[key] for row in rows}) != len(rows):
                raise ValueError(f"hay solicitudes duplicadas en el perfil {size}: {key}")
    return _sha(raw_source), result


def _utc_ns(ns: int) -> str:
    seconds, remainder = divmod(ns, 1_000_000_000)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{stamp}.{remainder:09d}Z"


async def _consume(generate, prompt, request_id, prompt_ids, expected_tokens) -> tuple:
    admitted_ns, admitted_utc_ns = time.monotonic_ns(), time.time_ns()
    terminal = None
    async with aclosing(generate(prompt, request_id)) as stream:
        async for output in stream:
            observed_ns, observed_utc_ns = time.monotonic_ns(), time.time_ns()
            if terminal is not None:
                raise ValueError(f"{request_id}: salida posterior a finished")
            if output.request_id != request_id or output.prompt_token_ids != prompt_ids:
                raise ValueError(f"{request_id}: el motor devolvió una identidad de entrada distinta")
            if output.finished is not True:
                continue
            if len(output.outputs) != 1:
                raise ValueError(f"{request_id}: el motor no devolvió exactamente una salida")
            completion = output.outputs[0]
            if not _valid_ids(completion.token_ids, expected_tokens) or completion.finish_reason != "length":
                raise ValueError(
                    f"{request_id}: se esperaban {expected_tokens} IDs con terminación length, "
                    f"se observaron {len(completion.token_ids)} IDs y {completion.finish_reason!r}"
                )
            terminal = (observed_ns, observed_utc_ns, list(completion.token_ids))
    if terminal is None:
        raise ValueError(f"{request_id}: el stream terminó sin output.finished")
    return admitted_ns, admitted_utc_ns, *terminal


async def run_phase(
    generate, rows: list[dict], *, job_name: str, input_tokens: int, concurrency: int,
    phase: str, prompt_factory, output_tokens: int = OUTPUT_TOKENS,
) -> dict:
    """Admite de una FIFO global cuando cada consumidor libera su plaza."""
    if not 1 <= concurrency <= len(rows):
        raise ValueError("lote vacío o concurrencia fuera del tamaño del lote")
    prompts = [prompt_factory(prompt_token_ids=row["token_ids"]) for row in rows]
    queue = iter(enumerate(zip(rows, prompts, strict=True)))
    observations = [None] * len(rows)

    async def consume_slot() -> None:
        for index, (row, prompt) in queue:
            request_id = f"{job_name}-{input_tokens}-c{concurrency}-{phase}-{row['id']}"
            observations[index] = await _consume(
                generate, prompt, request_id, row["token_ids"], output_tokens,
            )

    async with asyncio.TaskGroup() as group:
        for _ in range(concurrency):
            group.create_task(consume_slot())
    first = min(observations, key=lambda item: item[0])
    last = max(observations, key=lambda item: item[2])
    duration = last[2] - first[0]
    if duration <= 0:
        raise ValueError("la duración monotónica del lote debe ser positiva")
    requests = []
    for row, (admitted, admitted_utc, finished, finished_utc, ids) in zip(rows, observations, strict=True):
        requests.append({
            "request_id": f"{job_name}-{input_tokens}-c{concurrency}-{phase}-{row['id']}",
            "prompt_id": row["id"], "prompt_sha256": row["prompt_sha256"],
            "prompt_token_ids_sha256": row["token_ids_sha256"],
            "admitted_ns": admitted, "admitted_at": _utc_ns(admitted_utc),
            "finished_ns": finished, "finished_at": _utc_ns(finished_utc),
            "output_token_ids": ids, "output_token_ids_sha256": _token_hash(ids),
            "finished": True, "finish_reason": "length",
        })
    result = {
        "schema_version": 1, "job": job_name, "phase": phase,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "concurrency": concurrency, "request_count": len(rows), "requests": requests,
        "clock": "time.monotonic_ns", "started_ns": first[0], "ended_ns": last[2],
        "started_at": _utc_ns(first[1]), "ended_at": _utc_ns(last[3]),
        "duration_ns": duration,
    }
    if phase == "measured" and len(rows) == 32:
        result["t32_ns"] = duration
    return result


def command(config: dict, model: dict, world_size: int, job: dict, stage: str) -> list[str]:
    """Construye el comando que ejecuta el runner dentro del contenedor Pegasus."""
    runtime = config["runtime"]
    _check_job_model(job)
    if job["model"] != model:
        raise ValueError("identidad de modelo divergente entre configuración y trabajo")
    if (runtime["dtype"] != "bfloat16" or runtime["quantization"] is not None
            or runtime["pipeline_parallel_size"] != 1 or runtime["prefix_caching"] is not False
            or runtime["speculative_decoding"] is not False):
        raise ValueError("configuración del motor incompatible con el protocolo")
    return [
        "python3", "-B", "-m", "infraestructura.inference_offline_engine", "run",
        "--model-path", model_path(model), "--revision", model["revision"],
        "--workload", f"/work/workloads/{model['key']}", "--output", "/work/metrics/offline",
        "--job", "/work/job.json", "--tp", str(world_size), "--stage", stage,
        "--max-model-len", str(runtime["max_model_len"]),
        "--max-num-seqs", str(runtime["max_num_seqs"]),
        "--max-num-batched-tokens", str(runtime["max_num_batched_tokens"]),
        "--gpu-memory-utilization", str(runtime["gpu_memory_utilization"]),
    ]


def _check_job_model(job: dict) -> None:
    model = job["model"]
    if (model["id"] != MODEL_ID or model["tokenizer_id"] != MODEL_ID
            or model["revision"] != REVISION or model["tokenizer_revision"] != REVISION):
        raise ValueError("identidad Llama 3.1 70B incompatible con el trabajo")
    if not re.fullmatch(r"[a-z0-9-]+", job["name"]):
        raise ValueError("nombre de trabajo inválido")


def _engine_args(args: argparse.Namespace) -> dict:
    if (args.max_model_len, args.max_num_seqs, args.max_num_batched_tokens,
            args.gpu_memory_utilization) != (4096, 8, 4096, 0.70):
        raise ValueError("los límites internos deben coincidir con el protocolo offline")
    return {
        "model": str(args.model_path), "tokenizer": str(args.model_path),
        "revision": args.revision, "tokenizer_revision": args.revision,
        "dtype": "bfloat16", "quantization": None, "kv_cache_dtype": "auto",
        "tensor_parallel_size": args.tp, "pipeline_parallel_size": 1, "data_parallel_size": 1,
        "distributed_executor_backend": "ray", "worker_cls": "infraestructura.inference_worker.ObservedWorker",
        "max_model_len": args.max_model_len, "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": False, "enable_chunked_prefill": True,
        "speculative_config": None, "generation_config": "vllm", "seed": workload.SEED,
        "trust_remote_code": False, "disable_log_stats": True, "enable_log_requests": False,
    }


def _effective_engine(engine) -> dict:
    config = engine.vllm_config
    return {
        "dtype": str(config.model_config.dtype),
        "quantization": config.model_config.quantization,
        "max_model_len": config.model_config.max_model_len,
        "max_num_seqs": config.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
        "enable_chunked_prefill": config.scheduler_config.enable_chunked_prefill,
        "enable_prefix_caching": config.cache_config.enable_prefix_caching,
        "kv_cache_dtype": config.cache_config.cache_dtype,
        "gpu_memory_utilization": config.cache_config.gpu_memory_utilization,
        "tensor_parallel_size": config.parallel_config.tensor_parallel_size,
        "pipeline_parallel_size": config.parallel_config.pipeline_parallel_size,
        "data_parallel_size": config.parallel_config.data_parallel_size,
        "distributed_executor_backend": config.parallel_config.distributed_executor_backend,
        "worker_cls": config.parallel_config.worker_cls,
        "speculative_config": config.speculative_config,
    }


async def _run(args: argparse.Namespace) -> None:
    _check_snapshot(args.model_path, args.revision)
    workload_hash, profiles = load_source(args.workload, args.revision)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    _check_job_model(job)
    cells = [(cell["input_tokens"], cell["concurrency"]) for cell in job["cells"]]
    expected = {(size, concurrency) for size in INPUT_LENGTHS for concurrency in CONCURRENCIES}
    if set(cells) != expected or len(cells) != len(expected):
        raise ValueError("el trabajo debe contener una vez cada celda del protocolo")
    if job["group"] != {2: "pair", 4: "four"}[args.tp]:
        raise ValueError("grupo y TP incompatibles")
    engine_args = _engine_args(args)
    versions = {package: version(package) for package in ("vllm", "ray", "torch", "transformers")}
    if versions["vllm"].split("+", 1)[0] != "0.24.0":
        raise ValueError(f"se requiere vLLM 0.24.0, se observó {versions['vllm']}")

    from vllm import SamplingParams, TokensPrompt
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    args.output.mkdir(parents=True, exist_ok=False)
    sampling = {
        "n": 1, "temperature": 0.0, "ignore_eos": True, "max_tokens": OUTPUT_TOKENS,
        "min_tokens": 0, "seed": workload.SEED, "detokenize": False,
    }
    params = SamplingParams(**sampling, output_kind=RequestOutputKind.FINAL_ONLY)
    evidence = {
        "schema_version": 1, "stage": args.stage, "job": job, **_identity(args.revision),
        "hostname": socket.gethostname(), "workload_sha256": workload_hash,
        "engine_args": engine_args, "sampling_params": {**sampling, "output_kind": "FINAL_ONLY"},
        "package_versions": versions, "started_at": _utc_ns(time.time_ns()),
        "status": "failed", "completed_phases": [],
    }
    try:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_args))
        try:
            effective = _effective_engine(engine)
            for key, actual in effective.items():
                expected_value = engine_args[key] if key != "dtype" else "torch.bfloat16"
                if actual != expected_value:
                    raise ValueError(f"configuración efectiva {key}: {actual!r}, esperada {expected_value!r}")
            evidence["effective_engine"] = effective
            evidence["engine_ready_at"] = _utc_ns(time.time_ns())
            _publish_ready(args.output / "ready.json", {
                "schema_version": 1, "stage": args.stage, "job": job["name"],
                "workload_sha256": workload_hash, "engine_ready_at": evidence["engine_ready_at"],
            })
            print("IPRE_OFFLINE_ENGINE_READY", flush=True)

            def generate(prompt, request_id):
                return engine.generate(prompt=prompt, sampling_params=params, request_id=request_id)

            for size, concurrency in cells:
                for phase, count in zip(PHASES, STAGE_COUNTS[args.stage], strict=True):
                    filename = f"{size}-c{concurrency}-{phase}.json"
                    evidence["active_phase"] = filename
                    result = await run_phase(
                        generate, profiles[size][phase][:count], job_name=job["name"],
                        input_tokens=size, concurrency=concurrency, phase=phase,
                        prompt_factory=TokensPrompt,
                    )
                    _write_json(args.output / filename, result)
                    evidence["completed_phases"].append(filename)
                    del evidence["active_phase"]
        finally:
            engine.shutdown()
        evidence["status"] = "complete"
    finally:
        evidence["ended_at"] = _utc_ns(time.time_ns())
        _write_json(args.output / "engine.json", evidence)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    prepare = subcommands.add_parser("prepare")
    run = subcommands.add_parser("run")
    for subcommand in (prepare, run):
        subcommand.add_argument("--model-path", type=Path, required=True)
        subcommand.add_argument("--revision", required=True)
        subcommand.add_argument("--output", type=Path, required=True)
    run.add_argument("--workload", type=Path, required=True)
    run.add_argument("--job", type=Path, required=True)
    run.add_argument("--tp", type=int, choices=(2, 4), required=True)
    run.add_argument("--stage", choices=tuple(STAGE_COUNTS), required=True)
    run.add_argument("--max-model-len", type=int, default=4096)
    run.add_argument("--max-num-seqs", type=int, default=8)
    run.add_argument("--max-num-batched-tokens", type=int, default=4096)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        _check_snapshot(args.model_path, args.revision)
        tokenizer = workload.load_local_tokenizer(args.model_path, args.revision)
        prepare_source(args.output, args.revision, tokenizer, tokenizer_version=version("transformers"))
    else:
        asyncio.run(_run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
