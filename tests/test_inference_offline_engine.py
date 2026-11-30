import asyncio
from collections import Counter
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from infraestructura import inference_offline_engine as offline


REVISION = offline.REVISION


class FakeTokenizer:
    chat_template = "fake template"

    def apply_chat_template(self, messages, **kwargs):
        return "<user> " + messages[0]["content"] + " <assistant>"

    def __call__(self, prompt):
        return SimpleNamespace(input_ids=[sum(ord(char) for char in word) for word in prompt.split()])


def _rows(count):
    return [
        {
            "id": f"512-{index:03d}", "token_ids": [index],
            "prompt_sha256": "fake-prompt", "token_ids_sha256": "fake-token",
        }
        for index in range(count)
    ]


class OfflineSourceTests(unittest.TestCase):
    def test_ready_preserves_existing_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ready.json"
            offline._publish_ready(path, {"job": "first"})
            with self.assertRaises(FileExistsError):
                offline._publish_ready(path, {"job": "second"})
            self.assertEqual(json.loads(path.read_text()), {"job": "first"})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_common_source_validates_ids_counts_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            offline.prepare_source(source, REVISION, FakeTokenizer(), tokenizer_version="fixture")
            digest, profiles = offline.load_source(source, REVISION)
            self.assertEqual(len(digest), 64)
            for size, phases in profiles.items():
                self.assertEqual(len(phases["warmup"]), 16)
                self.assertEqual(len(phases["measured"]), 32)
                self.assertEqual(len(phases["measured"][0]["token_ids"]), size)
                self.assertEqual(phases["measured"][0]["id"], f"{size}-016")
            with self.assertRaises(ValueError):
                offline.load_source(source, "b" * 40)
            file = source / "512" / "measured.jsonl"
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "huella"):
                offline.load_source(source, REVISION)

    def test_command_uses_offline_one_job_contract(self):
        model = {
            "id": offline.MODEL_ID, "tokenizer_id": offline.MODEL_ID,
            "revision": REVISION, "tokenizer_revision": REVISION, "key": "llama31-70b",
        }
        config = {"runtime": {
            "dtype": "bfloat16", "quantization": None, "pipeline_parallel_size": 1,
            "prefix_caching": False, "speculative_decoding": False, "max_model_len": 4096,
            "max_num_seqs": 8, "max_num_batched_tokens": 4096, "gpu_memory_utilization": 0.7,
        }}
        argv = offline.command(config, model, 4, {"model": model, "name": "b1-llama31-70b-four"}, "matrix")
        self.assertEqual(argv[:5], ["python3", "-B", "-m", "infraestructura.inference_offline_engine", "run"])
        self.assertEqual(argv[argv.index("--job") + 1], "/work/job.json")
        self.assertEqual(argv[argv.index("--workload") + 1], "/work/workloads/llama31-70b")
        self.assertEqual(argv[argv.index("--tp") + 1], "4")


class OfflinePhaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_refills_when_faster_request_finishes(self):
        admitted = []
        finished = []
        active = set()
        second_admitted = asyncio.Event()
        third_admitted = asyncio.Event()

        async def generate(prompt, request_id):
            ids = prompt["prompt_token_ids"]
            index = ids[0]
            admitted.append(index)
            active.add(index)
            self.assertLessEqual(len(active), 2)
            if index == 0:
                await third_admitted.wait()
            elif index == 1:
                second_admitted.set()
            elif index == 2:
                self.assertTrue(second_admitted.is_set())
                self.assertIn(0, active)
                third_admitted.set()
            active.remove(index)
            finished.append(index)
            yield SimpleNamespace(
                request_id=request_id, prompt_token_ids=ids, finished=True,
                outputs=[SimpleNamespace(token_ids=[3, 4], finish_reason="length")],
            )

        result = await asyncio.wait_for(offline.run_phase(
            generate, _rows(4), job_name="offline-fixture", input_tokens=512, concurrency=2,
            phase="measured", prompt_factory=dict, output_tokens=2,
        ), timeout=1)
        self.assertEqual(admitted, [0, 1, 2, 3])
        self.assertEqual(finished[:2], [1, 2])
        self.assertEqual(result["started_ns"], min(row["admitted_ns"] for row in result["requests"]))
        self.assertEqual(result["ended_ns"], max(row["finished_ns"] for row in result["requests"]))
        self.assertEqual(result["duration_ns"], result["ended_ns"] - result["started_ns"])
        self.assertNotIn("t32_ns", result)

    async def test_t32_and_exact_token_hash(self):
        async def generate(prompt, request_id):
            await asyncio.sleep(0)
            yield SimpleNamespace(
                request_id=request_id, prompt_token_ids=prompt["prompt_token_ids"], finished=True,
                outputs=[SimpleNamespace(token_ids=list(range(128)), finish_reason="length")],
            )

        result = await offline.run_phase(
            generate, _rows(32), job_name="offline-fixture", input_tokens=512, concurrency=8,
            phase="measured", prompt_factory=dict,
        )
        self.assertEqual(len(result["requests"]), 32)
        self.assertEqual(result["t32_ns"], result["duration_ns"])
        row = result["requests"][0]
        self.assertEqual(row["output_token_ids_sha256"], offline._token_hash(list(range(128))))
        self.assertTrue(row["finished"])

    async def test_reject_missing_final_and_wrong_token_count(self):
        for finished, count, message in ((False, 2, "sin output.finished"),
                                         (True, 1, "se observaron 1 IDs")):
            with self.subTest(finished=finished, count=count):
                async def generate(prompt, request_id):
                    yield SimpleNamespace(
                        request_id=request_id, prompt_token_ids=prompt["prompt_token_ids"],
                        finished=finished,
                        outputs=[SimpleNamespace(token_ids=[0] * count, finish_reason="length")],
                    )

                with self.assertRaises(ExceptionGroup) as caught:
                    await offline.run_phase(
                        generate, _rows(1), job_name="offline-fixture", input_tokens=512,
                        concurrency=1, phase="measured", prompt_factory=dict, output_tokens=2,
                    )
                self.assertIn(message, str(caught.exception.exceptions[0]))

    async def test_job_runs_all_pilot_phases_with_one_engine(self):
        launches = []
        shutdowns = []
        streams = Counter()
        test = self

        class Engine:
            @classmethod
            def from_engine_args(cls, args):
                launches.append(args)
                return cls()

            async def generate(self, prompt, sampling_params, request_id):
                await asyncio.sleep(0)
                if not streams:
                    ready = json.loads((output / "ready.json").read_text())
                    test.assertEqual(ready["job"], "offline-fixture")
                    test.assertEqual(list(output.iterdir()), [output / "ready.json"])
                streams[request_id.split("-")[-3]] += 1
                yield SimpleNamespace(
                    request_id=request_id, prompt_token_ids=prompt["prompt_token_ids"],
                    finished=True, outputs=[SimpleNamespace(token_ids=[3] * 128, finish_reason="length")],
                )

            def shutdown(self):
                shutdowns.append(True)

        modules = {
            "vllm": SimpleNamespace(SamplingParams=dict, TokensPrompt=dict),
            "vllm.engine.arg_utils": SimpleNamespace(AsyncEngineArgs=dict),
            "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY="final_only")),
            "vllm.v1.engine.async_llm": SimpleNamespace(AsyncLLM=Engine),
        }
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            snapshot = directory / REVISION
            snapshot.mkdir()
            source = directory / "source"
            output = directory / "output"
            job_file = directory / "job.json"
            offline.prepare_source(source, REVISION, FakeTokenizer(), tokenizer_version="fixture")
            cells = [{"input_tokens": size, "concurrency": c}
                     for size in reversed(offline.INPUT_LENGTHS) for c in reversed(offline.CONCURRENCIES)]
            model = {"id": offline.MODEL_ID, "revision": REVISION,
                     "tokenizer_id": offline.MODEL_ID, "tokenizer_revision": REVISION}
            job = {"model": model, "group": "pair", "name": "offline-fixture", "cells": cells}
            job_file.write_text(json.dumps(job), encoding="utf-8")
            args = SimpleNamespace(
                model_path=snapshot, revision=REVISION, workload=source, job=job_file, tp=2,
                stage="pilot", output=output, max_model_len=4096, max_num_seqs=8,
                max_num_batched_tokens=4096, gpu_memory_utilization=0.70,
            )
            with (patch.dict(sys.modules, modules),
                  patch.object(offline, "version", return_value="0.24.0+fixture"),
                  patch.object(offline, "_effective_engine", return_value={"dtype": "torch.bfloat16"}),
                  patch("builtins.print")):
                await offline._run(args)
            self.assertEqual(len(launches), 1)
            self.assertEqual(shutdowns, [True])
            self.assertEqual(streams, {"warmup": 48, "measured": 96})
            metadata = json.loads((output / "engine.json").read_text())
            self.assertEqual(json.loads((output / "ready.json").read_text()), {
                "schema_version": 1, "stage": "pilot", "job": "offline-fixture",
                "workload_sha256": metadata["workload_sha256"],
                "engine_ready_at": metadata["engine_ready_at"],
            })
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["completed_phases"][:2], ["2048-c8-warmup.json", "2048-c8-measured.json"])
            self.assertEqual(len(metadata["completed_phases"]), 12)
            for start in range(0, len(metadata["completed_phases"]), 2):
                warmup, measured = (
                    json.loads((output / name).read_text())
                    for name in metadata["completed_phases"][start:start + 2]
                )
                self.assertLessEqual(warmup["ended_ns"], measured["started_ns"])
