import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infraestructura import inference_offline as cli
from infraestructura import inference_offline_protocol as protocol
from infraestructura import inference_runtime


class OfflineDesignTests(unittest.TestCase):
    def setUp(self):
        self.config, self.inventory, _ = protocol.load_config()

    def test_plan_is_local_and_preserves_within_block_pairing(self):
        with patch("subprocess.run", side_effect=AssertionError("plan must be local")):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "plan.json"
                self.assertEqual(cli.main(["plan", "--stage", "matrix", "--output", str(output)]), 0)
                plan = json.loads(output.read_text())
        self.assertEqual(plan["cell_count"], 36)
        self.assertEqual((plan["warmup_requests"], plan["measured_requests"]), (576, 1152))
        self.assertEqual(plan["single"]["weights_bytes"], 141_107_412_992)
        self.assertGreater(plan["single"]["weights_bytes"] / 2**30, plan["single"]["pegasus_memtotal_gib"])
        for block, (first_length, first_c) in enumerate([(512, 1), (2048, 4), (512, 8)]):
            four, pair = plan["jobs"][2*block : 2*block+2]
            self.assertEqual((four["group"], pair["group"]), ("four", "pair"))
            self.assertEqual(four["cells"], pair["cells"])
            self.assertEqual(four["cells"][0], {"input_tokens": first_length, "concurrency": first_c})
            for job in (four, pair):
                argv = job["engine_command"]
                self.assertIn("infraestructura.inference_offline_engine", argv)
                self.assertEqual(argv[argv.index("--tp") + 1], str(len(job["nodes"])))

    def test_pilot_budget_and_ports(self):
        pilot = protocol.make_plan(self.config, self.inventory, "pilot")
        self.assertEqual((pilot["cell_count"], pilot["warmup_requests"], pilot["measured_requests"]),
                         (12, 96, 192))
        self.assertEqual((pilot["session_limit_seconds"], pilot["cleanup_reserve_seconds"]), (7200, 300))
        before = inference_runtime.used_ports(self.config)
        legacy = copy.deepcopy(self.config)
        legacy["runtime"]["api_port"] = 18000
        self.assertEqual(inference_runtime.used_ports(legacy), [18000] + before)
        with self.assertRaises(ValueError):
            protocol.validate_config(legacy)

    def test_matrix_plan_exposes_calibration_without_starting_the_engine(self):
        pilot = {"stage": "pilot", "status": "partial", "qualified_groups": ["four"],
                 "campaign_id": "fixture", "campaign_sha256": "a" * 64,
                 "estimated_matrix_seconds": None, "projection": None}
        output = io.StringIO()
        with (patch("infraestructura.inference_offline_report.build_report", return_value=pilot),
              contextlib.redirect_stdout(output)):
            self.assertEqual(cli.main(["plan", "--stage", "matrix", "--pilot-dir", "fixture"]), 0)
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["pilot_qualified_both_groups"])
        self.assertIsNone(plan["pilot"]["estimated_matrix_seconds"])

    def test_rejects_changed_model_tokenizer_and_precision(self):
        for field in ("id", "revision", "tokenizer_revision"):
            with self.subTest(field=field):
                config = copy.deepcopy(self.config)
                config["models"][0][field] = "other"
                with self.assertRaises(ValueError):
                    protocol.validate_config(config)
        self.config["runtime"]["quantization"] = "awq"
        with self.assertRaises(ValueError):
            protocol.validate_config(self.config)

    def test_missing_execution_flag_and_invalid_limits_never_run_campaign(self):
        with patch("infraestructura.inference_offline_runner.run_campaign") as run, contextlib.redirect_stderr(io.StringIO()):
            for args in (["pilot"], ["pilot", "--execute", "--session-limit-seconds", "7201"],
                         ["run", "--pilot-dir", "x", "--session-limit-seconds", "300", "--execute"]):
                with self.subTest(args=args):
                    self.assertEqual(cli.main(args), 2)
            run.assert_not_called()

    def test_cannot_publish_into_raw(self):
        with patch("infraestructura.inference_offline_report.build_report") as read, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["report", "missing", "--output", "resultados/raw/fixture"]), 2)
            read.assert_not_called()
