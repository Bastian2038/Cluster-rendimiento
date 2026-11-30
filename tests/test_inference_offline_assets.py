import hashlib
from io import BytesIO
import json
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.request import Request

from infraestructura import cluster
from infraestructura import inference_offline_assets as assets


def fixture():
    contents = {name: name.encode() for name in assets.FILES}
    contents[assets.INDEX] = json.dumps({
        "weight_map": {f"tensor-{index}": shard for index, shard in enumerate(assets.SHARDS)},
    }).encode()
    tree = []
    for name, content in contents.items():
        entry = {"path": name, "type": "file", "size": len(content)}
        if name in assets.SHARDS:
            entry["lfs"] = {"oid": hashlib.sha256(content).hexdigest(), "size": len(content)}
        else:
            entry["oid"] = hashlib.sha1(f"blob {len(content)}\0".encode() + content,
                                       usedforsecurity=False).hexdigest()
        tree.append(entry)
    tree.append({"type": "directory", "path": "original"})
    return contents, tree


class OfflineAssetsTest(unittest.TestCase):
    def setUp(self):
        self.contents, tree = fixture()
        self.expected = assets._parse_tree(tree)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.node = {"node_id": "pegasus", "local": True,
                     "expected_hostname": socket.gethostname().split(".")[0]}
        self.deadline = time.monotonic() + 15

    def host(self, mode):
        return assets._call(self.node, self.root, mode, self.deadline, self.expected)

    def publish(self):
        pending = self.host("preflight")
        self.assertEqual(len(pending["pending"]), len(assets.FILES))
        transfer = self.root / ".ipre-offline" / assets.REVISION / "transfer"
        for name, content in self.contents.items():
            (transfer / self.expected[name]["hub_oid"]).write_bytes(content)
        return self.host("publish")

    def test_publish_and_reuse_then_detect_shard_change(self):
        receipt = self.publish()
        self.assertEqual(self.host("check"), receipt)
        self.assertEqual(set(receipt["files"]), set(assets.FILES))
        name = assets.SHARDS[0]
        snapshot = Path(receipt["snapshot"])
        self.assertTrue((snapshot / name).is_symlink())
        self.assertEqual(receipt["files"][name]["sha256"], hashlib.sha256(self.contents[name]).hexdigest())
        (snapshot / name).write_bytes(b"0" * len(self.contents[name]))
        with self.assertRaisesRegex(ValueError, "archivo cambió"):
            self.host("check")
        with self.assertRaisesRegex(ValueError, "contenido incompatible con el Hub"):
            self.host("publish")

    def test_check_rejects_extra_checkpoint_files(self):
        receipt = self.publish()
        (Path(receipt["snapshot"]) / "consolidated.pth").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "pesos adicionales"):
            self.host("check")

    def test_tree_rejects_missing_or_duplicate_files(self):
        _, tree = fixture()
        with self.assertRaisesRegex(ValueError, "incompletos"):
            assets._parse_tree(tree[1:])
        with self.assertRaisesRegex(ValueError, "incompatibles"):
            assets._parse_tree(tree + [tree[0]])

    def test_runner_rejects_divergent_fingerprints(self):
        inventory = cluster.load_config("experimentos/configs/cluster.json")
        config = {"paths": {"hf_hub": str(self.root)}, "models": [
            {"id": assets.MODEL_ID, "revision": assets.REVISION, "tokenizer_id": assets.MODEL_ID,
             "tokenizer_revision": assets.REVISION},
        ]}
        with patch.object(assets, "_call",
                          side_effect=lambda node, *_: {"fingerprint_sha256": node["node_id"]}):
            with self.assertRaisesRegex(ValueError, "huellas"):
                assets.read_receipts(inventory, config, self.deadline)

    def test_resumes_partial_and_checks_actual_digest(self):
        name = assets.SHARDS[0]
        wanted = self.expected[name]
        content = self.contents[name]
        (self.root / f"{wanted['hub_oid']}.incomplete").write_bytes(content[:4])

        class Response(BytesIO):
            status = 206
            headers = {"Content-Range": f"bytes 4-{len(content) - 1}/{len(content)}"}

        with patch.object(assets, "_hub_open", return_value=Response(content[4:])) as download:
            assets._download(name, wanted, self.root, "fixture", self.deadline)

        self.assertEqual(download.call_args.args[-1], 4)
        self.assertEqual((self.root / wanted["hub_oid"]).read_bytes(), content)

    def test_redirect_drops_hub_authorization(self):
        original = Request(assets.HUB, headers={"Authorization": "Bearer fixture", "Range": "bytes=4-"})
        handler = assets._HubRedirect()
        redirect = handler.redirect_request(original, None, 302, "", {}, "https://cdn.example.org/file")
        self.assertIsNone(redirect.get_header("Authorization"))
        self.assertEqual(redirect.get_header("Range"), "bytes=4-")
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            handler.redirect_request(original, None, 302, "", {}, "http://cdn.example.org/file")


if __name__ == "__main__":
    unittest.main()
