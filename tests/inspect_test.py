"""Exercise the native CLI with tiny and deliberately malformed local shards."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(sys.argv.pop(1)).resolve()
WEIGHT = "language_model.model.layers.0.mlp.gate.weight"
HEAD = "mtp.head.weight"
SHARD = "weights.safetensors"


class InspectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index({WEIGHT: SHARD})

    def index(self, weights):
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weights}))

    def shard(self, header, data, name=SHARD):
        raw = header.encode() if isinstance(header, str) else json.dumps(header).encode()
        (self.root / name).write_bytes(struct.pack("<Q", len(raw)) + raw + data)

    def run_inspect(self):
        return subprocess.run([RUNNER, "inspect", self.root], capture_output=True, text=True)

    def rejects(self):
        result = self.run_inspect()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr)

    def test_single_modelopt(self):
        index = self.root / "model.safetensors.index.json"
        index.unlink()
        self.shard({
            "model.layers.0.mlp.up_proj.weight": {
                "dtype": "U8", "shape": [1, 8], "data_offsets": [0, 8]},
            "model.layers.0.mlp.up_proj.weight_scale": {
                "dtype": "F8_E4M3", "shape": [1, 1], "data_offsets": [8, 9]},
        }, bytes(9), "model.safetensors")
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["payload_bytes"]["backbone"], 9)
        index.write_text("{}")
        self.rejects()  # No fallback past an invalid index.

    def test_inventory(self):
        tensor = {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}
        self.index({WEIGHT: SHARD, HEAD: "head.safetensors"})
        self.shard({WEIGHT: tensor}, bytes(4))
        self.shard({HEAD: tensor}, bytes(4), "head.safetensors")
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        totals = json.loads(result.stdout)
        self.assertEqual((totals["shards"], totals["tensors"]), (2, 2))
        self.assertEqual(totals["payload_bytes"], {"backbone": 4, "mtp": 4, "ple": 0, "vision": 0})
        self.assertEqual(totals["shard_file_bytes"], sum(p.stat().st_size for p in self.root.glob("*.safetensors")))

    def test_single_hf_shard(self):
        index = self.root / "model.safetensors.index.json"
        key = "model.visual.patch_embed.proj.weight"
        entry = dict(dtype="BF16", shape=[1, 3, 2, 16, 16], data_offsets=[0, 3072])
        self.shard({key: entry}, bytes(3072), "model.safetensors")
        self.rejects()  # an existing broken index still wins
        index.unlink()
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["payload_bytes"]["vision"], 3072)
        for shape in ([1, 2, 16, 16, 3], [1, 3, 2, 16, 15]):
            self.shard({key: dict(entry, shape=shape)}, bytes(3072), "model.safetensors")
            self.rejects()
        self.shard({}, b"", "model.safetensors")
        self.rejects()

    def test_unified_modalities(self):
        names = [WEIGHT, "embed_audio.weight", "vision_embedder.weight", "embed_vision.weight"]
        self.index(dict.fromkeys(names, SHARD))
        self.shard({name: {"dtype": "BF16", "shape": [1], "data_offsets": [2*i, 2*i+2]}
                    for i, name in enumerate(names)}, bytes(8))
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["payload_bytes"],
                         {"backbone": 2, "mtp": 0, "ple": 0, "vision": 4, "audio": 2})

    def test_fish_towers(self):
        names = ["model.language_model.norm.weight", "audio_encoder.conv_out.weight", "lm_head.weight"]
        self.index(dict.fromkeys(names, SHARD))
        self.shard({name: {"dtype": "BF16", "shape": [1], "data_offsets": [2*i, 2*i+2]}
                    for i, name in enumerate(names)}, bytes(6))
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["payload_bytes"],
                         {"backbone": 4, "mtp": 0, "ple": 0, "vision": 0, "audio": 2})

    def test_backbone_manifest_exports_file_offsets(self):
        self.index({WEIGHT: SHARD, HEAD: SHARD})
        payload = b"abcd"
        self.shard({
            HEAD: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            WEIGHT: {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
        }, payload)
        manifest = json.loads(subprocess.check_output([RUNNER, "backbone-manifest", self.root]))
        self.assertEqual(set(manifest), {WEIGHT})
        extent = manifest[WEIGHT]
        self.assertEqual(extent["shard"], SHARD)
        self.assertEqual(extent["bytes"], 2)
        raw = (self.root / SHARD).read_bytes()
        self.assertEqual(raw[extent["offset"]:extent["offset"] + extent["bytes"]], b"cd")

    def test_header_and_ranges(self):
        for shape, offsets, payload in [
            ([2], [0, 4], b"x"), ([1], [0, 3], bytes(3)), ([1], [1, 3], bytes(3)),
            ([-1], [0, 2], bytes(2)), ([2**62, 8], [0, 0], b""), ([0], [0, 0], b"x"),
        ]:
            with self.subTest(shape=shape, offsets=offsets):
                self.shard({WEIGHT: {"dtype": "BF16", "shape": shape, "data_offsets": offsets}}, payload)
                self.rejects()
        (self.root / SHARD).write_bytes(struct.pack("<Q", 100))
        self.rejects()

    def test_overlap_and_index_mismatch(self):
        tensor = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
        self.index({WEIGHT: SHARD, HEAD: SHARD})
        self.shard({WEIGHT: tensor, HEAD: tensor}, bytes(4))
        self.rejects()
        self.shard({WEIGHT: tensor}, bytes(2))
        self.rejects()
        self.index({WEIGHT: SHARD})
        self.shard({HEAD: tensor}, bytes(2))
        self.rejects()
        raw = json.dumps({WEIGHT: tensor})
        self.shard(raw[:-1] + "," + raw[1:], bytes(2))
        self.rejects()

    def test_snapshot_symlink(self):
        tensor = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
        self.shard({WEIGHT: tensor}, bytes(2), "cached-blob")
        (self.root / SHARD).symlink_to("cached-blob")
        result = self.run_inspect()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_local_regular_files(self):
        self.index({WEIGHT: "../elsewhere"})
        self.rejects()
        self.index({WEIGHT: SHARD})
        (self.root / SHARD).symlink_to("/dev/null")
        self.rejects()


if __name__ == "__main__":
    unittest.main()
