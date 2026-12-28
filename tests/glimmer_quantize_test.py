"""Exercise the Glimmer quantizer without a downloaded model or GPU."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from muse_glimmer_reference_test import H, TC, build, store

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from affine_fit import BiasCorrection, fit
from glimmer_calibrate import STRENGTH, collect, quantizer
from glimmer_pack import EMBED, HEAD, MATRIX, SOURCE_TEXT, config, pack, plan, widths
from glimmer_quantize import COPIED, RECIPE, install, metadata, sha256, verify
from muse_glimmer_reference import ShardReader, forward


class Quantization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_default_device(mx.cpu)
        mx.set_cache_limit(128 << 20)

    def test_codes(self):
        rng = np.random.default_rng(973)
        w = rng.normal(size=(71, H)).astype(np.float32)
        w[0] = 0
        w[1] = -0.25
        h = np.linspace(.1, 2, H, dtype=np.float32)
        for bits in (4, 5, 6, 8):
            q, s, b, e = fit(w, h, bits)

            def unpack(t):
                return mx.array(t.view(np.float16)).astype(mx.float32)

            values = mx.dequantize(mx.array(q), unpack(s), unpack(b), 64, bits)
            np.testing.assert_array_equal(e, w - np.array(values))
            baseline = fit(w, h, bits, steps=0)[3]
            self.assertLess(np.sum(h * e**2), np.sum(h * baseline**2))
        for bad in (h[:-1], h * 0, -h, h * np.nan):
            with self.assertRaises(ValueError):
                fit(w, bad, 4)
        with self.assertRaises(ValueError):
            fit(w, h, 3)

    def test_bias_solve(self):
        # With every sample direction kept, compare with a direct dense solve.
        rng = np.random.default_rng(6763)
        x = rng.standard_normal((14, H), dtype=np.float32)
        x[:, 17:23] *= 5
        h = np.mean(x * x, axis=0)
        e = rng.standard_normal((13, H), dtype=np.float32) * 0.02
        b = np.zeros((len(e), H // 64), np.uint16)
        correction = BiasCorrection(x, h, rank=len(x))
        actual = correction.apply(e, b).view(np.float16)
        moment = np.diag(h) + 0.25 * (x.T @ x) / len(x)
        lookup = np.eye(H // 64).repeat(64, axis=0)
        expected = np.linalg.solve(lookup.T @ moment @ lookup, lookup.T @ moment @ e.T)
        np.testing.assert_allclose(actual, expected.T, rtol=8e-4, atol=2e-7)
        with self.assertRaises(ValueError):
            BiasCorrection(x, h, rank=100)

    def test_refine_codes(self):
        rng = np.random.default_rng(21)
        x = rng.standard_normal((96, H), dtype=np.float32)
        h = np.mean(x * x, axis=0)
        w = rng.standard_normal((31, H), dtype=np.float32)
        w[0] = 0
        correction = BiasCorrection(x, h, strength=STRENGTH)

        def loss(e):
            return (e**2 * h).sum() + ((e @ correction.scaled)**2).sum()

        for bits in (4, 5, 6, 8):
            q, s, b, e = fit(w, h, bits)
            baseline = loss(e)
            old = q.copy()
            z = correction.refine(bits, q, s, b, e)
            sc, bias = (mx.array(t.view(np.float16)).astype(mx.float32) for t in (s, z))
            actual = w - np.array(mx.dequantize(mx.array(q), sc, bias, 64, bits))
            np.testing.assert_allclose(e, actual, rtol=1e-5, atol=1e-6)
            self.assertLess(loss(actual), baseline)
            self.assertFalse(np.array_equal(old, q))
            with self.assertRaises(ValueError):
                correction.refine(bits, q[:, :-1], s, b, e)

    def test_plan(self):
        recipe = json.loads(RECIPE.read_bytes())
        bits = widths(recipe)
        self.assertEqual(len(bits), 418)
        self.assertEqual(set(bits.values()), {4, 5, 6, 8})
        recipe["layer_bits"]["mlp.up_proj"] = "6" * 52
        with self.assertRaises(ValueError):
            widths(recipe)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src, out = base / "input", base / "build"
            src.mkdir()
            out.mkdir()
            build(src, "dense")
            vision = np.arange(256, dtype=np.uint16).reshape(16, 16)
            store(src / "vision.safetensors", {"model.vision_model.x.weight": ("BF16", vision)})
            for name in (*COPIED, "README.md"):
                (src / name).write_text("{}")
            (src / "generation_config.json").write_text('{"eos_token_id":[200001,200008]}')
            cfg = dict(text_config=TC)
            (src / "config.json").write_text(json.dumps(cfg))
            recipe = json.loads(RECIPE.read_bytes())
            recipe.update(base_model="example/tiny", revision="fixture")
            recipe["source_sha256"] = {p.name: sha256(p) for p in src.iterdir()}
            verify(src, recipe)
            original = ShardReader(src)
            ids = [0, 1, 400, 16447, 5, 6, 4, 38] * 5
            chats = [ids[::-1], ids[5:]]
            records = collect(original, cfg, ids, chats)
            self.assertEqual(len(records), 9)
            encode = quantizer(records)
            bits = {EMBED: 6, HEAD: 5}
            for i in range(2):
                for j, op in enumerate(MATRIX):
                    bits[f"{SOURCE_TEXT}layers.{i}.{op}"] = (4, 5, 6, 8)[j % 4]
            with self.assertRaises(ValueError):
                list(plan(original.index, 2, {EMBED: 6}))
            with contextlib.redirect_stdout(io.StringIO()):
                total = pack(original.index, out, 2, bits, encode)
            config(src, out, bits)
            recipe["tensor_bytes"] = total
            metadata(src, out, recipe, original.index, total, ids, chats)
            installed = base / recipe["long"]
            install(out, installed)
            with self.assertRaises(FileExistsError):
                install(out, installed)
            info = json.loads((installed / "quench_quant.json").read_bytes())
            card = (installed / "README.md").read_text()
            lines = card.splitlines()
            self.assertEqual(lines[0], "---")
            self.assertIn("library_name: quench", lines[1:lines.index("---", 1)])
            self.assertEqual(info["long"], "Muse-Glimmer-1.5-30B-Quench4")
            self.assertEqual(info["short"], "Qn4")
            self.assertEqual(info["calibration_tokens"], len(ids) + sum(map(len, chats)))
            for field in ("long", "display", "short"):
                self.assertIn(info[field], card)
            self.assertNotIn(str(base), card)
            index = json.loads((installed / "model.safetensors.index.json").read_bytes())
            converted = ShardReader(installed)
            self.assertEqual(set(index["weight_map"]), set(converted.index))
            self.assertEqual(total, sum(t[2] - t[1] for t in converted.index.values()))
            for key, path in index["weight_map"].items():
                self.assertEqual(converted.index[key][0].name, path)
            np.testing.assert_array_equal(np.array(converted.get("vision_model.x.weight").view(mx.uint16)), vision)
            scores, _ = forward(converted, cfg, ids, dtype=mx.float32)
            self.assertTrue(np.isfinite(scores).all())
            for record in (installed / "SHA256SUMS").read_text().splitlines():
                digest, name = record.split("  ")
                self.assertEqual(hashlib.sha256((installed / name).read_bytes()).hexdigest(), digest)
            (src / "LICENSE").write_text("changed")
            with self.assertRaises(ValueError):
                verify(src, recipe)


if __name__ == "__main__":
    unittest.main()
