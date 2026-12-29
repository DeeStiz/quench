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
from affine_fit import (
    BiasCorrection,
    HessianQuantizer,
    awq_search_scales,
    dequantize_affine,
    dequantize_lut4,
    fit,
    fit_ex,
    fit_lut4,
    fold_norm_scales,
    fold_up_down_scales,
)
from glimmer_calibrate import STRENGTH, collect, quantizer
from glimmer_pack import EMBED, HEAD, MATRIX, SOURCE_TEXT, config, pack, plan, widths
from glimmer_quantize import COPIED, RECIPE, install, metadata, sha256, verify
from muse_glimmer_reference import ShardReader, forward
from quench_quantize import (
    _gqa_rope_params,
    f32_to_bf16,
    quantize_gqa_dense,
    quantize_lfm3,
    rms_norm,
    write_safetensors,
)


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

    def test_hessian_solvers_and_awq(self):
        rng = np.random.default_rng(4242)
        k, n, t = 128, 32, 192
        # Correlated activations with strong outlier channels to exercise AWQ + Hessian.
        z = rng.standard_normal((t, 16), dtype=np.float32)
        proj = rng.standard_normal((16, k), dtype=np.float32) * 0.4
        x = (z @ proj + rng.standard_normal((t, k), dtype=np.float32) * 0.5).astype(np.float32)
        x[:, :8] *= 10.0
        w = rng.standard_normal((n, k), dtype=np.float32) * 0.08
        h_diag = np.mean(x * x, axis=0).astype(np.float32)

        # 1. Generalized group sizes (32, 64, 128) and widths (3, 4, 5, 6, 8), F16 & BF16.
        for grp in (32, 64, 128):
            for bits in (3, 4, 5, 6, 8):
                for half in (True, False):
                    q, s, b, e = fit_ex(w, h_diag, bits, group=grp, half=half, steps=4)
                    recon = dequantize_affine(q, s, b, bits, group=grp, half=half)
                    np.testing.assert_allclose(e, w - recon, rtol=1e-5, atol=1e-6)

        # 2. LUT4 codebook matches exact dequantization and beats uniform 4-bit on heavy-tailed weights.
        w_peaked = (rng.standard_normal((n, k), dtype=np.float32) ** 3) * 0.05
        _, _, _, e_u4 = fit_ex(w_peaked, h_diag, 4, group=64, half=True, steps=6)
        q_l, s_l, b_l, lut, e_l4 = fit_lut4(w_peaked, h_diag, group=64, half=True, steps=6)
        recon_l4 = dequantize_lut4(q_l, s_l, b_l, lut, group=64, half=True)
        np.testing.assert_allclose(e_l4, w_peaked - recon_l4, rtol=1e-5, atol=1e-6)
        self.assertLess(np.sum(h_diag * e_l4**2), np.sum(h_diag * e_u4**2))

        # 3. AWQ zero-overhead folding algebraic invariance (centered & uncentered RMSNorm, up->down).
        norm_w = rng.standard_normal(k, dtype=np.float32) * 0.2 + 1.0
        s_awq, alpha, _ = awq_search_scales([w], x, bits=4, group=64, half=True)
        self.assertIsNotNone(alpha)
        for centered in (False, True):
            y_orig = rms_norm(x, norm_w, 1e-5, centered=centered) @ w.T
            folded = fold_norm_scales(norm_w, s_awq, centered=centered)
            y_fold = rms_norm(x, folded, 1e-5, centered=centered) @ (w * s_awq[None, :]).T
            np.testing.assert_allclose(y_fold, y_orig, rtol=1e-5, atol=1e-5)
        w_up = rng.standard_normal((k, 64), dtype=np.float32) * 0.1
        w_dn = rng.standard_normal((64, k), dtype=np.float32) * 0.1
        gate = rng.standard_normal((t, k), dtype=np.float32)
        h_in = rng.standard_normal((t, 64), dtype=np.float32)
        y_mlp_orig = (gate * (h_in @ w_up.T)) @ w_dn.T
        w_up_s, w_dn_s = fold_up_down_scales(w_up, w_dn, s_awq)
        y_mlp_fold = (gate * (h_in @ w_up_s.T)) @ w_dn_s.T
        np.testing.assert_allclose(y_mlp_fold, y_mlp_orig, rtol=1e-5, atol=1e-5)

        # 4. Full-Hessian ActOrder GPTQ + CDQuant + joint (scale, bias) refit strictly improves loss.
        hessian = (x.astype(np.float64).T @ x.astype(np.float64)) / t
        hq = HessianQuantizer(hessian, damp=0.01)
        _, _, _, e_rtn = fit_ex(w, np.maximum(hq.diag / hq.diag.mean(), 0.01), 4, group=64, half=True)
        q_g, s_g, b_g, e_gptq = hq.quantize(w, 4, group=64, half=True, use_gptq=True, cd_sweeps=0)
        q_cd, s_cd, b_cd, e_cd = hq.quantize(w, 4, group=64, half=True, use_gptq=True, cd_sweeps=3)
        self.assertLess(hq.objective(e_gptq), hq.objective(e_rtn))
        self.assertLess(hq.objective(e_cd), hq.objective(e_gptq))
        np.testing.assert_allclose(e_cd, w - dequantize_affine(q_cd, s_cd, b_cd, 4, 64, True),
                                   rtol=1e-5, atol=1e-6)

        # 5. Sequential compensation W_eff lowers output MSE when X_q != X_fp.
        x_q = x + rng.standard_normal(x.shape, dtype=np.float32) * 0.25
        h_q = (x_q.astype(np.float64).T @ x_q.astype(np.float64)) / t
        cxx = (x.astype(np.float64).T @ x_q.astype(np.float64)) / t
        hq_no_seq = HessianQuantizer(h_q, damp=0.01)
        hq_seq = HessianQuantizer(h_q, damp=0.01, cross_xx=cxx)
        q0, s0, b0, _ = hq_no_seq.quantize(w, 4, group=64, half=True, cd_sweeps=2)
        q1, s1, b1, _ = hq_seq.quantize(w, 4, group=64, half=True, cd_sweeps=2)
        y_teacher = x @ w.T
        mse0 = np.mean((y_teacher - x_q @ dequantize_affine(q0, s0, b0, 4, 64, True).T) ** 2)
        mse1 = np.mean((y_teacher - x_q @ dequantize_affine(q1, s1, b1, 4, 64, True).T) ** 2)
        self.assertLess(mse1, mse0)

    def test_quench_quantize_synthetic_lfm3_and_gqa(self):
        rng = np.random.default_rng(77)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Tiny 2-layer LFM3 (1 conv + 1 full_attention)
            lfm_src, lfm_dst = base / "lfm_src", base / "lfm_dst"
            lfm_src.mkdir()
            h, inter, vocab, heads, kv, d = 64, 128, 32, 2, 1, 32
            cfg = dict(
                model_type="lfm3_vl", bos_token_id=1, eos_token_id=2, image_token_id=3,
                tie_word_embeddings=True,
                text_config=dict(
                    model_type="lfm3", hidden_size=h, intermediate_size=inter, vocab_size=vocab,
                    num_hidden_layers=2, num_attention_heads=heads, num_key_value_heads=kv,
                    head_dim=d, conv_L_cache=4, conv_bias=False, sliding_window=16,
                    max_position_embeddings=64, norm_eps=1e-5, use_sandwich_norm=True,
                    tie_word_embeddings=True, layer_types=["conv", "full_attention"],
                    rope_parameters={"full_attention": {"rope_theta": 10000.0,
                                                        "partial_rotary_factor": 0.5}},
                ),
            )
            (lfm_src / "config.json").write_text(json.dumps(cfg))

            def rand_bf16(shape, scale=0.08):
                arr = (rng.standard_normal(shape, dtype=np.float32) * scale)
                return ("BF16", list(shape), f32_to_bf16(arr))

            p = "model.language_model."
            tensors = {
                f"{p}embed_tokens.weight": rand_bf16((vocab, h), 0.2),
                f"{p}embedding_norm.weight": ("BF16", [h], f32_to_bf16(np.ones(h, np.float32))),
            }
            for i, kind in enumerate(("conv", "full_attention")):
                lp = f"{p}layers.{i}."
                for nm in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
                    tensors[f"{lp}{nm}.weight"] = ("BF16", [h], f32_to_bf16(np.ones(h, np.float32)))
                tensors[f"{lp}feed_forward.w1.weight"] = rand_bf16((inter, h))
                tensors[f"{lp}feed_forward.w3.weight"] = rand_bf16((inter, h))
                tensors[f"{lp}feed_forward.w2.weight"] = rand_bf16((h, inter))
                if kind == "conv":
                    tensors[f"{lp}conv.in_proj.weight"] = rand_bf16((3 * h, h))
                    tensors[f"{lp}conv.conv.weight"] = rand_bf16((h, 4, 1))
                    tensors[f"{lp}conv.out_proj.weight"] = rand_bf16((h, h))
                else:
                    tensors[f"{lp}self_attn.q_proj.weight"] = rand_bf16((heads * d, h))
                    tensors[f"{lp}self_attn.k_proj.weight"] = rand_bf16((kv * d, h))
                    tensors[f"{lp}self_attn.v_proj.weight"] = rand_bf16((kv * d, h))
                    tensors[f"{lp}self_attn.gate_proj.weight"] = rand_bf16((heads, h))
                    tensors[f"{lp}self_attn.o_proj.weight"] = rand_bf16((h, heads * d))
                    tensors[f"{lp}self_attn.q_norm.weight"] = ("BF16", [d], f32_to_bf16(np.ones(d, np.float32)))
                    tensors[f"{lp}self_attn.k_norm.weight"] = ("BF16", [d], f32_to_bf16(np.ones(d, np.float32)))
            write_safetensors(lfm_src / "model.safetensors", tensors)
            # Unequal sequence lengths with verbose=True verify progress reporting and [H, K, 1] conv layout.
            seqs = [list(range(1, 25)), list(range(15, 0, -1))]
            with self.assertRaises(ValueError):
                quantize_lfm3(lfm_src, lfm_dst, seqs, bits=3, embed_bits=8, group=32, verbose=False)
            with self.assertRaises(ValueError):
                quantize_lfm3(lfm_src, lfm_dst, seqs, bits=4, embed_bits=6, group=32, verbose=False)
            quantize_lfm3(lfm_src, lfm_dst, seqs, bits=4, embed_bits=8, group=32,
                          cd_sweeps=2, verbose=True)
            out_cfg = json.loads((lfm_dst / "config.json").read_bytes())
            self.assertEqual(out_cfg["quantization"]["group_size"], 32)
            self.assertEqual(out_cfg["quantization"]["bits"], 4)
            self.assertEqual(out_cfg["quantization"]["language_model.model.embed_tokens"]["bits"], 8)
            quant_meta = json.loads((lfm_dst / "quench_quant.json").read_bytes())
            expected_version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
            self.assertEqual(quant_meta["quench_version"], expected_version)

            # Tiny 1-layer standard GQA model (Llama 3 RoPE scaling + nested rope_parameters checks)
            gqa_src, gqa_dst = base / "gqa_src", base / "gqa_dst"
            gqa_src.mkdir()
            gcfg = dict(
                model_type="llama", hidden_size=h, intermediate_size=inter, vocab_size=vocab,
                num_hidden_layers=1, num_attention_heads=heads, num_key_value_heads=kv,
                head_dim=d, rms_norm_eps=1e-5, rope_theta=500000.0, tie_word_embeddings=False,
                rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0,
                                  high_freq_factor=4.0, original_max_position_embeddings=8192),
            )
            f_unscaled, s_unscaled = _gqa_rope_params(dict(rope_theta=500000.0), d)
            f_llama3, s_llama3 = _gqa_rope_params(gcfg, d)
            self.assertEqual(s_unscaled, 1.0)
            self.assertEqual(s_llama3, 1.0)
            self.assertFalse(np.allclose(f_llama3, f_unscaled))
            f_yarn, s_yarn = _gqa_rope_params(
                dict(rope_parameters=dict(rope_theta=1000000.0, rope_type="yarn", factor=4.0,
                                          original_max_position_embeddings=32768)), d)
            self.assertGreater(s_yarn, 1.0)
            self.assertEqual(f_yarn.shape, (d // 2,))
            with self.assertRaises(ValueError):
                _gqa_rope_params(dict(rope_theta=10000.0, rope_scaling=dict(rope_type="linear", factor=2.0,
                                                                            original_max_position_embeddings=4096)), d)
            (gqa_src / "config.json").write_text(json.dumps(gcfg))
            gt = {
                "model.embed_tokens.weight": rand_bf16((vocab, h), 0.2),
                "model.norm.weight": ("BF16", [h], f32_to_bf16(np.ones(h, np.float32))),
                "lm_head.weight": rand_bf16((vocab, h)),
                "model.layers.0.input_layernorm.weight": ("BF16", [h], f32_to_bf16(np.ones(h, np.float32))),
                "model.layers.0.post_attention_layernorm.weight": ("BF16", [h], f32_to_bf16(np.ones(h, np.float32))),
                "model.layers.0.self_attn.q_proj.weight": rand_bf16((heads * d, h)),
                "model.layers.0.self_attn.k_proj.weight": rand_bf16((kv * d, h)),
                "model.layers.0.self_attn.v_proj.weight": rand_bf16((kv * d, h)),
                "model.layers.0.self_attn.o_proj.weight": rand_bf16((h, heads * d)),
                "model.layers.0.mlp.gate_proj.weight": rand_bf16((inter, h)),
                "model.layers.0.mlp.up_proj.weight": rand_bf16((inter, h)),
                "model.layers.0.mlp.down_proj.weight": rand_bf16((h, inter)),
            }
            write_safetensors(gqa_src / "model.safetensors", gt)
            quantize_gqa_dense(gqa_src, gqa_dst, seqs, bits=4, embed_bits=8, head_bits=8,
                               group=64, half=True, cd_sweeps=2, verbose=True)
            gout = json.loads((gqa_dst / "config.json").read_bytes())
            self.assertEqual(gout["quantization"]["group_size"], 64)
            self.assertEqual(gout["quantization"]["lm_head"]["bits"], 8)


if __name__ == "__main__":
    unittest.main()
