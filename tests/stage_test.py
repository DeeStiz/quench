"""Small GPU regression tests for Qwen4's routing, scatter and causal selection."""

import argparse
import ctypes as ct
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from image_positions import pack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import AttentionCache, Device, Stage, barrier_plan, kernel_signatures


METALLIB = Path("build/stages.metallib")


def truncated_bf16(values):
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def assert_bf16_match(actual, expected, msg=""):
    if METALLIB.name not in ("stages-mma.metallib", "stages-linear.metallib"):
        np.testing.assert_array_equal(actual, expected, msg)
        return
    a = (actual.astype(np.uint32) << 16).view(np.float32)
    b = (expected.astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(np.isfinite(a), np.isfinite(b)), msg
    fin = np.isfinite(a)
    if fin.any():
        diff = np.abs(a[fin] - b[fin])
        ref_rms = float(np.sqrt(np.mean(b[fin] ** 2)))
        rel_rms = float(np.sqrt(np.mean(diff ** 2))) / max(ref_rms, 1e-6)
        max_rel = float(np.max(diff / np.maximum(np.abs(b[fin]), max(ref_rms, 1.0))))
        assert rel_rms <= 1e-2 and max_rel <= 0.03, (
            f"{msg}: max={diff.max():.5g}, max_rel={max_rel:.5g}, rel_rms={rel_rms:.5g}, ref_rms={ref_rms:.5g}"
        )


def assert_f32_bits_match(actual, expected, msg=""):
    if METALLIB.name not in ("stages-mma.metallib", "stages-linear.metallib"):
        np.testing.assert_array_equal(actual, expected, msg)
        return
    a = actual.view(np.float32)
    b = expected.view(np.float32)
    assert np.array_equal(np.isfinite(a), np.isfinite(b)), msg
    fin = np.isfinite(a)
    if fin.any():
        diff = np.abs(a[fin] - b[fin])
        ref_rms = float(np.sqrt(np.mean(b[fin] ** 2)))
        rel_rms = float(np.sqrt(np.mean(diff ** 2))) / max(ref_rms, 1e-6)
        max_rel = float(np.max(diff / np.maximum(np.abs(b[fin]), max(ref_rms, 1.0))))
        assert rel_rms <= 5e-3 and max_rel <= 0.03, (
            f"{msg}: max={diff.max():.5g}, max_rel={max_rel:.5g}, rel_rms={rel_rms:.5g}, ref_rms={ref_rms:.5g}"
        )


class StageLayoutTest(unittest.TestCase):
    def test_one_row_expert_buffer_slots(self):
        signatures = kernel_signatures()
        for name, count, writes in (("route_one", 3, {1, 2}), ("moe_one_glu", 15, {14}),
                                    ("moe_one_down", 9, {8}), ("moe_one_combine", 4, {3})):
            with self.subTest(kernel=name):
                self.assertEqual(signatures[name], (count, writes))

    def test_one_row_expert_layout_fallback(self):
        stage = Stage.__new__(Stage)
        stage.d = Mock()
        for code, scale, bias in (
            (SimpleNamespace(dtype=np.uint16, shape=(256, 512, 2048)), None, None),
            (SimpleNamespace(dtype=np.uint32, shape=(256, 512, 256)),
             SimpleNamespace(dtype=np.uint16, shape=(256, 512, 16)),
             SimpleNamespace(dtype=np.uint16, shape=(256, 512, 16))),
        ):
            # A dense checkpoint has no affine tables. A Q4 checkpoint can
            # have a valid group size that differs from the fused kernel's.
            tensors = [code] if scale is None else [code, scale, bias]
            stage.weight_tensor = Mock(side_effect=tensors)
            self.assertIsNone(stage.decode_expert_weights())
            self.assertEqual(stage.weight_tensor.call_count, len(tensors))
        stage.d.upload.assert_not_called()

    def test_short_expert_tiles(self):
        def tensor(name):
            k, n = (512, 2048) if "down_proj" in name else (2048, 512)
            if name.endswith(".weight"):
                return SimpleNamespace(dtype=np.uint32, shape=(256, n, k // 8))
            return SimpleNamespace(dtype=np.uint16, shape=(256, n, k // 64))

        weights = Mock()
        weights.tensor.side_effect = tensor
        with patch("native_stages.validate_boundary"), patch.object(Stage, "moe"):
            for rows in (9, 16, 32, 33, 63):
                fields = {"input": SimpleNamespace(shape=(1, rows, 2048))}
                stage = Stage(None, weights, 0, "mlp", fields, 0, input_handle=1)
                self.assertTrue(stage.tune)
                self.assertEqual(stage.expert_tile, 16)

    def test_expert_tile_selection_preserves_other_projection_paths(self):
        for rows, tune, dtype, packed_width, explicit, expected, inspections in (
            (8, None, np.uint32, 64, None, 32, 0),
            (9, None, np.uint16, 512, None, 32, 1),
            (63, None, np.uint32, 64, None, 32, 2),  # scales have the wrong shape
            (63, False, np.uint32, 64, None, 32, 0),
            (64, None, np.uint32, 64, None, 16, 1),
            (65, None, np.uint32, 128, None, 16, 1),
            (513, None, np.uint32, 96, None, 32, 1),
            (2042, None, np.uint32, 64, None, 16, 1),
            (2048, False, np.uint16, 512, None, 32, 0),
            (2048, True, np.uint16, 512, None, 32, 1),
            (2048, True, np.uint32, 64, None, 16, 1),
            (2048, True, np.uint32, 128, None, 16, 1),
            (2048, False, np.uint32, 64, 16, 16, 0),
        ):
            fields = {"input": SimpleNamespace(shape=(1, rows, 2048))}
            with self.subTest(rows=rows, tune=tune, dtype=dtype, width=packed_width, explicit=explicit):
                weights = Mock()
                weights.tensor.return_value = SimpleNamespace(dtype=dtype, shape=(256, 2048, packed_width))
                with patch("native_stages.validate_boundary"), patch.object(Stage, "moe"):
                    stage = Stage(None, weights, 0, "mlp", fields, 0, input_handle=1,
                                  tune=tune, expert_tile=explicit)
                self.assertEqual(stage.expert_tile, expected)
                self.assertEqual(weights.tensor.call_count, inspections)


class StageTest(unittest.TestCase):
    def setUp(self):
        self.d = Device("build/stage_device.dylib", METALLIB)
        self.addCleanup(self.d.close)

    def test_idle_dispatch_preserves_both_slots(self):
        # Warm-up must also work when the model has not compiled clear_counts.
        d, a = self.d, self.d.api
        u = ct.c_uint32
        a.stage_warm_residency.argtypes = []
        a.stage_warm_residency.restype = ct.c_double
        a.stage_encode_slot.argtypes = [u, u, u, ct.POINTER(ct.c_uint8)]
        a.stage_commit_slot.argtypes = a.stage_wait_slot.argtypes = [u]
        a.stage_wait_slot.restype = ct.c_double
        self.assertGreaterEqual(a.stage_warm_residency(), 0)
        out = d.alloc(256 * 4)
        d.op("clear_counts", [out], [], (2, 1, 1), 128)
        for slot in (0, 1):
            d.view(out, (256,), np.uint32)[:] = 41
            self.assertEqual(a.stage_encode_slot(slot, 0, 1, None), 0)
            encoded = a.stage_warm_residency()
            self.assertEqual(a.stage_commit_slot(slot), 0)
            pending = a.stage_warm_residency()
            self.assertGreaterEqual(a.stage_wait_slot(slot), 0)
            self.assertEqual((encoded, pending), (-1, -1))
            self.assertFalse(d.read(out, (256,), np.uint32).any())
            d.view(out, (256,), np.uint32)[:] = 17
            self.assertGreaterEqual(a.stage_warm_residency(), 0)
            self.assertTrue((d.read(out, (256,), np.uint32) == 17).all())

    def test_dflash_ring_wraps_values_after_two_windows(self):
        d = self.d
        heads, width, rows = 2, 128, 5
        source = np.arange(rows * heads * width, dtype=np.uint16).reshape(rows, heads, width)
        zeros = np.zeros_like(source)
        cache = [d.alloc(heads * 2048 * width * 2) for _ in range(2)]
        buffers = [d.upload(zeros), d.upload(source), d.upload(zeros[0, 0]), *cache]
        d.op("dflash_k_norm_rope_append", buffers, [rows, 6142, 2048], (2, 8, 1), 32)
        d.run()
        result = d.read(cache[1], (heads, 2048, width), "uint16")
        np.testing.assert_array_equal(result[:, [2046, 2047, 0, 1, 2]], source.transpose(1, 0, 2))

    def test_draft_top16_matches_full_sort(self):
        d = self.d
        vocab, blocks = 248320, 64
        values = np.random.default_rng(101).normal(size=(4, vocab)).astype(np.float32)
        values[1].fill(-1)
        values[2, ::391] = 12  # tied cutoff spanning first-pass blocks
        values[3, -1] = np.nan
        bits = (values.view(np.uint32) >> 16).astype(np.uint16)
        actual = (bits.astype(np.uint32) << 16).view(np.float32)
        x = d.upload(bits)
        for k, suffix in ((16, "_16"), (64, "")):
            partial = [d.alloc(4 * blocks * n * 4) for n in (k, k, 1)]
            result = [d.alloc(4 * n * 4) for n in (k, k, 1)]
            d.op("vocab_topk_pass1" + suffix, [x, d.dummy, *partial],
                 [vocab, blocks, 0, 0], (blocks, 4, 1), 256)
            d.op("vocab_topk_pass2" + suffix, [*partial, *result],
                 [blocks, 0], (1, 4, 1), 256)
            d.run()
            ids = d.read(result[1], (4, k), "uint32")
            vals = d.read(result[0], (4, k), "float32")
            meta = d.read(result[2], (4,), "uint32")
            for row in range(3):
                expected = np.argsort(-actual[row], kind="stable")[:k]
                np.testing.assert_array_equal(ids[row, :k], expected)
                np.testing.assert_array_equal(vals[row, :k], actual[row, expected])
                self.assertEqual(meta[row], expected[0])
            self.assertEqual(meta[3], 0xFFFFFFFF)

    def test_short_attention_matches_bf16_reference(self):
        import mlx.core as mx

        d = self.d
        rng = np.random.default_rng(146)
        def bf(shape):
            value = rng.normal(size=shape).astype(np.float32)
            return (value.view(np.uint32) >> 16).astype(np.uint16)

        def array(bits):
            return mx.array(bits).view(mx.bfloat16)
        for rows, past in ((5, 0), (6, 8), (8, 0), (8, 24), (7, 33), (8, 119)):
            with self.subTest(rows=rows, past=past):
                total = rows + past
                q, k, v = bf((rows, 16, 256)), bf((2, total, 256)), bf((2, total, 256))
                gates = bf((rows, 16, 512))
                query, keys, values, gate = (d.upload(a) for a in (q, k, v, gates))
                output = d.alloc(rows * 16 * 256 * 2)
                probabilities = d.alloc(rows * 16 * 128 * 2)
                d.op("attention_bf16_probs", [query, keys, probabilities], [past, total], (16, rows, 1), 32)
                d.op("attention_bf16_value", [probabilities, values, gate, output],
                     [rows, total, total], (8, 16, 1), 32)
                d.run()
                query = mx.transpose(array(q), (1, 0, 2))[None]
                expected = mx.fast.scaled_dot_product_attention(
                    query, array(k)[None], array(v)[None], scale=0.0625, mask="causal"
                )
                expected = mx.transpose(expected[0], (1, 0, 2)) * mx.sigmoid(array(gates[:, :, 256:]))
                reference = np.asarray(expected.view(mx.uint16))
                assert_bf16_match(d.read(output, q.shape, np.uint16), reference)

    def test_short_attention_scores_follow_mlx_summation_order(self):
        import mlx.core as mx

        # Each key cancels large values at its own dimensions among ones (or
        # small values), so a score depends on which partial sums absorb them.
        # MLX's wide GEMV uses 32 lanes, or 16 from six rows above 64 keys.
        d = self.d
        rng = np.random.default_rng(7)
        bits = lambda a: (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)
        cases = [(style, rows, past) for style in ("ones", "mixed")
                 for rows, past in ((5, 100), (8, 40), (6, 59), (6, 100), (8, 119))]
        for style, rows, past in cases:
            with self.subTest(style=style, rows=rows, past=past):
                total = rows + past
                q = bits(np.full((rows, 16, 256), 16.0))
                small = [1] if style == "ones" else [0.25, 0.5, 0.75, 1]
                large = (2.0**24,) if style == "ones" else (2.0**24, 2.0**23)
                k = rng.choice(np.float32(small), (2, total, 256))
                for kv in range(2):
                    for pos in range(total):
                        for big in large:
                            a, b = rng.choice(256, 2, replace=False)
                            k[kv, pos, a], k[kv, pos, b] = big, -big
                k = bits(k)
                probabilities = d.alloc(rows * 16 * 128 * 2)
                d.op("attention_bf16_probs", [d.upload(q), d.upload(k), probabilities],
                     [past, total], (16, rows, 1), 32)
                d.run()
                query = mx.array(q).view(mx.bfloat16).transpose(1, 0, 2).reshape(1, 2, 8, rows, 256)
                keys = mx.array(k).view(mx.bfloat16)[None, :, None]
                scores = (mx.array(0.0625, dtype=mx.bfloat16) * query) @ keys.swapaxes(-1, -2)
                causal = mx.arange(past, total)[:, None] >= mx.arange(total)[None]
                scores = mx.where(causal, scores, mx.array(np.finfo(np.float32).min).astype(mx.bfloat16))
                expected = mx.softmax(scores, axis=-1, precise=True).reshape(16, rows, total)
                expected = np.asarray(expected.transpose(1, 0, 2).view(mx.uint16))
                actual = d.read(probabilities, (rows, 16, 128), np.uint16)[..., :total]
                np.testing.assert_array_equal(actual, expected)

    def test_router_logits_follow_mlx_row_plans(self):
        import mlx.core as mx

        # One row uses MLX's gemv; more use its wide GEMV, with 16 lanes from
        # six rows. Each order changes a few logits in ten thousand.
        d = self.d
        rng = np.random.default_rng(11)
        for rows in (1, 2, 5, 6, 8):
            with self.subTest(rows=rows):
                for _ in range(24):
                    x = mx.array(rng.standard_normal((rows, 2048))).astype(mx.bfloat16)
                    w = mx.array(rng.standard_normal((256, 2048)) * 0.03).astype(mx.bfloat16)
                    logits = d.alloc(rows * 256 * 2)
                    d.op("moe_router_vector", [d.upload(np.asarray(x.view(mx.uint16))),
                                               d.upload(np.asarray(w.view(mx.uint16))), logits],
                         [2048, 256], (256, rows, 1))
                    d.run()
                    expected = np.asarray((x @ w.T).view(mx.uint16))
                    np.testing.assert_array_equal(d.read(logits, (rows, 256), np.uint16), expected)

    def test_route_rows_preserves_ties_and_zero_probabilities(self):
        # BF16 scores for the chosen experts. A sole high logit at ID 0
        # leaves 255 experts tied at zero after the exponential underflows.
        d = self.d
        logits = np.zeros((3, 256), dtype=np.uint16)
        logits[1, 0] = 0x447A  # 1000
        tied = [0, 1, 2, 17, 31, 32, 63, 64, 127, 130, 211, 255]
        logits[2, tied] = 0x447A
        order = np.asarray([list(range(255, 247, -1)), [0, *range(255, 248, -1)],
                            tied[::-1][:8]], dtype=np.uint32)
        scores = np.full((3, 8), 0x3E00, dtype=np.uint16)  # 1/8
        scores[1] = [0x3F80, 0, 0, 0, 0, 0, 0, 0]
        for plan in (1, 2, 8, 2048):
            with self.subTest(plan=plan):
                ids, weights = d.alloc(order.nbytes), d.alloc(scores.nbytes)
                d.op("route_rows", [d.upload(logits), ids, weights], [plan], (3, 1, 1))
                d.run()
                expected = scores.copy()
                if plan > 8:
                    # Eight rounded BF16 additions of BF16(1/12) produce
                    # 0.6640625, so the normalized score rounds one step up.
                    expected[2] = 0x3E01
                indices = slice(None, None, -1 if plan > 8 else 1)
                np.testing.assert_array_equal(d.read(ids, order.shape, np.uint32), order[:, indices])
                np.testing.assert_array_equal(d.read(weights, scores.shape, np.uint16), expected[:, indices])

    def test_routing_weights_follow_mlx_softmax_for_several_rows(self):
        import mlx.core as mx

        # Two to eight rows take mx.softmax(precise=True) before pinned oMLX's
        # fused top-k renormalizes the descending top 8 in FP32. The plan reads
        # only the chunk's row count, so one launch scores many 8-row chunks;
        # the softmax order changes about one routing weight in 50,000.
        d = self.d
        rng = np.random.default_rng(12)
        for plan in (2, 8):
            rows = 131072
            logits = mx.array(rng.standard_normal((rows, 256)) * 2).astype(mx.bfloat16)
            ids, weights = d.alloc(rows * 8 * 4), d.alloc(rows * 8 * 2)
            d.op("route_rows", [d.upload(np.asarray(logits.view(mx.uint16))), ids, weights], [plan], (rows, 1, 1))
            d.run()
            probs = np.asarray(mx.softmax(logits, axis=-1, precise=True).astype(mx.float32))
            # Equal probabilities select the higher expert first.
            order = np.stack([np.lexsort((-np.arange(256), -p))[:8] for p in probs])
            chosen = np.take_along_axis(probs, order, -1)
            total = np.zeros(rows, np.float32)
            for j in range(8):
                total = (total + chosen[:, j]).astype(np.float32)
            expected = mx.array(chosen * (np.float32(1) / total)[:, None]).astype(mx.bfloat16)
            actual_ids = d.read(ids, (rows, 8), np.uint32)
            np.testing.assert_array_equal(actual_ids, order)
            np.testing.assert_array_equal(d.read(weights, (rows, 8), np.uint16),
                                          np.asarray(expected.view(mx.uint16)))

    def test_head_rows_follow_mlx_quantized_plans(self):
        import mlx.core as mx

        # Pinned MLX projects the Q6 head with affine_qmv_wide for 2 to 5 rows
        # and affine_qmv_nax for 6 to 16; each kernel reproduces one row.
        d = self.d
        rng = np.random.default_rng(13)
        tokens = 2048
        weight = mx.array(rng.standard_normal((tokens, 2048)) * 0.05).astype(mx.bfloat16)
        codes, scales, biases = mx.quantize(weight, group_size=64, bits=6)
        head = [d.upload(np.asarray(codes).view(np.uint8)),
                d.upload(np.asarray(scales.view(mx.uint16))), d.upload(np.asarray(biases.view(mx.uint16)))]
        for rows, kernel, groups, width in ((2, "wide", tokens // 8, 64), (5, "wide", tokens // 8, 64),
                                            (6, "nax", tokens // 32, 256), (16, "nax", tokens // 32, 256)):
            with self.subTest(rows=rows):
                x = mx.array(rng.standard_normal((rows, 2048))).astype(mx.bfloat16)
                expected = np.asarray(mx.quantized_matmul(x, codes, scales, biases, transpose=True,
                                                          group_size=64, bits=6).view(mx.uint16))
                hidden = d.upload(np.asarray(x.view(mx.uint16)))
                for row in (0, rows - 1):
                    out = d.alloc(tokens * 2)
                    d.op(f"vocab_project_q6_{kernel}", [hidden, *head, out], [row, tokens], (groups, 1, 1), width)
                    d.run()
                    if kernel == "nax" or METALLIB.name == "stages-linear.metallib":
                        assert_bf16_match(d.read(out, (tokens,), np.uint16), expected[row])
                    else:
                        np.testing.assert_array_equal(d.read(out, (tokens,), np.uint16), expected[row])

    def test_recurrent_checkpoints_match_each_single_row_state(self):
        d = self.d
        rng = np.random.default_rng(38492)

        def bf(shape):
            value = (rng.standard_normal(shape) * .1).astype(np.float32)
            return (value.view(np.uint32) >> 16).astype(np.uint16)

        for rows in (1, 2, 4, 8):
            with self.subTest(rows=rows):
                q, prior, weights = bf((rows, 8192)), bf((3, 8192)), bf((8192, 4))
                state = (rng.standard_normal((32, 128, 128)) * .02).astype(np.float32)
                gates = np.tile(np.array([.98, .3], np.float32), (rows, 32, 1))
                qh, ph, wh, sh, gh = (d.upload(x) for x in (q, prior, weights, state, gates))
                conv, end = d.alloc(rows * 8192 * 2), d.alloc(3 * 8192 * 2)
                conv_snapshots = d.alloc(rows * 3 * 8192 * 2)
                out, state_end = d.alloc(rows * 4096 * 2), d.alloc(state.nbytes)
                snapshots = d.alloc(rows * state.nbytes)
                d.flat("causal_conv_checkpoints", [qh, ph, wh, conv, end, conv_snapshots], rows * 8192, rows)
                d.op("delta_scan_checkpoints", [qh, gh, sh, state_end, out, snapshots],
                     [rows], (128, 32, 1))
                old_conv, old_state, reference = ph, sh, []
                for row in range(rows):
                    qrow, grow = d.upload(q[row:row + 1]), d.upload(gates[row:row + 1])
                    one_conv, next_conv = d.alloc(8192 * 2), d.alloc(3 * 8192 * 2)
                    one_out, next_state = d.alloc(4096 * 2), d.alloc(state.nbytes)
                    d.flat("causal_conv", [qrow, old_conv, wh, one_conv, next_conv], 8192, 1)
                    d.op("delta_scan", [qrow, grow, old_state, next_state, one_out], [1], (128, 32, 1))
                    reference.append((next_conv, next_state, one_out))
                    old_conv, old_state = next_conv, next_state
                d.run()
                actual_conv = d.read(conv_snapshots, (rows, 3, 8192), np.uint16)
                actual_state = d.read(snapshots, (rows, 32, 128, 128), np.float32)
                actual_out = d.read(out, (rows, 4096), np.uint16)
                for row, (conv_ref, state_ref, out_ref) in enumerate(reference):
                    np.testing.assert_array_equal(actual_conv[row], d.read(conv_ref, (3, 8192), np.uint16))
                    np.testing.assert_array_equal(actual_state[row], d.read(state_ref, (32, 128, 128), np.float32))
                    np.testing.assert_array_equal(actual_out[row], d.read(out_ref, (4096,), np.uint16))

    def test_fused_convolution_preserves_every_checkpoint(self):
        d = self.d
        rng = np.random.default_rng(1710)

        def inputs(shape):
            values = rng.standard_normal(shape, dtype=np.float32) * .1
            return d.upload(truncated_bf16(values))

        for rows in (3, 4):
            with self.subTest(rows=rows):
                args = [inputs((rows, 8192)), inputs((3, 8192)), inputs((8192, 4))]
                sizes = [rows * 8192, 3 * 8192, rows * 3 * 8192]
                want, got = ([d.alloc(n * 2) for n in sizes] for _ in range(2))
                d.flat("causal_conv_checkpoints", [*args, *want], rows * 8192, rows)
                d.op("delta_qk", [want[0]], [], (32, rows, 1))
                d.op("causal_conv_qk", [*args, *got], [rows, 1], (64, 1, 1))
                d.run()
                for actual, expected, n in zip(got, want, sizes):
                    np.testing.assert_array_equal(d.read(actual, (n,), np.uint16),
                                                  d.read(expected, (n,), np.uint16))

    def test_deferred_scan_preserves_anchor_and_next_state(self):
        d = self.d
        rng = np.random.default_rng(797)
        shape = (32, 128, 128)

        def inputs(rows):
            values = rng.standard_normal((rows, 8192), dtype=np.float32) * .05
            gates = rng.uniform([.7, .1], [1., .9], size=(rows, 32, 2)).astype(np.float32)
            return [d.upload(truncated_bf16(values)), d.upload(gates)]

        prior = inputs(7)
        for rows in (3, 4):
            current = inputs(rows)
            for replay in (0, 1, 2, 7):
                with self.subTest(rows=rows, replay=replay):
                    state = rng.standard_normal(shape, dtype=np.float32) * .02
                    anchor = d.upload(state)
                    if replay:
                        seed, anchor = anchor, d.alloc(state.nbytes)
                        d.op("delta_scan", [*prior, seed, anchor, d.alloc(replay * 4096 * 2)],
                             [replay], (128, 32, 1))
                    end, ref = d.alloc(state.nbytes), d.alloc(rows * 4096 * 2)
                    d.op("delta_scan", [*current, anchor, end, ref], [rows], (128, 32, 1))
                    # A rejection leaves the old anchor in the alternate bank.
                    cur, alt = d.upload(state), d.alloc(state.nbytes)
                    if replay:
                        cur, alt = alt, cur
                    out = d.alloc(rows * 4096 * 2)
                    d.op("delta_scan_deferred", [*prior, *current, cur, alt, out],
                         [rows, replay], (128, 32, 1))
                    d.run()
                    for got, want in ((cur, anchor), (alt, end)):
                        np.testing.assert_array_equal(d.read(got, shape, np.uint32),
                                                      d.read(want, shape, np.uint32))
                    np.testing.assert_array_equal(d.read(out, (rows, 4096), np.uint16),
                                                  d.read(ref, (rows, 4096), np.uint16))

    def test_short_projections_match_reference(self):
        d = self.d
        rng = np.random.default_rng(125)
        for k, n in ((512, 16), (2048, 512), (4096, 2048)):
            x = rng.normal(size=(3, k)).astype(np.float32)
            inputs = d.upload((x.view(np.uint32) >> 16).astype(np.uint16))
            for bits in (4, 8):
                codes = d.upload(rng.integers(0, 2**32, (n, k * bits // 32), dtype=np.uint32))
                scales = d.upload(((rng.normal(size=(n, k // 64)).astype(np.float32) * 0.01).view(np.uint32) >> 16).astype(np.uint16))
                biases = d.upload(((rng.normal(size=(n, k // 64)).astype(np.float32) * 0.01).view(np.uint32) >> 16).astype(np.uint16))
                old = d.alloc(3 * n * 2)
                d.op("affine_vector_three", [inputs, codes, scales, biases, old], [k, n, bits, 64], (n, 1, 1), 32)
                if bits == 8:
                    split = d.alloc(n * 2)
                    d.op("affine_split_q8", [inputs, codes, scales, biases, split],
                         [k, n, bits, 64], (n, 1, 1), 128)
                pair = d.alloc(2 * n * 2)
                ref = d.alloc(2 * n * 2)
                d.op("affine_vector", [inputs, codes, scales, biases, ref, d.dummy, d.dummy],
                     [k, n, bits, 64, 0], (n, 2, 1), 32)
                d.op(f"affine_vector_n_2_q{bits}_r2", [inputs, codes, scales, biases, pair],
                     [k, n, bits, 64], (n // 4, 1, 1), 64)
                new = {}
                for per in (1, 2, 4):
                    new[per] = d.alloc(3 * n * 2)
                    d.op(f"affine_vector_three_q{bits}_r{per}", [inputs, codes, scales, biases, new[per]],
                         [k, n, bits, 64], (n // (2 * per), 1, 1), 64)
                d.run()
                if bits == 8:
                    np.testing.assert_array_equal(d.read(split, (n,), np.uint16), d.read(ref, (n,), np.uint16))
                np.testing.assert_array_equal(d.read(pair, (2, n), np.uint16), d.read(ref, (2, n), np.uint16))
                for per, out in new.items():
                    np.testing.assert_array_equal(d.read(out, (3, n), np.uint16), d.read(old, (3, n), np.uint16))

    def test_n_rows_kernels_match_affine_vector_n(self):
        d = self.d
        rng = np.random.default_rng(126)
        for k, n in ((512, 16), (4096, 2048)):
            for rows in range(4, 9):
                x = rng.normal(size=(rows, k)).astype(np.float32)
                inputs = d.upload((x.view(np.uint32) >> 16).astype(np.uint16))
                for bits in (4, 8):
                    codes = d.upload(rng.integers(0, 2**32, (n, k * bits // 32), dtype=np.uint32))
                    scales = d.upload(((rng.normal(size=(n, k // 64)).astype(np.float32) * 0.01).view(np.uint32) >> 16).astype(np.uint16))
                    biases = d.upload(((rng.normal(size=(n, k // 64)).astype(np.float32) * 0.01).view(np.uint32) >> 16).astype(np.uint16))
                    old, new = d.alloc(rows * n * 2), d.alloc(rows * n * 2)
                    d.op("affine_vector_four" if rows == 4 else f"affine_vector_n_{rows}", [inputs, codes, scales, biases, old],
                         [k, n, bits, 64], (n, 1, 1), 32)
                    d.op(("affine_vector_four" if rows == 4 else f"affine_vector_n_{rows}") + f"_q{bits}_r2", [inputs, codes, scales, biases, new],
                         [k, n, bits, 64], (n // 4, 1, 1), 64)
                    d.run()
                    np.testing.assert_array_equal(d.read(new, (rows, n), np.uint16), d.read(old, (rows, n), np.uint16))

    def test_narrow_q8_file_projections(self):
        # Match the gate, index, key/value, Z, QKV, PLE and output shapes. Weights
        # in the 35B checkpoint can start 7 or 13 bytes into a 16-byte block.
        d = self.d
        rng = np.random.default_rng(873)

        def mapped(values, offset):
            buf = d.upload(np.concatenate((np.zeros(offset, np.uint8), values.ravel().view(np.uint8))))
            d.seal(buf)
            return d.mapped_slice(buf, offset, values.nbytes)

        checks = []
        for k, n in ((2048, 32), (2048, 128), (2048, 512), (2048, 640),
                     (2048, 2048), (2048, 4096), (2048, 8192), (4096, 2048)):
            x = d.upload(truncated_bf16(rng.standard_normal((4, k), dtype=np.float32)))
            codes = rng.integers(256, size=(n, k), dtype=np.uint8)
            scale = truncated_bf16(rng.uniform(.001, .01, (n, k // 64)))
            bias = truncated_bf16(rng.uniform(-1., 0., (n, k // 64)))
            ref = d.alloc(4 * n * 2)
            d.op("affine_vector", [x, d.upload(codes), d.upload(scale), d.upload(bias),
                                   ref, d.dummy, d.dummy], [k, n, 8, 64, 0], (n, 4, 1))
            weights = [mapped(codes, 13), mapped(scale, 7), mapped(bias, 5)]
            for rows, name in ((3, "three"), (4, "four")):
                out = d.upload(np.full((rows + 1, n), 0x7fc1, np.uint16))
                d.op(f"affine_vector_{name}_q8_r2", [x, *weights, out], [k, n, 8, 64],
                     (n // 4, 1, 1), 64)
                checks.append((k, n, rows, ref, out))
        d.run()
        for k, n, rows, ref, out in checks:
            with self.subTest(k=k, n=n, rows=rows):
                actual = d.read(out, (rows + 1, n), np.uint16)
                expected = d.read(ref, (4, n), np.uint16)
                np.testing.assert_array_equal(actual[:rows], expected[:rows])
                np.testing.assert_array_equal(actual[rows], 0x7fc1)

    def test_batched_affine_matches_single_row_arithmetic(self):
        d = self.d
        rng = np.random.default_rng(124)
        k, n = 512, 16
        for rows, kernel in ((3, "affine_vector_three"), (4, "affine_vector_four")):
            x = rng.normal(size=(rows, k)).astype(np.float32)
            inputs = d.upload((x.view(np.uint32) >> 16).astype(np.uint16))
            for bits in (4, 8):
                codes = d.upload(rng.integers(0, 2**32, (n, k * bits // 32), dtype=np.uint32))
                scales = d.upload(np.full((n, k // 64), 0x3c00, dtype=np.uint16))
                biases = d.upload(np.full((n, k // 64), 0xbc00, dtype=np.uint16))
                old, new = d.alloc(rows * n * 2), d.alloc(rows * n * 2)
                d.op("affine_vector", [inputs, codes, scales, biases, old, d.dummy, d.dummy],
                     [k, n, bits, 64, 0], (n, rows, 1), 32)
                d.op(kernel, [inputs, codes, scales, biases, new],
                     [k, n, bits, 64], (n, 1, 1), 32)
                d.run()
                np.testing.assert_array_equal(d.read(old, (rows, n), np.uint16),
                                              d.read(new, (rows, n), np.uint16))

    def test_short_shared_down_matches_mlx_dispatch(self):
        import mlx.core as mx

        d = self.d
        mx.random.seed(284)
        weights = mx.random.normal((2048, 512)).astype(mx.bfloat16)
        quant = mx.quantize(weights, group_size=128, bits=8)
        names = ("weight", "scales", "biases")
        tensors = {f"shared_expert.down_proj.{name}": np.asarray(
            value if name == "weight" else value.view(mx.uint16)
        ) for name, value in zip(names, quant, strict=True)}
        for rows in (6, 7, 8):
            with self.subTest(rows=rows):
                x = mx.random.normal((32, 512)).astype(mx.bfloat16)
                stage = Stage.__new__(Stage)
                stage.d, stage.name, stage.rows, stage.padded = d, "mlp", rows, 32
                stage.weight_tensor = tensors.__getitem__
                handle = d.upload(np.asarray(x.view(mx.uint16)))
                begin = d.count()
                output = stage.linear(handle, "shared_expert.down_proj", 512)
                end = d.count()
                d.run_range(begin, end, d.plan(begin, end))
                expected = mx.quantized_matmul(x[:rows], *quant, transpose=True,
                                               group_size=128, bits=8)
                assert_bf16_match(
                    d.read(output, (32, 2048), np.uint16)[:rows],
                    np.asarray(expected.view(mx.uint16)),
                )

    def test_grouped_hyper_connection_down_matches_original(self):
        d = self.d
        rng = np.random.default_rng(984)
        rows, columns = 8, 256
        values = rng.normal(size=(rows, 8192)).astype(np.float32)
        inputs = d.upload((values.view(np.uint32) >> 16).astype(np.uint16))
        codes = d.upload(rng.integers(0, 256, (columns, 8192), dtype=np.uint8))
        scales = d.upload(np.full((columns, 128), 0x3c00, dtype=np.uint16))
        biases = d.upload(np.full((columns, 128), 0xbc00, dtype=np.uint16))
        original, grouped = d.alloc(rows * columns * 4), d.alloc(rows * columns * 4)
        args = [8192, columns, 64]
        d.op("hc_window_linear8", [inputs, codes, scales, biases, original],
             args, (columns, rows, 1), 128)
        d.op("hc_window_down8_grouped", [inputs, codes, scales, biases, grouped],
             args, (columns // 4, rows, 1), 512)
        d.run()
        np.testing.assert_array_equal(d.read(original, (rows, columns), np.float32),
                                      d.read(grouped, (rows, columns), np.float32))

    def test_grouped_hyper_connection_up_matches_original(self):
        d = self.d
        rng = np.random.default_rng(97)
        rows, columns = 8, 131
        floats = rng.normal(size=(rows, 256)).astype(np.float32)
        inputs = d.upload((floats.view(np.uint32) >> 16).astype(np.uint16))
        codes = d.upload(rng.integers(0, 256, (columns, 256), dtype=np.uint8))
        scales = d.upload(np.full((columns, 4), 0x3c00, dtype=np.uint16))
        biases = d.upload(np.full((columns, 4), 0xbc00, dtype=np.uint16))
        original, grouped = d.alloc(rows * columns * 4), d.alloc(rows * columns * 4)
        args = [256, columns, 64]
        d.op("hc_window_linear8", [inputs, codes, scales, biases, original],
             args, (columns, rows, 1), 32)
        d.op("hc_window_up8", [inputs, codes, scales, biases, grouped],
             args, ((columns + 3) // 4, rows, 1), 128)
        d.run()
        np.testing.assert_array_equal(d.read(original, (rows, columns), np.float32),
                                      d.read(grouped, (rows, columns), np.float32))

    def test_file_mapping_slices_keep_cpu_and_gpu_offsets(self):
        import os
        from tempfile import TemporaryFile
        from bench_loader import native_touch

        d = self.d
        page = os.sysconf("SC_PAGESIZE")
        payload = np.arange(page + 904, dtype=np.uint8)
        with TemporaryFile() as file:
            file.write(payload.tobytes())
            file.flush()
            fd = file.fileno()
            backing = d.map_file(fd, page - 45, 949)
            first = d.mapped_slice(backing, 37, 912)
            last = d.mapped_slice(first, 5, 907)
            self.assertEqual(d.mapped_slice(last, 0, 907), last)
            with self.assertRaises(ValueError):
                d.mapped_slice(first, 909, 4)
            with self.assertRaises(OSError):
                d.map_file(fd, len(payload) - 1, 2)
            self.assertNotEqual(d.api.stage_read_file(last, fd, 0, 1), 0)
        # Closing the descriptor leaves the mapping valid through GPU completion.
        view = d.view(last, (907,), "uint8")
        np.testing.assert_array_equal(view, payload[page - 3:])
        with self.assertRaises(ValueError):
            view.setflags(write=True)
        self.assertIsNone(d.api.stage_data(last))
        with self.assertRaisesRegex(ValueError, "read-only"):
            d.flat("clear_counts", [last], 1)
        actual = native_touch(d, last, len(view))
        reference = native_touch(d, d.upload(payload[page - 3:]), len(view))
        d.run()
        np.testing.assert_array_equal(d.read(actual, (2,), "uint32"), d.read(reference, (2,), "uint32"))

    def test_paired_delta_gates_keep_each_32_column_projection_order(self):
        import mlx.core as mx

        rows, k, n = 512, 2048, 32
        rng = np.random.default_rng(20)
        x = mx.array(rng.normal(size=(rows, k)).astype(np.float32)).astype(mx.bfloat16)
        weights = mx.array(rng.normal(size=(2 * n, k)).astype(np.float32)).astype(mx.bfloat16)
        codes, scales, biases = mx.quantize(weights, group_size=64, bits=8)
        expected = mx.concatenate([
            mx.quantized_matmul(x, codes[i:i+n], scales=scales[i:i+n],
                                biases=biases[i:i+n], transpose=True, group_size=64, bits=8)
            for i in (0, n)
        ], axis=-1)
        class GateProjections(Stage):
            def weight_tensor(self, name):
                return self.weights[name]

            def delta(self):
                self.result = self.linear(self.x, "in_proj_a", k, paired="in_proj_b")

        packed = {}
        for i, name in enumerate(("in_proj_a", "in_proj_b")):
            for suffix, values in (("weight", codes), ("scales", scales), ("biases", biases)):
                part = values[i * n:(i + 1) * n]
                packed[f"{name}.{suffix}"] = np.asarray(
                    part.view(mx.uint16) if part.dtype == mx.bfloat16 else part
                )
        stage = GateProjections(self.d, packed, 0, "linear_attn", {"input": x[None]}, 0)
        reference = np.asarray(expected.view(mx.uint16))
        partial, = [buffers[-1] for kernel, buffers in self.d.graph
                    if kernel == "delta_gate_partials"]
        shape = (self.d.sizes[partial] // 4,)
        # Rare changes in a single tile can vanish in the final BF16 rounding.
        # Check the partial sums across dispatches as well as the MLX result.
        for run in range(32):
            self.d.view(partial, shape, "uint32").fill(0x7fc00000)
            self.d.view(stage.result, reference.shape, "uint16").fill(0xffff)
            self.d.run()
            actual = self.d.view(stage.result, reference.shape, "uint16")
            np.testing.assert_array_equal(actual, reference, err_msg=f"gates, run {run}")
            sums = self.d.view(partial, shape, "uint32")
            if run == 0:
                self.assertTrue(np.isfinite(sums.view(np.float32)).all())
                first = sums.copy()
            else:
                np.testing.assert_array_equal(sums, first, err_msg=f"partials, run {run}")

    def test_stage_router_signature(self):
        # Qwen4 reads logits and writes the four routing outputs.
        self.assertEqual(kernel_signatures()["route"], (5, frozenset({1, 2, 3, 4})))

    def test_barrier_plan_follows_buffer_hazards(self):
        sig = kernel_signatures()
        self.assertEqual(sig["affine_staged_q4"], (7, frozenset({4})))
        self.assertEqual(sig["delta_qk"], (1, frozenset({0})))
        ops = [
            ("hc_low", (1, 2)),  # reads 1, writes 2
            ("hc_low", (1, 3)),  # independent of the first
            ("hc_low", (2, 4)),  # reads 2: needs the first
            ("hc_low", (5, 1)),  # writes 1, read before the last barrier
            ("hc_low", (6, 7)),
            ("no_such_kernel", (8,)),  # unknown: barrier before
            ("hc_low", (9, 10)),
            ("hc_low", (8, 11)),  # touches the unknown kernel's buffer
        ]
        self.assertEqual(
            barrier_plan(ops, sig),
            [False, False, True, False, False, True, False, True],
        )
        # Slot counts that disagree with the signature keep every barrier.
        self.assertEqual(barrier_plan([("hc_low", (1,)), ("hc_low", (2,))], sig), [False, True])

    def test_hazard_barriers_match_full_barriers(self):
        # Two independent elementwise ops share no barrier; the third reads
        # the first one's output and keeps one. Each op is deterministic.
        d = self.d
        n = 1 << 16
        rng = np.random.default_rng(3)
        bits = lambda: (rng.standard_normal(n, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
        x1, x2 = d.upload(bits()), d.upload(bits())
        y1, y2, z = d.alloc(n * 2), d.alloc(n * 2), d.alloc(n * 2)
        d.flat("hc_low", [x1, y1], n, n)
        d.flat("hc_low", [x2, y2], n, n)
        d.flat("hc_low", [y1, z], n, n)
        self.assertEqual(d.plan(), [False, False, True])
        outputs = lambda: [d.read(b, (n,), "uint16") for b in (y1, y2, z)]
        d.run_range(0, d.count())
        expected = outputs()
        self.assertTrue(all(np.any(e) for e in expected))
        for b in (y1, y2, z):
            d.view(b, (n,), "uint16")[:] = 0
        d.run()
        for actual, e in zip(outputs(), expected):
            np.testing.assert_array_equal(actual, e)

    def test_routed_q4_matches_separate_projections(self):
        # Include two permutations of the same experts and one disjoint
        # row in the three-row case. Also cover the wider copy batches.
        rng = np.random.default_rng(917)
        d = self.d
        routes = [rng.permutation(8), rng.permutation(8), np.arange(8, 16), np.arange(8)]
        routes.extend(rng.permutation(16)[:8] for _ in range(4))
        rows = len(routes)
        ids = d.upload(np.array(routes, np.uint32))

        def unaligned(data):
            # Tensor data in a safetensors file may start at an odd byte.
            raw = d.upload(np.r_[np.uint8(0), data.ravel().view(np.uint8)])
            d.seal(raw)
            return d.mapped_slice(raw, 1, data.nbytes)

        def matrix():
            count = 16 * 512 * 2048
            return [unaligned(rng.integers(256, size=count // 2, dtype=np.uint8)),
                    unaligned(truncated_bf16(rng.uniform(.001, .01, count // 64))),
                    unaligned(truncated_bf16(rng.uniform(-.075, 0, count // 64)))]

        gate, up, down = matrix(), matrix(), matrix()
        x = d.upload(truncated_bf16(rng.standard_normal((rows, 2048))))
        weights = d.upload(truncated_bf16(rng.uniform(.01, .2, (rows, 8))))
        # A zero gate logit halves the general kernel's ninth expert. Supply
        # the equivalent nonzero shared result directly to the fused kernels.
        values = np.zeros((rows, 9, 2048), np.uint16)
        contribution = rng.standard_normal((rows, 2048), dtype=np.float32)
        values[:, 8] = truncated_bf16(2 * contribution)
        shared = d.upload(truncated_bf16(contribution))
        separate = d.alloc(rows * 9 * 512 * 2)
        values = d.upload(values)
        logits = d.upload(np.zeros(rows, np.uint16))
        reference = d.alloc(rows * 2048 * 2)
        d.op("moe_one_glu", [x, *gate, *up, *gate, *up, ids, separate], [], (128, 8, rows), 128)
        d.op("moe_one_down", [separate, *down, *down, ids, values], [], (512, 8, rows), 128)
        d.op("moe_one_combine", [values, weights, logits, reference], [rows], (16 * rows, 1, 1), 128)

        checks = []
        for count in range(1, rows + 1):
            hidden = d.alloc(count * 8 * 512 * 2)
            d.op("moe_routed_glu", [x, *gate, *up, ids, hidden], [], (128, 8, count), 128)
            parallel = "parallel_r3" if count == 3 else "parallel"
            for kind, columns, threads in (("combine", 512, 128), (parallel, 1024, 256)):
                output = d.upload(np.full((count + 1, 2048), 0x7fc1, np.uint16))
                d.op("moe_routed_down_" + kind, [hidden, *down, ids, weights, shared, output],
                     [], (columns, count, 1), threads)
                checks.append((count, kind, hidden, output))
        d.run()
        expected = d.read(reference, (rows, 2048), np.uint16)
        expected_hidden = d.read(separate, (rows, 9, 512), np.uint16)[:, :8]
        self.assertTrue(expected.any())
        for count, kind, hidden, output in checks:
            with self.subTest(rows=count, kind=kind):
                np.testing.assert_array_equal(d.read(hidden, (count, 8, 512), np.uint16),
                                              expected_hidden[:count])
                actual = d.read(output, (count + 1, 2048), np.uint16)
                np.testing.assert_array_equal(actual[:count], expected[:count])
                np.testing.assert_array_equal(actual[count], 0x7fc1)

    def test_parallel_expert_rank_order(self):
        # At 256, adding a quarter rounds away in BF16. Only the middle
        # row keeps it. Adjacent columns have different dot products.
        d = self.d
        x = np.zeros((3, 8, 512), np.float32)
        x[:, :3, 0] = [[256, .25, -256], [256, -256, .25], [-256, .25, 256]]
        codes = np.zeros((8, 2048, 64), np.uint32)
        codes[:, :, 0] = np.tile([1, 2], 1024)
        scales = np.ones((8, 2048, 8), np.float32)
        ids = np.tile(np.arange(8, dtype=np.uint32), (3, 1))
        weights = np.full((3, 8), .125, np.float32)
        shared = np.full((3, 2048), 1 / 64, np.float32)
        output = d.alloc(shared.nbytes // 2)
        buffers = [d.upload(truncated_bf16(x)), d.upload(codes), d.upload(truncated_bf16(scales)),
                   d.upload(np.zeros(scales.shape, np.uint16)), d.upload(ids),
                   d.upload(truncated_bf16(weights)), d.upload(truncated_bf16(shared)), output]
        d.op("moe_routed_down_parallel_r3", buffers, [], (1024, 3, 1), 256)
        d.run()
        expected = shared.copy()
        expected[1] += codes[0, :, 0] / 32
        np.testing.assert_array_equal(d.read(output, expected.shape, np.uint16), truncated_bf16(expected))

    def test_expert_ties_and_inverse_scatter(self):
        d = self.d
        # Every one of these rows has exactly tied logits. Each selected expert
        # owns three logical records, padded to its own full 32-row tile.
        rows = 3
        logits = d.upload(np.zeros((rows, 256), np.uint16))
        ids, ordinal, inverse = [d.alloc(rows * 8 * 4) for _ in range(3)]
        prob = d.alloc(rows * 8 * 2)
        counts, base = d.alloc(1024), d.alloc(1024)
        owner, used = d.alloc(1024), d.alloc(4)
        src_bits = np.arange(rows * 2048, dtype=np.uint16).reshape(rows, 2048)
        src = d.upload(src_bits)
        packed = d.alloc(256 * 2048 * 2)
        d.flat("clear_counts", [counts], 256)
        d.op("route", [logits, ids, prob, ordinal, counts], [rows], (rows, 1, 1))
        runs = d.alloc(1024)
        d.op("expert_offsets32_parallel", [counts, base, owner, used, runs], [], (1, 1, 1), 256)
        d.op(
            "pack_tokens",
            [src, ids, ordinal, base, packed, inverse],
            [],
            (rows * 8, 1, 1),
        )
        for _ in range(2):
            d.run()
            chosen = d.read(ids, (rows, 8), "uint32")
            np.testing.assert_array_equal(
                chosen, np.tile(np.arange(255, 247, -1), (rows, 1))
            )
            mapping = d.read(inverse, (rows, 8), "uint32")
            self.assertEqual(np.unique(mapping).size, 24)
            self.assertEqual(d.read(used, (1,), "uint32")[0], 256)
            np.testing.assert_array_equal(
                d.read(runs, (9,), "uint32"),
                [8, *(np.arange(8) | (1 << 24) | (((32 - rows) >> 3) << 28))],
            )
            recovered = d.read(packed, (256, 2048), "uint16")[mapping]
            np.testing.assert_array_equal(
                recovered, np.repeat(src_bits[:, None, :], 8, axis=1)
            )

    def test_ranges_and_barrier_masks(self):
        d = self.d
        rows = 3
        logits = d.upload(np.zeros((rows, 256), np.uint16))
        ids, ordinal = d.alloc(rows * 8 * 4), d.alloc(rows * 8 * 4)
        prob, counts = d.alloc(rows * 8 * 2), d.alloc(1024)
        d.flat("clear_counts", [counts], 256)
        d.op("route", [logits, ids, prob, ordinal, counts], [rows], (rows, 1, 1))
        self.assertEqual(d.count(), 2)
        with self.assertRaises(ValueError):
            d.run_range(0, 2, [True])
        # A split run and a fully barriered masked run match the default run.
        d.run_range(0, 1)
        d.run_range(1, 2)
        split = d.read(ids, (rows, 8), "uint32")
        d.run_range(0, 2, [True, True])
        np.testing.assert_array_equal(d.read(ids, (rows, 8), "uint32"), split)
        np.testing.assert_array_equal(
            split, np.tile(np.arange(255, 247, -1), (rows, 1))
        )

    def test_expert_offsets_parallel(self):
        d = self.d
        rng = np.random.default_rng(418)
        # Include the last lane of one SIMD group and the first of the next.
        edge = np.zeros(256, np.uint32)
        edge[[0, 30, 31, 32, 33, 127, 128, 254, 255]] = [1, 16, 17, 32, 33, 63, 64, 65, 127]
        skew = np.zeros_like(edge)
        skew[248:] = 2048
        flat = rng.multinomial(2048 * 8, [1 / 256] * 256).astype(np.uint32)
        for size in (16, 32):
            for counts in (np.zeros_like(edge), edge, skew, flat):
                tiles = (counts + size - 1) // size
                bases = np.cumsum(np.r_[0, tiles[:-1]], dtype=np.uint32)
                owner = np.repeat(np.arange(256), tiles)
                runs = []
                for start, length, cnt in zip(bases.tolist(), tiles.tolist(), counts.tolist()):
                    for j in range(0, length, 64 // size):
                        ntiles = min(64 // size, length - j)
                        run_rows = min(ntiles * size, cnt - j * size)
                        trim8 = (ntiles * size - run_rows) >> 3
                        runs.append((start + j) | (ntiles << 24) | (trim8 << 28))
                expected = [bases * size, owner, [len(owner) * size], [len(runs), *runs]]
                # A trailing sentinel also catches past-the-end writes for
                # the empty final expert and the all-empty dispatch.
                refs = [np.array([*a, 0xDEADBEEF], np.uint32) for a in expected]
                buffers = [d.upload(np.full_like(a, 0xDEADBEEF)) for a in refs]
                begin = d.count()
                d.op(f"expert_offsets{size}_parallel", [d.upload(counts), *buffers],
                     [], (1, 1, 1), 256)
                d.run_range(begin, d.count())
                for handle, ref in zip(buffers, refs):
                    np.testing.assert_array_equal(d.read(handle, ref.shape, "uint32"), ref)

    def test_expert_runs_split_three_tiles(self):
        d = self.d
        # Sixty-five tied rows give each selected expert three tiles: one run
        # of two and a single remainder.
        rows = 65
        logits = d.upload(np.zeros((rows, 256), np.uint16))
        ids, ordinal = d.alloc(rows * 8 * 4), d.alloc(rows * 8 * 4)
        prob = d.alloc(rows * 8 * 2)
        counts, base = d.alloc(1024), d.alloc(1024)
        owner, used, runs = d.alloc(1024), d.alloc(4), d.alloc(1024)
        d.flat("clear_counts", [counts], 256)
        d.op("route", [logits, ids, prob, ordinal, counts], [rows], (rows, 1, 1))
        d.op("expert_offsets32_parallel", [counts, base, owner, used, runs], [], (1, 1, 1), 256)
        d.run()
        self.assertEqual(d.read(used, (1,), "uint32")[0], 8 * 96)
        first = 3 * np.arange(8)
        expected = np.stack([first | 2 << 24, first + 2 | 1 << 24 | 3 << 28], axis=1)
        np.testing.assert_array_equal(
            d.read(runs, (17,), "uint32"), [16, *expected.ravel()]
        )
        np.testing.assert_array_equal(
            d.read(owner, (24,), "uint32"), np.repeat(np.arange(248, 256), 3)
        )
        # A 16-row tail after 64 rows keeps four full tiles and one trailing
        # tile in distinct runs; all following experts move to new bases.
        begin = d.count()
        d.op("expert_offsets16_parallel", [counts, base, owner, used, runs], [], (1, 1, 1), 256)
        d.run_range(begin, d.count())
        self.assertEqual(d.read(used, (1,), "uint32")[0], 8 * 80)
        first = 5 * np.arange(8)
        expected = np.stack([first | 4 << 24, first + 4 | 1 << 24 | 1 << 28], axis=1)
        np.testing.assert_array_equal(
            d.read(runs, (17,), "uint32"), [16, *expected.ravel()]
        )
        np.testing.assert_array_equal(
            d.read(owner, (40,), "uint32"), np.repeat(np.arange(248, 256), 5)
        )

    def test_sparse_prefill_nvfp4_values(self):
        # Every key has the same score and every token stores the same
        # vector. The causal weighted mean must recover that vector, then
        # the zero gate halves it. Cover all 256 pairs of E2M1 nibbles.
        d, rows = self.d, 32
        pairs = np.random.default_rng(231).permutation(256).astype(np.uint8).reshape(2, 128)
        scales = np.tile(np.array([0.25, 0.5, 1, 2], np.float16), (2, 4))
        values = np.zeros((2, rows, 160), np.uint8)
        values[:, :, :128] = pairs[:, None, :]
        values[:, :, 128:] = scales.view(np.uint8)[:, None, :]
        query = d.upload(np.zeros((rows, 16, 256), np.uint16))
        gate = d.upload(np.zeros((rows, 16, 512), np.uint16))
        selected = d.upload(np.tile(np.arange(512, dtype=np.uint32), (rows, 1)))
        keys = d.upload(np.zeros_like(values))
        out = d.alloc(rows * 4096 * 2)
        d.op("attention_selected_fast_q4", [query, keys, d.upload(values), selected, gate, out],
             [0, rows, rows], (rows, 2, 1), 64)
        d.run()
        bits = d.read(out, (rows, 2, 8, 256), "uint16")
        actual = (bits.astype(np.uint32) << 16).view(np.float32)
        lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
        codes = np.stack([pairs & 15, pairs >> 4], axis=2).reshape(2, 256)
        expected = lut[codes] * np.repeat(scales, 16, axis=1) * .5
        np.testing.assert_array_equal(actual, np.broadcast_to(expected[None, :, None], actual.shape))

    def test_sparse_prefill_nvfp4_matches_representable_bf16(self):
        # Cross the 512-block boundary with nonuniform logits, a padded KV
        # stride and every causal tail. These inputs fit both formats exactly.
        d, rng = self.d, np.random.default_rng(813)
        start, rows, stride = 2015, 73, 2112

        def bf16(x):
            return d.upload((x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))

        def cache():
            lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
            codes = rng.integers(0, 16, (2, stride, 256), dtype=np.uint8)
            scales = rng.choice([.125, .25, .5], (2, stride, 16)).astype(np.float16)
            packed = np.empty((2, stride, 160), np.uint8)
            packed[:, :, :128] = codes[:, :, ::2] | (codes[:, :, 1::2] << 4)
            packed[:, :, 128:] = scales.view(np.uint8)
            return bf16(lut[codes] * np.repeat(scales, 16, axis=2)), d.upload(packed)

        picks = np.zeros((rows, 512), np.uint32)
        for row in range(rows):
            count = (start + row + 1) // 4
            n = min(count, 512)
            picks[row, :n] = np.sort(rng.choice(count, n, replace=False))
        selected = d.upload(picks)
        query = bf16(rng.integers(-8, 9, (rows, 16, 256)) / 8)
        gate = bf16(rng.integers(-8, 9, (rows, 16, 512)) / 4)
        keys, values = cache(), cache()
        out = [d.alloc(rows * 4096 * 2) for _ in range(2)]
        for i, kernel in enumerate(("attention_selected_fast", "attention_selected_fast_q4")):
            d.op(kernel, [query, keys[i], values[i], selected, gate, out[i]],
                 [start, rows, stride], (rows, 2, 1), 64)
        d.run()
        ref, got = (d.read(h, (rows, 16, 256), "uint16") for h in out)
        self.assertTrue(np.any(ref))
        np.testing.assert_array_equal(got, ref)

    def test_expert_row_gather_matches_packed_glu(self):
        d, rng = self.d, np.random.default_rng(97)
        rows, k, n, group = 65, 2048, 512, 64

        def projection():
            shape = (8, n, k // group)
            return [d.upload(rng.integers(0, 2**32, (8, n, k // 8), dtype=np.uint32)),
                    d.upload(truncated_bf16(rng.uniform(0.001, 0.01, shape))),
                    d.upload(truncated_bf16(rng.uniform(-0.1, 0, shape)))]

        # All eight experts get a full run and a one-row tail. Different
        # atomic arrival orders make the two halves of each SIMD tile
        # gather unrelated token rows.
        tokens = truncated_bf16(rng.standard_normal((rows, k)))
        x, gate, up = d.upload(tokens), projection(), projection()
        ids = np.tile(np.arange(8, dtype=np.uint32), rows)
        ranks = np.stack([rng.permutation(rows) for _ in range(8)], axis=1).astype(np.uint32)
        counts = d.upload(np.pad(np.full(8, rows, dtype=np.uint32), (0, 248)))
        for tile in (16, 32):
            stride = 64 + tile
            capacity = 8 * stride
            expected = ids * stride + ranks.ravel()
            mapping = np.zeros(capacity, np.uint32)
            mapping[expected] = np.arange(len(ids)) // 8
            base, owner, used, runs = [d.alloc(1024) for _ in range(4)]
            source = d.upload(np.full(capacity, rows - 1, np.uint32))
            inverse = d.alloc(len(ids) * 4)
            d.op("expert_offsets16_parallel" if tile == 16 else "expert_offsets32_parallel",
                 [counts, base, owner, used, runs], [], (1, 1, 1), 256)
            d.flat("expert_row_map", [d.upload(ids), d.upload(ranks), base, counts, source, inverse],
                   len(ids), len(ids), tile)
            old, new = [d.alloc(capacity * n * 2) for _ in range(2)]
            params = [k, n, capacity, group, 32 // tile, 1]
            d.op("affine_staged_q4_glu", [d.upload(tokens[mapping]), *gate, old, owner, runs, *up],
                 params, (n // 64, 16, 1), 128)
            d.op("affine_staged_q4_glu_dual32", [x, *gate, new, owner, runs, *up, source],
                 params, (n // 32, 16, 1), 128)
            d.run()
            np.testing.assert_array_equal(d.read(inverse, ids.shape, "uint32"), expected)
            np.testing.assert_array_equal(d.read(source, mapping.shape, "uint32"), mapping)
            reference = d.read(old, (capacity, n), "uint16")
            self.assertTrue(np.any(reference))
            # Leave out the padding, which the gathering kernel may skip.
            np.testing.assert_array_equal(d.read(new, (capacity, n), "uint16")[expected],
                                          reference[expected])

    def test_gemma_expert_plan_full_bank(self):
        # One selection for every expert, then exactly 31 more full runs
        # on the last 16 experts. This reaches both host allocation bounds.
        d = self.d
        e, top = 256, 16
        ids = np.arange(e, dtype=np.uint32).reshape(-1, top)
        ids = np.vstack((ids, np.tile(ids[-1], (31 * 64, 1))))
        slots = ids.size
        cap = (e + (slots - e) // 16) * 16
        bound = e + (slots - e) // 64
        sizes = [slots, cap // 16, bound + 1, cap]
        marker = 0xDEADBEEF
        buf = [d.upload(np.full(n + 1, marker, np.uint32)) for n in sizes]
        start = d.count()
        d.op("expert_plan", [d.upload(ids), *buf], [slots, e, top], (1, 1, 1), 256)
        d.run_range(start, d.count())
        pos, owner, runs, source = [d.read(b, (n + 1,), "uint32") for b, n in zip(buf, sizes)]
        for a in (pos, owner, runs, source):
            self.assertEqual(a[-1], marker)
        counts = np.bincount(ids.ravel())
        tiles = (counts + 15) // 16
        bases = np.cumsum(tiles) - tiles
        np.testing.assert_array_equal(owner[:-1], np.repeat(np.arange(e), tiles))
        expected = [
            int(base + j)
            | (min(4, int(count) - j) << 24)
            | (((min(4, int(count) - j) * 16 - min(min(4, int(count) - j) * 16, int(cnt) - j * 16)) >> 3) << 28)
            for base, count, cnt in zip(bases, tiles, counts)
            for j in range(0, count, 4)
        ]
        np.testing.assert_array_equal(runs[:-1], [bound, *expected])
        np.testing.assert_array_equal(owner[pos[:-1] // 16], ids.ravel())
        np.testing.assert_array_equal(source[pos[:-1]], np.arange(slots) // top)
        live = np.zeros(cap, bool)
        live[pos[:-1]] = True
        self.assertEqual(live.sum(), slots)
        np.testing.assert_array_equal(source[:-1][~live], 0)

    def test_gemma_expert_gather_matches_separate_geglu(self):
        d, rng = self.d, np.random.default_rng(713)

        # Two full runs, tails, and unused experts. The real 26B bank has
        # H=2816 and MF=704. Only the first three experts need weights.
        h, n, e = 2816, 704, 64

        def projection():
            shape = (3, n, h // 64)
            return [d.upload(rng.integers(2**32, size=(3, n, h // 8), dtype=np.uint32)),
                    d.upload(truncated_bf16(rng.uniform(.001, .01, shape))),
                    d.upload(truncated_bf16(rng.uniform(-.1, 0, shape)))]

        gate, up = projection(), projection()
        for rows, top in ((65, 2), (9, 1), (273, 2)):
            ids = np.zeros((rows, top), np.uint32)
            if top == 2:
                ids[:, 1] = 1
                ids[-1, 1] = 2
                ids[::2] = ids[::2, ::-1].copy()
            tokens = truncated_bf16(rng.standard_normal((rows, h)) * 4)
            slots = ids.size
            counts = np.bincount(ids.ravel(), minlength=e)
            padded = (counts + 15) // 16 * 16
            used = int(padded.sum())
            bound = int(((counts + 63) // 64).sum())
            pos, owner, runs = d.alloc(slots * 4), d.alloc(used // 16 * 4), d.alloc((bound + 1) * 4)
            source = d.upload(np.full(used, 0xFFFFFFFF, np.uint32))
            start = d.count()
            d.op("expert_plan", [d.upload(ids), pos, owner, runs, source],
                 [slots, e, top], (1, 1, 1), 256)
            d.run_range(start, d.count())
            # Atomics may order the rows within an expert differently on
            # each submission. Check the permutation and invert it once.
            inverse = d.read(pos, (slots,), "uint32")
            mapping = np.zeros(used, np.uint32)
            for expert, base in enumerate(np.cumsum(padded) - padded):
                indices = np.flatnonzero(ids.ravel() == expert)
                np.testing.assert_array_equal(np.sort(inverse[indices]), base + np.arange(len(indices)))
                mapping[inverse[indices]] = indices // top
            np.testing.assert_array_equal(d.read(source, (used,), "uint32"), mapping)
            expected_owner = np.repeat(np.arange(e), padded // 16)
            np.testing.assert_array_equal(d.read(owner, (len(expected_owner),), "uint32"), expected_owner)
            self.assertEqual(int(d.read(runs, (1,), "uint32")[0]), bound)
            old, tmp, new = [d.alloc(used * n * 2) for _ in range(3)]
            packed = d.upload(tokens[mapping])
            params = [h, n, used, 64, 2, 1]
            start = d.count()
            for weights, out in ((gate, old), (up, tmp)):
                d.op("affine_staged_q4", [packed, *weights, out, owner, runs],
                     params, (n // 64, bound, 1), 128)
            d.flat("gemma_geglu", [old, tmp], used * n, used * n)
            d.op("affine_staged_q4_glu_dual32_geglu",
                 [d.upload(tokens), *gate, new, owner, runs, *up, source],
                 params, (n // 32, bound, 1), 128)
            d.run_range(start, d.count())
            ref = d.read(old, (used, n), "uint16")
            self.assertTrue(np.any(ref))
            self.assertTrue(np.all((ref & 0x7f80) != 0x7f80))
            # Leave out the padding, which the gathering kernel may skip.
            np.testing.assert_array_equal(d.read(new, (used, n), "uint16")[inverse], ref[inverse])

    def test_gemma_dense_fused_geglu_matches_separate_geglu(self):
        # Dense prefill (src/gemma4.c): non-grouped mode with an identity row
        # map, against the separate projections and gemma_geglu, including a
        # 16-row tail of a partial 64-row tile.
        d, rng = self.d, np.random.default_rng(714)

        h, n = 1024, 1536

        def projection():
            shape = (n, h // 64)
            return [d.upload(rng.integers(2**32, size=(n, h // 8), dtype=np.uint32)),
                    d.upload(truncated_bf16(rng.uniform(.001, .01, shape))),
                    d.upload(truncated_bf16(rng.uniform(-.1, 0, shape)))]

        gate, up = projection(), projection()
        for m in (16, 37, 80, 257):
            rows = (m + 15) // 16 * 16
            x = d.upload(truncated_bf16(rng.standard_normal((rows, h)) * 4))
            source = d.upload(np.arange(rows, dtype=np.uint32))
            old, tmp, new = [d.alloc(rows * n * 2) for _ in range(3)]
            params = [h, n, rows, 64, 0, 1]
            start = d.count()
            for weights, out in ((gate, old), (up, tmp)):
                d.op("affine_staged_q4", [x, *weights, out, x, x], params,
                     (n // 64, (rows + 63) // 64, 1), 128)
            d.flat("gemma_geglu", [old, tmp], m * n, m * n)
            d.op("affine_staged_q4_glu_dual32_geglu",
                 [x, *gate, new, x, x, *up, source], params,
                 (n // 32, (rows + 63) // 64, 1), 128)
            d.run_range(start, d.count())
            ref = d.read(old, (m, n), "uint16")
            self.assertTrue(np.any(ref))
            self.assertTrue(np.all((ref & 0x7f80) != 0x7f80))
            np.testing.assert_array_equal(d.read(new, (m, n), "uint16"), ref)

    def test_narrow_mpp_tiles_match_full_reduction(self):
        d = self.d
        rng = np.random.default_rng(217)

        def matrix(rows, k):
            values = rng.standard_normal((rows, k), dtype=np.float32)
            return d.upload((values.view(np.uint32) >> 16).astype(np.uint16))

        for k, n in ((2048, 32), (2048, 256), (8192, 256)):
            x, w = matrix(2048, k), matrix(n, k)
            cases = ([(96, 16, 16), (2048, 16, 16)] if n == 32 else
                     [(320, 16, 16), (448, 16, 32), (2048, 32, 64)])
            for rows, m, width in cases:
                with self.subTest(k=k, n=n, rows=rows):
                    size = rows * n
                    before = d.alloc(size * 2)
                    after = d.upload(np.full(size + 32, 0xdddd, dtype=np.uint16))
                    start = d.count()
                    if n == 32:
                        d.op("projection", [x, w, before, x, w], [k, n, rows, 0],
                             (1, rows // 32, 1), 128)
                    else:
                        d.op("projection_wide", [x, w, before], [k, n, rows],
                             (n // 64, rows // 64, 1), 128)
                    d.op(f"projection_{m}x{width}", [x, w, after], [k, n, rows],
                         (n // width, rows // m, 1), 32 if m == 16 else 64)
                    d.run_range(start, d.count())
                    result = d.read(after, (size + 32,), np.uint16)
                    np.testing.assert_array_equal(result[:size], d.read(before, (size,), np.uint16))
                    np.testing.assert_array_equal(result[size:], 0xdddd)

    def test_staged_projection_matches_tile_kernel(self):
        if METALLIB.name == "stages-mma.metallib":
            self.skipTest("this library keeps FP32 weights; see matrix_kernels_test.py")
        d = self.d
        # Three 32-row tiles exercise a full 64-row tile and a half tile.
        k, n, m, group = 192, 128, 96, 64
        rng = np.random.default_rng(7)

        x = d.upload(truncated_bf16(rng.standard_normal((m, k))))
        scale = d.upload(truncated_bf16(rng.uniform(0.001, 0.01, (n, k // group))))
        bias = d.upload(truncated_bf16(rng.uniform(-0.5, 0.5, (n, k // group))))
        for bits in (4, 8):
            codes = d.upload(
                rng.integers(0, 2**32, (n, k * bits // 32), dtype=np.uint32)
            )
            old, new = d.alloc(m * n * 2), d.alloc(m * n * 2)
            d.op(
                "affine_projection",
                [x, codes, scale, bias, old, d.dummy, d.dummy],
                [k, n, m, 0, bits, group, 1],
                (n // 32, m // 32, 1),
                128,
            )
            d.op(
                f"affine_staged_q{bits}",
                [x, codes, scale, bias, new, d.dummy, d.dummy],
                [k, n, m, group, 0, 1],
                (n // 64, (m + 63) // 64, 1),
                128,
            )
            d.run()
            expected = d.read(old, (m, n), "uint16")
            self.assertGreater(np.unique(expected).size, 1000)
            np.testing.assert_array_equal(d.read(new, (m, n), "uint16"), expected)

    def test_paired_delta_projections_match_staged(self):
        # Both 32-channel halves of the mixed tiles, then QKV-only tiles.
        d, rng = self.d, np.random.default_rng(98)
        k, widths, rows, group = 512, (256, 128), 96, 64

        x = d.upload(truncated_bf16(rng.standard_normal((rows, k))))
        weights = [[d.upload(rng.integers(0, 2**32, (n, k // 4), dtype=np.uint32)),
                    d.upload(truncated_bf16(rng.uniform(0.001, 0.01, (n, k // group)))),
                    d.upload(truncated_bf16(rng.uniform(-0.5, 0.5, (n, k // group))))] for n in widths]
        old, new = ([d.alloc(rows * n * 2) for n in widths] for _ in range(2))
        for n, matrix, out in zip(widths, weights, old):
            d.op("affine_staged_q8", [x, *matrix, out, d.dummy, d.dummy], [k, n, rows, group, 0, 1],
                 (n // 64, 2, 1), 128)
        d.op("delta_qkv_z", [x, *weights[0], *weights[1], *new], [k, *widths, rows, group],
             (sum(widths) // 64, 2, 1), 128)
        d.run()
        for n, a, b in zip(widths, old, new):
            expected = d.read(a, (rows, n), "uint16")
            self.assertGreater(np.unique(expected).size, 1000)
            if METALLIB.name == "stages-linear.metallib":
                assert_bf16_match(d.read(b, (rows, n), "uint16"), expected)
            else:
                np.testing.assert_array_equal(d.read(b, (rows, n), "uint16"), expected)

    def test_staged_dense_attention_matches_tile_kernel(self):
        d = self.d
        rng = np.random.default_rng(11)

        # Cached rows, a row count that fills neither a 64-row block nor a
        # 4-row tile, and totals that do and do not end on a 32-key block.
        for past, rows in ((0, 64), (40, 101), (27, 37), (0, 2048)):
            total = past + rows
            q = d.upload(truncated_bf16(rng.standard_normal((rows, 16, 256))))
            keys, values = (truncated_bf16(rng.standard_normal((2, total, 256))) for _ in range(2))
            stride = total + 7
            wide_keys, wide_values = (
                d.upload(np.pad(kv, ((0, 0), (0, 7), (0, 0)))) for kv in (keys, values)
            )
            groups = (rows + 3) // 4
            packed = d.alloc(groups * 2 * 32 * 256 * 2)
            old, new = d.alloc(rows * 16 * 258 * 4), d.alloc(rows * 16 * 258 * 4)
            d.flat("pack_queries", [q, packed], groups * 2 * 32 * 256, rows)
            d.op(
                "attention_dense_tile",
                [packed, d.upload(keys), d.upload(values), old],
                [past, rows],
                (2, groups, 1),
                128,
            )
            d.op(
                "attention_dense_staged",
                [q, wide_keys, wide_values, new],
                [past, rows, stride],
                (16, (rows + 63) // 64, 1),
                256,
            )
            d.run()
            expected = d.read(old, (rows, 16, 258), "uint32")
            self.assertGreater(np.unique(expected).size, rows * 1000)
            actual = d.read(new, (rows, 16, 258), "uint32")
            for name, part in (("peak", 256), ("sum", 257), ("values", slice(256))):
                assert_f32_bits_match(
                    actual[..., part], expected[..., part], f"{name} {past} {rows}"
                )

    def test_index_score_bands_preserve_picks(self):
        d, rng = self.d, np.random.default_rng(41)
        for end, rows, band, selector, threads in (
            (16388, 85, 32, "select_blocks", 256),
            (65536, 137, 64, "select_blocks_512", 512),
            (131200, 33, 16, "select_blocks_wide", 1024),
            (1048576, 33, 16, "select_blocks_wide", 1024),
        ):
            width = (end // 4 + 31) // 32 * 32
            count = (rows + 7) // 8 * 32

            def bf16(shape):
                x = rng.standard_normal(shape, dtype=np.float32)
                return (x.view("uint32") >> 16).astype("uint16")

            q = d.upload(bf16((count, 128)))
            keys = bf16((width, 128))
            keys[1::2] = keys[::2]  # identical scores test tie order
            k = d.upload(keys)
            full = d.alloc(rows * width * 4)
            part = d.alloc((band + 1) * width * 4)
            sentinel = 0x7FC0ABED
            d.view(part, (band + 1, width), "uint32").fill(sentinel)
            result = d.alloc((rows + 1) * 512 * 4)
            d.view(result, (rows + 1, 512), "uint32").fill(sentinel)
            begin = d.count()
            d.op("index_scores_reduced_32x128", [q, k, full], [count, width, rows],
                 ((width + 127) // 128, count // 32, 1), 128)
            for first in range(0, rows, band):
                take = min(rows - first, band)
                heads = (take + 7) // 8 * 32
                d.op("index_scores_band_32x128", [q, k, part], [heads, width, take, first],
                     ((width + 127) // 128, heads // 32, 1), 128)
                d.op(selector, [part, result], [end - rows + first, width, first],
                     (take, 1, 1), threads)
            d.run_range(begin, d.count(), d.plan(begin))
            selections = d.read(result, (rows + 1, 512), "uint32")
            scores = d.read(full, (rows, width), "float32")
            for row in range(rows):
                valid = (end - rows + row + 1) // 4
                ids = np.argsort(-scores[row, :valid], kind="stable")[:512]
                np.testing.assert_array_equal(selections[row], np.sort(ids))
            self.assertTrue(np.all(selections[rows] == sentinel))
            last = d.read(part, (band + 1, width), "uint32")
            self.assertTrue(np.all(last[band] == sentinel))
            np.testing.assert_array_equal(last[:take], scores[-take:].view("uint32"))

    def test_fused_index_scores_match_two_pass(self):
        d = self.d
        rng = np.random.default_rng(7)
        for rows, width in ((5, 64), (37, 96), (64, 32), (40, 160)):
            count = (rows * 4 + 31) // 32 * 32
            bits = lambda n: (
                rng.standard_normal(n, dtype=np.float32).view(np.uint32) >> 16
            ).astype(np.uint16)
            q = d.upload(bits(count * 128))
            k = d.upload(bits(width * 128))
            scores = d.alloc(count * width * 4)
            two_pass, fused = d.alloc(rows * width * 4), d.alloc(rows * width * 4)
            begin = d.count()
            groups = (width // 32, count // 32, 1)
            d.op("index_scores", [q, k, scores], [count, width], groups, 128)
            d.flat("reduce_scores", [scores, two_pass], rows * width, rows, width)
            d.run_range(begin, d.count())
            expected = d.read(two_pass, (rows, width), "uint32")
            self.assertTrue(np.any(expected))
            for m, n in ((32, 128),):
                begin = d.count()
                d.op(
                    f"index_scores_reduced_{m}x{n}",
                    [q, k, fused],
                    [count, width, rows],
                    (-(-width // n), -(-count // m), 1),
                    128,
                )
                d.view(fused, (rows, width), "uint32")[:] = 0
                d.run_range(begin, d.count())
                np.testing.assert_array_equal(
                    d.read(fused, (rows, width), "uint32"), expected, f"{m}x{n}"
                )

    def test_short_dense_attention_dispatch_matches_mlx(self):
        import mlx.core as mx

        rng = np.random.default_rng(302)
        def sample(shape):
            return mx.array(rng.standard_normal(shape).astype("float32")).astype(mx.bfloat16)

        for rows, total in ((4, 4), (1, 67), (5, 128), (8, 511), (4, 1024), (1, 2048)):
            q = sample((rows, 16, 256))
            qgate = sample((rows, 16, 512))
            k, v = (sample((1, 2, total, 256)) for _ in range(2))
            logits = mx.fast.scaled_dot_product_attention(
                q.transpose(1, 0, 2)[None], k, v, scale=0.0625, mask="causal")
            expected = logits.transpose(0, 2, 1, 3)[0] * mx.sigmoid(qgate[:, :, 256:])
            stage = Stage.__new__(Stage)
            stage.d, stage.rows, stage.padded = self.d, rows, 32
            cache = AttentionCache(self.d, total)
            for handle, source in ((cache.k, k), (cache.v, v)):
                self.d.view(handle, source.shape, "uint16")[:] = np.asarray(source.view(mx.uint16))
            begin = self.d.count()
            output = stage.short_dense_attention(self.d.upload(q), self.d.upload(qgate), cache, total - rows)
            self.d.run_range(begin, self.d.count())
            actual = self.d.read(output, (rows, 16, 256), "uint16")
            assert_bf16_match(actual, np.asarray(expected.view(mx.uint16)))

    def test_attention_cache_append_and_rewind(self):
        d = self.d
        rng = np.random.default_rng(42)
        capacity, total = 2072, 2061

        def bf16(shape):
            return (rng.standard_normal(shape).astype("float32").view("uint32") >> 16).astype("uint16")

        k, v = (bf16((total, 2, 256)) for _ in range(2))
        raw = bf16((total, 640))
        positions = np.arange(total, dtype="int32")
        norm = d.upload(bf16((128,)))
        cache = AttentionCache(d, capacity, norm)
        full = AttentionCache(d, total, norm)

        def append(target, first, end, key_only=False, temporary=False):
            index = raw[first:end, -128:] if key_only else raw[first:end]
            if temporary:
                index = index.copy()
                index[2053 - first:] ^= 0x8000
            target.append(
                first, end - first, d.upload(k[first:end]), d.upload(v[first:end]),
                d.upload(index), d.upload(positions[first:end]), index.shape[1],
            )

        append(cache, 0, 2049, key_only=True)
        append(cache, 2049, 2058, temporary=True)
        append(cache, 2053, total)  # rewind inside a completed block
        append(full, 0, total)
        d.run()

        expected = (k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None],
                    raw[None, :, -128:], positions[None])
        for actual, reference in zip(cache.state(total), expected):
            np.testing.assert_array_equal(actual, reference)
        completed = total // 4
        shape = completed, 128
        np.testing.assert_array_equal(
            d.read(cache.bank, shape, "uint16"), d.read(full.bank, shape, "uint16"),
        )

    def check_selections(self, past, scores):
        d = self.d
        rows, width = scores.shape
        data = d.upload(scores)
        # Unused output for rows with <512 complete blocks must stay intact.
        expected = np.full(rows * 512 + 8, 0xEEEEEEEE, dtype=np.uint32)
        for row in range(rows):
            valid = (past + row + 1) // 4
            ids = np.argsort(-scores[row, :valid], kind="stable")[:512]
            expected[row * 512:row * 512 + len(ids)] = np.sort(ids)
        for kernel, threads in (("select_blocks", 256), ("select_blocks_512", 512),
                                ("select_blocks_wide", 1024)):
            picks = d.upload(np.full_like(expected, 0xEEEEEEEE))
            d.op(kernel, [data, picks], [past, width], (rows, 1, 1), threads)
            d.run()
            np.testing.assert_array_equal(
                d.read(picks, expected.shape, "uint32"), expected, f"{kernel}, past={past}",
            )

    def test_sparse_cutoff_ties_and_future_blocks(self):
        for past in (4 * 512 - 2, 4 * 520 - 2):
            scores = np.zeros((8, 544), np.float32)
            scores[:, ::3] = 2
            scores[:, 520:] = 20
            self.check_selections(past, scores)

    def test_sparse_selection_long_rows(self):
        rng = np.random.default_rng(81)
        # The 512-thread kernel switches from 64-bit masks to a rescan
        # above 131,072 tokens. Exercise both sides and the full capacity.
        for total in (8300, 45000, 65000, 65536, 131072, 131200, 262144, 1048576):
            rows = 3
            width = (total // 4 + 31) // 32 * 32
            scores = np.abs(rng.standard_normal((rows, width))).astype(np.float32)
            self.check_selections(total - rows, scores)
            self.check_selections(total - rows, np.round(scores * 4) / 4)

    def test_image_positions_rotate_like_text(self):
        # Each axis of an image row (src/image_positions.h) must rotate its channels as
        # text at that position does, up to the last position.
        d, rng = self.d, np.random.default_rng(272)
        rows = np.array([(5, 0, 0), (262143, 3, 90), (524288, 90, 3), (1048000, 21, 22)])
        t, h, w = rows.T
        packed = pack(t, t + h, t + w)
        x = d.upload(rng.integers(0x3E00, 0x4080, (4 * len(rows), 128)).astype("uint16"))
        weight, n = d.upload(np.zeros(128, "uint16")), len(rows)

        def rotated(kernel, positions):
            out, positions = d.alloc(n * 128 * 2), positions.astype("uint32")
            if kernel == "normalize_rope":
                d.op(kernel, [x, weight, d.upload(positions), out], [128, 1, 128, 128, 0], (1, n, 1), 32)
            else:
                d.op(kernel, [x, d.upload(np.repeat(positions, 4)), weight, out], [n, 0], (n, 1, 1), 32)
            d.run()
            return d.read(out, (n, 128), "uint16").copy()

        axis = np.arange(64) % 32 % 3
        for kernel in ("normalize_rope", "pool_normalize_bank"):
            got = rotated(kernel, packed)
            for i, at in enumerate((t, t + h, t + w)):
                np.testing.assert_array_equal(got[:, :64][:, axis == i],
                                              rotated(kernel, at)[:, :64][:, axis == i], f"{kernel} axis {i}")
            self.assertTrue((rotated(kernel, t) != rotated(kernel, t + 1)).any(1).all())

    def test_rotation_angles_at_long_positions(self):
        # One nonzero channel per frequency gives its cosine and sine. A float32
        # angle near 1,048,576 is within 0.04 radians, plus the BF16 output.
        d = self.d
        at = np.array([1, 1000, 131199, 278000, 524289, 777777, 1048575], np.uint32)
        weight, angle = d.upload(np.zeros(128, "uint16")), at[:, None] / 1e7 ** (np.arange(32) / 32)
        x = np.zeros((len(at), 128), "uint16")
        x[:, :32] = 0x3F80
        for kernel in ("normalize_rope", "pool_normalize_bank"):
            out, wide = d.alloc(x.nbytes), kernel == "pool_normalize_bank"
            buffers = [d.upload(np.repeat(x, 4, 0) if wide else x),
                       d.upload(np.repeat(at, 4) if wide else at)]
            if wide:
                d.op(kernel, [*buffers, weight, out], [len(at), 0], (len(at), 1, 1), 32)
            else:
                d.op(kernel, [buffers[0], weight, buffers[1], out], [128, 1, 128, 128, 0],
                     (1, len(at), 1), 32)
            d.run()
            got = (d.read(out, x.shape, "uint16").astype("uint32") << 16).view("float32")
            off = np.angle((got[:, :32] + 1j * got[:, 32:64]) * np.exp(-1j * angle))
            self.assertLess(np.abs(off[:, 0]).max(), 0.01, kernel)  # its angle is the position
            self.assertLess(np.abs(off).max(), 0.08, kernel)

    def test_sparse_selection_radix_bins(self):
        # A full cutoff bin, an exact fit with several low bytes, and
        # scattered equal scores across SIMD groups and the 64th mask bit.
        n = 32768
        scores = np.zeros((4, n), np.float32)
        scores[0] = 1
        scores[1, 63::64] = np.linspace(2, 3, 512, dtype=np.float32)
        scores[2, 63::64] = 1
        scores[2, 31::64] = 1
        scores[2, -127:] = 2
        scores[3] = np.arange(n)
        self.check_selections(n * 4 - 1, scores)

    def test_single_token_convolution_carries_history(self):
        d = self.d
        prior = np.repeat(np.array([0x3F80, 0x4000, 0x4040], np.uint16), 8192)
        current = np.full(8192, 0x4080, np.uint16)
        y, state = d.alloc(8192 * 2), d.alloc(3 * 8192 * 2)
        d.flat(
            "causal_conv",
            [
                d.upload(current),
                d.upload(prior),
                d.upload(np.zeros(8192 * 4, np.uint16)),
                y,
                state,
            ],
            8192,
            1,
        )
        d.run()
        np.testing.assert_array_equal(
            d.read(state, (3 * 8192,), "uint16"),
            np.concatenate([prior[8192:], current]),
        )

    def test_delta_activation_and_gates_match_bfloat_rounding(self):
        import mlx.core as mx
        from mlx import nn

        d = self.d
        x = mx.linspace(-8, 8, 8192).astype(mx.bfloat16)
        weights = np.zeros((8192, 4), np.uint16)
        weights[:, 3] = 0x3F80
        conv, state = d.alloc(8192 * 2), d.alloc(3 * 8192 * 2)
        d.flat(
            "causal_conv",
            [
                d.upload(x),
                d.upload(np.zeros(3 * 8192, np.uint16)),
                d.upload(weights),
                conv,
                state,
            ],
            8192,
            1,
        )
        gates = d.alloc(32 * 2 * 4)
        inputs = mx.linspace(-5, 5, 32).astype(mx.bfloat16)
        zero = mx.zeros_like(inputs)
        d.flat(
            "delta_gates",
            [d.upload(inputs), d.upload(inputs), d.upload(zero), d.upload(zero), gates],
            32,
            1,
        )
        d.run()
        np.testing.assert_array_equal(
            d.read(conv, (8192,), "uint16"), np.asarray(nn.silu(x).view(mx.uint16))
        )
        actual = d.read(gates, (32, 2), "float32")
        np.testing.assert_array_equal(
            actual[:, 1], np.asarray(mx.sigmoid(inputs).astype(mx.float32))
        )
        expected = mx.exp(-nn.softplus(inputs).astype(mx.float32))
        np.testing.assert_allclose(actual[:, 0], np.asarray(expected), rtol=2e-7)

    def test_sparse_four_row_tail_matches_masked_bf16_attention(self):
        import mlx.core as mx
        from native_stages import masked_attention_partitions

        rows, past = 4, 4095
        total = rows + past
        partitions = masked_attention_partitions(rows, total)
        if not partitions:
            self.skipTest("requires Max-class masked vector attention")
        rng = np.random.default_rng(39)

        def random_bf16(shape):
            return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

        q = random_bf16((rows, 16, 256))
        k, v = (random_bf16((2, total, 256)) for _ in range(2))
        winners = np.empty((rows, 512), dtype=np.uint32)
        selected = np.zeros((rows, total), dtype=bool)
        for row in range(rows):
            end = past + row + 1
            winners[row] = np.sort(rng.choice(end // 4, 512, replace=False))
            for sub in range(4):
                selected[row, winners[row] * 4 + sub] = True
            selected[row, end // 4 * 4:end] = True
        expected = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None], k[None], v[None], scale=1 / 16,
            mask=mx.array(selected)[None, None],
        )[0].transpose(1, 0, 2) * 0.5

        d = self.d
        width = (total + 3) // 4
        mask, parts = d.alloc(rows * width), d.alloc(rows * 16 * partitions * 258 * 4)
        gate = d.upload(np.zeros((rows, 16, 512), np.uint16))
        out = d.alloc(rows * 16 * 256 * 2)
        d.flat("attention_mask_blocks", [d.upload(winners), mask], rows * width, width, rows, past)
        d.op("attention_masked_partition", [d.upload(q), d.upload(k), d.upload(v), mask, parts],
             [past, rows, total, partitions], (16, rows, partitions))
        d.op("attention_masked_gate", [parts, gate, out], [partitions], (256, rows * 16, 1))
        d.run()
        np.testing.assert_array_equal(d.read(out, expected.shape, "uint16"),
                                      np.asarray(expected.view(mx.uint16)))

    def test_partition_gate_matches_each_bf16_channel(self):
        rng = np.random.default_rng(76)
        d = self.d
        for rows, parts in ((1, 1), (3, 31), (8, 32), (6, 33), (2, 64), (4, 128), (1, 1024)):
            heads = rows * 16
            partial = rng.standard_normal((heads, parts, 258), dtype=np.float32)
            partial[:, :, 256] *= 6
            partial[:, :, 257] = 1 + np.abs(partial[:, :, 257])
            # Empty partitions have no contribution. Keep the first nonempty.
            partial[:, 1::5, :] = 0
            partial[:, 1::5, 256] = -np.finfo(np.float32).max
            query = rng.standard_normal((heads, 512), dtype=np.float32) * 4
            inputs = [d.upload(partial), d.upload((query.view(np.uint32) >> 16).astype(np.uint16))]
            size = heads * 256
            ref, packed = [d.upload(np.full(size + 32, 0x7fc0, np.uint16)) for _ in range(2)]
            begin = d.count()
            d.op("attention_masked_gate", [*inputs, ref], [parts], (256, heads, 1))
            d.op("attention_masked_gate4", [*inputs, packed], [parts], (8, heads, 1), 256)
            d.run_range(begin, d.count())
            got = d.read(packed, (size + 32,), np.uint16)
            np.testing.assert_array_equal(got[:size], d.read(ref, (size,), np.uint16),
                                          err_msg=f"{rows} rows, {parts} partitions")
            self.assertTrue(np.all(got[size:] == 0x7fc0))

    def test_picked_partitions_match_masked_attention(self):
        # Partitions over the selected keys give the attention of the masked
        # plan, up to the order of the sums, at any context length.
        import mlx.core as mx

        rng = np.random.default_rng(41)
        d = self.d
        for rows, past in ((3, 4095), (8, 9000), (3, 45000)):
            total = rows + past

            def random_bf16(shape):
                return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

            q = random_bf16((rows, 16, 256))
            k, v = (random_bf16((2, total, 256)) for _ in range(2))
            winners = np.empty((rows, 512), dtype=np.uint32)
            selected = np.zeros((rows, total), dtype=bool)
            for row in range(rows):
                end = past + row + 1
                winners[row] = np.sort(rng.choice(end // 4, 512, replace=False))
                for sub in range(4):
                    selected[row, winners[row] * 4 + sub] = True
                selected[row, end // 4 * 4:end] = True
            expected = mx.fast.scaled_dot_product_attention(
                q.transpose(1, 0, 2)[None], k[None], v[None], scale=1 / 16,
                mask=mx.array(selected)[None, None],
            )[0].transpose(1, 0, 2) * 0.5
            want = np.asarray(expected.astype(mx.float32))
            for partitions in (32, 64, 128):
                parts = d.alloc(rows * 16 * partitions * 258 * 4)
                gate = d.upload(np.zeros((rows, 16, 512), np.uint16))
                out = d.alloc(rows * 16 * 256 * 2)
                d.op("attention_picked_partition",
                     [d.upload(q), d.upload(k), d.upload(v), d.upload(winners), parts],
                     [past, rows, total, partitions], (16, rows, partitions))
                d.op("attention_masked_gate", [parts, gate, out], [partitions], (256, rows * 16, 1))
                d.run()
                bits = d.read(out, expected.shape, "uint16").astype(np.uint32) << 16
                got = bits.view(np.float32)
                np.testing.assert_allclose(got, want, rtol=0.02, atol=2e-3,
                                           err_msg=f"{rows} rows after {past}, {partitions} parts")

    def test_dense_and_sparse_attention_respect_causal_tail(self):
        d = self.d
        # Constant logits give an independent mean over exactly the visible keys.
        # V encodes time and KV head, exposing head, mask and tail indexing errors.
        for past, rows in ((0, 37), (2047, 5)):
            total = past + rows
            q = d.upload(np.zeros((rows, 16, 256), np.uint16))
            k = d.upload(np.zeros((2, total, 256), np.uint16))
            values = (np.arange(total) % 29).astype(np.float32)
            by_head = np.stack([values, values + 32])
            bits = (by_head.view(np.uint32) >> 16).astype(np.uint16)
            v = d.upload(np.repeat(bits[:, :, None], 256, axis=-1))
            partial = d.alloc(rows * 16 * 258 * 4)
            chosen = np.zeros((rows, 512), np.uint32)
            if past:
                for i in range(rows):
                    full = (past + i + 1) // 4
                    chosen[i] = np.arange(full - 512, full)
                d.op(
                    "attention_selected",
                    [q, k, v, d.upload(chosen), partial],
                    [past, rows],
                    (2, rows, 1),
                    64,
                )
            else:
                groups = (rows + 3) // 4
                packed = d.alloc(groups * 2 * 32 * 256 * 2)
                d.flat("pack_queries", [q, packed], groups * 2 * 32 * 256, rows)
                d.op(
                    "attention_dense_tile",
                    [packed, k, v, partial],
                    [past, rows],
                    (2, groups, 1),
                    128,
                )
            d.run()
            parts = d.read(partial, (rows, 16, 258), "float32")
            numerator = parts[:, :, 0]
            denominator = parts[:, :, 257]
            for i in range(rows):
                end = past + i + 1
                first = max(0, (end // 4 - 512) * 4)
                self.assertTrue(np.all(denominator[i] == end - first))
                expected = np.repeat(by_head[:, first:end].mean(axis=1), 8)
                np.testing.assert_allclose(
                    numerator[i] / denominator[i], expected, rtol=1e-6
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--metallib", type=Path, default=METALLIB)
    options, tests = parser.parse_known_args()
    METALLIB = options.metallib
    unittest.main(argv=[sys.argv[0], *tests])
