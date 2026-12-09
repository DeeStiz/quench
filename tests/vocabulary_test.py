"""Compare native fixed-token embedding, Q6 logits and greedy IDs with MLX."""
import sys
from pathlib import Path
import unittest

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_forward import ForwardDevice
from native_vocabulary import NativeVocabulary


class VocabularyTest(unittest.TestCase):
    def test_fixed_token_math(self):
        d = ForwardDevice("build/stage_device.dylib", "build/stages.metallib")
        self.addCleanup(d.close)
        mx.random.seed(31)
        small = 128
        handles = {}
        params = []
        for prefix, bits in [("language_model.model.embed_tokens", 8), ("language_model.lm_head", 6)]:
            values = mx.random.normal((small, 2048)).astype(mx.bfloat16)
            quant = mx.quantize(values, group_size=64, bits=bits)
            params.append(quant)
            for suffix, a in zip(("weight", "scales", "biases"), quant, strict=True):
                handles[f"{prefix}.{suffix}"] = d.upload(np.array(a if suffix=="weight" else a.view(mx.uint16)))
        class SmallVocabulary(NativeVocabulary):
            size = small
        vocab = SmallVocabulary(d, handles)
        embedded = vocab.embed([7, 12, 31, 47])
        x = mx.random.normal((4, 2048)).astype(mx.bfloat16)
        hidden = d.upload(np.array(x.view(mx.uint16)))
        score = vocab.project(hidden, 4, 2)
        d.run()
        embed_ref = mx.dequantize(*params[0], group_size=64, bits=8)[mx.array([7, 12, 31, 47])]
        ref = np.array(embed_ref.view(mx.uint16))
        actual = d.read(embedded, (4,4,2048),"uint16")
        np.testing.assert_array_equal(actual, np.broadcast_to(ref[:,None,:], actual.shape))
        reference = mx.quantized_matmul(x[2:3], *params[1], transpose=True, group_size=64, bits=6)
        a = d.read(score, (small,), "uint16")
        expected = np.array(reference.view(mx.uint16))[0]
        np.testing.assert_array_equal(a, expected)
        # Draft shortlists keep the full verifier vocabulary untouched and must
        # handle sizes that do not end on a projection or argmax block.
        for size in (1, 67, small):
            logits = vocab.project(hidden, 4, 2, size=size)
            token = vocab.greedy(logits, size=size)
            scores = (expected[:size].astype(np.uint32) << 16).view(np.float32)
            self.assertEqual(token, int(np.argmax(scores)))
        for size in (0, small + 1):
            with self.assertRaises(ValueError):
                vocab.project(hidden, 4, 2, size=size)
            with self.assertRaises(ValueError):
                vocab.greedy(score, size=size)
        # The fused verifier projection must retain the single-row arithmetic.
        for rows, kernel in ((3, "vocab_project_q6_three"), (4, "vocab_project_q6_four")):
            serial = [d.alloc(small * 2) for _ in range(rows)]
            combined = d.alloc(rows * small * 2)
            for row, target in enumerate(serial):
                d.op("vocab_project_q6", [hidden, *vocab.head, target],
                     [row, small], ((small + 7) // 8, 1, 1), 64)
            d.op(kernel, [hidden, *vocab.head, combined], [small], ((small + 7) // 8, 1, 1), 64)
            d.run()
            fused = d.read(combined, (rows, small), "uint16")
            for row, target in enumerate(serial):
                np.testing.assert_array_equal(fused[row], d.read(target, (small,), "uint16"))
            winners = d.alloc(4)
            tokens = [d.alloc(4) for _ in range(rows)]
            for row, target in enumerate(tokens):
                d.op("vocab_argmax", [combined, d.dummy, winners], [small, 1, 0, row * small], (1, 1, 1), 256)
                d.op("vocab_argmax", [combined, winners, target], [1, 1, 1, row * small], (1, 1, 1), 256)
            d.run()
            for row, target in enumerate(tokens):
                scores = (fused[row].astype(np.uint32) << 16).view(np.float32)
                self.assertEqual(int(d.read(target, (1,), "uint32")[0]), int(np.argmax(scores)))
        # Encoding can follow a producer in the same submission. This covers
        # the single-row and batched verifier paths without an intervening wait.
        for rows in range(1, 5):
            produced = d.alloc(rows * 2048 * 2)
            d.flat("forward_copy_bf16", [hidden, produced], rows * 2048, rows * 2048)
            vocab.encode_greedy_rows(produced, rows)
            d.run()
            expected_scores = mx.quantized_matmul(x[:rows], *params[1], transpose=True, group_size=64, bits=6)
            expected_tokens = np.array(mx.argmax(expected_scores, axis=-1)).tolist()
            self.assertEqual(vocab.read_greedy_rows(rows), expected_tokens)
        # Repeated maxima straddle groups in the real vocabulary.
        ties = np.zeros(1024, dtype=np.uint16)
        ties[[717,348,378]] = 0x4000
        logits = d.upload(ties)
        blocks, winner = d.alloc(4*4), d.alloc(4)
        d.op("vocab_argmax", [logits,d.dummy,blocks], [1024,4,0], (4,1,1),256)
        d.op("vocab_argmax", [logits,blocks,winner], [4,1,1], (1,1,1),256)
        d.run()
        self.assertEqual(d.read(winner, (1,), "uint32").item(), 348)
        d.view(logits, (1024,), "uint16")[10] = 0x7fc0
        d.run()
        self.assertEqual(d.read(winner, (1,), "uint32").item(), 0xffffffff)


if __name__ == "__main__":
    unittest.main()
