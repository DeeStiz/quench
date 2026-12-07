"""Small GPU regression tests for Qwen4's routing, scatter and causal selection."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from native_stages import Device


class StageTest(unittest.TestCase):
    def setUp(self):
        self.d = Device("build/stage_device.dylib", "build/stages.metallib")
        self.addCleanup(self.d.close)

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
        d.op("route", [logits, ids, prob, ordinal, counts], [], (rows, 1, 1))
        d.op("expert_offsets", [counts, base, owner, used], [], (1, 1, 1), 1)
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
                chosen, np.tile(np.arange(248, 256), (rows, 1))
            )
            mapping = d.read(inverse, (rows, 8), "uint32")
            self.assertEqual(np.unique(mapping).size, 24)
            self.assertEqual(d.read(used, (1,), "uint32")[0], 256)
            recovered = d.read(packed, (256, 2048), "uint16")[mapping]
            np.testing.assert_array_equal(
                recovered, np.repeat(src_bits[:, None, :], 8, axis=1)
            )

    def test_sparse_cutoff_ties_and_future_blocks(self):
        d = self.d
        past, rows, width = 4 * 520 - 2, 8, 544
        scores = np.zeros((rows, width), np.float32)
        scores[:, ::3] = 2
        scores[:, 520:] = 20
        data = d.upload(scores)
        picks = d.alloc(rows * 512 * 4)
        d.op("select_blocks", [data, picks], [past, width], (rows, 1, 1), 256)
        d.run()
        for row, actual in enumerate(d.read(picks, (rows, 512), "uint32")):
            valid = (past + row + 1) // 4
            expected = np.sort(np.argsort(-scores[row, :valid], kind="stable")[:512])
            np.testing.assert_array_equal(actual, expected)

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


if __name__ == "__main__":
    unittest.main()
