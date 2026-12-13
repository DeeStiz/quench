"""Greedy verification commits the same tokens and state as single-row decode."""

import sys
import unittest
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_mtp import fuse_inputs, speculative_greedy
from prompt_chunks import prompt_chunks


def residual(index):
    return np.array([index], np.uint16)


class Target:
    def __init__(self):
        self.history = []
        self.recurrent = 0

    @property
    def position(self):
        return len(self.history)

    def checkpoint(self):
        return len(self.history), self.recurrent

    def restore(self, state):
        n, self.recurrent = state
        del self.history[n:]

    def verify(self, ids):
        batch = []
        for token in ids:
            self.history.append(token)
            self.recurrent = (self.recurrent * 7 + token) % 997
            batch.append((token + 1, residual(len(self.history))))
        return batch


class Draft:
    def __init__(self, wrong):
        self.history = []
        self.wrong = wrong

    @property
    def offset(self):
        return len(self.history)

    def rewind(self, n):
        del self.history[n:]

    def advance(self, hidden, ids, *, predict=True):
        for row, token in zip(np.asarray(hidden).reshape(len(ids), -1), ids):
            self.history.append((int(row[0]), token))
        if predict:
            token = ids[-1]
            return token + (13 if token in self.wrong else 1), residual(600)


class MTPTest(unittest.TestCase):
    def test_pinned_prompt_schedule_preserves_every_shifted_head_pair(self):
        for width, expected in ((1, [1, 1, 1, 1]), (2, [2, 1, 1]), (4, [3, 1])):
            self.assertEqual([len(c) for c in prompt_chunks(range(4), width, reserve_last=True)], expected)
        for length, width in product(range(1, 18), range(1, 9)):
            ids = list(range(length))
            chunks = prompt_chunks(ids, width, reserve_last=True)
            self.assertEqual(chunks[-1], ids[-1:])
            self.assertEqual(sum(chunks, []), ids)
            following = []
            offset = 0
            for chunk in chunks:
                following.extend(zip(chunk, ids[offset + 1:offset + 1 + len(chunk)]))
                offset += len(chunk)
            self.assertEqual(following, list(zip(ids, ids[1:])))
        self.assertEqual(prompt_chunks([1, 2, 3, 4], 4), [[1, 2, 3, 4]])

    def test_verification_stays_within_each_attention_plan(self):
        class RecordingTarget(Target):
            @property
            def position(self):
                return start + len(self.history)

            def verify(self, ids):
                calls.append((self.position, len(ids)))
                return super().verify(ids)

        for start in (1020, 2048, 8190, 32766, 65534):
            with self.subTest(start=start):
                base = RecordingTarget()
                calls = []
                out, _ = speculative_greedy(base, Draft(set()), 10, residual(0), 12, 3,
                                            batch_verify=True)
                self.assertEqual(out, list(range(10, 22)))
                self.assertEqual(base.history, out[:-1])
                for position, rows in calls:
                    for end in (1023, 1024, 2051, 8192, 32768, 65536):
                        self.assertFalse(position < end < position + rows)

    def test_accepted_and_rejected_chains_match_base_state(self):
        patterns = (set(), {10}, {11, 15, 17}, set(range(10, 20)))
        for wrong, batch in product(patterns, (False, True)):
            with self.subTest(wrong=wrong, batch=batch):
                base, head = Target(), Draft(wrong)
                out, stats = speculative_greedy(base, head, 10, residual(0), 11, 3, batch_verify=batch)
                self.assertEqual(out, list(range(10, 21)))
                expected = Target()
                expected.verify(out[:-1])
                self.assertEqual(base.history, expected.history)
                self.assertEqual(base.recurrent, expected.recurrent)
                self.assertEqual(head.history, list(enumerate(out[:-1])))
                self.assertEqual(stats["replayed_prefixes"] > 0, bool(wrong) and batch)
                if not batch:
                    self.assertEqual(stats["target_calls"], len(out) - 1)

    def test_canonical_mode_keeps_base_ids_when_chunked_math_changes_a_near_tie(self):
        class NearTie(Target):
            def verify(self, ids):
                result = super().verify(ids)
                if len(ids) > 1:
                    result[1] = (77, result[1][1])
                return result
        out, _ = speculative_greedy(NearTie(), Draft(set()), 10, residual(0), 6)
        self.assertEqual(out, list(range(10, 16)))

    def test_prefix_restore_preserves_each_rejection_position(self):
        class PrefixTarget(Target):
            def __init__(self):
                super().__init__()
                self.restored = []

            def restore_prefix(self, checkpoint, ids, count):
                self.restore(checkpoint)
                self.verify(ids[:count])
                self.restored.append(count)

        for wrong, expected_count in (({10}, 1), ({11}, 2), ({12}, 3)):
            with self.subTest(wrong=wrong):
                base, head = PrefixTarget(), Draft(wrong)
                out, stats = speculative_greedy(base, head, 10, residual(0), 8, 3, batch_verify=True)
                expected = Target()
                expected.verify(out[:-1])
                self.assertEqual(base.checkpoint(), expected.checkpoint())
                self.assertEqual(out, list(range(10, 18)))
                self.assertIn(expected_count, base.restored)
                self.assertEqual(stats["replayed_prefixes"], 0)

    def test_fixed_budget_and_recurrent_state_for_all_supported_depths(self):
        class Recurrent(Target):
            def verify(self, ids):
                super().verify(ids)
                # Canonical calls must commit just one token even when the draft is wrong.
                assert len(ids) == 1
                return [(self.recurrent % 17, residual(self.recurrent))]

        for depth, count in product(range(1, 8), range(1, 26)):
            with self.subTest(depth=depth, count=count):
                actual, head, expected = Recurrent(), Draft({3, 9, 12}), Recurrent()
                tokens, stats = speculative_greedy(actual, head, 4, residual(0), count, depth)
                baseline = [4]
                pairs = []
                while len(baseline) < count:
                    pairs.append((expected.recurrent, baseline[-1]))
                    baseline.append(expected.verify([baseline[-1]])[0][0])
                self.assertEqual(tokens, baseline)
                self.assertEqual(actual.checkpoint(), expected.checkpoint())
                self.assertEqual(head.history, pairs)
                self.assertEqual(stats["target_calls"], count - 1)

    def test_zero_and_one_token_generate_without_a_forward(self):
        for n in (0, 1):
            base, head = Target(), Draft(set())
            out, stats = speculative_greedy(base, head, 9, residual(0), n)
            self.assertEqual(out, [9][:n])
            self.assertEqual(stats["verification_blocks"], 0)
            self.assertEqual(base.history, [])
            self.assertEqual(head.history, [])


class MTPFusionTest(unittest.TestCase):
    def test_small_router_gemv(self):
        from native_forward import ForwardDevice

        build = Path(__file__).resolve().parents[1] / "build"
        d = ForwardDevice(build / "stage_device.dylib", build / "stages.metallib")
        self.addCleanup(d.close)
        rng = np.random.default_rng(59)
        shape = (256, 2048)
        def bf16(x):
            u = x.view(np.uint32)
            return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        def fp32(bits):
            return (bits.astype(np.uint32) << 16).view(np.float32)
        w = bf16(rng.normal(size=shape).astype(np.float32))
        inputs = bf16(rng.normal(size=(4, 2048)).astype(np.float32))
        wh, xh = d.upload(w), d.upload(inputs)
        expected = []
        for row in fp32(inputs):
            products = (row * fp32(w)).reshape(256, 16, 32, 4)
            sums = np.zeros((256, 32), np.float32)
            for block in range(16):
                for item in range(4):
                    sums += products[:, block, :, item]
            for stride in (16, 8, 4, 2, 1):
                sums[:, :stride] += sums[:, stride:2 * stride]
            expected.append(bf16(sums[:, 0]))
        for rows in range(1, 5):
            output = d.alloc(rows * 256 * 2)
            d.op("moe_router_vector", [xh, wh, output], [2048, 256], (256, rows, 1))
            d.flush()
            np.testing.assert_array_equal(d.read(output, (rows, 256), np.uint16), expected[:rows])

    def test_embedding_projects_once_and_broadcasts_to_four_normalized_streams(self):
        from native_forward import ForwardDevice

        build = Path(__file__).resolve().parents[1] / "build"
        device = ForwardDevice(build / "stage_device.dylib", build / "stages.metallib")
        self.addCleanup(device.close)
        weights = {}
        for name, width, norm in (("embedding", 2048, 0x3F80), ("hidden", 8192, 0)):
            weights[f"mtp.pre_fc_norm_{name}.weight"] = device.upload(np.full(width, norm, np.uint16))
            # An affine Q8 identity makes every packed projection observable.
            for field, data in (("weight", np.eye(2048, dtype=np.uint8).view(np.uint32)),
                                ("scales", np.full((2048, 32), 0x3F80, np.uint16)),
                                ("biases", np.zeros((2048, 32), np.uint16))):
                weights[f"mtp.fc_{name}.{field}"] = device.upload(data)

        rng = np.random.default_rng(31)
        for rows in range(1, 9):
            embedding = rng.choice(np.array([-1., 1.], np.float32), (rows, 2048))
            hidden = rng.choice(np.array([-1., 1.], np.float32), (rows, 4, 2048))
            expected = 2 * embedding[:, None] + hidden
            def bf16(x):
                return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)
            with device.scratch_scope():
                output = fuse_inputs(device, weights, device.upload(bf16(embedding)),
                                     device.upload(bf16(hidden)), rows)
                device.flush()
                np.testing.assert_array_equal(device.read(output, hidden.shape, np.uint16),
                                              bf16(expected))


if __name__ == "__main__":
    unittest.main()
