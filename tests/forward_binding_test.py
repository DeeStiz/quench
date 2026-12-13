"""Check typed Metal reads of checkpoint payloads behind odd-length headers."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_forward import ForwardDevice


class BindingTest(unittest.TestCase):
    def test_failed_prefix_restore_invalidates_session(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from native_forward import NativeForward

        engine = NativeForward.__new__(NativeForward)
        engine.failed = False
        engine.serial = 1
        engine.recurrent = {}
        engine.d = SimpleNamespace(graph=[], verify_state_buffers={})
        engine.ple = SimpleNamespace(restore=Mock(side_effect=RuntimeError("restore failed")))
        checkpoint = SimpleNamespace(owner=engine, serial=0, ple=None)
        with self.assertRaisesRegex(RuntimeError, "restore failed"):
            engine.restore_prefix(checkpoint, [1, 2], 1)
        self.assertTrue(engine.failed)

    def test_prepare_rejects_equal_size_layout_changes(self):
        """A partial checkpoint should reach the up projection only with valid inputs."""
        import ctypes as ct
        import json
        import math
        from native_decode import declare

        base = "language_model.model.layers.0.attn_hyper_connection."
        norm = "hc_norm.weight"
        down = "input_mix_weight_down."
        layouts = {norm: ("BF16", [8192]),
                   down + "weight": ("U32", [256, 2048]),
                   down + "scales": ("BF16", [256, 128]),
                   down + "biases": ("BF16", [256, 128])}

        def prepare(folder, changes):
            shard = folder / "model.safetensors"
            header, cursor = {}, 0
            for name, (dtype, shape) in (layouts | changes).items():
                end = cursor + math.prod(shape) * (4 if dtype in ("U32", "F32") else 2)
                header[base + name] = dict(dtype=dtype, shape=shape, data_offsets=[cursor, end])
                cursor = end
            data = json.dumps(header).encode()
            with shard.open("wb") as f:
                f.write(len(data).to_bytes(8, "little") + data)
                f.truncate(f.tell() + cursor)
            (folder / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": dict.fromkeys(header, shard.name)}))
            d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
            try:
                d._bind_native(folder, 0)
                weights, _ = d.native_weights[0]
                lib = d.api
                declare(lib)
                for i in range(lib.qd_weights_count(weights)):
                    t = lib.qd_weights_tensor(weights, i).contents
                    shape = header[t.name.decode()]["shape"]
                    self.assertEqual((t.rank, t.rows, t.columns),
                                     (len(shape), shape[0], shape[1] if len(shape) > 1 else 0))
                model = lib.qd_model_new(256, 1, (ct.c_uint8 * 1)(0), 0)
                self.assertTrue(model)
                try:
                    self.assertEqual(lib.qd_model_bind_weights(model, weights), 0)
                    self.assertNotEqual(lib.qd_prepare(model), 0)
                    return lib.qd_error(model).decode()
                finally:
                    lib.qd_model_free(model)
            finally:
                d.close()

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(prepare(Path(tmp), {}), "missing binding " + base + "input_mix_weight_up.weight")
        for name, (dtype, shape) in layouts.items():
            wrong = [("F32" if dtype == "U32" else "F16", shape)]
            if len(shape) == 1:
                wrong.append((dtype, shape + [1]))
            else:
                wrong.extend([(dtype, shape[::-1]), (dtype, [math.prod(shape)])])
            for layout in wrong:
                with self.subTest(name=name, layout=layout), tempfile.TemporaryDirectory() as tmp:
                    self.assertEqual(prepare(Path(tmp), {name: layout}), "unexpected tensor layout " + base + name)

    def test_checkpoint_view_cache_rechecks_extent_metadata(self):
        from unittest.mock import patch
        import native_forward

        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights"
            path.write_bytes(bytes(range(128)))
            mapping = np.memmap(path, dtype=np.uint8, mode="r")
            d.bind_extents(Path(tmp), {"weights": {"shard": path.name, "offset": 0, "bytes": 128}})
            with patch("native_forward.file_extent", wraps=native_forward.file_extent) as extent:
                original = d.upload(mapping)
                self.assertEqual(d.upload(mapping), original)
                self.assertEqual(extent.call_count, 1)
                mapping.offset = 16
                d.upload(mapping)
                self.assertEqual(extent.call_count, 2)

    def test_saved_operation_reuses_bindings_and_keeps_parameters_distinct(self):
        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        d.cache_operations = True
        source = d.upload(np.array([1, 2, 3, 4], dtype=np.uint16))
        target = d.alloc(8)
        d.op("forward_copy_bf16", [source, target], [4], (1, 1, 1), 128)
        d.flush()
        d.view(source, (4,), np.uint16)[:] = [5, 6, 7, 8]
        d.op("forward_copy_bf16", [source, target], [4], (1, 1, 1), 128)
        self.assertEqual(len(d.saved_operations), 1)
        d.flush()
        np.testing.assert_array_equal(d.read(target, (4,), np.uint16), [5, 6, 7, 8])
        d.op("forward_copy_bf16", [source, target], [2], (1, 1, 1), 128)
        self.assertEqual(len(d.saved_operations), 2)
        d.flush()

    def test_saved_parameter_update_is_visible_to_replay(self):
        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        source = d.upload(np.array([1, 2, 3, 4], dtype=np.uint16))
        target = d.upload(np.zeros(4, dtype=np.uint16))
        d.op("forward_copy_bf16", [source, target], [2], (1, 1, 1), 128)
        saved = d.api.stage_save_range(0, 1)
        self.assertGreaterEqual(saved, 0)
        d.flush()
        np.testing.assert_array_equal(d.read(target, (4,), np.uint16), [1, 2, 0, 0])
        self.assertEqual(d.api.stage_patch_saved_u32(saved, 0, 0, 4), 0)
        self.assertNotEqual(d.api.stage_patch_saved_u32(saved, 1, 0, 4), 0)
        self.assertNotEqual(d.api.stage_patch_saved_u32(saved, 0, 8, 4), 0)
        self.assertEqual(d.api.stage_replay_saved(saved), 0)
        d.graph.append(("forward_copy_bf16", (source, target)))
        d.flush()
        np.testing.assert_array_equal(d.read(target, (4,), np.uint16), [1, 2, 3, 4])

    def test_sparse_mask_padded_dispatch_preserves_logical_rows(self):
        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        rows, past = 3, 2050
        width = (past + rows + 3) // 4
        padded = ((width + 31) // 32) * 32
        picks = d.upload(np.tile(np.arange(512, dtype=np.uint32), rows))
        original = d.alloc(rows * width)
        extended = d.alloc(rows * padded)
        d.flat("attention_mask_blocks", [picks, original], rows * width, width, rows, past)
        d.op("attention_mask_blocks", [picks, extended], [width, rows, past],
             ((rows * padded + 127) // 128, 1, 1), 128)
        d.flush()
        np.testing.assert_array_equal(d.read(original, (rows, width), np.uint8),
                                      d.read(extended, (rows, width), np.uint8))

    def test_unaligned_uint32_and_bf16_in_affine_projection(self):
        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard"
            blob = Path(tmp) / "blob"
            path.symlink_to(blob)
            manifest = {}
            with blob.open("wb") as file:
                file.write(b"odd")
                # Dot([1]*64, [1,2,3,4]*16) = 160, with exactly one BF16 group.
                for name, data in (
                    ("input", np.full(64, 0x3F80, "<u2")),
                    ("weight", np.full(16, 0x04030201, "<u4")),
                    ("scales", np.array([0x3F80], "<u2")),
                    ("biases", np.array([0], "<u2")),
                ):
                    manifest[name] = dict(shard=path.name, offset=file.tell(), bytes=data.nbytes)
                    file.write(data.tobytes())
            handles = d.bind_extents(Path(tmp), manifest)
            weight = manifest["weight"]
            source = np.memmap(path, mode="r", dtype="<u4", offset=weight["offset"], shape=(16,))
            self.assertEqual(d.upload(source), handles["weight"])
            sub = d.upload(source[1:4])
            self.assertIn(sub, d.mapped)
            self.assertEqual(sub, d.upload(source[1:4]))
            np.testing.assert_array_equal(d.view(sub, (3,), "uint32"), source[1:4])
            dense = np.memmap(path, mode="r", dtype="<u2", offset=manifest["input"]["offset"], shape=(64,))
            aligned_copy = d.upload(dense[1:])
            self.assertNotIn(aligned_copy, d.byte_aligned)
            self.assertIn(aligned_copy, d.mapped)
            np.testing.assert_array_equal(d.view(aligned_copy, (63,), "uint16"), dense[1:])

            # A nested slice can both lose and recover natural GPU alignment.
            with path.open("rb") as file:
                mapped = d.map_file(file.fileno(), 0, 64)
            odd = d.mapped_slice(mapped, 1, 48)
            with self.assertRaisesRegex(ValueError, "aligned weight binding"):
                d.op("hc_norm", [mapped, odd, d.dummy], [], (1, 1, 1))
            copy = d.aligned_weight(odd)
            self.assertEqual(copy, d.aligned_weight(odd))
            self.assertNotIn(copy, d.byte_aligned)
            self.assertIn(copy, d.mapped)
            np.testing.assert_array_equal(d.view(copy, (48,), "uint8"),
                                          d.view(odd, (48,), "uint8"))
            aligned = d.mapped_slice(odd, 15, 16)
            self.assertNotIn(aligned, d.byte_aligned)
            self.assertEqual(d.view(aligned, (16,), "uint8").tobytes(), blob.read_bytes()[16:32])

            output = d.alloc(2)
            parameters = [handles[key] for key in ("input", "weight", "scales", "biases")]
            d.op("affine_vector", [*parameters, output, d.dummy, d.dummy],
                 [64, 1, 8, 64, 0], (1, 1, 1))
            d.flush()
            self.assertEqual(d.read(output, (1,), np.uint16).item(), 0x4320)


    def test_native_backbone_bind_of_odd_payload(self):
        import json
        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        tensors = (
            ("language_model.input", "BF16", np.full(64, 0x3F80, "<u2")),
            ("language_model.p.weight", "U32", np.full(16, 0x04030201, "<u4")),
            ("language_model.p.scales", "BF16", np.array([0x3F80], "<u2")),
            ("language_model.p.biases", "BF16", np.array([0], "<u2")),
            ("mtp.norm", "BF16", np.zeros(8, "<u2")),
        )
        header, at = {}, 0
        for name, dtype, data in tensors:
            header[name] = {"dtype": dtype, "shape": [data.size], "data_offsets": [at, at + data.nbytes]}
            at += data.nbytes
        text = json.dumps(header).encode()
        text += b" " * ((len(text) + 1) % 2)  # odd payload start
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "model.safetensors"
            shard.write_bytes(len(text).to_bytes(8, "little") + text +
                              b"".join(data.tobytes() for *_, data in tensors))
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(
                {"metadata": {}, "weight_map": {name: shard.name for name, *_ in tensors}}))
            handles = d.bind_backbone(tmp, None)
            self.assertEqual(sorted(handles), sorted(name for name, *_ in tensors[:4]))
            dense = handles["language_model.input"]
            self.assertNotIn(dense, d.byte_aligned)
            self.assertEqual(d.copied_bytes, 128)
            for stem in ("weight", "scales", "biases"):
                handle = handles["language_model.p." + stem]
                self.assertIn(handle, d.affine_handles)
                self.assertEqual(d.address_remainders[handle] % 2, 1)
            self.assertEqual(d.file_bytes, 68)
            np.testing.assert_array_equal(d.view(dense, (64,), "uint16"), tensors[0][2])
            output = d.alloc(2)
            parameters = [handles["language_model." + key]
                          for key in ("input", "p.weight", "p.scales", "p.biases")]
            d.op("affine_vector", [*parameters, output, d.dummy, d.dummy],
                 [64, 1, 8, 64, 0], (1, 1, 1))
            d.flush()
            self.assertEqual(d.read(output, (1,), np.uint16).item(), 0x4320)
        other = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(other.close)
        with self.assertRaisesRegex(ValueError, "missing: No such file"):
            other.bind_backbone(Path(tmp) / "missing", None)

    def test_native_index_slices_aligned_copies_and_mtp(self):
        import json
        from native_stages import Weights
        d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        self.addCleanup(d.close)
        rng = np.random.default_rng(5)
        tensors = []
        for stem, rows in (("language_model.l.self_attn.indexer.index_qk_proj.", 640),
                           ("language_model.l.mlp.shared_expert.down_proj.", 2),
                           ("mtp.layers.0.self_attn.indexer.index_qk_proj.", 640)):
            tensors += [(stem + "weight", "U32", rng.integers(0, 2**32, (rows, 3), "<u4")),
                        (stem + "scales", "BF16", rng.integers(0, 2**16, (rows, 1), "<u2")),
                        (stem + "biases", "BF16", rng.integers(0, 2**16, (rows, 1), "<u2"))]
        header, at = {}, 0
        for name, dtype, data in tensors:
            header[name] = {"dtype": dtype, "shape": list(data.shape), "data_offsets": [at, at + data.nbytes]}
            at += data.nbytes
        text = json.dumps(header).encode()
        text += b" " * ((len(text) + 1) % 2)  # odd payload start
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "model.safetensors"
            shard.write_bytes(len(text).to_bytes(8, "little") + text +
                              b"".join(data.tobytes() for *_, data in tensors))
            (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(
                {"metadata": {}, "weight_map": {name: shard.name for name, *_ in tensors}}))
            weights = Weights(tmp)
            handles = d.bind_backbone(tmp, None)
            self.assertEqual(len(handles), 6)
            allocated = len(d.sizes)
            for suffix in ("weight", "scales", "biases"):
                name = "language_model.l.self_attn.indexer.index_qk_proj." + suffix
                view = weights.tensor(name)[..., 512:640, :]
                handle = d.upload(view)  # the C view, not a new buffer
                self.assertEqual(len(d.sizes), allocated)
                self.assertNotEqual(handle, handles[name])
                self.assertIn(handle, d.byte_aligned)
                np.testing.assert_array_equal(d.view(handle, view.shape, view.dtype), view)
            d.native_align(".mlp.shared_expert.down_proj.")
            d.native_align(".mlp.shared_expert.down_proj.")  # idempotent
            names = dict(d.native_names())
            for suffix in ("weight", "scales", "biases"):
                name = "language_model.l.mlp.shared_expert.down_proj." + suffix
                source = handles[name]
                self.assertIn(source, d.byte_aligned)
                copy = d.aligned_weight(source)
                self.assertEqual(copy, names[name + "@aligned"])
                self.assertNotIn(copy, d.byte_aligned)
                np.testing.assert_array_equal(d.view(copy, (d.sizes[copy],), "uint8"),
                                              d.view(source, (d.sizes[source],), "uint8"))
            self.assertEqual(sum(n.endswith("[512:640]") for n in names), 3)
            self.assertEqual(sum(n.endswith("@aligned") for n in names), 3)
            mtp = d.bind_mtp(tmp)
            self.assertEqual(sum(n.startswith("mtp.") for n in mtp), 3)
            self.assertEqual(sum(n.endswith("[512:640]") for n, _ in d.native_names()), 6)
            with self.assertRaisesRegex(ValueError, "already bound"):
                d.bind_mtp(tmp)

class BarrierCacheTest(unittest.TestCase):
    def test_cache_keys_include_buffer_bindings_and_stays_bounded(self):
        from collections import defaultdict
        from unittest.mock import Mock

        device = ForwardDevice.__new__(ForwardDevice)
        device.barriers = "hazards"
        device.barrier_plans = {}
        device.graph = []
        device.cpu_cursor = defaultdict(int)
        device.gpu_seconds = 0
        device.api = Mock()
        device.api.stage_gpu_seconds.return_value = 0.1
        device.plan = Mock(side_effect=lambda: [False] * len(device.graph))
        device.run_range = Mock(return_value=0.1)

        def submit(binding):
            device.graph.append(("kernel", (binding,)))
            device.flush()

        submit(1)
        submit(1)
        self.assertEqual(device.plan.call_count, 1)
        for binding in range(2, 11):
            submit(binding)
        self.assertEqual(device.plan.call_count, 10)
        self.assertEqual(len(device.barrier_plans), 8)
        submit(1)
        self.assertEqual(device.plan.call_count, 11)


if __name__ == "__main__":
    unittest.main()
