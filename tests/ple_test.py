"""Check native Qwen4 PLE row lookup, residual output, and both history windows."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_ple import NativePLE, NGramRows, PREFIX
from native_forward import ForwardDevice
from native_stages import Weights


def reference(weights, checkpoint):
    import mlx.core as mx
    import mlx.nn as nn
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer, configure_ple_runtime

    configure_ple_runtime(checkpoint, "mmap")
    config = json.loads((checkpoint / "config.json").read_bytes())["text_config"]
    layer = Qwen4ExpPLELayer(TextConfig.from_dict(config), 1, 0)

    def weight(name):
        raw = weights.tensor(PREFIX + name)
        value = mx.array(np.asarray(raw))
        return value.view(mx.bfloat16) if raw.dtype == np.uint16 else value

    for name, columns in (("key_proj", 8192), ("value_proj", 2048)):
        proj = nn.QuantizedLinear(2048, columns, bias=False, group_size=64, bits=8)
        for field in ("weight", "scales", "biases"):
            setattr(proj, field, weight(name + "." + field))
        setattr(layer, name, proj)
    for name in ("norm_key", "norm_query", "norm_conv", "conv1d"):
        layer[name].weight = weight(name + ".weight")
    layer.ple_embedding.ngram_embedding.weight_scale = weight("ple_embedding.ngram_embedding.weight_scale")
    return layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("device", type=Path)
    parser.add_argument("metallib", type=Path)
    parser.add_argument("--host", action="store_true")
    args = parser.parse_args()
    weights = Weights(args.checkpoint)
    table = NGramRows(weights, args.checkpoint)
    eos = table.eos
    sizes = (1, 2, 3, 4, 1, 1, 1, 1, 1, 1, 5, 6, 7, 8)
    ids = [37, 37, eos, 37, 37, 248318, 42, 2, 7, eos, eos, 19, 19, 19, 256, 1]
    ids += [eos, 4, 4, 2048, 248318, 97, 103, 121] * 4
    ids = ids[:sum(sizes)]
    indices, history = table.indices(ids, (eos, eos))
    assert indices[:16] == indices[48:64] and history == tuple(ids[-2:])
    serial = table.gather(indices)
    assert len(serial) == len(ids) * 16 * 20
    import ctypes
    assert table.attach_reader(ctypes.CDLL(str(args.device)))
    assert np.array_equal(table.gather(indices), serial)
    rng = np.random.default_rng(7)
    spread = [int(i) for i in rng.integers(0, table.stops[-1], 64)] + indices[:5]
    assert np.array_equal(table.gather(spread), table.gather_serial(spread))
    table.close()
    if args.host:
        print("PLE host row lookup passed")
        return

    import mlx.core as mx
    layer = reference(weights, args.checkpoint)
    from mlx_vlm.models.cache import ArraysCache
    cache = ArraysCache(size=4)
    mx_ids = mx.array(ids, dtype=mx.int64)[None]
    padded = mx.concatenate([mx.full((1, 2), eos, dtype=mx.int64), mx_ids], axis=1)
    reference_indices = np.asarray(layer.ple_embedding._ngram_indices(padded, len(ids)))
    np.testing.assert_array_equal(indices, reference_indices.ravel())
    device = ForwardDevice(args.device, args.metallib)
    extents = {}
    for name, shard in weights.index.items():
        if name.startswith(PREFIX) and ".shards." not in name:
            tensor = weights.tensor(name)
            extents[name] = {"shard": shard, "offset": tensor.offset, "bytes": tensor.nbytes}
    device.bind_extents(args.checkpoint, extents)
    ple = NativePLE(device, weights, args.checkpoint)
    for stem in ("key_proj", "value_proj"):
        for field in ("weight", "scales", "biases"):
            assert ple.params[f"{stem}.{field}"] in device.mapped
    rng = np.random.default_rng(38492)
    try:
        start = 0
        for size in sizes:
            values = mx.array(rng.standard_normal((1, size, 8192)).astype(np.float32) * .2).astype(mx.bfloat16)
            tokens = ids[start:start + size]
            input_handle = device.upload(values)
            snapshot = ple.checkpoint()
            out = ple.encode(input_handle, tokens, start, 32)
            device.flush()
            actual = device.read(out, (32, 8192), np.uint16)
            assert not np.any(actual[size:])
            delta = layer(values, mx.array(tokens)[None], cache, None)
            expected = np.asarray((values + delta).view(mx.uint16))[0]
            np.testing.assert_array_equal(actual[:size], expected,
                                          err_msg=f"PLE residual at position {start}, width {size}")
            history = np.asarray(cache[3])[0]
            np.testing.assert_array_equal(ple.history, history)
            old_state = np.asarray(cache[2].view(mx.uint16))[0]
            ring = device.read(ple.conv_state, (9, 8192), np.uint16)
            order = (np.arange(9) + start + size) % 9
            np.testing.assert_array_equal(ring[order], old_state,
                                          err_msg=f"PLE history at position {start}, width {size}")
            if start == 6:
                ple.restore(snapshot)
                again = ple.encode(input_handle, tokens, start, 32)
                device.flush()
                np.testing.assert_array_equal(device.read(again, actual.shape, np.uint16), actual)
            start += size
        print(f"PLE parity passed for {start} tokens, 1 to 8 rows, EOS, FIR wrap and rollback")
    finally:
        ple.close()
        device.close()


if __name__ == "__main__":
    main()
