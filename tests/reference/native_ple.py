"""Qwen4's file-backed n-gram embedding and short, stateful PLE forward."""

from bisect import bisect_right
from contextlib import ExitStack
import json
import ctypes as ct
import operator
import os
from pathlib import Path

import numpy as np

from native_stages import VERIFY_ROWS, multi_row_kernel, three_rows_kernel


PREFIX = "language_model.model.layers.1.ple."


class NGramRows:
    """Resolve global table rows from checkpoint I64 constants and read only those rows."""

    def __init__(self, weights, checkpoint):
        cfg = json.loads((Path(checkpoint) / "config.json").read_bytes())
        cfg = cfg.get("text_config", cfg)
        self.eos = cfg["eos_token_id"]
        if isinstance(self.eos, list):
            self.eos = self.eos[0]
        self.vocab = cfg["vocab_size"]
        self.ngram = cfg["ngram_size"]
        self.heads = cfg["heads_per_ngram"]
        if (self.ngram, self.heads, cfg["ple_embed_dim"], cfg["ple_layer_ids"]) != (3, 8, 2048, [2]):
            raise ValueError("unsupported Qwen4 PLE configuration")

        def constants(name, length):
            data = weights.tensor(PREFIX + "ple_embedding." + name)
            if data.dtype != np.dtype("<i8") or data.shape != (length,):
                raise ValueError(f"invalid PLE hash table {name}")
            return tuple(map(int, data))

        self.multipliers = constants("layer_multipliers", 3)
        self.sizes = constants("ngram_heads_vocab_sizes", 16)
        self.offsets = constants("ngram_heads_offsets", 16)
        if min(self.sizes) <= 0 or self.offsets != tuple(np.cumsum((0,) + self.sizes[:-1])):
            raise ValueError("invalid PLE head ranges")
        if any(m < 0 or (self.vocab - 1) * m >= 2**63 for m in self.multipliers):
            raise ValueError("invalid PLE hash multipliers")

        # Set by attach_reader when the native library can read rows concurrently.
        self.reader = None
        self.tables = []
        self.stops = []
        self.files = ExitStack()
        open_files = {}
        try:
            for index in range(cfg["split_ngram_parts"]):
                parts = []
                nrows = None
                for field, width, dtype in (("weight", 16, "<u4"), ("scales", 4, "<u2"),
                                             ("biases", 4, "<u2")):
                    key = f"{PREFIX}ple_embedding.ngram_embedding.shards.{index}.{field}"
                    tensor = weights.tensor(key)
                    if tensor.ndim != 2 or tensor.shape[1] != width or tensor.dtype != np.dtype(dtype):
                        raise ValueError(f"invalid packed PLE table {key}")
                    if nrows is not None and tensor.shape[0] != nrows:
                        raise ValueError(f"unequal PLE table rows in shard {index}")
                    nrows = tensor.shape[0]
                    path = Path(tensor.filename)
                    if path not in open_files:
                        open_files[path] = self.files.enter_context(path.open("rb", buffering=0))
                    parts.append((open_files[path].fileno(), tensor.offset, tensor.strides[0]))
                self.tables.append(parts)
                self.stops.append((self.stops[-1] if self.stops else 0) + nrows)
            if self.stops[-1] < self.offsets[-1] + self.sizes[-1]:
                raise ValueError("PLE tables do not cover the head ranges")
        except BaseException:
            self.files.close()
            raise

    def indices(self, ids, previous):
        history = list(previous)
        if len(history) != 2:
            raise ValueError("PLE requires two preceding tokens")
        selected = []
        for value in ids:
            token = operator.index(value)
            if not 0 <= token < self.vocab:
                raise ValueError("token outside checkpoint vocabulary")
            older, last = history
            # An EOS belongs to its preceding segment. The following token
            # sees EOS padding for all positions on the other side of it.
            if last == self.eos:
                older = self.eos
            mixed = (token * self.multipliers[0]) ^ (last * self.multipliers[1])
            triple = mixed ^ (older * self.multipliers[2])
            selected.extend(offset + (mixed if h < self.heads else triple) % size
                            for h, (offset, size) in enumerate(zip(self.offsets, self.sizes)))
            history = [last, token]
        return selected, tuple(history)

    def attach_reader(self, api):
        """Use the native concurrent reader; cold rows otherwise cost one SSD wait each."""
        fn = getattr(api, "stage_pread_gather", None)
        if fn is None:
            return False
        fn.argtypes = [ct.c_void_p] * 4 + [ct.c_uint32, ct.c_void_p]
        fn.restype = ct.c_int
        self.reader = fn
        return True

    def _locate(self, index):
        if not 0 <= index < self.stops[-1]:
            raise ValueError("invalid global PLE row")
        shard = bisect_right(self.stops, index)
        return self.tables[shard], index - (self.stops[shard - 1] if shard else 0)

    def gather(self, indices):
        if self.reader is None:
            return self.gather_serial(indices)
        indices = [operator.index(i) for i in indices]
        unique = list(dict.fromkeys(indices))
        pieces = 3 * len(unique)
        fds = np.empty(pieces, np.int32)
        offsets = np.empty(pieces, np.uint64)
        sizes = np.empty(pieces, np.uint32)
        targets = np.empty(pieces, np.uint64)
        k = 0
        for slot, index in enumerate(unique):
            parts, row = self._locate(index)
            at = slot * 80
            for fd, offset, stride in parts:
                fds[k], offsets[k], sizes[k], targets[k] = fd, offset + row * stride, stride, at
                at += stride
                k += 1
            if at != slot * 80 + 80:
                raise ValueError("invalid PLE row width")
        rows = np.empty((len(unique), 80), np.uint8)
        if self.reader(fds.ctypes.data, offsets.ctypes.data, sizes.ctypes.data,
                       targets.ctypes.data, pieces, rows.ctypes.data):
            raise OSError("incomplete PLE checkpoint row")
        if len(unique) != len(indices):
            where = {index: slot for slot, index in enumerate(unique)}
            rows = rows[[where[i] for i in indices]]
        return rows.reshape(-1).view(np.uint32)

    def gather_serial(self, indices):
        # Each logical row has 64 code bytes, eight scale bytes and eight bias
        # bytes. The checkpoint's 128 table partitions share seven shard files.
        result = bytearray(80 * len(indices))
        loaded = {}
        for position, index in enumerate(indices):
            if index not in loaded:
                if not 0 <= index < self.stops[-1]:
                    raise ValueError("invalid global PLE row")
                shard = bisect_right(self.stops, index)
                row = index - (self.stops[shard - 1] if shard else 0)
                pieces = []
                for fd, offset, stride in self.tables[shard]:
                    piece = os.pread(fd, stride, offset + row * stride)
                    if len(piece) != stride:
                        raise OSError("incomplete PLE checkpoint row")
                    pieces.append(piece)
                loaded[index] = b"".join(pieces)
            result[position * 80:(position + 1) * 80] = loaded[index]
        return np.frombuffer(result, dtype=np.uint32)

    def close(self):
        self.files.close()


class NativePLE:
    """Append real tokens to the Layer 1 PLE state and encode its residual addition."""

    def __init__(self, device, weights, checkpoint):
        self.d = device
        self.rows = NGramRows(weights, checkpoint)
        self.rows.attach_reader(getattr(device, "api", None))
        self.params = {}
        try:
            for name, shape in (("norm_key.weight", (8192,)), ("norm_query.weight", (8192,)),
                                ("norm_conv.weight", (8192,)), ("conv1d.weight", (8192, 4, 1)),
                                ("ple_embedding.ngram_embedding.weight_scale", (1,))):
                self._weight(weights, name, shape, np.uint16)
            for name, outputs in (("key_proj", 8192), ("value_proj", 2048)):
                for suffix, columns, dtype in ((".weight", 512, np.uint32),
                                               (".scales", 32, np.uint16),
                                               (".biases", 32, np.uint16)):
                    self._weight(weights, name + suffix, (outputs, columns), dtype)
            self.conv_state = device.upload(np.zeros((9, 8192), dtype=np.uint16))
        except BaseException:
            self.rows.close()
            raise
        self.position = 0
        self.history = (self.rows.eos, self.rows.eos)

    def _weight(self, weights, name, shape, dtype):
        key = PREFIX + name
        tensor = weights.tensor(key)
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"unexpected PLE tensor {key}")
        self.params[name] = self.d.upload(tensor)

    def _project(self, name, source, rows, columns):
        dest = self.d.alloc(rows * columns * 2)
        handles = [source, *(self.params[name + suffix] for suffix in (".weight", ".scales", ".biases")), dest]
        if rows >= 3 and getattr(self.d, "verify_rows", False) and three_rows_kernel(rows, columns, 8):
            self.d.op(three_rows_kernel(rows, columns, 8), handles,
                      [2048, columns, 8, 64], (columns // 4, 1, 1), 64)
        elif rows >= 3 and getattr(self.d, "verify_rows", False):
            self.d.op(multi_row_kernel(rows), handles,
                      [2048, columns, 8, 64], (columns, 1, 1))
        elif rows == 1 or getattr(self.d, "verify_rows", False):
            self.d.op("affine_vector", [*handles, self.d.dummy, self.d.dummy],
                      [2048, columns, 8, 64, 0], (columns, rows, 1))
        elif rows >= 6:
            self.d.op("affine_short_nax", handles, [2048, columns, 8, 64, rows],
                      (columns // 32, 1, 1), 256)
        else:
            self.d.op("affine_short_batch", handles, [2048, columns, 8, 64, rows],
                      (columns // 4, (rows + 3) // 4, 1))
        return dest

    def encode(self, hidden, token_ids, start, padded_rows=None):
        rows = len(token_ids)
        padded = rows if padded_rows is None else padded_rows
        if start != self.position or not 1 <= rows <= 8 or padded < rows:
            raise ValueError("invalid PLE step position or row count")
        if start < 0 or start + rows > 2**31 - 1 or self.d.sizes[hidden] < rows * 8192 * 2:
            raise ValueError("invalid PLE residual extent")
        d = self.d
        ids, next_history = self.rows.indices(token_ids, self.history)
        packed = d.upload(self.rows.gather(ids))
        embedding = d.alloc(rows * 2048 * 2)
        d.flat("ple_dequantize", [packed, self.params["ple_embedding.ngram_embedding.weight_scale"],
                                  embedding], rows * 2048, rows)
        key = self._project("key_proj", embedding, rows, 8192)
        values = self._project("value_proj", embedding, rows, 2048)
        def norm(handle, name):
            out = d.alloc(rows * 8192 * 2)
            d.op("ple_norm", [handle, self.params[name + ".weight"], out], [],
                 (rows * 4, 1, 1), 512)
            return out

        keys, queries = norm(key, "norm_key"), norm(hidden, "norm_query")
        gated = d.alloc(rows * 8192 * 2)
        d.op("ple_gate", [keys, queries, values, gated], [], (rows * 4, 1, 1), 512)
        normed = norm(gated, "norm_conv")
        if getattr(d, "capture_verify_states", False) and 1 < rows <= VERIFY_ROWS:
            if not hasattr(self, "verify_normed"):
                self.verify_normed = d.persistent_alloc(VERIFY_ROWS * 8192 * 2)
            d.copy_bf16(normed, self.verify_normed, rows * 8192)
        output = d.alloc(padded * 8192 * 2)
        d.flat("ple_conv", [hidden, gated, normed, self.conv_state,
                            self.params["conv1d.weight"], output], padded * 8192, rows, start)
        d.flat("ple_save_conv", [normed, self.conv_state], rows * 8192, rows, start)
        self.history = next_history
        self.position += rows
        return output

    def checkpoint(self):
        """Retain the FIR and token windows at a completed forward boundary."""
        if hasattr(self.d, "flush"):
            self.d.flush()
        return self.position, self.history, self.d.read(self.conv_state, (9, 8192), np.uint16)

    def restore(self, checkpoint):
        position, history, state = checkpoint
        if state.shape != (9, 8192) or state.dtype != np.uint16 or len(history) != 2:
            raise ValueError("invalid PLE rollback state")
        if hasattr(self.d, "flush"):
            self.d.flush()
        self.d.view(self.conv_state, state.shape, state.dtype)[:] = state
        self.position, self.history = position, history

    def close(self):
        self.rows.close()
