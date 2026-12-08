"""Read checkpoint tensor metadata and expose read-only NumPy views of each shard."""

import json
import math
from pathlib import Path

import numpy as np


def file_extent(array):
    """Identify the actual byte range of a contiguous memmap view within its file."""
    root = array
    while isinstance(root.base, np.memmap):
        root = root.base
    offset = root.offset + array.ctypes.data - root.ctypes.data
    return str(root.filename), offset, array.nbytes


class Weights:
    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_bytes()
        )["weight_map"]
        self.headers = {}
        self._shards = {}
        self._views = None

    def share_views(self):
        """Cache tensor views across decode steps using at most one descriptor per shard."""
        if self._views is None:
            self._views = {}

    def tensor(self, key):
        if self._views is not None and key in self._views:
            return self._views[key]
        path = self.root / self.index[key]
        if path not in self.headers:
            with path.open("rb") as file:
                n = int.from_bytes(file.read(8), "little")
                self.headers[path] = json.loads(file.read(n)), n + 8
        header, base = self.headers[path]
        field = header[key]
        dtype = np.dtype({"U32": "<u4", "BF16": "<u2", "I64": "<i8", "F32": "<f4"}[field["dtype"]])
        shape = tuple(field["shape"])
        begin, end = field["data_offsets"]
        if begin < 0 or end - begin != math.prod(shape) * dtype.itemsize:
            raise ValueError(key)
        if self._views is None:
            return np.memmap(path, dtype=dtype, mode="r", offset=base + begin, shape=shape)
        if path not in self._shards:
            self._shards[path] = np.memmap(path, dtype=np.uint8, mode="r")
        shard = self._shards[path]
        if base + end > shard.nbytes:
            raise ValueError(key)
        result = shard[base + begin:base + end].view(dtype).reshape(shape)
        # NumPy normally inherits the parent map's offset when slicing. Keep
        # the tensor's true origin for callers building native extent manifests.
        result.offset = base + begin
        self._views[key] = result
        return result
