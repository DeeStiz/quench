"""Run a boundary-writing tool with multi-row layer traces reduced to sampled rows.

Usage: python tests/sampled_boundaries.py TOOL.py [tool arguments]

A 2,048-row chunk traces 40 layers x 2,048 rows x 4 streams x 8,192 BF16
values, about 5.4 GB per step. This wrapper keeps every 31st row and the last
16 rows of each layer and the mixer, so a pinned oMLX reference
(tools/forward_reference.py) and the native runner (tests/reference/reference_generate.py
or tests/large_chunk_reference.py) can be compared with tools/check_accuracy.py
in a few hundred megabytes. The stride is odd, so the sampled rows fall at
varying positions within 64-row tiles; attention and the recurrent state carry
any row's error into later rows. Logits and single-row steps are unchanged.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

STRIDE, TAIL = 31, 16


def sample(name, array):
    if name == "logits" or array.ndim < 2:
        return array
    axis = 1 if array.ndim >= 3 and array.shape[0] == 1 else 0
    rows = array.shape[axis]
    if rows <= TAIL:
        return array
    keep = sorted(set(range(0, rows, STRIDE)) | set(range(rows - TAIL, rows)))
    return np.take(array, keep, axis=axis)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    tool = Path(sys.argv[1]).resolve()
    savez = np.savez

    def sampled(file, *args, **arrays):
        return savez(file, *args, **{k: sample(k, np.asarray(v)) for k, v in arrays.items()})

    np.savez = sampled
    sys.path.insert(0, str(tool.parent))
    sys.argv = [str(tool), *sys.argv[2:]]
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()
