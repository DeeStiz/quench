"""Run the large-chunk reference with each layer fed pinned oMLX's previous boundary.

Usage: python tests/teacher_forced.py REFERENCE MODEL --boundaries DIR --ids ... [flags]

REFERENCE is a tools/forward_reference.py --boundaries directory for the same
IDs and chunk. At every step, layer i reads oMLX's merged layer i-1 output
(the PLE layer reads it before its residual addition). The final mixer keeps
layer 39's own unrounded residual, branch and gates, which it merges itself;
forcing it with the rounded boundary would add a rounding oMLX does not make.
tools/check_forward.py then compares each layer
on identical inputs, so one rounding difference cannot spread through later
layers. IDs here follow the forced states; check greedy IDs with an unforced run.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_chunk_reference as large  # noqa: E402
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
import native_forward  # noqa: E402

LAYER = re.compile(r"\.layers\.(\d+)$")


def main():
    reference = Path(sys.argv.pop(1))
    state = {"step": -1, "file": None, "owner": None}

    def boundary(device, index, rows):
        padded = (rows + 31) // 32 * 32
        values = np.zeros((padded, 8192), np.uint16)
        values[:rows] = state["file"][f"layer_{index}"][0]
        return device.upload(values)

    Forward = native_forward.NativeForward
    forward, encode_layer = Forward.forward, Forward.encode_layer
    ple_encode = large.ple_encode

    def stepped(self, token_ids, *args, **kwargs):
        state["step"] += 1
        state["owner"] = self
        state["file"] = np.load(reference / f"step-{state['step']}.npz")
        return forward(self, token_ids, *args, **kwargs)

    def forced_layer(self, prefix, streams, token_ids, start, **kwargs):
        index = int(LAYER.search(prefix).group(1))
        if index and index not in self.ple_layers:
            streams = boundary(self.d, index - 1, len(token_ids))
            kwargs["write"] = None
        return encode_layer(self, prefix, streams, token_ids, start, **kwargs)

    def forced_ple(self, hidden, token_ids, start, padded_rows=None):
        layers = sorted(state["owner"].ple_layers)
        if len(layers) != 1 or not layers[0]:
            raise ValueError("expected one PLE layer after layer 0")
        hidden = boundary(self.d, layers[0] - 1, len(token_ids))
        return ple_encode(self, hidden, token_ids, start, padded_rows)

    Forward.forward, Forward.encode_layer = stepped, forced_layer
    large.ple_encode = forced_ple
    large.main()


if __name__ == "__main__":
    main()
