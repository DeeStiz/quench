"""The Python runner with prompt chunks above 8 rows, as a test reference.

Usage: python tests/large_chunk_reference.py MODEL --chunk 2048 --ids ... [reference_generate.py flags]

tests/reference/reference_generate.py accepts at most 8-row chunks. This wrapper raises
that limit in its own process only, and lets PLE take chunks above 8 rows
with Stage.linear's staged projection. The large-row kernels read the mapped,
byte-aligned checkpoint directly; a kernel that cannot still fails the
device's check rather than copying weights. It then runs reference_generate.py
unchanged, so --python-prefill, --python-decode, --force-ids and
--boundaries produce the reports tools/check_accuracy.py judges against pinned
oMLX (tools/forward_reference.py). It is the reference for porting large
chunks to the C graph; the request path itself stays at 8 rows.

Scratch is capped: once the first chunk starts encoding, new Metal buffers
may total at most QUENCH_REFERENCE_CAP_GIB (default 6) GiB, or the run stops
before submitting and prints the largest allocation sites. With
QUENCH_REFERENCE_DRY_RUN=1 it stops after encoding the first chunk, without
running it, and prints the same report.
"""
import os
import runpy
import sys
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
import native_forward  # noqa: E402
import native_ple  # noqa: E402
import native_stages  # noqa: E402

LIMIT = 2048


def ple_project(self, name, source, rows, columns):
    """NativePLE._project, with Stage.linear's staged kernel above 8 rows."""
    if rows <= 8:
        return small_project(self, name, source, rows, columns)
    padded = (rows + 31) // 32 * 32
    dest = self.d.alloc(padded * columns * 2)
    handles = [source, *(self.params[name + suffix] for suffix in (".weight", ".scales", ".biases")), dest]
    self.d.op("affine_staged_q8", [*handles, self.d.dummy, self.d.dummy],
              [2048, columns, padded, 64, 0, 1], (columns // 64, (padded + 63) // 64, 1), 128)
    return dest


def ple_encode(self, hidden, token_ids, start, padded_rows=None):
    """NativePLE.encode without its 8-row limit."""
    rows = len(token_ids)
    padded = rows if padded_rows is None else padded_rows
    if start != self.position or not 1 <= rows <= LIMIT or padded < rows:
        raise ValueError("invalid PLE step position or row count")
    d = self.d
    ids, next_history = self.rows.indices(token_ids, self.history)
    packed = d.upload(self.rows.gather(ids))
    embedding = d.alloc(((rows + 31) // 32 * 32 if rows > 8 else rows) * 2048 * 2)
    d.flat("ple_dequantize", [packed, self.params["ple_embedding.ngram_embedding.weight_scale"],
                              embedding], rows * 2048, rows)
    key = self._project("key_proj", embedding, rows, 8192)
    values = self._project("value_proj", embedding, rows, 2048)

    def norm(handle, name):
        out = d.alloc(rows * 8192 * 2)
        d.op("ple_norm", [handle, self.params[name + ".weight"], out], [], (rows * 4, 1, 1), 512)
        return out

    keys, queries = norm(key, "norm_key"), norm(hidden, "norm_query")
    gated = d.alloc(rows * 8192 * 2)
    d.op("ple_gate", [keys, queries, values, gated], [], (rows * 4, 1, 1), 512)
    normed = norm(gated, "norm_conv")
    output = d.alloc(padded * 8192 * 2)
    d.flat("ple_conv", [hidden, gated, normed, self.conv_state,
                        self.params["conv1d.weight"], output], padded * 8192, rows, start)
    d.flat("ple_save_conv", [normed, self.conv_state], rows * 8192, rows, start)
    self.history = next_history
    self.position += rows
    return output


small_project = native_ple.NativePLE._project


class Budget:
    """Count new Metal buffers from the first forward on, by allocation site."""

    def __init__(self):
        self.cap = int(float(os.environ.get("QUENCH_REFERENCE_CAP_GIB", "6")) * 2**30)
        self.dry = os.environ.get("QUENCH_REFERENCE_DRY_RUN") == "1"
        self.counting = False
        self.total = 0
        self.sites = Counter()

    def site(self):
        """The two innermost tool or test frames outside the allocator."""
        found = []
        for frame in reversed(traceback.extract_stack()[:-3]):
            name = Path(frame.filename).name
            if frame.name in ("alloc", "persistent_alloc", "_pooled", "add") or name in ("runpy", "<frozen runpy>"):
                continue
            if name.startswith("native_") or name == Path(__file__).name:
                found.append(f"{name}:{frame.lineno} {frame.name}: {frame.line}")
                if len(found) == 2:
                    break
        return " <- ".join(found) or "other"

    def add(self, size):
        if not self.counting:
            return
        self.total += size
        self.sites[self.site()] += size
        if self.total > self.cap:
            self.report(f"scratch passed {self.cap / 2**30:.1f} GiB")

    def report(self, reason):
        print(f"{reason}: {self.total / 2**30:.2f} GiB in new buffers", file=sys.stderr)
        for where, size in self.sites.most_common(15):
            print(f"  {size / 2**20:10.1f} MiB  {where}", file=sys.stderr)
        sys.stderr.flush()
        os._exit(3)


def main():
    native_forward.NativeForward.max_chunk = LIMIT
    native_ple.NativePLE._project = ple_project
    native_ple.NativePLE.encode = ple_encode
    budget = Budget()
    allocate = native_stages.Device.alloc

    def alloc(self, n):
        budget.add(n)
        return allocate(self, n)

    native_stages.Device.alloc = alloc
    forward = native_forward.NativeForward.forward

    def counted_forward(self, *args, **kwargs):
        budget.counting = True
        return forward(self, *args, **kwargs)

    native_forward.NativeForward.forward = counted_forward
    flush = native_forward.ForwardDevice.flush

    def guarded_flush(self):
        if budget.dry and budget.counting:
            budget.report(f"dry run: first chunk encoded, {len(self.graph)} ops, not submitted")
        return flush(self)

    native_forward.ForwardDevice.flush = guarded_flush
    sys.argv = [str(ROOT / "tests" / "reference" / "reference_generate.py"), *sys.argv[1:]]
    runpy.run_path(str(ROOT / "tests" / "reference" / "reference_generate.py"), run_name="__main__")


if __name__ == "__main__":
    main()
