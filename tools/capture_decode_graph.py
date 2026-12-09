"""Record the op list of every submission from the Python runner.

Test oracle for the native decode graph builder. Usage:
  [CAPTURE_NO_CACHE=1] [CAPTURE_CAPACITY=8192] python tools/capture_decode_graph.py OUT.json MODEL <reference_generate args>
CAPTURE_NO_CACHE=1 with --rebuild-layers records params for every op.
Decode runs in the Python runner (--python-decode) so its ops are recorded.
"""
import json, runpy, sys
sys.path.insert(0, "tools")
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
import native_stages, native_forward
records, current = [], []
orig_op = native_stages.Device.op
def op(self, kernel, buffers, params, groups, width=32):
    current.append([kernel, [int(b) for b in buffers], [int(p) for p in params], [int(g) for g in groups], int(width)])
    return orig_op(self, kernel, buffers, params, groups, width)
native_stages.Device.op = op
import os
if os.environ.get("CAPTURE_NO_CACHE") == "1":
    orig_fop = native_forward.ForwardDevice.op
    def fop(self, *a, **k):
        self.cache_operations = False
        return orig_fop(self, *a, **k)
    native_forward.ForwardDevice.op = fop
if os.environ.get("CAPTURE_CAPACITY"):
    orig_init = native_forward.NativeForward.__init__
    def init(self, device, weights, capacity, ple):
        return orig_init(self, device, weights, int(os.environ["CAPTURE_CAPACITY"]), ple)
    native_forward.NativeForward.__init__ = init
orig_flush = native_forward.ForwardDevice.flush
dev = {}
def flush(self):
    dev["d"] = self
    graph = list(self.graph)
    plan = None
    if self.graph and self.barriers == "hazards":
        plan = [int(x) for x in self.plan()]
    records.append(dict(ops=list(current), graph=[[k, [int(b) for b in bs]] for k, bs in graph], plan=plan))
    current.clear()
    return orig_flush(self)
native_forward.ForwardDevice.flush = flush
out = sys.argv[1]
sys.argv = ["tests/reference/reference_generate.py"] + sys.argv[2:] + ["--python-decode"]
try:
    runpy.run_path("tests/reference/reference_generate.py", run_name="__main__")
finally:
    d = dev.get("d")
    names = {}
    if d is not None:
        for n, h in getattr(d, "resident", {}).items():
            names[int(h)] = n
    json.dump(dict(records=records, names=names), open(out, "w"))
