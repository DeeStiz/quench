"""Run a reference or native tool for correctness only, ignoring the memory window.

Usage: python tests/unmeasured.py TOOL.py [tool arguments]

tools/memory_probe.py rejects a run when host memory pressure or swap changes,
which invalidates timing and footprint but not the computed IDs or traces.
This wrapper prints the probe's objection to stderr and lets the tool write its
report, so tools/check_forward.py can compare traces on a busy machine. Do not
use its timings or memory figures.
"""
import runpy
import sys
from pathlib import Path


def main():
    tool = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(tool.parent), str(Path(__file__).resolve().parents[1] / "tools")]
    import memory_probe

    sample = memory_probe.MemoryProbe.sample

    def tolerant(self):
        try:
            sample(self)
        except RuntimeError as exc:
            self.failed = self.failed or exc

    def check(self):
        if self.failed is not None:
            print(f"memory window not measured: {self.failed}", file=sys.stderr)

    memory_probe.MemoryProbe.sample = tolerant
    memory_probe.MemoryProbe.check = check
    memory_probe.wait_for_idle_memory = lambda *args, **kwargs: None
    sys.argv = [str(tool), *sys.argv[2:]]
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()
