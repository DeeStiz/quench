"""Check the run order and the summary of tools/bench_prefill.py (no engine)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_prefill as bench  # noqa: E402


class BenchTest(unittest.TestCase):
    def test_orders_alternate(self):
        rows = bench.schedule(["bf16", "int8"], [2048, 512], 2)
        self.assertEqual([(m, n, k) for _, _, m, n, k in rows[:2]],
                         [("bf16", 512, 0), ("int8", 512, 0)])
        kept = [(r, m, n) for r, _, m, n, k in rows if k]
        self.assertEqual(kept, [(1, "bf16", 2048), (1, "int8", 2048), (1, "bf16", 512),
                                (1, "int8", 512), (2, "int8", 2048), (2, "bf16", 2048),
                                (2, "int8", 512), (2, "bf16", 512)])

    def test_report_leaves_out_the_first_pair(self):
        def row(kept, mode, s):
            return dict(kept=kept, prompt_ids=512, prefill=mode, first_id_s=s)
        rows = [row(0, "bf16", 99.0), row(0, "int8", 1.0), row(1, "bf16", 3.0), row(1, "int8", 2.0),
                row(1, "int8", 1.0), row(1, "bf16", 2.0)]
        self.assertEqual(bench.report(rows, ["bf16", "int8"]),
                         ["512 IDs: bf16 2.500 s, int8 1.500 s, 1.67x (1.50 to 2.00)"])


if __name__ == "__main__":
    unittest.main()
