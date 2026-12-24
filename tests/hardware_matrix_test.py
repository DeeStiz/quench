"""Validate the report allowlist and deny unsupported profile evidence."""
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hardware_matrix as matrix


class MatrixTest(unittest.TestCase):
    def test_reports(self):
        r = json.loads((ROOT / "docs/data/tiles-m5.json").read_text())[1]
        matrix.validate(r)
        self.assertTrue(matrix.native_win(r))
        self.assertFalse(matrix.native_win(dict(r, thermal=1)))
        for updates in (dict(schema=2), dict(measured=False), dict(family=7), dict(path="/private"),
                        dict(operations={}), dict(version="0.3.2-dev")):
            with self.assertRaises(ValueError):
                matrix.validate(dict(r, **updates))
        row = r["operations"]["layout"]
        row["native_us"] = float("nan")
        with self.assertRaises(ValueError):
            matrix.validate(r)


if __name__ == "__main__":
    unittest.main()
