"""Reject comparisons that silently drop work or change the model output."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stream_compare as bench


def sample():
    return dict(clean=True, prefill="bf16", results={"chat": dict(out=[0, 1], generated=2,
                reused=0, first_id_s=.25, decode_s=.1, peak_bytes=32, metal_bytes=4, logits="3f804000")})


class TestStreamCompare(unittest.TestCase):
    def test_cases(self):
        ids = {"chat": [0, 1]}
        self.assertEqual(bench.requests(ids, 4, 2)["chat"]["ids"], [0, 1])
        for bad in ({}, [], {"a": []}, {"a": [False]}, {"a": [1, -1]}, {"a": [2**32]},
                    {"a": [1.0]}, {"a": [0, 1, 2]}):
            with self.assertRaises(ValueError):
                bench.requests(bad, 4, 2)

        with self.assertRaises(ValueError):
            bench.cases_by_name([("a", [0]), ("a", [1])])

    def test_real_library_peers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("base", "next"):
                build = root / name
                build.mkdir()
                (build / "stream_cli").write_bytes(b"cli")
                (build / "stages.metallib").symlink_to(root / "metal41" / "stages.metallib")
            (root / "metal41").mkdir()
            (root / "metal41" / "stages.metallib").write_bytes(b"lib")
            (root / "stages-portable.metallib").write_bytes(b"peer")
            (root / "model.safetensors").write_bytes(b"model")
            builds = dict(before=root / "base", after=root / "next")
            with self.assertRaises(ValueError):
                bench.pins(root, builds)
            (root / "next" / "stream_cli").write_bytes(b"new")
            pins = bench.pins(root, builds)
            self.assertIn("stages-portable.metallib", pins["after"])

    def test_intermediate_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows"
            result = dict(out=[0, 1], logits="3f804000")
            path.write_bytes(b"abcd")
            with self.assertRaises(ValueError):
                bench.score_rows(path, result)
            path.write_bytes(b"abcdefgh")
            with self.assertRaises(ValueError):
                bench.score_rows(path, result | dict(out=[0, 2]))
            rows = bench.score_rows(path, result)
            self.assertEqual(rows, [hashlib.sha256(b).hexdigest() for b in (b"abcd", b"efgh")])
            a, b = sample(), sample()
            a["results"]["chat"]["score_rows"] = rows
            self.assertEqual(bench.parity(a, b), {"chat": ["score_rows"]})
            b["results"]["chat"]["score_rows"] = ["changed", rows[1]]
            self.assertEqual(bench.parity(a, b), {"chat": ["score_rows"]})

    def test_missing_work(self):
        result = sample()["results"]["chat"]
        for change in (dict(out=[2]), dict(generated=1), dict(reused=1), dict(logits=""),
                       dict(proposed=1), dict(logits="  12"), dict(logits="123"),
                       dict(out=[0, 2]), dict(out=[False, 1]), dict(decode_s=float("nan")),
                       dict(first_id_s=0)):
            with self.assertRaises(ValueError):
                bench.check(result | change, 2)
        self.assertEqual(bench.check(result, 2)["logits"], hashlib.sha256(bytes.fromhex("3f804000")).hexdigest())

    def test_correctness(self):
        original, changed = sample(), sample()
        changed["results"]["chat"]["decode_s"] = 1
        self.assertEqual(bench.parity(original, changed), {"chat": []})
        changed["results"]["chat"]["out"] = [1, 0]
        self.assertEqual(bench.parity(original, changed), {"chat": ["out"]})
        changed["results"]["chat"]["logits"] = "3f804001"
        self.assertEqual(bench.parity(original, changed), {"chat": ["out", "logits"]})
        for bad in (dict(prefill="int8"), dict(results={})):
            with self.assertRaises(ValueError):
                bench.parity(original, changed | bad)

    def test_order_and_dirty_samples(self):
        for failure in (False, True):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                ids, out = root / "in", root / "out"
                ids.write_text('{"chat":[1]}')
                argv = ["compare", td, td, str(ids), str(out), "--capacity", "4", "--tokens", "2"]
                rows = [sample() for _ in range(4)]
                rows[3]["clean"] = not failure
                with (patch.object(sys, "argv", argv), patch.object(bench, "isolated"),
                      patch.object(bench, "hardware", return_value={}),
                      patch.object(bench, "pins", return_value={}),
                      patch.object(bench, "signal"), patch.object(bench, "launch", side_effect=rows)):
                    if failure:
                        with self.assertRaises(SystemExit):
                            bench.main()
                    else:
                        bench.main()
                records = [json.loads(s) for s in out.read_text().splitlines()]
                self.assertEqual([s["arm"] for s in records[1:]], ["before", "after", "after", "before"])
                self.assertEqual(records[-1]["clean"], not failure)


if __name__ == "__main__":
    unittest.main()
