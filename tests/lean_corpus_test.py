"""Offline checks for the GLN manifest and statement-preserving extraction."""
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import lean_corpus as corpus


class LeanCorpusTest(unittest.TestCase):
    def test_manifest(self):
        files = json.loads(corpus.MANIFEST.read_text(encoding="utf-8"))
        tasks = [t for file in files.values() for t in file["tasks"]]
        counts = {"easy": 40, "intermediate": 30, "repair": 20, "long_context": 10}
        ids = {f"{category}-{i:02}" for category, n in counts.items() for i in range(1, n + 1)}
        self.assertEqual({t["id"] for t in tasks}, ids)
        self.assertEqual(len(tasks), len(ids))
        self.assertEqual(len({t["name"] for t in tasks}), len(tasks))
        for path, file in files.items():
            self.assertRegex(path, r"^[a-zA-Z0-9_/]+\.lean$")
            self.assertFalse(Path(path).is_absolute())
            self.assertRegex(file["sha256"], r"^[a-f0-9]{64}$")
            for item in file["tasks"]:
                first, declaration, last = item["range"]
                self.assertTrue(1 <= first <= declaration <= last)
                self.assertEqual(item["id"].startswith("repair-"), bool(item.get("broken")))

    def test_preserve_prefix_and_indent(self):
        lines = ["import Mathlib.Logic.Basic", "namespace Check", "lemma test (b : Bool) :",
                 "    b = b := by", "  cases b", "  · rfl", "  · exact rfl",
                 "theorem later : True := trivial"]
        spec = {"id": "repair-01", "name": "Check.test", "end": ["Check"],
                "range": [2, 3, 7], "keep": 2, "broken": "· assumption"}
        task = corpus.extract("Fixture.lean", lines, spec)
        self.assertEqual(task["prefix"], "import Mathlib\n\n" + "\n".join(lines[1:6]) + "\n")
        self.assertEqual(task["suffix"], "end Check\n")
        self.assertEqual(task["indent"], 2)
        self.assertEqual(task["reference"], "· exact rfl")
        self.assertTrue(task["prompt"].endswith(task["prefix"]))
        self.assertIn(spec["broken"], task["prompt"])
        self.assertNotIn("later", task["prompt"])
        self.assertNotIn(task["reference"], task["prompt"])
        self.assertEqual(task["source"], "ForMathlib/Fixture.lean#L3-L7")
        with self.assertRaisesRegex(ValueError, "Reference already in prompt"):
            corpus.extract("Fixture.lean", lines, dict(spec, broken=task["reference"]))
        with self.assertRaisesRegex(ValueError, "Empty or misaligned"):
            corpus.extract("Fixture.lean", lines, dict(spec, keep=3))

    def test_term_and_inline_tactics(self):
        spec = {"id": "easy-01", "name": "t", "range": [1, 1, 1]}
        for body, expected, start in [("True.intro", "exact True.intro", "by"),
                                      ("by trivial", "trivial", "by")]:
            lines = [f"theorem t : True := {body}"]
            task = corpus.extract("T.lean", lines, spec)
            self.assertEqual(task["reference"], expected)
            self.assertTrue(task["prefix"].endswith(" := " + start + "\n"))
        lines = ["theorem t : ∀ n : ℕ, n = n := fun n => by", "  rfl"]
        task = corpus.extract("T.lean", lines, dict(spec, range=[1, 1, 2]))
        self.assertTrue(task["prefix"].endswith(" := fun n => by\n"))
        self.assertEqual(task["reference"], "rfl")

    def test_pin_before_extraction(self):
        raw = b"theorem t : True := by trivial\n"
        fixture = {"Test.lean": {"sha256": hashlib.sha256(raw).hexdigest(),
                                 "tasks": [{"id": "easy-01", "name": "t", "range": [1, 1, 1]}]}}
        with patch.object(corpus, "MANIFEST") as manifest, patch.object(corpus, "urlopen") as get:
            manifest.read_text.return_value = json.dumps(fixture)
            get.side_effect = [io.BytesIO(raw), io.BytesIO(b"tampered")]
            self.assertEqual(corpus.prepare(None)[0]["reference"], "trivial")
            self.assertIn(corpus.COMMIT + "/ForMathlib/Test.lean", get.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                corpus.prepare(None)


if __name__ == "__main__":
    unittest.main()
