"""Checks of tools/nemochonk_convert.py beyond the core's acceptance tests:
the source identity that guards shard reuse, and verify's exit status.

numpy and the standard library only; run by make nemochonk-convert-test.
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nemochonk_convert as nc  # noqa: E402


def tiny_checkpoint(root: Path, value: float = 1.0):
    """A consolidated checkpoint with one shard and two tensors."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text(json.dumps({"dim": 4}))
    (root / "tekken.json").write_text("{}")
    shard = "consolidated-00001-of-00001.safetensors"
    nc.write_safetensors(root / shard, {
        "norm.weight": ("F32", [4], struct.pack("<4f", value, 2, 3, 4)),
        "output.weight": ("F32", [2, 4], bytes(32)),
    }, {})
    (root / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"norm.weight": shard, "output.weight": shard}}))
    return root / shard


class SourceIdentity(unittest.TestCase):
    def test_same_content_same_identity(self):
        with tempfile.TemporaryDirectory() as d:
            a = tiny_checkpoint(Path(d) / "a")
            tiny_checkpoint(Path(d) / "b")
            self.assertEqual(nc.source_identity(a.parent), nc.source_identity(Path(d) / "b"))

    def test_a_changed_weight_changes_it(self):
        # Same names, dtypes and shapes: only the content differs.
        with tempfile.TemporaryDirectory() as d:
            a = tiny_checkpoint(Path(d) / "a")
            b = tiny_checkpoint(Path(d) / "b", value=1.5)
            self.assertEqual(a.stat().st_size, b.stat().st_size)
            self.assertNotEqual(nc.source_identity(a.parent), nc.source_identity(b.parent))

    def test_params_and_tokenizer_count(self):
        with tempfile.TemporaryDirectory() as d:
            a = tiny_checkpoint(Path(d) / "a").parent
            before = nc.source_identity(a)
            (a / "tekken.json").write_text('{"x": 1}')
            after = nc.source_identity(a)
            self.assertNotEqual(before, after)
            (a / "params.json").write_text(json.dumps({"dim": 5}))
            self.assertNotEqual(after, nc.source_identity(a))


class VerifyStatus(unittest.TestCase):
    CLEAN = {"structure_problems": [], "numpy_rule_mismatches": 0}

    def test_clean_report_passes(self):
        self.assertEqual(nc.verify_failures(dict(self.CLEAN)), [])
        self.assertEqual(nc.verify_failures(dict(self.CLEAN, study_mismatches=[],
                                                 alloc_sha_matches_file=True)), [])

    def test_requested_checks_fail_the_run(self):
        for extra in ({"study_mismatches": [{"what": "x"}]}, {"alloc_sha_matches_file": False},
                      {"structure_problems": ["hole"]}, {"numpy_rule_mismatches": 1}):
            self.assertEqual(len(nc.verify_failures(dict(self.CLEAN, **extra))), 1, extra)


if __name__ == "__main__":
    unittest.main()
