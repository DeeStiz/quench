"""The generated tables in the docs are current, and changing a family is noticed."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import docs_tables

TOOL = "tools/docs_tables.py"
REGISTRY = "src/model_family.c"
FILES = [
    TOOL, REGISTRY, "src/model_family.h", "src/chat.c", "src/model_plan.c",
    "docs/data/families.toml", "docs/data/speed.toml", "README.md", "AGENTS.md", "docs/runtime.md",
]


def run(root, *args):
    return subprocess.run([sys.executable, root / TOOL, *args], capture_output=True, text=True)


@contextmanager
def edited(path, old, new):
    """A copy of the tables and their sources with one edit."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name in FILES:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, root / name)
        text = (root / path).read_text(encoding="utf-8")
        assert old in text, f"{path} no longer has {old!r}, update this test"
        (root / path).write_text(text.replace(old, new, 1), encoding="utf-8")
        yield root


class DocsTables(unittest.TestCase):
    def test_tables_are_current(self):
        result = run(ROOT, "--check")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_changed_source_fails_until_regenerated(self):
        changes = {
            "capability": (REGISTRY, " | QD_CAP_LOOP_DEPTH", ""),
            "model_type": (REGISTRY, '{"nemotron_h", NULL}', '{"nemotron_h2", NULL}'),
            "display name": (REGISTRY, '.display_name = "LFM3"', '.display_name = "LFM"'),
            "draft rows": (REGISTRY, ".dflash_max_rows = 8", ".dflash_max_rows = 12"),
            "headline speed": ("docs/data/speed.toml", 'plain = "174.7"', 'plain = "125.4"'),
        }
        for what, change in changes.items():
            with self.subTest(what), edited(*change) as root:
                stale = run(root, "--check")
                self.assertEqual(stale.returncode, 1)
                self.assertIn("out of date", stale.stderr)
                self.assertEqual(run(root).returncode, 0)
                self.assertEqual(run(root, "--check").returncode, 0)

    def test_incomplete_sources_are_named(self):
        changes = {
            "[lfm3]": ("docs/data/families.toml", "[lfm3]", "[lfm4]"),
            "QD_ARCH_NEW": ("src/model_family.h", "QD_ARCH_LLAMA = 10,", "QD_ARCH_LLAMA = 10, QD_ARCH_NEW = 11,"),
            "TELEPATHY": ("src/model_family.h", "QD_CAP_CHAT = 1u,", "QD_CAP_CHAT = 1u, QD_CAP_TELEPATHY = 1u << 20,"),
            "Qwen3.5 4B": ("docs/data/speed.toml", 'model = "Qwen3.5 4B"', 'model = "Qwen3.5 4B"\nspeed = "fast"'),
        }
        for name, change in changes.items():
            with self.subTest(name), edited(*change) as root:
                result = run(root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(name, result.stderr)

    def test_named_files_exist(self):
        providers = (ROOT / "docs/runtime.md").read_text(encoding="utf-8")
        for f in docs_tables.read_families():
            for pattern in (*f["build"].split(", "), f["chat"], f["plan"]):
                self.assertTrue(list(ROOT.glob(pattern)), f"{f['title']}: no {pattern}")
            self.assertIn(f"](../{f['chat']})", providers, f"docs/runtime.md's provider table lacks {f['title']}")


if __name__ == "__main__":
    unittest.main()
