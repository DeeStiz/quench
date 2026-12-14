"""No GPU. Run with KLEIN_MODEL set to include checkpoint tokenizer checks."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

CLI = "build/quench-image"
MODEL = os.environ.get("KLEIN_MODEL")


class ImageTests(unittest.TestCase):
    def test_usage(self):
        for args in ([], ["--prompt", "name"], ["--output", "foo"],
                     ["--dry-run", "--prompt", "x", "--output", "foo"],
                     ["--prompt", "x", "--dry-run", "--width", "510"],
                     ["--dry-run", "--prompt", "x", "--height", "4096"],
                     ["--dry-run", "--prompt", "x", "--seed", "-4"],
                     ["--dry-run", "--prompt", "x", "--seed", str(1 << 64)]):
            with self.subTest(args=args):
                self.assertNotEqual(subprocess.run([CLI, *args], capture_output=True).returncode, 0)

    def test_preserve(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "existing.png"
            out.write_bytes(b"old")
            result = subprocess.run([CLI, "--prompt", "foo", "--output", out], capture_output=True)
            self.assertIn(b"fresh output", result.stderr)
            self.assertEqual(out.read_bytes(), b"old")

    @unittest.skipUnless(MODEL, "set KLEIN_MODEL to test the actual tokenizer")
    def test_default_model_with_router(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            (root / ".config/build-router/quench").mkdir(parents=True)
            (root / "models").mkdir()
            (root / "models/FLUX.2-klein-4B").symlink_to(Path(MODEL).resolve())
            output = subprocess.check_output([CLI, "--dry-run", "--prompt", "a blue teapot"],
                                             env={**os.environ, "HOME": home}, text=True)
            self.assertIn("prompt tokens 16:", output)

    @unittest.skipUnless(MODEL, "set KLEIN_MODEL to test the actual tokenizer")
    def test_tokenizer(self):
        # tokenizers 0.23.3, published Qwen3 chat template with thinking off.
        for prompt, tokens in [("a blue teapot", [64, 6303, 1013, 89901]),
                               ("金魚 🐟 42!", [34230, 108371, 11162, 238, 253, 220, 19, 17, 0])]:
            answer = subprocess.check_output([CLI, "--dry-run", "--model", MODEL,
                                              "--prompt", prompt], text=True)
            ids = list(map(int, answer.split(":")[1].split()))
            self.assertEqual(ids, [151644, 872, 198, *tokens, 151645, 198, 151644, 77091,
                                   198, 151667, 271, 151668, 271])
        result = subprocess.run([CLI, "--dry-run", "--model", MODEL, "--prompt", "cat " * 512],
                                capture_output=True)
        self.assertIn(b"exceeds 512 tokens", result.stderr)


if __name__ == "__main__":
    unittest.main()
