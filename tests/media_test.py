"""Model-free native C provider and MP4 publication checks."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ltx_compare import read_steps
from media_verify import verify

DECODER_FLAGS = ([], ["--reference-decoder"], ["--encoder", "q8", "--no-prompt-cache"],
                 ["--encoder", "packed"], ["--encoder", "bf16"], ["--buffered-weights"])


def run(model, *args):
    return subprocess.run(["build/quench-media", "--model", model, "--prompt", "teapot", *args],
                          capture_output=True, text=True)


class MediaTests(unittest.TestCase):
    def test_step_log(self):
        lines = [f"LTX step {i}/8 {i}.0000 s\n" for i in range(1, 9)]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("loading\n" + "".join(lines))
            self.assertEqual(read_steps(log), list(range(1, 9)))
            for bad in (lines[:-1], lines * 2, lines[::-1], ["LTX step 1/8 0.0000 s\n", *lines[1:]]):
                log.write_text("".join(bad))
                with self.assertRaises(ValueError):
                    read_steps(log)

    def test_options(self):
        for model, expected in (("flux3-klein", "512x512 seed 42 steps 16 frames 1"),
                                ("ltx-2.5", "384x256 seed 42 steps 8 frames 25")):
            result = run(model, "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(expected, result.stdout)

    def test_decoder_selection(self):
        for flags in DECODER_FLAGS:
            result = run("ltx-2.5", *flags, "--dry-run", "--seconds", "4",
                         "--width", "768", "--height", "768", "--seed", "0",
                         "--weights", 'weights "with" special characters',
                         "--prompt", 'a "quote" and a newline\n }')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("frames 97", result.stdout)
        self.assertGreater(run("flux3-klein", "--dry-run", "--reference-decoder").returncode, 0)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(["build/ltx_cache_test", temp], check=True)

    def test_encoder_selection(self):
        for flags in [["--encoder", "q8"], ["--no-prompt-cache"], ["--buffered-weights"]]:
            self.assertGreater(run("ltx-2.5", "--dry-run", "--reference-decoder", *flags).returncode, 0)
            self.assertGreater(run("flux3-klein", "--dry-run", *flags).returncode, 0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf").write_bytes(b"x")
            args = ["--weights", root, "--output", root / "clip.mp4"]
            self.assertIn("bf16.safetensors", run("ltx-2.5", *args).stderr)
            self.assertIn("Q8_0.gguf", run("ltx-2.5", "--encoder", "q8", *args).stderr)
            self.assertIn("bf16.gguf", run("ltx-2.5", "--encoder", "packed", *args).stderr)
            self.assertGreater(run("ltx-2.5", "--encoder", "bad", "--dry-run").returncode, 0)
            quant = ["build/quench-ltx-pack", "q8", temp]
            self.assertNotEqual(subprocess.run(quant, capture_output=True).returncode, 0)
            bf = root / "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
            q8 = root / "gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf"
            bf.write_bytes(b"original")
            q8.write_bytes(b"existing")
            self.assertNotEqual(subprocess.run(quant, capture_output=True).returncode, 0)
            self.assertEqual(bf.read_bytes(), b"original")
            self.assertEqual(q8.read_bytes(), b"existing")

    def test_connector_rejects_unpinned_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf"
            model.write_bytes(b"bad")
            cmd = [sys.executable, "tools/ltx_connector.py", temp]
            failure = subprocess.run(cmd, capture_output=True, text=True)
            self.assertIn("Expected the pinned", failure.stderr)
            self.assertEqual(list(root.iterdir()), [model])
            connectors = root / "ltx-2.5-connectors.gguf"
            connectors.write_bytes(b"keep")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(connectors.read_bytes(), b"keep")

    def test_inputs(self):
        for model, args in (("other", []), ("flux3-klein", ["--seconds", "2"]),
                            ("flux3-klein", ["--seed", "-1"]),
                            ("ltx-2.5", ["--height", "272"]),
                            ("ltx-2.5", ["--width", "1024"]),
                            ("ltx-2.5", ["--seconds", "5"]),
                            ("ltx-2.5", ["--image", "x", "--image", "y"]),
                            ("flux3-klein", ["--image", "missing"]),
                            ("flux3-klein", ["--output", "foo.png"])):
            with self.subTest(args=args):
                self.assertGreater(run(model, "--dry-run", *args).returncode, 0)

    def test_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "out.mp4"
            args = ["--weights", temp, "--output", out]
            self.assertIn("Missing or unreadable", run("ltx-2.5", *args).stderr)
            out.write_bytes(b"old")
            self.assertIn("fresh output", run("ltx-2.5", *args).stderr)
            self.assertEqual(out.read_bytes(), b"old")

    def test_router(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".config/build-router/quench").mkdir(parents=True)
            model = root / "models/flux-3-image-klein"
            model.mkdir(parents=True)
            for name in ("flux3-image-klein-Q8_0.gguf", "Qwen3VL-4B-Instruct-Q8_0.gguf",
                         "flux2-vae.safetensors"):
                (model / name).write_bytes(b"fixture")
            result = subprocess.run(["build/quench-media", "--model", "flux3-klein",
                                     "--prompt", "teapot", "--output", root / "test.png"],
                                    env={**os.environ, "HOME": temp, "QUENCH_SLOT": ""},
                                    capture_output=True, text=True)
            self.assertIn("exclusive window", result.stderr)
            self.assertFalse((root / "test.png").exists())

    def test_mux(self):
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "test clip.mp4"
            png = Path(temp) / "test image.png"
            subprocess.run(["build/media_output_test", video, png], check=True)
            self.assertEqual(set(Path(temp).iterdir()), {video, png})
            self.assertTrue(png.read_bytes().startswith(b"\x89PNG"))
            self.assertGreater(verify(video, 1), -32)
            for flags in DECODER_FLAGS:
                result = run("ltx-2.5", *flags, "--dry-run", "--width", "256", "--image", png)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("inputs 1", result.stdout)


if __name__ == "__main__":
    unittest.main()
