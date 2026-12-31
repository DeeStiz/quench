"""Every way that src/ reads or maps a file, with the reason it may (no GPU, no model).

A plain read leaves what it read in macOS's file cache. For weights that Quench keeps
in memory of its own, that is the model twice. So those go through src/weight_read.c,
and any other call must be listed here. If this test fails for a new loader, use
qd_weight_read. Add the call below only if one of the reasons holds.
"""
from collections import Counter
from pathlib import Path
import re
import unittest

SRC = Path(__file__).resolve().parent.parent / "src"
CALL = re.compile(r"\b(pread|mmap|fread|mlx_load_safetensors|CreateSession)\)?\(")

READER = "the shared reader itself"
HEADER = "reads a header or config, a few MB at most"
IN_PLACE = "maps weights that are used in place, so the file cache holds their only copy"
ROWS = "picks single rows of a table that is never loaded whole"
SMALL = "reads a small input file, not weights"
BENCH = "a benchmark or test tool"
DROPPED = "MLX reads through the cache, and qd_file_cache_drop follows"
STREAMED = "reads single experts past the cache (F_NOCACHE), again and again"
SPEECH = "a small speech model that ONNX Runtime opens itself"

# File: {call: (how many, why)}
ALLOWED = {
    "ace_decoder.c": {"pread": (2, HEADER)},
    "ace_dit.c": {"pread": (2, HEADER)},
    "bench.c": {"fread": (1, BENCH)},
    "chat_template.c": {"fread": (1, SMALL)},
    "cli.c": {"fread": (1, SMALL)},
    "coding_profile.c": {"fread": (1, "fingerprints the server executable and Metal libraries only")},
    "decision_config.c": {"mmap": (1, IN_PLACE)},
    "decode_main.c": {"fread": (4, SMALL)},
    "dflash.c": {"mmap": (1, IN_PLACE), "pread": (1, HEADER)},
    "dflash_check.c": {"pread": (2, HEADER)},
    "dit_main.c": {"fread": (4, SMALL)},
    "dspark.c": {"pread": (1, HEADER)},
    "dspark_check.c": {"pread": (2, HEADER)},
    "expert_store.c": {"pread": (1, STREAMED)},
    "fish_model.c": {"mmap": (1, IN_PLACE)},
    "fish_voice.c": {"CreateSession": (1, SPEECH)},
    "flow.c": {"fread": (1, SMALL)},
    "gemma4_table.c": {"mmap": (1, IN_PLACE)},
    "gguf.c": {"fread": (2, HEADER)},
    "gguf_model.c": {"pread": (1, HEADER), "fread": (1, SMALL)},
    "klein_tensor.c": {"mlx_load_safetensors": (1, DROPPED)},
    "ltx_audio.c": {"mlx_load_safetensors": (1, DROPPED)},
    "ltx_cache.c": {"fread": (1, SMALL)},
    "ltx_upscale.c": {"mlx_load_safetensors": (1, DROPPED)},
    "model_mark.c": {"pread": (1, "reads 1 MB of each file, spread across it")},
    "model_plan.c": {"pread": (2, HEADER)},
    "muse_glimmer_draft.c": {"fread": (1, SMALL)},
    "music_main.c": {"fread": (1, SMALL)},
    "nemochonk_embedding.c": {"mmap": (1, ROWS)},
    "q4_kv_store.c": {"pread": (1, "selected KV rows from an anonymous F_NOCACHE file")},
    "qwen3_tts_config.c": {"mmap": (1, IN_PLACE)},
    "qwen3_tts_speaker.c": {"fread": (4, SMALL)},
    "qwen4_ple.c": {"pread": (1, ROWS)},
    "qwen_asr.c": {"mmap": (1, ROWS), "CreateSession": (2, SPEECH)},
    "server_media.c": {"fread": (1, SMALL)},
    "stage_device.m": {"mmap": (2, IN_PLACE), "pread": (1, ROWS)},
    "tokenizer.c": {"fread": (1, SMALL)},
    "weight_read.c": {"mmap": (1, READER), "pread": (1, READER)},
}


def calls(path):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", path.read_text(), flags=re.S)
    return dict(Counter(CALL.findall(text)))


class FileCacheLint(unittest.TestCase):
    def test_every_reader_is_listed(self):
        for path in sorted(p for p in SRC.iterdir() if p.suffix in (".c", ".m", ".h", ".mm", ".cpp")):
            with self.subTest(path.name):
                self.assertEqual(calls(path), {c: n for c, (n, _) in ALLOWED.get(path.name, {}).items()},
                                 f"{path.name}: read weights with qd_weight_read, or list the call with its reason")

    def test_dropped_files_are_dropped(self):
        for name, found in ALLOWED.items():
            path = SRC / name
            if any(why == DROPPED for _, why in found.values()) and path.is_file():
                self.assertIn("qd_file_cache_drop(", path.read_text())

    def test_copies_are_pinned_first(self):
        # Else macOS compresses them while they're read (tests/file_cache_server_test.py).
        for path in sorted(SRC.glob("*.c")):
            text = path.read_text()
            for read in ("qd_weight_read(", "qd_gguf_read("):  # the second is built on the first
                if path.name not in ("weight_read.c", "gguf_read.c") and read in text:
                    with self.subTest(path.name, read=read):
                        self.assertIn("stage_pin_buffers();", text.split(read)[0])


if __name__ == "__main__":
    unittest.main()
