"""quench bench against a stub generator and a byte tokenizer (no GPU, no model).

Usage: python tests/bench_test.py build/quench

build/quench is copied beside a Python script named quench-generate, which goes
on with the answer in the prompt as a model would, or misbehaves as told.
"""
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from qwen4_tokenizer_json_test import write_model

QUENCH = Path(sys.argv.pop(1)).resolve()

STUB = '''#!%s
import json, os, signal, sys, time
args = sys.argv[1:]
prompt = json.load(sys.stdin)
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps({"args": args, "prompt": prompt, "pid": os.getpid()}) + "\\n")
mode, only = (os.environ.get("STUB_MODE", "") + ":").split(":")[:2]
if only and len(prompt) != int(only):
    mode = ""
if mode == "alarm" and "--chunk" in args and args[args.index("--chunk")+1] == "9":
    os.kill(os.getppid(), signal.SIGALRM)
    time.sleep(5)
if mode == "hang":
    time.sleep(60)
if mode == "crash":
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)
if "--profile-prefill" in args:
    time.sleep(10.5 if mode == "slowload" and args[args.index("--chunk")+1] == "4" else 0)
    print('{"loaded": true}', flush=True)
    time.sleep(30 if mode == "stall" and args[args.index("--chunk")+1] == "5" else 0)
    key = "/private/path" if mode == "wrong" else "attention_dense_staged"
    print(json.dumps({"dispatch_us": {key: {"calls": 4, "us": 13.0}},
                      "chunk": int(args[args.index("--chunk")+1]), "partial": False}))
    sys.exit(0)
tail = prompt[-40:]
at = next(i for i in range(len(prompt)) if prompt[i:i + 40] == tail) + 40
reply = prompt[at:at + 128]
if mode == "wrong":
    reply[16] += 1
beside = os.path.join(os.path.dirname(sys.argv[0]), "stages.metallib")
library = args[args.index("--metallib") + 1] if "--metallib" in args else beside
step = int(args[args.index("--chunk") + 1]) if "--chunk" in args else 2048
if mode == "tuned" and len(prompt) <= 4096:
    step = 512
for n in range(int(args[args.index("--repeat") + 1])):
    if mode == "fail" and n == 1:
        sys.exit("a warning\\nquench-generate: cannot read %%s/x.bin or %%s: '/Volumes/My Disk/it/y.bin' and /Volumes/My Disk/z.bin: I/O error" %% (args[0], library))
    speed = 25 if mode == "fallback" else 100 if mode == "slow" else 10000
    print(json.dumps({"generated_ids": reply, "prompt_ids": len(prompt), "chunk": min(step, len(prompt)),
                      "kv_cache": "bf16", "first_id_s": len(prompt) / speed * (1 + n / 10),
                      "decode_tokens_s": 50.0 + n, "metal_allocated_bytes": 3 << 30,
                      "peak_process_bytes": 1 << 30, "thermal": [int(mode == "warm"), n], "shader_library": library}), flush=True)
''' % sys.executable


SPECIAL = {260: "<|im_start|>", 261: "<think>", 262: "</think>", 263: "<|endoftext|>"}


# Gemma 4's control tokens where src/tokenizer_hf.c expects them.
GEMMA = {1: "<eos>", 2: "<bos>", 46: "<|tool>", 47: "<tool|>", 48: "<|tool_call>", 49: "<tool_call|>",
         50: "<|tool_response>", 51: "<tool_response|>", 52: '<|"|>', 98: "<|think|>", 100: "<|channel>",
         101: "<channel|>", 105: "<|turn>", 106: "<turn|>", 255999: "<|image>", 256000: "<|audio>",
         258880: "<|image|>", 258881: "<|audio|>", 258882: "<image|>", 258883: "<audio|>", 258884: "<|video|>"}


def write_gemma(folder):
    """A Gemma 4 tokenizer of single characters. The loader checks the size of
    the real one, so unused entries and merges fill it up."""
    names = {**GEMMA, **{300 + i: f"<0x{i:02X}>" for i in range(256)},
             **{600 + i: c for i, c in enumerate("\n\u2581" + "".join(map(chr, range(33, 127))))}}
    folder.mkdir(parents=True)
    (folder / "tokenizer.json").write_text(json.dumps({
        "added_tokens": [{"id": i, "content": name, "special": True} for i, name in GEMMA.items()],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious",
                          "invert": False},
        "model": {"type": "BPE", "byte_fallback": True, "merges": [["~", "~"]] * 514906,
                  "vocab": {names.get(i, f"<unused{i}>"): i for i in range(262144)}}}))
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "gemma4_unified", "text_config": {"model_type": "gemma4_unified_text"}}))
    return {i: name.replace("\u2581", " ") for i, name in names.items()}


class BenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.bin, self.models, self.log = self.root / "bin", self.root / "models", self.root / "log"
        self.bin.mkdir()
        shutil.copy2(QUENCH, self.bin / "quench")
        (self.bin / "quench-generate").write_text(STUB)
        (self.bin / "quench-generate").chmod(0o755)
        (self.bin / "stages.metallib").write_bytes(b"shaders")
        self.add_model(self.models / "publisher/tiny")
        self.env = dict(os.environ, QUENCH_MODELS=str(self.models), STUB_LOG=str(self.log),
                        TMPDIR=str(self.root), HOME=str(self.root))

    def add_model(self, folder, **config):
        write_model(folder, "qwen3_5")
        tokenizer = json.loads((folder / "tokenizer.json").read_text())
        tokenizer["added_tokens"] += [{"id": i, "content": name, "special": True}
                                      for i, name in SPECIAL.items()]
        (folder / "tokenizer.json").write_text(json.dumps(tokenizer))
        config = {"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64, "mode": "affine",
                                                            "lm_head": {"bits": 8}}, **config}
        (folder / "config.json").write_text(json.dumps(config))

    def bench(self, *args, status=0, mode="", **env):
        r = subprocess.run([self.bin / "quench", "bench", *args], capture_output=True, text=True,
                           env=dict(self.env, STUB_MODE=mode, **env), timeout=60)
        self.assertEqual(r.returncode, status, r.stdout + r.stderr)
        for secret in (str(self.root), getpass.getuser(), socket.gethostname()):
            if len(secret) > 3 and secret != "root":
                self.assertNotIn(secret, r.stdout)
        return r

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def row(self, report, length):
        return next(line for line in report.splitlines() if line.split()[:1] == [length])

    def test_report(self):
        report = self.bench("publisher/tiny").stdout
        self.assertTrue(report.startswith("```\nQuench "), report)
        self.assertTrue(report.endswith("```\n"), report)
        self.assertRegex(report, r"\nModel: publisher/tiny \(Qwen3.5, 4-bit mixed, 0.0 GB\), fingerprint [0-9a-f]{12}\n")
        self.assertIn(f"Shaders: Metal 4.0 library, SHA-256 {hashlib.sha256(b'shaders').hexdigest()[:12]}\n", report)
        self.assertIn("Settings: BF16 context, no draft model, 128-token replies, median of 3 rounds\n", report)
        # The middle of three rounds: 1.1 times the prompt's length / 10,000, and 51 tokens a second.
        for length, first in (("512", "0.056"), ("2,048", "0.225"), ("8,192", "0.901"), ("32,768", "3.604")):
            self.assertEqual(self.row(report, length).split(),
                             [length, first, "s", "9,091", "51.0", "3.00", "GiB", "as", "expected"])
        self.assertIn("Rounds differ by up to 18.2% (first token) and 3.9% (reply)\n", report)
        self.assertIn("Thermal state: nominal at the start, serious at worst", report)
        calls = self.calls()
        self.assertEqual([len(c["prompt"]) for c in calls], [512, 2048, 8192, 32768])
        self.assertEqual(calls[0]["args"][1:], ["--ids-stdin", "--tokens", "128", "--mtp", "0", "--repeat", "3"])

    def test_prompt_holds_the_answer(self):
        self.bench("publisher/tiny", "--lengths", "3000,700", "--rounds", "1")
        names = {**SPECIAL, 258: "<|im_end|>"}
        prompts = ["".join(names.get(i) or chr(i) for i in c["prompt"]) for c in self.calls()]
        self.assertEqual([len(c["prompt"]) for c in self.calls()], [700, 3000])
        for text in prompts:
            user, answer = text.split("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            self.assertTrue(user.startswith("<|im_start|>user\nHere is a delivery ledger.\n\n1. On "), user[:80])
            first, last = map(int, re.search(r"\nWrite out entries (\d+) to (\d+) again, exactly as above\.$", user).groups())
            entries = re.findall(r"^\d+\. .*\n", user, re.M)
            self.assertEqual(len(entries), last)
            source = "".join(entries[first - 1:])
            self.assertTrue(source.startswith(answer), answer)
            self.assertGreaterEqual(len(answer), 40)
            self.assertGreaterEqual(len(source) - len(answer), 128)

    def test_prompt_opens_the_reply_as_the_model_does(self):
        # A finished Gemma answer drops the empty thought block that a reply starts with.
        names = write_gemma(self.models / "publisher/gemma")
        self.bench("publisher/gemma", "--lengths", "700", "--rounds", "1")
        text = "".join(names[i] for i in self.calls()[0]["prompt"])
        user, answer = text.split("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
        self.assertTrue(user.endswith(" again, exactly as above."), user[-80:])
        self.assertRegex(answer, r"^\d+\. On \d+ ")

    def test_json(self):
        library = self.root / "metal41/stages.metallib"
        library.parent.mkdir()
        library.write_bytes(b"newer")
        r = self.bench("publisher/tiny", "--json", "--lengths", "512", "--rounds", "2", "--metallib",
                       str(library), "--kv-cache", "bf16", "--chunk", "256")
        report = json.loads(r.stdout)
        self.assertLessEqual({"name": "publisher/tiny", "family": "Qwen3.5", "format": "4-bit mixed"}.items(),
                             report["model"].items())
        self.assertEqual(report["shaders"], {"library": "Metal 4.1",
                                             "sha256_start": hashlib.sha256(b"newer").hexdigest()[:12]})
        self.assertIs(report["output_as_expected"], True)
        (one,) = report["lengths"]
        self.assertEqual((one["status"], one["matching_reply_tokens"], len(one["rounds"])), ("ran", 128, 2))
        self.assertAlmostEqual(one["first_token_s"], 0.05376)
        self.assertEqual(report["thermal"], {"start": "nominal", "worst": "fair"})
        self.assertEqual(one["prompt_step"], 256)
        self.assertEqual(self.calls()[0]["args"][8:],
                         ["--kv-cache", "bf16", "--metallib", str(library), "--chunk", "256"])

    def test_warm_mac(self):
        hint = "The Mac was already warm"
        self.assertIn(hint, self.bench("publisher/tiny", "--lengths", "512", mode="warm").stderr)
        self.assertNotIn(hint, self.bench("publisher/tiny", "--lengths", "512").stderr)

    def test_only_nemochonk_is_known_to_go_wrong(self):
        report = self.bench("publisher/tiny", "--lengths", "512", status=1, mode="wrong").stdout
        self.assertIn("wrong from token 17", report)
        self.assertNotIn("NemoChonk", report)

    def test_switches(self):
        env = dict(QUENCH_QWEN35_PREFILL="matrix", QUENCH_API_KEY="key-1234", QUENCH_COREAI_CACHE="/x/cache")
        args = ("publisher/tiny", "--lengths", "512", "--rounds", "1")
        text = self.bench(*args, **env).stdout
        self.assertIn("replies, 1 round, QUENCH_QWEN35_PREFILL=matrix\n", text)
        self.assertNotIn("Rounds differ", text)
        report = self.bench(*args, "--json", **env).stdout
        self.assertEqual(json.loads(report)["settings"]["switches"], {"QUENCH_QWEN35_PREFILL": "matrix"})
        for hidden in ("key-1234", "cache"):
            self.assertNotIn(hidden, text)
            self.assertNotIn(hidden, report.replace("kv_cache", ""))

    def test_prompt_steps(self):
        report = self.bench("publisher/tiny", mode="tuned").stdout  # a smaller step for short prompts only
        self.assertTrue(self.row(report, "512").endswith("as expected"))
        self.assertTrue(self.row(report, "2,048").endswith("as expected; prompt in steps of 512"))
        self.assertTrue(self.row(report, "8,192").endswith("as expected"))
        report = json.loads(self.bench("publisher/tiny", "--json", mode="tuned").stdout)
        self.assertEqual([one["prompt_step"] for one in report["lengths"]], [512, 512, 2048, 2048])

    def test_fingerprint(self):
        def mark(folder):
            r = self.bench(str(folder), "--json", "--lengths", "512", "--rounds", "1")
            return json.loads(r.stdout)["model"]["fingerprint"]
        first, copy = self.models / "publisher/tiny", self.root / "copy"
        (first / "model.safetensors").write_bytes(b"weights" * 300_000)
        shutil.copytree(first, copy)
        (copy / "README.md").write_text("notes")
        self.assertRegex(mark(first), r"^[0-9a-f]{12}$")
        self.assertEqual(mark(first), mark(copy))
        for change in (b"another" * 300_000, b"weights" * 300_001):
            (copy / "model.safetensors").write_bytes(change)
            self.assertNotEqual(mark(first), mark(copy))

    def test_wrong_output(self):
        report = self.bench("publisher/tiny", mode="wrong:2048", status=1).stdout
        self.assertIn("wrong from token 17", self.row(report, "2,048"))
        self.assertIn("as expected", self.row(report, "8,192"))

    def test_failure_keeps_the_rest_and_hides_paths(self):
        r = self.bench("publisher/tiny", mode="fail:2048", status=1)
        row = self.row(r.stdout, "2,048")
        self.assertTrue(row.endswith("as expected (1 round), then failed: quench-generate: cannot read "
                                     "publisher/tiny/x.bin or stages.metallib: 'y.bin' and z.bin: I/O error"), row)
        self.assertIn("as expected", self.row(r.stdout, "8,192"))
        report = self.bench("publisher/tiny", mode="crash:512", status=1).stdout
        self.assertIn("failed: quench-generate ended with signal 15", self.row(report, "512"))
        (self.bin / "quench-generate").unlink()
        report = self.bench("publisher/tiny", "--lengths", "512", status=1).stdout
        self.assertIn("failed: cannot start quench-generate: No such file", self.row(report, "512"))

    def test_time_limit(self):
        report = self.bench("publisher/tiny", "--minutes", "1", mode="slow").stdout
        self.assertIn("(2 rounds)", self.row(report, "2,048"))
        self.assertRegex(self.row(report, "8,192"), r"not run: would take too long; add --minutes [5-9]$")
        self.assertRegex(self.row(report, "32,768"), r"not run: would take too long; add --minutes 2\d$")
        self.assertEqual(len(self.calls()), 2)

    def test_interrupt_still_reports(self):
        p = subprocess.Popen([self.bin / "quench", "bench", "publisher/tiny"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=dict(self.env, STUB_MODE="hang:2048"))
        for _ in range(400):
            if self.log.exists() and self.log.read_text().count("\n") == 2:
                break
            time.sleep(0.05)
        p.send_signal(signal.SIGINT)
        report, _ = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 1)
        self.assertIn("as expected", self.row(report, "512"))
        self.assertIn("failed: stopped early", self.row(report, "2,048"))
        self.assertIn("not run: stopped early", self.row(report, "32,768"))
        with self.assertRaises(ProcessLookupError):
            os.kill(self.calls()[1]["pid"], 0)

    def test_model_names(self):
        cached = self.root / "hub/models--someone--tiny-model/snapshots/0123abcd"
        self.add_model(cached)
        self.add_model(self.root / "plain", quantization=None, dtype="bfloat16")
        for given, line in ((cached, "Model: someone/tiny-model (Qwen3.5, 4-bit mixed,"),
                            (self.root / "plain", "Model: plain (Qwen3.5, bfloat16,")):
            self.assertIn(line, self.bench(str(given) + "/", "--lengths", "512", "--rounds", "1").stdout)

    def test_diagnose(self):
        helper = self.bin / "quench-tune"
        helper.write_text(f"#!{sys.executable}\n" +
                          """print('{"qualified":true,"operations":{}}')\n""")
        helper.chmod(0o755)
        for mode in ("", "wrong", "fail", "crash"):
            p = subprocess.run([self.bin / "quench", "diagnose", "publisher/tiny", "--report"],
                               env=dict(self.env, STUB_MODE=mode), capture_output=True,
                               text=True, timeout=20)
            self.assertEqual(p.returncode, int(bool(mode)), p.stderr)
            data = json.loads(p.stdout)
            self.assertEqual([row["requested_chunk"] for row in data["lengths"]],
                             [4, 5, 9, 512, None])
            self.assertEqual(data["output_as_expected"], not mode)
            self.assertEqual(data["lengths"][0]["planned_rounds"], 3)
            self.assertEqual(data["recommended_chunk_512"], None if mode else 4)
            if not mode:
                self.assertEqual([x["chunk"] for x in data["prefill_samples"]], [4, 5, 9, 128])
                self.assertTrue(all("dispatch_us" in x for x in data["prefill_samples"]))
            else:
                reason = "no usable counters" if mode == "wrong" else "skipped"
                self.assertEqual(data["prefill_samples"],
                                 [{"chunk": c, "prompt": 128, "reason": reason} for c in (4, 5, 9, 128)])
            self.assertNotIn("/private/path", p.stdout)
            self.assertNotIn("tiny", p.stdout)
            self.assertNotIn(str(self.root), p.stdout)
            self.assertNotIn("My Disk", p.stdout)
        p = subprocess.run([self.bin / "quench", "qualify", "--report"],
                           env=self.env, capture_output=True, text=True, timeout=5)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["qualified"])
        p = subprocess.run([self.bin / "quench", "diagnose", "publisher/tiny", "--report"],
                           env=dict(self.env, STUB_MODE="alarm"), capture_output=True,
                           text=True, timeout=15)
        self.assertEqual(p.returncode, 1, p.stderr)
        data = json.loads(p.stdout)
        self.assertFalse(data["interrupted"])
        self.assertEqual(data["recommended_chunk_512"], 4)
        self.assertIn("timed out", str(data["lengths"][2]))
        self.assertEqual(data["lengths"][-1]["matching_reply_tokens"], 128)
        helper.write_text(f"#!{sys.executable}\n" +
                          """print('{"qualified":true,"operations":{"layout":{"native_pass":false}}}')\n""")
        p = subprocess.run([self.bin / "quench", "diagnose", "publisher/tiny", "--report"],
                           env=dict(self.env, STUB_MODE="fallback"), capture_output=True,
                           text=True, timeout=20)
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertEqual([x["planned_rounds"] for x in data["lengths"]], [3, 3, 1, 1, 1])
        self.assertEqual(data["recommended_chunk_512"], 4)
        helper.unlink()
        p = subprocess.run([self.bin / "quench", "diagnose", "publisher/tiny", "--report"],
                           env=self.env, capture_output=True, text=True, timeout=5)
        self.assertEqual(p.returncode, 1)
        self.assertFalse(json.loads(p.stdout)["kernels"]["qualified"])

    def test_kernel_profile_limit_starts_after_loading(self):
        helper = self.bin / "quench-tune"
        helper.write_text(f"#!{sys.executable}\n" +
                          """print('{"qualified":true,"operations":{}}')\n""")
        helper.chmod(0o755)
        # Longer than the limit to load, then longer than the limit to run.
        slow, stalled = (subprocess.Popen(
            [self.bin / "quench", "diagnose", "publisher/tiny", "--report"], stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=dict(self.env, STUB_MODE=mode))
            for mode in ("slowload", "stall"))
        out, err = stalled.communicate(timeout=30)
        self.assertEqual(stalled.returncode, 0, err)
        samples = json.loads(out)["prefill_samples"]
        self.assertEqual([x["chunk"] for x in samples], [4, 5, 9, 128])
        self.assertEqual(samples[1], {"chunk": 5, "prompt": 128, "reason": "timed out"})
        self.assertIn("  no kernel times for chunk 5: timed out\n", err)
        self.assertEqual(["dispatch_us" in x for x in samples], [True, False, True, True])
        out, err = slow.communicate(timeout=60)
        self.assertEqual(slow.returncode, 0, err)
        self.assertTrue(all("dispatch_us" in x for x in json.loads(out)["prefill_samples"]), out)
        self.assertNotIn("no kernel times", err)

    def test_usage(self):
        self.assertIn("usage: quench bench", self.bench("--help").stdout)
        for bad in ([], ["publisher/tiny", "--lengths", "64"], ["publisher/tiny", "--lengths", "512,x"],
                    ["publisher/tiny", "--lengths", "1048576"], ["publisher/tiny", "--rounds", "0"],
                    ["publisher/tiny", "--kv-cache", "fp8"], ["publisher/tiny", "--chunk", "4096"],
                    ["publisher/tiny", "extra"]):
            with self.subTest(args=bad):
                self.assertIn("usage: quench bench", self.bench(*bad, status=2).stderr)
        self.assertIn("  publisher/tiny\n", self.bench("absent", status=1).stderr)


if __name__ == "__main__":
    unittest.main()
