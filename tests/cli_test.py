"""quench list, serve and run against stub models and a stub server (no GPU).

Usage: python tests/cli_test.py build/quench

build/quench is copied beside a Python script named quench-server, which records
its arguments and answers with a fixed stream, so nothing here loads a model.
"""
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

QUENCH = Path(sys.argv.pop(1)).resolve()
sys.argv.insert(1, str(QUENCH))  # model_plan_test takes the program from there too
import model_plan_test as plans  # noqa: E402

STUB = '''#!%s
import http.server, json, os, sys
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "pid": os.getpid()}) + "\\n")
if os.environ.get("STUB_FAIL"):
    sys.exit("stub: cannot open the model")
if os.environ.get("STUB_ARGS_ONLY"):
    sys.exit(0)
port = int(sys.argv[sys.argv.index("--port") + 1])
recording = []
name = os.environ.get("STUB_NAME") or os.path.basename(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/quench/queue":
            data = dict(running=True, waiting=3, paused=1, served=123, rejected=2)
        else:
            data = {"data": [{"id": name, "context_length": 8192,
                              "quench": {"lane": "llm", "kv_cache": "bf16", "active": True}}]}
        self.reply(200, "application/json", json.dumps(data).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(os.environ["STUB_LOG"], "a") as f:
            f.write(json.dumps({"body": body}) + "\\n")
        last = body["messages"][-1]["content"]
        if "--record" in sys.argv:
            folder = sys.argv[sys.argv.index("--record") + 1]
            turn = {"output": [ord(c) for c in last][:body.get("max_tokens")], "prompt_hash": last,
                    "prompt_tokens": 1, "reused": 0, "finish": "stop"}
            lines = [{"turn": turn}]
            if not recording:
                recording.append(open(os.path.join(folder, "quench-x-%%d.jsonl" %% os.getpid()), "w"))
                lines[:0] = [{"quench_recording": 1, "args": sys.argv[1:]}, {"model": {"chunk": 512}}]
            for line in lines:
                print(json.dumps(line), file=recording[0], flush=True)
        if last == "fail":
            return self.reply(400, "application/json", b'{"error": {"message": "stub says no"}}')
        out = [{"choices": [{"delta": {"reasoning_content": "hmm"}}]},
               {"choices": [{"delta": {"content": "you said "}}]},
               {"choices": [{"delta": {"content": last}}]},
               {"choices": [], "usage": {"completion_tokens": 3}}]
        text = "".join("data: " + json.dumps(e) + "\\n\\n" for e in out)
        if last != "cut":
            text += "data: [DONE]\\n\\n"
        self.reply(200, "text/event-stream", text.encode())
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''' % sys.executable


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name).resolve()
        self.bin, self.models, self.log = root / "bin", root / "models", root / "log"
        self.bin.mkdir()
        shutil.copy2(QUENCH, self.bin / "quench")
        server = self.bin / "quench-server"
        server.write_text(STUB)
        server.chmod(0o755)
        # A family is recognised from config.json. Without weights there is no
        # memory plan, so the server's own defaults apply.
        for name in ("tiny", "publisher/nested"):
            folder = self.models / name
            folder.mkdir(parents=True)
            (folder / "config.json").write_text('{"model_type": "qwen3_5"}')
        self.port = free_port()
        self.env = dict(os.environ, QUENCH_MODELS=str(self.models), STUB_LOG=str(self.log),
                        TMPDIR=str(root), HOME=str(root / "home"))
        for name in ("QUENCH_API_KEY", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME",
                     "OMLX_BASE_PATH", "OSU_MODELS_DIR", "QUENCH_CODING_PROFILES"):
            self.env.pop(name, None)
        self.home = root / "home"
        self.home.mkdir()

    def add_model(self, folder, shards=("model.safetensors",), missing=()):
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"model_type": "qwen3_5"}')
        if len(shards) > 1:
            (folder / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {f"t{i}": s for i, s in enumerate(shards)}}))
        for shard in set(shards) - set(missing):
            (folder / shard).write_bytes(b"weights")
        return folder

    def add_hub(self, repo, commit="abc123", root=".cache/huggingface/hub", main=True, **kw):
        """A repository as huggingface_hub 2.8 stores it: links through blobs/ to a shared store."""
        hub = self.home / root
        folder = hub / ("models--" + repo.replace("/", "--"))
        snapshot = self.add_model(folder / "snapshots" / commit, **kw)
        (folder / "blobs").mkdir(exist_ok=True)
        (hub / "blobs/ab").mkdir(parents=True, exist_ok=True)
        for file in list(snapshot.iterdir()):
            etag = f"{folder.name}-{commit}-{file.name}"
            file.rename(hub / "blobs/ab" / etag)
            (folder / "blobs" / etag).symlink_to(f"../../blobs/ab/{etag}")
            file.symlink_to(f"../../blobs/{etag}")
        if main:
            (folder / "refs").mkdir(exist_ok=True)
            (folder / "refs/main").write_text(commit)
        return snapshot

    def add_draft(self, name, age):
        """A Qwen4 DFlash2 draft: src/dflash_check.c's tensors, with no data on disk."""
        shapes = {"fc.weight": [2048, 10240], "hidden_norm.weight": [2048], "norm.weight": [2048],
                  "candidate_selector.hidden_projection.weight": [256, 2048],
                  "candidate_selector.predecessor_codebook": [248320, 256],
                  "candidate_selector.successor_codebook": [248320, 256]}
        for i in range(5):
            for part, shape in (("input_layernorm", [2048]), ("post_attention_layernorm", [2048]),
                                ("attention_conv.kernel_projection", [512, 2048]),
                                ("mlp_conv.kernel_projection", [512, 2048]),
                                ("self_attn.q_proj", [2048, 2048]), ("self_attn.k_proj", [256, 2048]),
                                ("self_attn.v_proj", [256, 2048]), ("self_attn.o_proj", [2048, 2048]),
                                ("self_attn.q_norm", [128]), ("self_attn.k_norm", [128]),
                                ("mlp.gate_proj", [6144, 2048]), ("mlp.up_proj", [6144, 2048]),
                                ("mlp.down_proj", [2048, 6144])):
                shapes[f"layers.{i}.{part}.weight"] = shape
            for part in ("attention_conv", "mlp_conv"):
                shapes[f"layers.{i}.{part}.base_kernel"] = [2, 2, 2048]
        config = {"model_type": "qwen3", "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
                  "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2,
                  "head_dim": 128, "sliding_window": 2048,
                  "dflash_config": {"block_size": 8, "mask_token_id": 1, "conv_kernel_size": 2,
                                    "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                                    "target_layer_ids": [19, 23, 27, 31, 35]}}
        folder = self.models / name
        plans.write_model(folder, config, [(n, "BF16", s) for n, s in shapes.items()], index=False)
        os.utime(folder / "config.json", (age, age))
        return folder

    def found(self, name, **env):
        r = self.quench("serve", name, "--dry-run", "--no-draft", **env)
        return Path(r.stdout.split()[1])

    def quench(self, *args, stdin="", status=0, **env):
        r = subprocess.run([self.bin / "quench", *args], input=stdin, capture_output=True,
                           text=True, env=dict(self.env, **env), timeout=60)
        self.assertEqual(r.returncode, status, r.stdout + r.stderr)
        return r

    def run_model(self, *args, **kw):
        return self.quench("run", *args, "--port", str(self.port), **kw)

    def records(self, key):
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [r[key] for r in map(json.loads, lines) if key in r]

    def assert_stopped(self):
        for pid in self.records("pid"):
            for _ in range(100):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(pid, signal.SIGKILL)
                self.fail("quench run left its server running")

    def test_help(self):
        for args in (["--help"], ["-h"], ["help"], ["list", "--help"], ["run", "--help"],
                     ["serve", "--help"], ["check", "--help"], ["inspect", "--help"],
                     ["search", "--help"], ["pull", "--help"], ["recommend", "--help"],
                     ["top", "--help"], ["doctor", "--help"], ["optimize", "--help"]):
            with self.subTest(args=args):
                r = self.quench(*args)
                self.assertIn("usage: quench", r.stdout)
                self.assertEqual(r.stderr, "")
        self.assertIn("unknown command bogus", self.quench("bogus", status=2).stderr)
        self.assertIn("quench COMMAND", self.quench(status=2).stderr)

    def test_list_without_models(self):
        shutil.rmtree(self.models)
        self.assertIn("hf download", self.quench("list").stdout)
        self.assertIn("hf download", self.run_model("tiny", "hi", status=1).stderr)

    def test_search_and_recommend_local_plans(self):
        plans.write_model(self.models / "agent", plans.QWEN35, plans.TENSORS)
        self.assertIn("agent", self.quench("search", "GeNt").stdout)
        self.assertIn("agent", self.quench("search", "qWen").stdout)
        self.assertNotIn("agent", self.quench("search", "gemma").stdout)
        recommendation = self.quench("recommend", "--capacity", "4096")
        self.assertIn("agent:", recommendation.stdout)
        self.assertIn("GPU budget beside other apps", recommendation.stdout)
        self.quench("recommend", "--capacity", "2000000", status=1)
        if sys.platform == "darwin":
            self.quench("recommend", QUENCH_OTHER_APPS_GIB="9999", status=1)
            self.quench("optimize", "agent", "--workload", "coding", "--serve",
                        QUENCH_OTHER_APPS_GIB="9999", status=1)
        self.assertFalse(self.log.exists())

    def test_optimize_suggests_a_verified_shorter_context_without_changing_the_request(self):
        (self.bin / "stages.metallib").write_bytes(b"metal")
        config = dict(plans.QWEN35, text_config=dict(plans.QWEN35["text_config"], max_position_embeddings=8192))
        plans.write_model(self.models / "agent", config, plans.TENSORS)
        args = ("optimize", "agent", "--workload", "coding", "--capacity")
        self.assertEqual(self.quench("recommend", "--capacity", "16384", status=1).stdout, "")
        for flags in ((), ("--calibration-plan",)):
            with self.subTest(flags=flags):
                result = self.quench(*args, "16384", *flags, status=1)
                self.assertEqual(result.stdout, "")
                self.assertIn("Try --capacity 8192", result.stderr)
                result = self.quench(*args, "8192", *flags)
                if flags:
                    self.assertEqual(json.loads(result.stdout)["plan"]["capacity"], 8192)
                else:
                    self.assertIn("GPU budget beside other apps", result.stderr)
                    self.assertIn("--capacity", shlex.split(result.stdout))
        if sys.platform == "darwin":
            result = self.quench(*args, "8192", "--calibration-plan", status=1,
                                 QUENCH_OTHER_APPS_GIB="9999")
            self.assertEqual(result.stdout, "")
            self.assertIn("Free memory in other apps", result.stderr)
            self.assertIn("lower-bit quantization", result.stderr)
            self.assertNotIn("Try --capacity", result.stderr)
        self.assertFalse(self.log.exists())

    @unittest.skipUnless(sys.platform == "darwin", "macOS reports memory held by other apps")
    def test_zero_other_app_memory_is_distinct_from_missing_data(self):
        plans.write_model(self.models / "agent", plans.QWEN35, plans.TENSORS)
        (self.bin / "stages.metallib").write_bytes(b"metal")
        for args in (("recommend", "--capacity", "4096"),
                     ("optimize", "agent", "--workload", "coding", "--capacity", "4096", "--calibration-plan")):
            self.quench(*args, QUENCH_OTHER_APPS_GIB="0")
            for bad in ("", "-1", "1junk", "nan", "inf", "1e99"):
                with self.subTest(args=args, bad=bad):
                    result = self.quench(*args, QUENCH_OTHER_APPS_GIB=bad, status=1)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("Cannot measure", result.stderr)

    def test_recommend_uses_bf16_plan_with_nvfp4_env(self):
        self.env["QUENCH_OTHER_APPS_GIB"] = "0"
        plans.write_model(self.models / "Qwen4-tiny", plans.qwen4_config(), plans.TENSORS)
        plain = self.quench("recommend", "--capacity", "65536", QUENCH_KV_CACHE="")
        nvfp4 = self.quench("recommend", "--capacity", "65536", QUENCH_KV_CACHE="nvfp4")
        self.assertIn("Qwen4-tiny:", plain.stdout)
        self.assertIn("(BF16 KV, no external draft)", plain.stdout)
        self.assertEqual(plain.stdout, nvfp4.stdout)

    def test_pull_only_prints_a_quoted_command(self):
        root = self.home / "one's $folder"
        repo = "org/Qwen3.5-4B"
        r = self.quench("pull", repo, QUENCH_MODELS=str(root), PATH="")
        self.assertEqual(shlex.split(r.stdout), ["hf", "download", repo, "--local-dir", str(root / repo)])
        self.assertFalse(root.exists())
        for invalid in ("../model", "org/..", "org/a/b", "org/$model", "-o/x", "org/;echo"):
            self.assertEqual(self.quench("pull", invalid, status=2).stdout, "")

    def test_doctor_missing_files_and_top_offline(self):
        self.assertIn("stages.metallib: missing", self.quench("doctor", status=1).stdout)
        self.assertIn("No response", self.quench("top", "--port", str(self.port), status=1).stderr)
        self.assertFalse(self.log.exists())

    def test_missing_model_lists_installed(self):
        r = self.quench("serve", "absent", status=1)
        self.assertIn("  tiny\n", r.stderr)
        self.assertIn("  publisher/nested\n", r.stderr)

    def test_plain_name_finds_a_publisher_folder(self):
        self.assertEqual(self.found("nested"), self.models / "publisher/nested")
        flat = self.add_model(self.models / "nested")
        self.assertEqual(self.found("nested"), flat)
        self.assertEqual(self.found("publisher/nested"), self.models / "publisher/nested")

    def test_finds_models_of_other_apps(self):
        hub = self.add_hub("org/cached")
        studio = self.add_model(self.home / ".lmstudio/models/org/from-studio", shards=("a.safetensors", "b.safetensors"))
        omlx = self.add_model(self.home / ".omlx/models/omlx-flat")
        osaurus = self.add_model(self.home / "MLXModels/org/osaurus-one")
        for name, folder, app in (("cached", hub, "Hugging Face"), ("from-studio", studio, "LM Studio"),
                                  ("omlx-flat", omlx, "oMLX"), ("osaurus-one", osaurus, "Osaurus")):
            with self.subTest(app=app):
                self.assertEqual(self.found(name), folder)
                self.assertIn(f"Using the copy from {app}: ~/", self.quench("serve", name, "--dry-run").stderr)
                self.assertIn(name, self.quench("serve", "absent", status=1).stderr)
        self.assertEqual(self.found("org/cached"), hub)
        self.assertEqual(self.found("org/from-studio"), studio)
        # Quench's own copy wins, and says nothing.
        own = self.add_model(self.models / "cached")
        r = self.quench("serve", "cached", "--dry-run")
        self.assertEqual((r.stdout.split()[1], r.stderr), (str(own), ""))

    def test_run_names_a_cached_model_by_its_repository(self):
        self.add_hub("org/cached")
        r = self.run_model("cached", "hi")
        self.assertEqual(r.stdout, "you said hi\n")
        self.assertIn("Loading cached...", r.stderr)
        self.assertEqual(self.records("body")[0]["model"], "cached")

    def test_other_apps_can_move_their_folders(self):
        self.add_hub("org/one", root="cache-a")
        self.add_hub("org/two", root="hf/hub")
        self.assertTrue(self.found("one", HF_HUB_CACHE="~/cache-a").is_dir())
        self.assertTrue(self.found("two", HF_HOME=str(self.home / "hf")).is_dir())
        lm = self.home / "lm"
        (self.home / ".lmstudio-home-pointer").write_text(f"{lm}\n")
        lm.mkdir()
        (lm / "settings.json").write_text(json.dumps({"downloadsFolder": str(self.home / "big disk")}))
        self.add_model(self.home / "big disk/org/three")
        self.assertIn("big disk/org/three", self.quench("serve", "three", "--dry-run").stdout)
        base = self.home / "Library/Application Support/oMLX"
        base.mkdir(parents=True)
        (base / "base-path").write_text(str(self.home / "omlx"))
        (self.home / "omlx").mkdir()
        (self.home / "omlx/settings.json").write_text(
            json.dumps({"model": {"model_dirs": [str(self.home / "m1"), str(self.home / "m2")]}}))
        four = self.add_model(self.home / "m2/four")
        self.assertEqual(self.found("four"), four)

    def test_skips_incomplete_downloads(self):
        self.add_model(self.home / ".lmstudio/models/org/partial", shards=("a.safetensors", "b.safetensors"),
                       missing=("b.safetensors",))
        self.add_hub("org/config-only", missing=("model.safetensors",))
        for name in ("partial", "config-only"):
            self.assertIn(f"No model named {name}", self.quench("serve", name, status=1).stderr)
        # An update in progress leaves the earlier snapshot in use.
        old = self.add_hub("org/updated", commit="old")
        self.add_hub("org/updated", commit="new", missing=("model.safetensors",))
        self.assertEqual(self.found("updated"), old)
        (old.parents[1] / "refs/main").write_text("../../elsewhere")
        self.assertEqual(self.found("updated"), old)

    def test_a_linked_folder_is_one_model(self):
        (self.home / ".omlx").mkdir()
        (self.home / ".omlx/models").symlink_to(self.models)
        r = self.quench("serve", "absent", status=1)
        self.assertEqual(r.stderr.count("  tiny\n"), 1)

    def test_the_measured_draft_wins_over_a_newer_one(self):
        # A few tensors of a Qwen4, so that model and draft fit any machine.
        plans.write_model(self.models / "Qwen4-tiny", plans.qwen4_config(), plans.TENSORS)
        def serve(*args):
            r = self.quench("serve", "Qwen4-tiny", "--dry-run", "--capacity", "4096", *args)
            words = r.stdout.split()
            return Path(words[words.index("--dflash") + 1]).name if "--dflash" in words else None, r.stderr
        self.add_draft("draft-old", 1000)
        self.assertEqual(serve(), ("draft-old", "Draft model: draft-old\n"))
        self.add_draft("draft-new", 3000)
        self.assertEqual(serve(), ("draft-new", "Draft model: draft-new (newest of 2; choose with --dflash)\n"))
        self.add_draft("audreyt/Qwen4-35B-A3B-DFlash2-r12", 2000)
        self.assertEqual(serve(), ("Qwen4-35B-A3B-DFlash2-r12", "Draft model: Qwen4-35B-A3B-DFlash2-r12 "
                                   "(the one we measured of 3; choose with --dflash)\n"))
        self.assertEqual(serve("--no-draft"), (None, ""))
        self.assertEqual(serve("--kv-profile", "local.json"), (None, ""))
        # A server-wide NemoChonk setting leaves Qwen4 draft selection intact.
        self.assertEqual(serve("--nemo-mtp", "3"), serve())
        self.assertEqual(serve("--dflash", "draft-old")[0], "draft-old")

    def test_gemma4_drafts(self):
        # Drafts come on for the sizes and formats where they measured faster. One in
        # the model's companions folder comes before the installed ones.
        four = {"group_size": 64, "bits": 4}
        for name in ("E2B", "E4B", "12B"):
            plans.write_model(self.models / f"{name}-mlx", *plans.gemma4_release(name, four, lambda module: 4))
            plans.write_gemma4_gguf(self.models / f"{name}-gguf", name)
            plans.write_model(self.models / f"{name}-assistant", *plans.gemma4_draft(name))

        def serve(name, *args):
            r = self.quench("serve", name, "--dry-run", "--capacity", "4096", *args)
            words = r.stdout.split()
            return Path(words[words.index("--dflash") + 1]) if "--dflash" in words else None, r.stderr
        for name in ("E2B", "E4B", "12B"):
            assistant = self.models / f"{name}-assistant"
            self.assertEqual(serve(f"{name}-gguf"), (assistant, f"Draft model: {name}-assistant\n"))
            self.assertEqual(serve(f"{name}-gguf", "--no-draft"), (None, ""))
        for name in ("E2B-mlx", "E4B-mlx", "12B-mlx"):
            self.assertEqual(serve(name), (None, ""))
        self.assertEqual(serve("12B-mlx", "--dflash", str(self.models / "12B-assistant"))[0], self.models / "12B-assistant")
        beside = self.models / "E4B-gguf/companions"
        plans.write_model(beside, *plans.gemma4_draft("12B"))  # another size's
        self.assertEqual(serve("E4B-gguf")[0], self.models / "E4B-assistant")
        plans.write_model(beside, *plans.gemma4_draft("E4B"))
        self.assertEqual(serve("E4B-gguf"), (beside, "Draft model: in the model's companions folder\n"))
        self.assertIn("3 draft models found", self.quench("list").stdout)

    def test_check_finds_models_as_serve_does(self):
        r = self.quench("check", "org/absent", status=3)
        self.assertEqual(r.stdout, "")
        self.assertIn("  tiny\n", r.stderr)
        self.assertIn(f"hf download org/absent --local-dir {self.models}/absent\n", r.stderr)
        r = self.quench("check", "org/absent", "--json", status=3)
        self.assertFalse(json.loads(r.stdout)["supported"])
        self.assertIn("hf download org/absent", r.stderr)
        # A model and its draft by name.
        plans.write_model(self.models / "Qwen4-tiny", plans.qwen4_config(), plans.TENSORS)
        self.add_draft("draft", 1000)
        r = self.quench("check", "Qwen4-tiny", "--dflash", "draft", "--memory-gib", "64", "--gpu-family", "10", "--json")
        self.assertEqual(json.loads(r.stdout)["drafts"], "dflash2")

    def test_check_names_the_smaller_cache_only_when_it_helps(self):
        plans.write_model(self.models / "nem", plans.NEMOTRON, plans.TENSORS)
        r = self.quench("check", "nem", "--memory-gib", "0.0625", status=1)
        self.assertIn("No context length fits with these settings; choose a smaller model.", r.stdout)
        self.assertNotIn("nvfp4", r.stdout)

        def says(gib, *args):
            command = [QUENCH, "check", "nem", "--memory-gib", str(gib), *args]
            return subprocess.run(command, capture_output=True, text=True, env=self.env).stdout

        def least(*args):
            """The least memory in which some context fits."""
            low, high = 0.0625, 1.0
            for _ in range(20):
                middle = (low + high) / 2
                low, high = (middle, high) if "No context length" in says(middle, *args) else (low, middle)
            return high
        packed, plain = least("--kv-cache", "nvfp4"), least("--kv-cache", "bf16")
        self.assertLess(packed, plain)
        self.assertIn("settings; try --kv-cache nvfp4.", says((packed + plain) / 2))

    def test_missing_model_says_how_to_get_it(self):
        r = self.quench("serve", "org/tiny", status=1)
        self.assertIn(f"hf download org/tiny --local-dir {self.models}/tiny\n", r.stderr)
        self.assertIn("leave out the publisher", r.stderr)
        self.assertNotIn("hf download", self.quench("serve", "absent", status=1).stderr)

    def test_optimize_prints_the_exact_command_it_serves(self):
        model = self.models / "agent's $model"
        plans.write_model(model, plans.QWEN35, plans.TENSORS)
        args = ("optimize", model.name, "--workload", "coding", "--capacity", "8192", "--port", "8976")
        cmd = shlex.split(self.quench(*args).stdout)
        self.assertFalse(self.log.exists())
        self.assertEqual(cmd[:2], [str(self.bin / "quench-server"), str(model)])
        self.assertIn("--early-prefix-mark", cmd)
        self.assertEqual(cmd[cmd.index("--kv-cache") + 1], "bf16")
        self.assertEqual(cmd[cmd.index("--capacity") + 1], "8192")
        self.quench(*args, "--serve", STUB_ARGS_ONLY="1")
        self.assertEqual(json.loads(self.log.read_text())["args"], cmd[1:])
        for work in ("chat", "long-context"):
            self.assertNotIn("--early-prefix-mark", self.quench("optimize", model.name,
                                                                "--workload", work).stdout)

    def test_optimize_refuses_unplannable_or_invalid_settings(self):
        self.quench("optimize", "tiny", "--workload", "chat", "--serve", status=1)
        plans.write_model(self.models / "short", plans.QWEN35, plans.TENSORS)
        for extra in [("--capacity", "4096x"), ("--port", "0"), ("--workload", "chat")]:
            self.quench("optimize", "short", "--workload", "coding", *extra, status=2)
        self.quench("optimize", "short", "--workload", "chat", "--capacity", "2000000", status=1)
        self.assertFalse(self.log.exists())

    def coding_plan(self, model, capacity, reasoning, draft=None):
        args = ["optimize", model, "--workload", "coding", "--capacity", str(capacity),
                "--calibration-plan", "--reasoning-budget", reasoning]
        if draft:
            args += ["--dflash", draft, "--dflash-max-rows", "4"]
        result = json.loads(self.quench(*args).stdout)
        plan, argv = result["plan"], result["argv"]
        expected = dict(model=str(model.resolve()), capacity=capacity, reasoning=reasoning,
                        draft=str(draft.resolve()) if draft else "", rows=4 if draft else 0)
        self.assertEqual({k: plan[k] for k in expected}, expected)
        self.assertEqual(argv[:2], [str(self.bin / "quench-server"), expected["model"]])
        self.assertNotIn("--port", argv)
        self.assertEqual(argv[argv.index("--metallib") + 1], str(self.bin / "stages.metallib"))
        self.assertIn("--early-prefix-mark", argv)
        for flag, value in (("--capacity", str(capacity)), ("--kv-cache", "bf16"),
                            ("--reasoning-budget", "coding" if reasoning == "auto" else None),
                            ("--dflash", expected["draft"]), ("--dflash-max-rows", "4" if draft else None)):
            if value:
                self.assertEqual(argv[argv.index(flag) + 1], value)
            else:
                self.assertNotIn(flag, argv)
        return plan, argv

    @staticmethod
    def coding_profile(plan, seconds):
        return dict(plan=plan, seconds_per_success=seconds, peak_bytes=1 << 30,
                    output_tokens=512, trials=2, successes=8)

    def test_coding_selects_the_fastest_calibrated_command_at_the_requested_capacity(self):
        (self.bin / "stages.metallib").write_bytes(b"metal")
        short, fast = self.models / "short", self.models / "agent's $model"
        plans.write_model(short, plans.QWEN35, plans.TENSORS)
        plans.write_model(fast, plans.qwen4_config(), plans.TENSORS)
        draft = self.add_draft("draft model", 1000)
        small, small_cmd = self.coding_plan(short, 4096, "unlimited")
        large, _ = self.coding_plan(short, 8192, "auto")
        winner, win_cmd = self.coding_plan(fast, 8192, "auto", draft)
        cache = self.home / ".quench/coding.json"
        cache.parent.mkdir(exist_ok=True)
        profiles = [self.coding_profile(small, 1.5), self.coding_profile(winner, 1.25),
                    self.coding_profile(large, 2.0), dict(self.coding_profile(large, 0.1), successes=0)]
        cache.write_text(json.dumps(dict(version=1, profiles=profiles)))
        cache.chmod(0o600)  # Match the calibrator regardless of the host umask.
        coding = ("--workload", "coding")
        for capacity, expected in (((), win_cmd), (("--capacity", "4096"), small_cmd),
                                   (("--capacity", "8192"), win_cmd)):
            r = self.quench("recommend", *coding, *capacity)
            self.assertIn(Path(expected[1]).name, r.stdout)
            self.assertIn("s/success", r.stdout)
            for field in ("weights", "drafts", "state", "KV", "scratch", "GPU budget beside other apps"):
                self.assertIn(field, r.stdout)
            self.assertEqual(shlex.split(self.quench("optimize", *coding, *capacity).stdout), expected)
        for command in ("recommend", "optimize"):
            r = self.quench(command, *coding, "--capacity", "6144")
            self.assertIn("No calibrated coding plan", r.stderr)
            self.assertIn("calibrate_coding.py", r.stderr)
            self.assertIn("--capacity 6144", r.stdout)
        self.assertFalse(self.log.exists())
        args = ("optimize", *coding, "--port", "8976")
        cmd = shlex.split(self.quench(*args).stdout)
        i = cmd.index("--port")
        self.assertEqual(cmd[i + 1], "8976")
        self.assertEqual(cmd[:i] + cmd[i + 2:], win_cmd)
        self.quench(*args, "--serve", STUB_ARGS_ONLY="1")
        self.assertEqual(self.records("args"), [cmd[1:]])

    def test_coding_rejects_invalid_profiles_and_never_serves_cached_argv(self):
        (self.bin / "stages.metallib").write_bytes(b"metal")
        model = self.models / "agent"
        plans.write_model(model, plans.QWEN35, plans.TENSORS)
        plan, argv = self.coding_plan(model, 4096, "unlimited")
        profile = self.coding_profile(plan, 1.0)
        cache = self.home / "profiles.json"
        self.env.update(QUENCH_CODING_PROFILES=str(cache), STUB_ARGS_ONLY="1")
        args = ("optimize", "--workload", "coding")
        invalid = [dict(profile, seconds_per_success=-1), dict(profile, trials=0),
                   dict(profile, plan=dict(plan, rows=4)), dict(profile, plan=dict(plan, model=model.name)),
                   dict(profile, plan=dict(plan, reasoning="32")), dict(profile, plan={}, argv=argv),
                   dict(profile, plan=dict(plan, reasoning="auto"))]
        for data in (None, "{", json.dumps(dict(version=2, profiles=[profile])),
                     json.dumps(dict(version=1, profiles=invalid))):
            if data is not None:
                cache.write_text(data)
                cache.chmod(0o600)
            r = self.quench(*args, "--serve")
            self.assertIn("We have not tested", r.stderr)
        cache.write_text(json.dumps(dict(version=1, profiles=[profile])))
        cache.chmod(0o620)
        self.quench(*args, "--serve")
        # Each time the server got the untested default, never the cached argv.
        default = shlex.split(self.quench(*args).stdout)
        self.assertNotIn("--no-autotune", default)
        self.assertEqual(self.records("args"), [default[1:]] * 5)
        cache.chmod(0o600)
        self.assertEqual(shlex.split(self.quench(*args).stdout), argv)
        for name in ("QUENCH_QWEN35_DECODE", "QUENCH_PICKED_PARTS"):
            r = self.quench(*args, **{name: "2"})
            self.assertIn(f"Unset {name}", r.stderr)
            self.assertEqual(shlex.split(r.stdout), default)
        (self.bin / "stages-portable.metallib").write_bytes(b"fallback")
        r = self.quench(*args)
        self.assertIn("plan for agent no longer applies. Changed since: the shaders.", r.stderr)
        self.assertEqual(shlex.split(r.stdout), default)

    def test_coding_drops_stale_server_kernels_model_and_draft(self):
        metal = self.bin / "stages.metallib"
        metal.write_bytes(b"metal")
        model = self.models / "Qwen4-tiny"
        plans.write_model(model, plans.qwen4_config(), plans.TENSORS)
        draft = self.add_draft("draft", 1000)
        cache = self.home / "profiles.json"
        self.env["QUENCH_CODING_PROFILES"] = str(cache)
        sidecar = model / "companions/dspark-test.gguf"
        sidecar.parent.mkdir()
        sidecar.write_bytes(b"sidecar")
        plan, _ = self.coding_plan(model, 4096, "auto", draft)
        altered = self.coding_profile(dict(plan, rows=6), 1.0)
        cache.write_text(json.dumps(dict(version=1, profiles=[altered])))
        cache.chmod(0o600)
        self.assertIn("no longer applies", self.quench("recommend", "--workload", "coding").stderr)
        files = "Its model, draft or macOS changed."
        for path, why in ((metal, "Changed since: the shaders."),
                          (self.bin / "quench-server", "Changed since: quench-server."),
                          (model / "model.safetensors", files), (draft / "model.safetensors", files),
                          (sidecar, files)):
            with self.subTest(path=path):
                plan, _ = self.coding_plan(model, 4096, "auto", draft)
                cache.write_text(json.dumps(dict(version=1, profiles=[self.coding_profile(plan, 1.0)])))
                cache.chmod(0o600)
                self.quench("recommend", "--workload", "coding")
                st = path.stat()
                if path.parent == self.bin:
                    # Replace one byte without changing the size or mtime.
                    path.write_bytes(path.read_bytes()[:-1] + b" ")
                    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
                else:
                    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
                r = self.quench("recommend", "--workload", "coding")
                self.assertIn(f"plan for Qwen4-tiny no longer applies. {why}\n", r.stderr)
                self.assertNotIn("s/success", r.stdout)

    def test_coding_without_a_calibration_prefers_the_model_that_repaired_most(self):
        coding = ("--workload", "coding")
        (self.bin / "stages.metallib").write_bytes(b"metal")
        r = self.quench("optimize", *coding, "--serve", QUENCH_OTHER_APPS_GIB="100000", status=1)
        self.assertIn("  Muse-Glimmer-1.5-30B-Quench4\n", r.stderr)
        self.assertFalse(self.log.exists())

        def pick():
            r = self.quench("optimize", *coding, "--port", "8976")
            cmd = shlex.split(r.stdout)
            self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], "coding")
            self.assertIn("calibrate_coding.py", r.stderr)
            return Path(cmd[1]).name, cmd, r.stderr
        # Among untested models, the largest one that calls tools.
        big = [("language_model.big.weight", "BF16", [256, 256]), *plans.TENSORS]
        plans.write_model(self.models / "a-small", plans.QWEN35, plans.TENSORS)
        plans.write_model(self.models / "b-large", plans.QWEN35, big)
        plans.write_model(self.models / "c-small", plans.QWEN35, plans.TENSORS)
        name, _, said = pick()
        self.assertEqual(name, "b-large")
        self.assertIn("We have not tested", said)
        # A tested one wins whatever its size, and the best of them wins.
        for tested, config, passed in (("Qwen3.8-27B-4bit", plans.QWEN35, 18),
                                       ("Qwen4-35B-A3B-abliterated-oQ4-mtp", plans.qwen4_config(), 20),
                                       ("Muse-Glimmer-1.5-30B-Quench4", plans.GLIMMER, 25)):
            plans.write_model(self.models / tested, config, plans.TENSORS)
            name, cmd, said = pick()
            self.assertEqual(name, tested)
            self.assertIn(f"fixed {passed} of 25 test repairs on a 48 GiB M5 Max", said)
            self.assertNotIn("--dflash", cmd)
        self.quench("optimize", *coding, "--port", "8976", "--serve", STUB_ARGS_ONLY="1")
        self.assertEqual(self.records("args"), [cmd[1:]])
        r = self.quench("recommend", *coding)
        for text in ("Planned GiB for weights", "coding: ", "Muse-Glimmer-1.5-30B-Quench4 --capacity"):
            self.assertIn(text, r.stdout)

    def test_coding_default_uses_the_draft_the_repairs_ran_with(self):
        (self.bin / "stages.metallib").write_bytes(b"metal")
        plans.write_model(self.models / "Qwen4-35B-A3B-abliterated-oQ4-mtp", plans.qwen4_config(), plans.TENSORS)
        self.add_draft("newer", 2000)
        args = ("optimize", "--workload", "coding")
        self.assertNotIn("--dflash", self.quench(*args).stdout)
        draft = self.add_draft("Qwen4-35B-A3B-DFlash2-r12", 1000)
        cmd = shlex.split(self.quench(*args).stdout)
        self.assertEqual(cmd[cmd.index("--dflash") + 1], str(draft))

    def test_coding_rejects_unsupported_options_before_launch(self):
        model = self.models / "Qwen4-tiny"
        plans.write_model(model, plans.qwen4_config(), plans.TENSORS)
        draft = self.add_draft("draft", 1000)
        coding = ("--workload", "coding")
        plan = ("optimize", model, *coding, "--calibration-plan", "--reasoning-budget", "auto")
        cap = ("--capacity", "4096")
        self.quench(*plan, *cap, status=1)  # No stages.metallib to fingerprint.
        (self.bin / "stages.metallib").write_bytes(b"metal")
        rows = (*plan, *cap, "--dflash", draft, "--dflash-max-rows")
        for args in [plan, (*plan, *cap, "--serve"), (*plan, *cap, "--port", "8989"),
                     (*plan, *cap, "--dflash-max-rows", "4"), (*rows, "2"), (*rows, "9"),
                     ("optimize", "--workload", "chat"), ("optimize", *coding, "--reasoning-budget", "auto"),
                     ("recommend", *coding, "--serve"), ("recommend", *coding, "--port", "8989")]:
            with self.subTest(args=args):
                self.quench(*args, status=2, STUB_ARGS_ONLY="1")
        self.assertFalse(self.log.exists())

    def test_optimize_lean_and_reasoning_overrides(self):
        self.env["QUENCH_OTHER_APPS_GIB"] = "0"
        served = []
        for name, config, detail in (("Qwen4-tiny", plans.qwen4_config(), "target 32 reasoning tokens"),
                                     ("Glimmer", plans.GLIMMER, "no numeric cutoff")):
            model = self.models / name
            plans.write_model(model, config, plans.TENSORS)
            args = ("optimize", name, "--capacity", "4096", "--port", "8976", "--workload")
            base = [str(self.bin / "quench-server"), str(model), "--capacity", "4096",
                    "--kv-cache", "bf16", "--explain", "--port", "8976"]
            coding = ["--early-prefix-mark"]
            if name == "Glimmer":
                coding.append("--defer-opencode-background")
            for work in ("chat", "coding", "long-context"):
                plan = self.quench(*args, work)
                self.assertEqual(shlex.split(plan.stdout), base + (coding if work == "coding" else []))
                self.assertNotIn("Reasoning:", plan.stderr)

            # The alias must use coding's automatic context sizing too.
            auto = ("optimize", name, "--workload")
            lean = self.quench(*auto, "lean")
            coded = self.quench(*auto, "coding", "--reasoning-budget", "auto")
            self.assertEqual(lean.stdout, coded.stdout.replace("--reasoning-budget coding", "--reasoning-budget auto"))
            self.assertIn("--reasoning-budget coding", coded.stdout)
            self.assertIn(detail, lean.stderr)
            options = [((), "auto"), (("--reasoning-budget", "unlimited"), None)]
            if name == "Qwen4-tiny":
                options.extend((("--reasoning-budget", n), n) for n in ("1", "1048576"))
            for flags, budget in options:
                cmd = shlex.split(self.quench(*args, "lean", *flags).stdout)
                self.assertEqual(cmd, base + (["--reasoning-budget", budget] if budget else []) + coding)
                self.quench(*args, "lean", *flags, "--serve", STUB_ARGS_ONLY="1")
                served.append(cmd[1:])
        self.assertEqual(self.records("args"), served)
        plans.write_model(self.models / "short", plans.QWEN35, plans.TENSORS)
        for work, detail in (("lean", "none where supported, no"), ("coding", "low where supported, else none")):
            r = self.quench("optimize", "short", "--workload", work, "--reasoning-budget", "auto")
            self.assertIn(detail, r.stderr)

    def test_optimize_rejects_invalid_reasoning_before_launch(self):
        plans.write_model(self.models / "Qwen4-tiny", plans.qwen4_config(), plans.TENSORS)
        flags = ("--workload", "lean", "--capacity", "4096", "--serve", "--reasoning-budget")
        for values in [(), ("",), ("0",), ("-1",), ("+7",), ("3.5",), ("32x",), ("1048577",),
                       ("steps",), ("auto", "--reasoning-budget", "1"),
                       ("unlimited", "--reasoning-budget", "auto")]:
            with self.subTest(values=values):
                self.quench("optimize", "Qwen4-tiny", *flags, *values, status=2, STUB_ARGS_ONLY="1")
        for name, config in (("Glimmer", plans.GLIMMER), ("short", plans.QWEN35)):
            plans.write_model(self.models / name, config, plans.TENSORS)
            result = self.quench("optimize", name, *flags, "32", status=2, STUB_ARGS_ONLY="1")
            self.assertIn("requires Qwen4", result.stderr)
        self.assertFalse(self.log.exists())

    def test_serve_passes_options(self):
        r = self.quench("serve", "publisher/nested", "--dry-run", "--no-draft", "--port", "9", "--bulk-copy")
        self.assertEqual(r.stdout.split(), [str(self.bin / "quench-server"),
                                            str(self.models / "publisher/nested"),
                                            "--port", "9", "--bulk-copy"])
        self.assertIn("Name the model first", self.quench("serve", "--port", "9", status=2).stderr)

    def test_workspace_cache(self):
        cache = self.bin.parent / "private"
        args = ("serve", "tiny", "--dry-run", "--workspace-cache", str(cache))
        r = self.quench(*args)
        self.assertIn(f"--early-prefix-mark --park-dir {cache} --park-disk-gib 4", r.stdout)
        self.assertIn("unencrypted", r.stderr)
        self.assertFalse(cache.exists())
        r = self.quench(*args, "--early-prefix-mark", "--park-disk-gib", "1")
        self.assertEqual(r.stdout.count("--early-prefix-mark"), 1)
        self.assertEqual(r.stdout.count("--park-disk-gib"), 1)
        self.assertIn("--park-disk-gib 1", r.stdout)
        for extra in [("--park-dir", str(cache)), ("--no-reuse",), ("--workspace-cache", "/tmp/x")]:
            self.quench(*args, *extra, status=2)
        self.quench(*args[:-1], "relative", status=2)

    def test_finds_the_server_from_path_and_through_a_link(self):
        links = self.bin.parent / "links"
        links.mkdir()
        (links / "quench").symlink_to(self.bin / "quench")
        for folder, found in ((self.bin, self.bin), (links, self.bin)):
            env = {**self.env, "PATH": f"{folder}:{self.env['PATH']}"}
            r = subprocess.run(["quench", "serve", "tiny", "--dry-run"], env=env, capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stdout.split()[:1]), (0, [str(found / "quench-server")]), r.stderr)

    def test_run_starts_and_stops_a_server(self):
        r = self.run_model("tiny", "héllo", "--system", "be brief", "--max-tokens", "9", "--temperature", "0")
        self.assertEqual(r.stdout, "you said héllo\n")
        self.assertNotIn("hmm", r.stderr)
        body = self.records("body")[0]
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual((body["model"], body["max_tokens"], body["temperature"]), ("tiny", 9, 0))
        self.assertNotIn("enable_thinking", body)
        self.assertNotIn(str(self.port), self.records("args")[0])
        self.assert_stopped()
        self.assertFalse(list(Path(self.env["TMPDIR"]).glob("quench-run-*")))

    def test_run_reads_a_pipe_and_shows_thinking(self):
        r = self.run_model("tiny", "--think", stdin="piped\n")
        self.assertEqual(r.stdout, "you said piped\n")
        self.assertIn("hmm", r.stderr)
        self.assertTrue(self.records("body")[0]["enable_thinking"])
        self.assertIn("prompt is empty", self.run_model("tiny", status=2).stderr)

    def recording(self, *turns, args=()):
        path = Path(self.temp.name) / "chats.jsonl"
        lines = [{"quench_recording": 1, "folder": self.temp.name, "args": ["tiny", *args]},
                 {"model": {"chunk": 2048}}]
        lines += [{"turn": {"request": {"messages": [{"role": "user", "content": asked}]},
                            "output": [ord(c) for c in said], "prompt_hash": asked,
                            "prompt_tokens": 1, "reused": 0, "finish": finish}}
                  for asked, said, finish in turns]
        path.write_text("".join(json.dumps(v) + "\n" for v in lines) + '{"turn": {"cut')
        return path

    def test_cache_report_offline(self):
        path = self.recording(("secret", "one", "stop"), ("other", "two", "stop"))
        args = ("replay", path, "--cache-report")
        old = self.quench(*args)
        self.assertIn("2 turns: 0 of 2 prompt tokens reused", old.stdout)
        self.assertIn("history changed at message 1", old.stdout)
        self.assertNotIn("secret", old.stdout)
        lines = list(map(json.loads, path.read_text().splitlines()[:-1]))
        lines[2]["turn"]["cache"] = dict(source="none", engine=1, pressure_drops=0)
        turn = lines[3]["turn"]
        turn.update(prompt_tokens=100, reused=40,
                    cache=dict(source="parked", engine=2, pressure_drops=1, shared=80, fork=80))
        turn["request"]["tools"] = [{"name": "private_tool"}]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        out = self.quench(*args).stdout
        for detail in ("source: parked", "40 shared tokens not reused", "save point 80",
                       "engine reloaded", "memory pressure", "tools changed", "61 uncached"):
            self.assertIn(detail, out)
        self.assertNotIn("private_tool", out)
        self.assertIn("tokens 41-80", out)
        self.assertIn("40 uncached tokens matched", out)
        self.quench(*args, "--force", status=2)
        turn["reused"] = 101
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertIn("Invalid prompt", self.quench(*args, status=1).stderr)
        self.assertEqual(self.records("args"), [])

    def test_cache_report_change_locations_and_opt_in_text(self):
        path = self.recording(("é\nsecret", "one", "stop"), ("é\nsecond", "two", "stop"))
        lines = list(map(json.loads, path.read_text().splitlines()[:-1]))
        a, b = (line["turn"]["request"] for line in lines[2:])
        a["tools"] = [dict(function=dict(name="x", description="tool one"))]
        b["tools"] = [dict(function=dict(name="x", description="tool two"))]
        b["enable_thinking"] = True
        b["messages"] += [dict(role="tool", content="z" * 4096)] * 2
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        args = ("replay", path, "--cache-report")
        out = self.quench(*args).stdout
        self.assertIn("message 1 (content, byte offset 6)", out)
        self.assertIn("tool 1 (description, byte offset 5)", out)
        self.assertIn("enable_thinking changed", out)
        self.assertIn("message 3 repeats 4096 tool bytes from message 2", out)
        self.assertNotIn("secret", out)
        self.assertNotIn("tool one", out)
        shown = self.quench(*args, "--show-diff").stdout
        self.assertIn(r"\xc3\xa9\x0asecret", shown)
        self.assertIn('"tool one" -> "tool two"', shown)
        self.quench("replay", path, "--show-diff", status=2)
        b["tools"] = [dict(function=dict(description="tool one", name="x"))]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertIn("tool 1 (key order)", self.quench(*args).stdout)

    def test_replay_compares_replies(self):
        path = self.recording(("one", "one", "stop"), ("gone", "", "client left"),
                              ("longer", "lon", "client left"))
        r = self.quench("replay", path, "--force")
        self.assertIn("2 of 2 replies are the same", r.stdout)
        self.assertIn("setting chunk: 2048, now 512", r.stdout)
        self.assertIn("skipped", r.stdout)
        self.assertIn("Line 6 of", r.stderr)  # cut short
        self.assertEqual([b.get("max_tokens") for b in self.records("body")], [None, 3])
        self.assert_stopped()
        self.assertFalse(list(Path(self.env["TMPDIR"]).glob("quench-re*")))
        r = self.quench("replay", self.recording(("one", "own", "stop"), ("two", "tw", "stop")),
                        "--force", status=1)
        self.assertIn(f"differs at token 2 of 3: ID {ord('w')}, now {ord('n')}", r.stdout)
        self.assertIn("the same for 2 tokens, then one ends: 2 tokens, now 3", r.stdout)

    def test_replay_options(self):
        path = self.recording(("one", "one", "stop"), args=[
            "--chunk", "512", "--park-dir", "/cache", "--image-model", "x", "--no-reuse",
            "--dflash-max-rows", "8", "--dflash-max-rows", "other=5", "--port", "1"])
        out = Path(self.temp.name) / "kept"
        self.quench("replay", path, "--force", "--out", out, "--", "--dflash-max-rows", "16")
        args = self.records("args")[0]
        self.assertEqual(args[:-4], ["tiny", "--chunk", "512", "--no-reuse", "--dflash-max-rows",
                                     "other=5", "--dflash-max-rows", "16"])
        self.assertEqual(args[-2:], ["--record", str(out.resolve())])
        self.assertEqual(len(list(out.glob("*.jsonl"))), 1)

    def test_replay_errors(self):
        for args, status, says in (((), 2, "usage"), (("missing",), 1, "cannot open"),
                                   ((self.log.parent / "log",), 1, "not a recording")):
            self.log.write_text("{}\n")
            self.assertIn(says, self.quench("replay", *args, status=status).stderr)
        path = self.recording(("one", "one", "stop"), ("two", "two", "stop"))
        whole = path.read_text()
        for broken, says in ((whole.replace('"request": {', '"request": ', 1), "Line 3 of .* is not valid JSON"),
                             (whole.replace('"output"', '"outputs"', 1), "Line 3 of .* is not a chat")):
            path.write_text(broken)
            self.assertRegex(self.quench("replay", path, "--force", status=1).stderr, says)
        self.assertEqual(self.records("args"), [])
        path = self.recording(("one", "one", "stop"))
        self.assertIn("stub: cannot open the model",
                      self.quench("replay", path, "--force", status=1, STUB_FAIL="1").stderr)
        self.assertIn("nothing", self.quench("replay", self.recording(), "--force",
                                             status=1).stderr.replace("no replies", "nothing"))

    def test_run_reports_errors(self):
        self.assertIn("stub says no", self.run_model("tiny", "fail", status=1).stderr)
        self.assertIn("closed the connection early", self.run_model("tiny", "cut", status=1).stderr)
        self.assertIn("stub: cannot open the model",
                      self.run_model("tiny", "hi", status=1, STUB_FAIL="1").stderr)
        self.assertIn("quotes", self.run_model("tiny", "two", "words", status=2).stderr)
        self.assertIn("--max-tokens", self.run_model("tiny", "hi", "--max-tokens", "x", status=2).stderr)
        self.assert_stopped()

    def start_stub(self):
        server = subprocess.Popen([self.bin / "quench-server", "x", "--port", str(self.port)],
                                  env=dict(self.env, STUB_NAME="tiny"))
        self.addCleanup(server.wait)
        self.addCleanup(server.terminate)
        for _ in range(200):
            with socket.socket() as s:
                if not s.connect_ex(("127.0.0.1", self.port)):
                    break
            time.sleep(0.05)
        return server

    def test_top_reads_queue_and_catalog_without_generating(self):
        self.start_stub()
        r = self.quench("top", "--port", str(self.port))
        self.assertIn("running, 3 waiting, 1 paused, 123 served, 2 rejected", r.stdout)
        self.assertIn("Active: tiny, 8192 positions, KV bf16", r.stdout)
        self.assertFalse(self.records("body"))

    def test_run_uses_a_running_server(self):
        server = self.start_stub()
        self.assertEqual(self.run_model("tiny", "hi").stdout, "you said hi\n")
        self.assertEqual(self.run_model(f"{self.models}/tiny//", "hi").stdout, "you said hi\n")
        r = self.run_model("nested", "hi", status=1)
        self.assertIn("already running", r.stderr)
        self.assertIn("  tiny\n", r.stderr)
        self.assertIn("publisher/nested,\nbut that server does not offer it", r.stderr)
        r = self.run_model("org/absent", "hi", status=1)
        self.assertIn("not on this Mac", r.stderr)
        self.assertIn("hf download org/absent", r.stderr)
        self.assertEqual(len(self.records("args")), 1)
        self.assertIsNone(server.poll())

    def test_chat_keeps_history_and_stops_its_server(self):
        import pty
        main, side = pty.openpty()
        p = subprocess.Popen([self.bin / "quench", "run", "tiny", "--port", str(self.port)], stdin=side,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=self.env, text=True)
        os.close(side)
        os.write(main, b"one\ntwo\n/new\nthree\n/exit\n")
        out, _ = p.communicate(timeout=60)
        os.close(main)
        self.assertEqual((p.returncode, out), (0, "you said one\nyou said two\nyou said three\n"))
        bodies = self.records("body")
        self.assertEqual([len(b["messages"]) for b in bodies], [1, 3, 1])
        self.assertEqual(bodies[1]["messages"][1], {"role": "assistant", "content": "you said one",
                                                    "reasoning_content": "hmm"})
        self.assert_stopped()

    def test_interrupt_stops_the_server(self):
        import pty
        main, side = pty.openpty()
        p = subprocess.Popen([self.bin / "quench", "run", "tiny", "--port", str(self.port)], stdin=side,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.env)
        os.close(side)
        for _ in range(200):
            if self.records("pid"):
                break
            time.sleep(0.05)
        p.send_signal(signal.SIGINT)
        self.assertEqual(p.wait(20), 130)
        os.close(main)
        self.assert_stopped()


if __name__ == "__main__":
    unittest.main()
