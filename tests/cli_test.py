"""quench list, serve and run against stub models and a stub server (no GPU).

Usage: python tests/cli_test.py build/quench

build/quench is copied beside a Python script named quench-server, which records
its arguments and answers with a fixed stream, so nothing here loads a model.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

QUENCH = Path(sys.argv.pop(1)).resolve()

STUB = '''#!%s
import http.server, json, os, sys
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "pid": os.getpid()}) + "\\n")
if os.environ.get("STUB_FAIL"):
    sys.exit("stub: cannot open the model")
port = int(sys.argv[sys.argv.index("--port") + 1])
name = os.environ.get("STUB_NAME") or os.path.basename(sys.argv[1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply(200, "application/json", json.dumps({"data": [{"id": name}]}).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(os.environ["STUB_LOG"], "a") as f:
            f.write(json.dumps({"body": body}) + "\\n")
        last = body["messages"][-1]["content"]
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
                        TMPDIR=str(root))
        self.env.pop("QUENCH_API_KEY", None)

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
                     ["serve", "--help"], ["check", "--help"], ["inspect", "--help"]):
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

    def test_missing_model_lists_installed(self):
        r = self.quench("serve", "absent", status=1)
        self.assertIn("  tiny\n", r.stderr)
        self.assertIn("  publisher/nested\n", r.stderr)

    def test_serve_passes_options(self):
        r = self.quench("serve", "publisher/nested", "--dry-run", "--no-draft", "--port", "9", "--bulk-copy")
        self.assertEqual(r.stdout.split(), [str(self.bin / "quench-server"),
                                            str(self.models / "publisher/nested"),
                                            "--port", "9", "--bulk-copy"])
        self.assertIn("Name the model first", self.quench("serve", "--port", "9", status=2).stderr)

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

    def test_run_reports_errors(self):
        self.assertIn("stub says no", self.run_model("tiny", "fail", status=1).stderr)
        self.assertIn("closed the connection early", self.run_model("tiny", "cut", status=1).stderr)
        self.assertIn("stub: cannot open the model",
                      self.run_model("tiny", "hi", status=1, STUB_FAIL="1").stderr)
        self.assertIn("quotes", self.run_model("tiny", "two", "words", status=2).stderr)
        self.assertIn("--max-tokens", self.run_model("tiny", "hi", "--max-tokens", "x", status=2).stderr)
        self.assert_stopped()

    def test_run_uses_a_running_server(self):
        server = subprocess.Popen([self.bin / "quench-server", "x", "--port", str(self.port)],
                                  env=dict(self.env, STUB_NAME="tiny"))
        self.addCleanup(server.wait)
        self.addCleanup(server.terminate)
        for _ in range(200):
            with socket.socket() as s:
                if not s.connect_ex(("127.0.0.1", self.port)):
                    break
            time.sleep(0.05)
        self.assertEqual(self.run_model("tiny", "hi").stdout, "you said hi\n")
        self.assertEqual(self.run_model(f"{self.models}/tiny//", "hi").stdout, "you said hi\n")
        r = self.run_model("nested", "hi", status=1)
        self.assertIn("already running", r.stderr)
        self.assertIn("  tiny\n", r.stderr)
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
