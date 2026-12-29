"""quench-server --record and quench replay over the stub engine (no model, no GPU).

    make replay-http-test
    python3.15 tests/replay_http_test.py build/quench-server-stub build/quench
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from server_queue_http_test import Server, write_model

STUB, QUENCH = (Path(p).resolve() for p in sys.argv[1:3])
del sys.argv[1:3]
TOOL = {"name": "look", "description": "Looks.", "input_schema": {"type": "object", "properties": {}}}


def post(port, path, body, wait=True):
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json",
                                               "Authorization": "Bearer secret-key"})
    r = c.getresponse()
    if not wait:  # leave in the middle of the reply
        r.read(200)
        r.close()
        c.close()
        return None
    assert r.status == 200, r.read()
    return r.read()


class Replay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model, self.bin = self.root / "model", self.root / "bin"
        self.model.mkdir()
        self.bin.mkdir()
        write_model(self.model)
        shutil.copy2(QUENCH, self.bin / "quench")
        shutil.copy2(STUB, self.bin / "quench-server")
        self.folder = self.root / "recordings"

    def record(self):
        user = [{"role": "user", "content": "héllo"}]
        with Server(STUB, self.model, "--record", str(self.folder), "--api-key", "secret-key",
                    token_ms=2) as s:
            self.assertEqual(list(self.folder.iterdir()), [])
            post(s.port, "/v1/chat/completions", {"messages": user, "max_tokens": 9, "seed": 7,
                                                  "stream": True,
                                                  "stream_options": {"include_usage": True}})
            post(s.port, "/v1/messages", {"model": "stub", "max_tokens": 12, "system": "Be brief.",
                                          "tools": [TOOL], "messages": user})
            post(s.port, "/v1/responses", {"model": "stub", "instructions": "Be brief.",
                                           "input": "hello", "max_output_tokens": 5})
            post(s.port, "/v1/chat/completions", {"messages": user, "stream": True}, wait=False)
            path, = self.folder.iterdir()
            for _ in range(500):
                if path.read_text().count("\n") == 6:
                    break
                time.sleep(0.02)
        return path

    def replay(self, path, *args, status=0):
        r = subprocess.run([self.bin / "quench", "replay", path, "--force", *args], text=True,
                           capture_output=True, timeout=60,
                           env=dict(os.environ, QUENCH_STUB_TOKEN_MS="2", TMPDIR=str(self.root)))
        self.assertEqual(r.returncode, status, r.stdout + r.stderr)
        return r.stdout

    def test_schema_prompt_once(self):
        schema = {"type": "string", "enum": ["A", "B"], "description": "The first letter."}
        user = [{"role": "user", "content": "Pick one"}]
        ask = {"messages": user, "max_tokens": 12, "temperature": 0,
               "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}
        suffix = "\n\nUse this JSON Schema for the final answer.\n" + json.dumps(schema, separators=(",", ":"))
        with Server(STUB, self.model, "--record", str(self.folder), "--api-key", "secret-key",
                    token_ms=2) as s:
            for extra in ({}, {"quench_schema_prompt": False}, {"quench_schema_prompt": True},
                          {"messages": [{"role": "user", "content": "Pick one" + suffix}]}):
                post(s.port, "/v1/chat/completions", {**ask, **extra})
        path, = self.folder.iterdir()
        turns = [r["turn"] for r in map(json.loads, path.read_text().splitlines()) if "turn" in r]
        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[0]["prompt_hash"], turns[1]["prompt_hash"])
        self.assertNotEqual(turns[0]["prompt_hash"], turns[2]["prompt_hash"])
        self.assertEqual(turns[2]["prompt_hash"], turns[3]["prompt_hash"])
        self.assertEqual(turns[2]["request"]["messages"], user)
        self.assertIs(turns[2]["request"]["quench_schema_prompt"], True)
        self.assertIn("4 of 4 replies are the same", self.replay(path))

    def test_record_and_replay(self):
        path = self.record()
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.folder.stat().st_mode & 0o777, 0o700)
        text = path.read_text()
        self.assertNotIn("secret-key", text)
        head, model, *turns = map(json.loads, text.splitlines())
        self.assertEqual(head["quench_recording"], 1)
        self.assertNotIn("--port", head["args"])
        self.assertEqual((model["model"]["name"], model["model"]["capacity"]), ("stub", 8192))
        self.assertEqual(len(model["model"]["fingerprint"]), 12)
        turns = [t["turn"] for t in turns]
        self.assertEqual([len(t["output"]) for t in turns[:3]], [9, 12, 5])
        self.assertEqual(turns[0]["request"]["seed"], 7)
        self.assertGreaterEqual(turns[1]["request"]["seed"], 0)
        self.assertNotIn("stream", turns[0]["request"])
        self.assertEqual(turns[3]["finish"], "client left")
        self.assertEqual(turns[0]["cache"]["shared"], 0)
        self.assertEqual(turns[0]["cache"]["pressure_drops"], 0)
        self.assertGreater(turns[0]["cache"]["engine"], 0)
        report = subprocess.check_output([self.bin / "quench", "replay", path, "--cache-report"],
                                         text=True, timeout=10)
        self.assertIn("4 turns:", report)
        self.assertIn("source: " + turns[0]["cache"]["source"], report)
        self.assertIn("tools changed", report)
        self.assertNotIn("héllo", report)

        out = self.replay(path)
        self.assertIn("4 of 4 replies are the same", out)
        for word in ("changed", "setting", "reused"):
            self.assertNotIn(word, out)
        self.assertEqual(list(self.root.glob("quench-re*")), [])

        lines = text.splitlines()
        turn = json.loads(lines[3])
        turn["turn"]["output"][4] += 1
        turn["turn"]["request"]["messages"][-1]["content"] = "hello there"
        lines[3] = json.dumps(turn)
        path.write_text("\n".join(lines) + "\n")
        out = self.replay(path, "--", "--chunk", "64", status=1)
        self.assertIn("differs at token 5 of 12", out)
        self.assertIn("the prompt changed", out)
        self.assertIn("setting chunk", out)
        self.assertIn("3 of 4 replies are the same", out)

    def test_folder_must_be_writable(self):
        self.folder.write_text("a file")
        r = subprocess.run([STUB, self.model, "--port", "0", "--record", self.folder], text=True,
                           capture_output=True, timeout=60)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("Not a directory", r.stderr)


if __name__ == "__main__":
    unittest.main()
