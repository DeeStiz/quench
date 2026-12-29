"""Exercise the Lean runner with a fake Quench server and checker, without a GPU or Lean."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import lean_bench as bench


class LeanBench(unittest.TestCase):
    def setUp(self):
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=build)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.tasks = self.folder / "tasks.json"
        self.cases = [
            dict(id=key, category=key.split("-")[0], source="a.lean#L5", prefix="prefix", full_name="foo",
                 reference="HIDDEN", prompt=f"Prove ∀ x, x = x in {key}")
            for key in ("easy-01", "repair-01")]
        self.tasks.write_text(json.dumps(self.cases))
        thinking = dict(efforts=["none", "low", "high", "xhigh"], can_disable=True)
        self.active = dict(id="m", context_length=8192,
                           quench=dict(architecture="qwen4", active=True, kv_cache="bf16",
                                       thinking=thinking))
        self.engine = dict(name="m", fingerprint="123456789abc", capacity=8192,
                           chunk=2048, short_chunk=32, narrow_below=15, kv_cache="bf16",
                           prefill="bf16", draft="mtp", draft_depth=2, draft_vocab=32768,
                           draft_rows=4, copy_gram=8)
        self.output_ids = [7, 8, 9]
        self.sent = []
        self.answers = [("rfl", "stop"), ("trivial", "stop"), ("rfl", "stop")]
        self.log = self.folder / "server.log"
        self.record = self.folder / "quench-one.jsonl"
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(bench, "active_model", return_value=self.active))
        patches.enter_context(patch.object(bench, "http_send", return_value=self.send))
        self.check = patches.enter_context(patch.object(bench.lean_check, "check_many", side_effect=self.grade))

    def send(self, data):
        request = json.loads(data)
        self.assertNotIn("HIDDEN", data.decode())
        self.sent.append(request)
        candidate, finish = self.answers.pop(0)
        choice = dict(message=dict(content=candidate), finish_reason=finish)
        usage = dict(prompt_tokens=50, completion_tokens=3, prompt_tokens_details=dict(cached_tokens=9),
                     completion_tokens_details=dict(reasoning_tokens=1))
        with self.log.open("a") as f:
            print("prompt 50 (reused 9, live) first token 0.12 s, 3 tokens at 3.0/s, "
                  "stop, 1.00 s; t 0 p 0.95 k 20 pp 0 rp 1; drafts 2/4 (copied 1/1 in 1 blocks)", file=f)
        with self.record.open("a") as f:
            if not f.tell():
                print(json.dumps(dict(model=self.engine)), file=f)
            turn = dict(request=request, finish=finish, output=self.output_ids, prompt_tokens=50,
                        prompt_hash="abcd")
            print(json.dumps(dict(turn=turn)), file=f)
        return json.dumps(dict(model="m", choices=[choice], usage=usage)).encode()

    def grade(self, tasks, candidates, **kwargs):
        return [dict(passed=c == "rfl", diagnostic="" if c == "rfl" else "unsolved goals",
                     elapsed_s=.1, error=False) for c in candidates]

    def cli(self, name, mode, *options, source=None, exit_code=0):
        out = self.folder / name
        argv = [str(self.tasks), str(out), "--mode", mode, *options]
        if mode != "grade":
            argv.extend(["--model-name", "m"])
        if source:
            argv.extend(["--input", str(self.folder / source)])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(bench.main(argv), exit_code, err.getvalue())
        if out.exists():
            return [json.loads(line) for line in out.read_text().splitlines()]

    def test_offline_stages(self):
        self.log.write_text("startup\n")
        self.record.write_text('{"quench_recording": 1}\n' + json.dumps(dict(model=self.engine)) + "\n")
        with patch.object(bench, "previous_engine", wraps=bench.previous_engine) as read:
            raw = self.cli("raw", "generate", "--effort", "low", "--reasoning-budget", "24",
                           "--record-dir", str(self.folder), "--server-log", str(self.log))
            read.assert_called_once()
        self.assertEqual([r["status"] for r in raw], ["ungraded", "ungraded"])
        self.assertIsNone(raw[0]["passed"])
        self.assertIsNone(raw[0]["elapsed_s"])
        self.check.assert_not_called()
        a = raw[0]["attempts"][0]
        b = raw[1]["attempts"][0]
        self.assertEqual(a["engine"], self.engine)
        self.assertEqual(a["generation_id"], b["generation_id"])
        self.assertLessEqual(a["started_ns"], a["ended_ns"])
        self.assertLessEqual(a["ended_ns"], b["started_ns"])
        self.assertEqual((a["output_ids"], a["first_token_s"], a["draft_accepted"],
                          a["draft_proposed"]), ([7, 8, 9], .12, 2, 4))
        with patch.object(bench, "active_model", side_effect=AssertionError):
            first = self.cli("first", "grade", source="raw")
        self.assertEqual([r["passed"] for r in first], [True, False])
        self.assertEqual(first[1]["attempt_limit"], 1)
        self.cli("retry", "retry", "--record-dir", str(self.folder), source="first")
        self.assertEqual(len(self.sent), 3)
        self.assertIn("unsolved goals", self.sent[2]["messages"][-1]["content"])
        self.assertEqual(self.sent[2]["reasoning_budget"], 24)
        final = self.cli("final", "grade", source="retry")
        self.assertEqual(final[1]["attempts"][0]["generation_id"], a["generation_id"])
        self.assertNotEqual(final[1]["attempts"][1]["generation_id"], a["generation_id"])
        self.assertEqual([r["passed"] for r in final], [True, True])
        self.assertEqual([r["attempt_limit"] for r in final], [2, 2])
        self.assertEqual([r["first_pass"] for r in final], [True, False])
        self.assertEqual(final[1]["completion_tokens"], 6)
        self.assertEqual(final[1]["cached_tokens"], 18)
        self.assertEqual(final[1]["reasoning_tokens"], 2)
        self.assertEqual(final[1]["elapsed_s"], final[1]["request_s"] + .2)
        self.cli("third", "retry", source="final", exit_code=3)

    def test_recorded_engine_and_context_must_match(self):
        self.answers = [("wrong", "stop"), ("rfl", "stop")]
        self.cli("raw", "generate", "--ids", "easy-01", "--record-dir", str(self.folder))
        self.cli("first", "grade", source="raw")
        self.cli("missing", "retry", source="first", exit_code=3)
        self.active["context_length"] = 4096
        self.cli("context", "retry", "--record-dir", str(self.folder), source="first", exit_code=3)
        self.assertEqual(len(self.sent), 1)
        self.active["context_length"] = 8192
        self.active["quench"]["reasoning_budget"] = 32
        self.cli("budget", "retry", "--record-dir", str(self.folder), source="first", exit_code=3)
        self.assertEqual(len(self.sent), 1)
        del self.active["quench"]["reasoning_budget"]
        self.record = self.folder / "quench-new.jsonl"
        self.engine["chunk"] = 1024
        self.cli("engine", "retry", "--record-dir", str(self.folder), source="first", exit_code=3)
        self.assertEqual(len(self.sent), 2)

    def test_do_not_round_effort_or_use_incomplete_ids(self):
        self.cli("bad-effort", "generate", "--effort", "medium", exit_code=3)
        self.assertFalse(self.sent)
        self.output_ids = [7, 8]
        self.cli("short", "generate", "--ids", "easy-01", "--record-dir", str(self.folder),
                 exit_code=3)
        self.assertEqual(len(self.sent), 1)

    def test_resume_generate_and_retry(self):
        self.answers = [("wrong", "stop")] * 3 + [("rfl", "stop")] * 3
        record = ["--record-dir", str(self.folder)]
        prefix = self.folder / "partial"
        resume = [*record, "--resume", str(prefix)]
        raw = self.cli("raw", "generate", *record)
        prefix.write_text(json.dumps(raw[0]) + "\n")
        combined = self.cli("combined", "generate", *resume)
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(combined[0], raw[0])
        self.assertNotEqual(combined[1]["attempts"][0]["generation_id"],
                            raw[1]["attempts"][0]["generation_id"])
        self.cli("first", "grade", source="combined")
        retry = self.cli("retry", "retry", *record, source="first")
        prefix.write_text(json.dumps(retry[0]) + "\n")
        combined = self.cli("retried", "retry", *resume, source="first")
        self.assertEqual(len(self.sent), 6)
        self.assertEqual(combined[0], retry[0])
        self.assertTrue(all(r["passed"] for r in self.cli("final", "grade", source="retried")))
        retry[0]["attempts"][0]["diagnostic"] = "changed"
        prefix.write_text(json.dumps(retry[0]) + "\n")
        self.cli("altered", "retry", *resume, source="first", exit_code=3)
        self.assertEqual(len(self.sent), 6)

    def test_resume_rejects_mismatches(self):
        record = ["--record-dir", str(self.folder)]
        prefix = self.folder / "partial"
        resume = [*record, "--resume", str(prefix)]
        raw = self.cli("raw", "generate", *record)
        for lines in ([], raw, [raw[1]]):
            prefix.write_text("".join(json.dumps(r) + "\n" for r in lines))
            self.cli("bad", "generate", *resume, exit_code=3)
        for field, bad in (("request_sha256", "wrong"), ("output_ids", [7]),
                           ("status", "pass"), ("engine", {})):
            changed = dict(raw[0], attempts=[dict(raw[0]["attempts"][0], **{field: bad})])
            prefix.write_text(json.dumps(changed) + "\n")
            self.cli("bad", "generate", *resume, exit_code=3)
        prefix.write_text(json.dumps(raw[0]) + "\n")
        self.cli("bad", "generate", *resume, "--seed", "5", exit_code=3)
        self.cli("bad", "generate", "--resume", str(prefix), exit_code=3)
        self.cli("bad", "live", *resume, exit_code=3)
        self.assertEqual(len(self.sent), 2)
        self.engine["chunk"] = 1024
        self.record = self.folder / "quench-restarted.jsonl"
        self.cli("different-engine", "generate", *resume, exit_code=3)
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(prefix.read_text(), json.dumps(raw[0]) + "\n")

    def test_live_and_truncated(self):
        self.answers = [(None, "length"), ("rfl", "stop")]
        row, = self.cli("live", "live", "--ids", "easy-01")
        self.assertFalse(row["first_pass"])
        self.assertTrue(row["passed"])
        self.assertIn("length", self.sent[1]["messages"][-1]["content"])
        self.check.assert_called_once()
        self.answers = [("rfl", "length")]
        row, = self.cli("single", "live", "--ids", "easy-01", "--attempts", "1")
        self.assertFalse(row["passed"])
        self.assertEqual(row["attempt_limit"], 1)

    def test_reject_different_or_partial_inputs(self):
        self.cli("duplicates", "generate", "--ids", "easy-01,easy-01", exit_code=3)
        raw = self.cli("raw", "generate")
        self.cli("raw", "generate", exit_code=3)  # don't overwrite an existing file
        (self.folder / "partial").write_text(json.dumps(raw[0]))
        self.cli("bad", "grade", source="partial", exit_code=3)
        self.cases[0]["prefix"] += "changed"
        self.tasks.write_text(json.dumps(self.cases))
        self.cli("bad", "grade", source="raw", exit_code=3)
        self.check.assert_not_called()

    def test_errors_do_not_count_as_misses(self):
        self.check.side_effect = None
        self.check.return_value = [dict(passed=False, diagnostic="no checker", error=True, elapsed_s=.1)]
        row, = self.cli("infra", "live", "--ids", "easy-01", exit_code=3)
        self.assertIsNone(row["passed"])
        self.assertEqual(row["error"], "no checker")
        self.assertEqual(len(self.sent), 1)
        with patch.object(bench, "http_send", return_value=lambda _: b"{}"):
            self.cli("bad", "live", exit_code=3)
        self.active["quench"].update(architecture="muse_glimmer", thinking=dict(can_disable=False))
        self.cli("unsupported", "generate", "--effort", "none", exit_code=3)
        self.assertEqual(len(self.sent), 1)


if __name__ == "__main__":
    unittest.main()
