"""Model-free checks of the CPU plan, native launch, isolation and record."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import competitive_bench as bench


class Runner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(plan=root / "plan", output=root / "log", seconds=60)
        self.plan = dict(rounds=3, tokens=2, ids=[42], prompt_sha256=bench.sha([42]), model="test",
                         competitor="mlx", max_slowdown=0.05, require_match=True,
                         candidate="build", baseline="control", inputs={"test": 1})
        self.args.plan.write_text(json.dumps(self.plan))
        self.args.sha256 = bench.digest(self.args.plan)
        self.result = dict(prompt_ids=1, generated_ids=[11, 12], prefill_chunk_s=[.1], thermal=[0, 0],
                           kv_cache="bf16", prefill="bf16", chunk=1, mtp=None, first_id_s=.1, decode_wall_s=.1)

    def test_isolation(self):
        with patch.dict(bench.os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                bench.isolated()
        with patch.dict(bench.os.environ, QUENCH_SLOT="exclusive", BUILD_ROUTER_PID="1"), \
                patch.object(bench.os, "kill"), patch.object(bench.subprocess, "run") as check:
            for code in (0, 2):
                check.return_value.returncode = code
                with self.assertRaises(RuntimeError):
                    bench.isolated()
            check.return_value.returncode = 1
            bench.isolated()

    def test_shards(self):
        folder = self.args.plan.parent
        index = folder / "model.safetensors.index.json"
        index.write_text('{"weight_map":{"w":"a.safetensors"}}')
        (folder / "b.safetensors").write_bytes(b"b")
        with self.assertRaises(ValueError):
            bench.weights(folder, "mlx")
        (folder / "a.gguf").write_bytes(b"x")
        for competitor in ("llama", "mlx"):
            with self.assertRaisesRegex(ValueError, "only one weight format"):
                bench.weights(folder, competitor)
        folder = folder / "gguf"
        folder.mkdir()
        for i in range(2):
            (folder / f"{i}.gguf").write_bytes(b"a")
        with self.assertRaises(ValueError):
            bench.weights(folder, "llama")

    @patch.object(bench, "isolated")
    @patch.object(bench, "host_state", return_value=(1, 0))
    @patch.object(bench.time, "sleep")
    @patch.object(bench, "launch", return_value=[{}])
    def test_cooldown(self, launch, sleep, host, isolated):
        with patch.object(bench, "thermal", side_effect=[1, 0, 0]):
            result = bench.measure(self.plan, "mlx", bench.time.monotonic() + 60)
        self.assertEqual(result["thermal"], [0, 0])
        sleep.assert_called_once_with(2)
        self.assertEqual(isolated.call_count, 2)
        with patch.object(bench, "thermal", return_value=1), self.assertRaises(RuntimeError):
            bench.measure(self.plan, "mlx", 0)
        launch.assert_called_once()

    @patch.object(bench, "isolated")
    def test_plan_changed(self, _):
        self.args.plan.write_text("{}")
        with self.assertRaisesRegex(ValueError, "plan changed"):
            bench.run(self.args)
        self.assertFalse(self.args.output.exists())

    def simulate(self, changed=False):
        inputs = [self.plan["inputs"], {} if changed else self.plan["inputs"]]
        def output(cmd, **kwargs):
            result = json.dumps(self.result)
            if "--mlx-child" in cmd:
                return result
            self.assertEqual(json.loads(kwargs["input"]), self.plan["ids"])
            self.assertIn("--no-autotune", cmd)
            self.assertNotIn("QUENCH_GPU_FAMILY", kwargs["env"])
            return result + "\n" + result

        with patch.object(bench, "isolated"), patch.object(bench, "host_state", return_value=(1, 0)), \
                patch.object(bench, "thermal", return_value=0), patch.object(bench, "fingerprint", side_effect=inputs), \
                patch.object(bench.subprocess, "check_output", side_effect=output):
            with patch.dict(bench.os.environ, QUENCH_GPU_FAMILY="1"):
                return bench.run(self.args)

    def test_inputs_changed(self):
        with self.assertRaisesRegex(ValueError, "during benchmark"):
            self.simulate(changed=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench.replay(self.args)

    def test_replay(self):
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(self.simulate(), 0)
            recorded = log.getvalue()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(bench.replay(self.args), 0)
            self.assertEqual(log.getvalue(), recorded)
        text = self.args.output.read_text()
        self.args.output.write_text(text.replace('"bf16"', '"q8"', 1))
        with self.assertRaisesRegex(ValueError, "changed benchmark"):
            bench.replay(self.args)
        with self.assertRaisesRegex(ValueError, "configuration"):
            bench.native_settings(self.result | {"mtp": {}}, 1)


if __name__ == "__main__":
    unittest.main()
