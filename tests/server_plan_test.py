"""quench-server's memory planning on synthetic checkpoints and simulated Macs
(no GPU): the default capacity, the startup and switch decisions, and with a
second argument quench-server --plan itself.

  server_plan_test.py build/server_plan_cli [build/quench-server]

The checkpoints and Macs are those of tests/model_plan_test.py. A local Qwen4
checkpoint, when present, pins the 131,072-position rule on real file sizes.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import model_plan_test as mp  # takes argv[1], and skips the adapters' config checks

CLI = mp.RUNNER
SERVER = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
GIB = 2**30
QWEN4 = os.environ.get("QUENCH_TEST_QWEN4",
                       str(Path.home() / ".quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"))
DFLASH = os.environ.get("QUENCH_TEST_DFLASH",
                        str(Path.home() / ".quench/models/Qwen4-35B-A3B-Dflash2"))


def cli(model, *args, code=None, env=None):
    r = subprocess.run([CLI, str(model), *map(str, args)], capture_output=True, text=True, env=env)
    if code is not None:
        assert r.returncode == code, (r.returncode, r.stdout, r.stderr)
    return json.loads(r.stdout)


class ServerPlan(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q35 = self.root / "q35"
        mp.write_model(self.q35, mp.QWEN35, [("language_model.w", "BF16", [64])])
        self.nem = self.root / "nem"
        mp.write_model(self.nem, mp.NEMOTRON, mp.TENSORS)
        self.gem = self.root / "gem"
        mp.write_model(self.gem, mp.GEMMA, mp.TENSORS)

    def test_default_capacity_is_unchanged(self):
        # Before the planner supplied it, a model without --capacity got its
        # family's 65,536 on every Mac (the earlier rule applied to Qwen4
        # with NVFP4 KV only). The plan never changes that number: where it
        # does not fit, the server warns and names the capacity that would.
        lowered = 0
        for model in (self.q35, self.nem, self.gem):
            for gib in (4, 8, 12, 16, 24, 32, 64):
                for family in ((), ("--gpu-family", 10), ("--gpu-family", 9)):
                    for extra in ((), ("--no-tune",), ("--chunk", 512)):
                        plan = cli(model, "--memory-gib", gib, *family, *extra, code=0)
                        self.assertEqual(plan["capacity"], 65536, (model, gib))
                        self.assertEqual(plan["capacity_source"], "default")
                        if plan["planned"] and plan["verdict"] == "does not fit":
                            lowered += 1
                            self.assertEqual(plan["action"], "warn")
                            self.assertLess(plan["max_capacity_tight"], 65536)
                            self.assertIn("keeping the default 65536 positions", plan["message"])
                        else:
                            self.assertEqual(plan["action"], "load")
                            self.assertNotIn("message", plan)
        self.assertGreater(lowered, 0)  # Qwen3.5 at 65,536 positions on a 4 GiB Mac
        # NVFP4 on a family without tuning is still its policy default.
        self.assertEqual(cli(self.nem, "--kv-cache", "nvfp4", "--memory-gib", 64,
                             "--gpu-family", 10)["capacity"], 65536)

    def test_plan_is_the_one_quench_check_makes(self):
        # Same options, same bytes: the server plans with the planner, not a copy.
        quench = CLI.parent / "quench"
        if not quench.exists():
            self.skipTest("no build/quench beside the CLI")
        for model, args in ((self.q35, ("--capacity", 4096)), (self.q35, ()),
                            (self.nem, ("--chunk", 512)), (self.nem, ("--kv-cache", "nvfp4"))):
            got = cli(model, *args, "--memory-gib", 16)
            check = list(map(str, args))
            r = subprocess.run([quench, "check", str(model), *check, "--memory-gib", "16",
                                "--json"], capture_output=True, text=True)
            want = json.loads(r.stdout)
            for key in ("capacity", "chunk", "kv", "drafts", "total", "weights", "state",
                        "kv_bytes", "scratch", "max_capacity_fits", "max_capacity_tight"):
                self.assertEqual(got[key], want[key], (model, args, key))
            self.assertEqual(got["verdict"], want["fit"])
            self.assertEqual(got["memory"], {
                "planned_bytes": want["total"], "working_set_bytes": 16 * GIB // 3 * 2,
                "verdict": want["fit"], "max_capacity_fits": want["max_capacity_fits"],
                "max_capacity_tight": want["max_capacity_tight"]})

    def test_prefill_reaches_the_plan(self):
        glimmer = self.root / "glimmer"
        mp.write_model(glimmer, mp.GLIMMER, mp.TENSORS)
        mac = ("--memory-gib", 512, "--gpu-family", 10)
        for model in (glimmer, self.q35):
            plain = cli(model, *mac)["scratch"]
            self.assertEqual(cli(model, "--prefill", "bf16", *mac)["scratch"], plain)
            self.assertGreater(cli(model, "--prefill", "int8", *mac)["scratch"], plain)
        # The planner refuses a family without the kernels. The server clears a
        # server-wide choice before it plans one (test_prefill_needs_the_kernels).
        plan = cli(self.nem, "--prefill", "int8", *mac)
        self.assertNotIn("scratch", plan)
        self.assertIn("no 8-bit prompt processing", json.dumps(plan))
        self.assertEqual(cli(self.nem, "--prefill", "bf16", *mac), cli(self.nem, *mac))

    def test_explicit_capacity_that_cannot_fit(self):
        mac = ("--memory-gib", 4)
        default = cli(self.q35, *mac, code=0)
        self.assertEqual((default["action"], default["verdict"]), ("warn", "does not fit"))
        tight = default["max_capacity_tight"]
        self.assertGreater(tight, 0)
        plan = cli(self.q35, "--name", "small", "--capacity", 65536, *mac, code=1)
        self.assertEqual((plan["action"], plan["capacity_source"]), ("refuse", "explicit"))
        self.assertEqual(plan["shortfall"], plan["total"] - plan["working_set"])
        self.assertIn("small does not fit", plan["message"])
        self.assertIn(f"up to {tight} positions fit (--capacity small={tight})", plan["message"])
        self.assertIn("--allow-overcommit", plan["message"])
        # The override loads it with a warning; the named capacity fits.
        plan = cli(self.q35, "--capacity", 65536, "--allow-overcommit", *mac, code=0)
        self.assertEqual(plan["action"], "warn")
        self.assertIn("--allow-overcommit lets it load", plan["message"])
        plan = cli(self.q35, "--capacity", tight, *mac, code=0)
        self.assertEqual((plan["action"], plan["verdict"]), ("load", "tight"))
        plan = cli(self.q35, "--capacity", default["max_capacity_fits"], *mac, code=0)
        self.assertEqual((plan["action"], plan["verdict"]), ("load", "fits"))
        self.assertIn(": fits; up to", plan["line"])
        self.assertIn("GiB GPU working set (weights", plan["line"])

    def test_switch_counts_other_lanes(self):
        mac = ("--memory-gib", 16, "--switch")  # working set 10.67 GiB
        alone = cli(self.q35, *mac, code=0)
        self.assertEqual((alone["action"], alone["verdict"]), ("load", "fits"))
        beside = cli(self.q35, *mac, "--resident-gib", 9, code=1)
        self.assertEqual((beside["action"], beside["fit"]), ("refuse", "does not fit"))
        self.assertEqual(beside["verdict"], "fits")  # alone it would
        self.assertEqual(beside["available"], alone["working_set"] - 9 * GIB)
        self.assertEqual(beside["shortfall"], alone["total"] - beside["available"])
        self.assertIn("(other lanes hold 9.00 GiB)", beside["message"])
        # A default capacity that cannot fit is refused on a switch too.
        plan = cli(self.q35, "--memory-gib", 4, "--switch", code=1)
        self.assertEqual((plan["action"], plan["capacity"]), ("refuse", 65536))
        plan = cli(self.q35, "--memory-gib", 4, "--switch", "--allow-overcommit", code=0)
        self.assertEqual(plan["action"], "warn")

    def test_capacity_max_is_what_fits(self):
        for gib in (4, 6, 16, 64):
            default = cli(self.q35, "--memory-gib", gib)
            most = cli(self.q35, "--capacity", "max", "--memory-gib", gib, code=0)
            self.assertEqual(most["capacity"], default["max_capacity_fits"], gib)
            self.assertEqual((most["action"], most["verdict"]), ("load", "fits"), gib)
        # Never past the model's own maximum, even where its default would be.
        self.assertEqual(cli(self.gem, "--capacity", "max", "--memory-gib", 64, code=0)["capacity"],
                         32768)
        # Without a plan there is no answer, and it says to give a number.
        odd = self.root / "odd"
        mp.write_model(odd, {"model_type": "llama"}, mp.TENSORS)
        out = cli(odd, "--capacity", "max", "--memory-gib", 64, code=2)
        self.assertIn("give a number", out["capacity_error"])
        self.assertEqual(out["capacity"], 0)

    @unittest.skipUnless(sys.platform == "darwin", "other apps' memory is read on macOS")
    def test_capacity_max_counts_other_apps(self):
        def most(gib):
            env = dict(os.environ, QUENCH_OTHER_APPS_GIB=str(gib))
            return cli(self.q35, "--capacity", "max", code=0, env=env)["capacity"]
        self.assertEqual(most(0), cli(self.q35)["max_capacity_fits"])
        # A busy Mac gets the default, never less.
        self.assertGreater(most(0), 65536)
        self.assertEqual(most(1000), 65536)

    def test_a_capacity_past_the_limit_names_both_limits(self):
        out = cli(self.gem, "--capacity", 40000, "--memory-gib", 64, code=2)
        self.assertIn("the model's maximum of 32768 positions", out["capacity_error"])
        self.assertIn("up to 32768 positions fit this Mac", out["capacity_error"])
        self.assertEqual(out["capacity"], 32768)
        long = self.root / "long"
        mp.write_model(long, mp.NEMOTRON | {"max_position_embeddings": 262144}, mp.TENSORS)
        out = cli(long, "--capacity", 262145, "--memory-gib", 64, code=2)
        self.assertIn("262144", out["capacity_error"])
        plan = cli(long, "--memory-gib", 64, code=0)
        self.assertEqual(plan["model_max_context"], 262144)
        self.assertIn("the model's own maximum is 262144", plan["line"])

    def test_unplannable_models_load_as_before(self):
        # No family, a default past the model's positions, an option the
        # planner rejects and a checkpoint its adapter check refuses: no plan,
        # no refusal, and the capacity the server always used.
        odd = self.root / "odd"
        mp.write_model(odd, {"model_type": "llama"}, mp.TENSORS)
        plan = cli(odd, "--memory-gib", 4, code=0)
        self.assertEqual((plan["planned"], plan["action"], plan["capacity"]), (False, "load", 65536))
        self.assertEqual(plan["architecture"], "unknown")
        # Gemma's planner stops at max_position_embeddings (32,768 here); the
        # server has always opened 65,536.
        plan = cli(self.gem, "--memory-gib", 64, code=0)
        self.assertEqual((plan["planned"], plan["action"], plan["capacity"]), (False, "load", 65536))
        self.assertIn("32768 positions", plan["note"])
        self.assertIn("none (", plan["line"])
        self.assertNotIn("memory", plan)
        plan = cli(self.gem, "--capacity", 32768, "--memory-gib", 64, code=0)
        self.assertTrue(plan["planned"])
        plan = cli(self.nem, "--dflash", self.root, "--memory-gib", 64, code=0)
        self.assertFalse(plan["planned"])
        # Nemotron-H's loader takes MLX 4-bit weights only (nh_config_load); the
        # fixture's config passes it, so the refused one drops its quantization.
        env = {k: v for k, v in os.environ.items() if k != "QUENCH_PLAN_SKIP_ADAPTER_CHECK"}
        plain = self.root / "nem-plain"
        mp.write_model(plain, {k: v for k, v in mp.NEMOTRON.items() if k != "quantization"},
                       mp.TENSORS)
        plan = cli(plain, "--memory-gib", 512, code=0, env=env)
        self.assertEqual((plan["planned"], plan["action"]), (False, "load"))
        self.assertIn("would refuse", plan["note"])
        self.assertIn("not an MLX quantized checkpoint", plan["note"])
        self.assertTrue(cli(self.nem, "--memory-gib", 512, code=0, env=env)["planned"])

    def test_qwen4_default_follows_the_earlier_rule(self):
        if not Path(QWEN4, "config.json").exists():
            self.skipTest("no Qwen4 checkpoint (set QUENCH_TEST_QWEN4)")
        big = ("--memory-gib", 64, "--gpu-family", 10)
        self.assertEqual(cli(QWEN4, *big, "--kv-cache", "nvfp4")["capacity"], 131072)
        self.assertEqual(cli(QWEN4, *big, "--kv-cache", "bf16")["capacity"], 65536)
        self.assertEqual(cli(QWEN4, *big, "--kv-cache", "nvfp4", "--no-tune")["capacity"], 65536)
        self.assertEqual(cli(QWEN4, "--memory-gib", 64, "--kv-cache", "nvfp4")["capacity"], 65536)
        # A 32 GiB Mac keeps 65,536 (weights > working set - 3 GiB) although
        # the plan says it does not fit there: a warning, never a smaller default.
        plan = cli(QWEN4, "--memory-gib", 32, "--gpu-family", 10, "--kv-cache", "nvfp4", code=0)
        self.assertEqual((plan["capacity"], plan["action"], plan["verdict"]),
                         (65536, "warn", "does not fit"))
        self.assertLess(plan["max_capacity_tight"], 65536)
        # 8-bit prompts keep codes where BF16 keeps whole normalized streams.
        plain, coded = (cli(QWEN4, *big, "--prefill", p)["scratch"] for p in ("bf16", "int8"))
        self.assertLess(coded, plain)
        self.assertEqual(cli(QWEN4, "--memory-gib", 64, "--gpu-family", 9, "--prefill", "int8")["scratch"],
                         cli(QWEN4, "--memory-gib", 64, "--gpu-family", 9)["scratch"])
        if Path(DFLASH, "config.json").exists():
            plan = cli(QWEN4, *big, "--kv-cache", "nvfp4", "--dflash", DFLASH, "--chunk", 2048)
            self.assertEqual((plan["capacity"], plan["drafts"]), (131072, "dflash2"))
            # An explicit capacity is planned as given and fits on 48 GiB.
            plan = cli(QWEN4, "--memory-gib", 48, "--gpu-family", 10, "--capacity", 131072,
                       "--dflash", DFLASH, "--chunk", 2048, code=0)
            self.assertEqual((plan["action"], plan["verdict"], plan["kv"]), ("load", "fits", "bf16"))


@unittest.skipUnless(SERVER, "no quench-server binary given")
class ServerPlanFlag(unittest.TestCase):
    """quench-server --plan resolves its arguments as a real start does and
    exits before any model, lane or stage device is opened."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q35 = self.root / "q35"
        mp.write_model(self.q35, mp.QWEN35, [("language_model.w", "BF16", [64])])
        self.nem = self.root / "nem"
        mp.write_model(self.nem, mp.NEMOTRON, mp.TENSORS)

    def server(self, *args, env=None):
        r = subprocess.run([SERVER, *map(str, args)], capture_output=True, text=True, env=env,
                           timeout=60)
        return (json.loads(r.stdout) if r.stdout.strip() else None), r

    def test_launch_reasoning_options(self):
        base = (self.q35, "--plan", "--plan-memory-gib", 16, "--reasoning-budget")
        for flag in ("auto", "coding", "unlimited"):
            plan, r = self.server(*base, flag)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(plan["starts"])
        for extra in ((), ("32",), ("-2",), ("steps",), ("auto", "--adaptive-reasoning"),
                      ("auto", "--step-reasoning"), ("unlimited", "--reasoning-budget", "auto")):
            _, r = self.server(*base, *extra)
            self.assertEqual(r.returncode, 2, (extra, r.stderr))
            self.assertIn("--reasoning-budget", r.stderr)

    def test_profile_uses_q8_only_with_evidence_and_memory_pressure(self):
        library = self.root / "test.metallib"
        library.write_bytes(b"fixture")
        path = self.root / "profile.json"
        args = (self.q35, "--plan", "--no-autotune", "--metallib", library,
                "--plan-gpu-family", 10, "--capacity", 65536)
        out, r = self.server(*args, "--plan-memory-gib", 16)
        self.assertEqual(r.returncode, 0, r.stderr)
        bf = out["models"][0]
        q8 = self.server(*args, "--plan-memory-gib", 16, "--kv-cache", "q8")[0]["models"][0]
        # Set the comfortable budget between the two estimated totals.
        gib = (bf["total"] + q8["total"]) / 2 / GIB * 1.5 * 8 / 7
        self.assertEqual((bf["drafts"], q8["drafts"]), ("copy", "none"))
        trials = [dict(prompt_tokens=n, prompt_hash=f"{n:016x}", bf16=[1, 2], q8=[1, 2], retrieved=True)
                  for n in (2048, 32768, 65472)]
        profile = dict(key=bf["kv_profile_key"], trials=trials)
        path.write_text(json.dumps(profile))
        args += ("--kv-profile", path, "--plan-memory-gib")
        for budget, mode in ((16, "bf16"), (gib, "q8")):
            out, r = self.server(*args, budget)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(out["models"][0]["kv"], mode)
            self.assertEqual(out["models"][0]["kv_retrieval_tokens"], 65472)
        self.assertIn("headroom", self.server(*args, 0.1)[1].stderr)
        for change in (dict(retrieved=False), dict(q8=[1, 3]), dict(prompt_tokens=2048),
                       dict(prompt_hash=None), dict(bf16=[], q8=[])):
            path.write_text(json.dumps(dict(profile, trials=[*trials[:2], trials[2] | change])))
            self.assertEqual(self.server(*args, gib)[1].returncode, 2)
        path.write_text(json.dumps(profile))
        self.assertEqual(self.server(*args, gib, "--kv-cache", "q8")[1].returncode, 2)
        self.assertEqual(self.server(*args, gib, "--kv-cache", "q35=bf16")[1].returncode, 2)
        self.assertEqual(self.server(*args, gib, "--chunk", 512)[1].returncode, 2)
        library.write_bytes(b"changed fixture")
        self.assertIn("different model", self.server(*args, gib)[1].stderr)

    def test_plan_lists_every_llm(self):
        mac = ("--plan", "--plan-memory-gib", 16, "--plan-gpu-family", 10)
        out, r = self.server(self.q35, "--model-name", "main", "--alt-model", f"side={self.nem}",
                             "--capacity", "main=8192", "--kv-cache", "side=nvfp4",
                             "--chunk", 512, *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(out["starts"])
        self.assertEqual(out["hardware"]["working_set"], 16 * GIB // 3 * 2)
        self.assertEqual(out["hardware"]["apple_family"], 10)
        self.assertEqual(out["hardware"]["gpu_support"], "supported")
        # The GPU verdict is the stage device's (qd_hardware_support): an M1 to
        # M4 is unverified and starts, a family below M1 does not start.
        for family, verdict, code in ((7, "unverified", 0), (9, "unverified", 0),
                                      (11, "unverified", 0), (6, "unsupported", 1)):
            got, ran = self.server(self.q35, "--plan", "--plan-memory-gib", 16,
                                 "--plan-gpu-family", family)
            self.assertEqual((ran.returncode, got["starts"], got["hardware"]["gpu_support"]),
                             (code, code == 0, verdict), ran.stderr)
            self.assertIn(f"Apple GPU family {family}", got["hardware"]["gpu_summary"])
            self.assertIn(got["hardware"]["gpu_summary"], ran.stderr)
            self.assertEqual(got["models"][0]["verdict"], "fits")
        got, ran = self.server(self.q35, "--plan", "--plan-memory-gib", 16)
        self.assertEqual((ran.returncode, got["hardware"]["gpu_support"]), (0, "unchecked"))
        main, side = out["models"]
        self.assertEqual((main["id"], main["role"], side["id"], side["role"]),
                         ("main", "primary", "side", "alternate"))
        # The same plans the portable CLI makes for the same settings.
        want_main = cli(self.q35, "--name", "main", "--capacity", 8192, "--chunk", 512,
                        "--memory-gib", 16, "--gpu-family", 10)
        want_side = cli(self.nem, "--name", "side", "--kv-cache", "nvfp4", "--chunk", 512,
                        "--memory-gib", 16, "--gpu-family", 10, "--switch")
        for got, want in ((main, want_main), (side, want_side)):
            for key in ("capacity", "capacity_source", "planned", "chunk", "kv", "drafts",
                        "total", "weights", "kv_bytes", "scratch", "verdict", "action",
                        "max_capacity_fits", "max_capacity_tight", "architecture"):
                self.assertEqual(got[key], want[key], (got["id"], key))
        self.assertEqual((main["capacity_source"], side["capacity_source"]),
                         ("explicit", "default"))
        self.assertEqual((main["chunk"], side["chunk"]), (512, 512))
        self.assertEqual(side["kv"], "nvfp4")
        # One log line per model, as at startup.
        self.assertIn("memory plan for main: ", r.stderr)
        self.assertIn("at 8192 positions, chunk 512, KV bf16, drafts copy: fits", r.stderr)
        self.assertIn("memory plan for side: ", r.stderr)

    def test_nemo_mtp(self):
        from nemochonk_gguf_test import SETTINGS, manifest, write_sparse
        from nemochonk_mtp_test import write_companion

        nano = self.root / "nano"
        nano.mkdir()
        write_sparse(nano / "nano.gguf", SETTINGS, manifest())
        mac = ("--plan", "--plan-memory-gib", 64, "--plan-gpu-family", 10, "--capacity", 2048)
        for depth in (0, 4, "x", 2):  # 2 is a valid depth but the head is missing
            _, r = self.server(nano, *mac, "--nemo-mtp", depth)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("--nemo-mtp", r.stderr)
        write_companion(nano)
        _, r = self.server(nano, *mac, "--nemo-mtp", 2, "--dflash", self.q35)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("DFlash2", r.stderr)
        both = (self.q35, "--model-name", "main", "--alt-model", f"nano={nano}", *mac)
        plain, r = self.server(*both)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(plain["models"][1]["drafts"], "copy")
        for depth in (1, 2, 3):
            out, r = self.server(*both, "--nemo-mtp", f"nano={depth}", "--nemo-mtp", 1,
                                 "--expert-memory", "nano=8")
            self.assertEqual(r.returncode, 0, r.stderr)
            main, side = out["models"]
            self.assertEqual(main, plain["models"][0])
            self.assertEqual((side["drafts"], side["mtp_depth"]), ("mtp", depth))
            self.assertGreater(side["draft_weights"], 0)
            self.assertEqual(side["experts"], 8 * GIB)
        _, r = self.server(*both, "--nemo-mtp", "main=2")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("NemoChonk with an MTP head", r.stderr)

    def test_qwen35_nvfp4_is_named_only(self):
        # A server-wide --kv-cache nvfp4 (as on the LaunchAgent) leaves a
        # Qwen3.5 alternate on BF16; naming it, or making it the primary,
        # selects its opt-in NVFP4 KV.
        mac = ("--plan", "--plan-memory-gib", 16, "--plan-gpu-family", 10)
        out, r = self.server(self.nem, "--model-name", "main", "--alt-model", f"side={self.q35}",
                             "--kv-cache", "nvfp4", *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([m["kv"] for m in out["models"]], ["nvfp4", "bf16"])
        out, r = self.server(self.nem, "--model-name", "main", "--alt-model", f"side={self.q35}",
                             "--kv-cache", "nvfp4", "--kv-cache", "side=nvfp4", *mac)
        self.assertEqual([m["kv"] for m in out["models"]], ["nvfp4", "nvfp4"])
        out, r = self.server(self.q35, "--kv-cache", "nvfp4", *mac)
        self.assertEqual((r.returncode, out["models"][0]["kv"]), (0, "nvfp4"), r.stderr)
        nvfp4 = out["models"][0]
        out, r = self.server(self.q35, *mac)
        self.assertEqual(out["models"][0]["kv"], "bf16")
        self.assertEqual(nvfp4["kv_bytes"] * 16, out["models"][0]["kv_bytes"] * 5)
        self.assertEqual(nvfp4["scratch"], out["models"][0]["scratch"])

    def test_prefill_needs_the_kernels(self):
        glimmer = self.root / "glimmer"
        mp.write_model(glimmer, mp.GLIMMER, mp.TENSORS)
        mac = ("--plan", "--plan-memory-gib", 512, "--plan-gpu-family", 10)
        both = (glimmer, "--model-name", "main", "--alt-model", f"side={self.nem}", *mac)
        plain, r = self.server(*both)
        self.assertEqual(r.returncode, 0, r.stderr)
        # A server-wide choice passes over an alternate without them.
        fast, r = self.server(*both, "--prefill", "int8")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertGreater(fast["models"][0]["scratch"], plain["models"][0]["scratch"])
        self.assertEqual(fast["models"][1], plain["models"][1])
        # Naming it, or serving it first, is refused before anything loads.
        for args in ((*both, "--prefill", "side=int8"), (self.nem, "--prefill", "int8", *mac)):
            _, r = self.server(*args)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("has no 8-bit prompt processing (use --prefill bf16)", r.stderr)
        _, r = self.server(glimmer, "--prefill", "int4", *mac)
        self.assertEqual(r.returncode, 2)
        self.assertIn("invalid --prefill", r.stderr)

    def test_refusals_and_the_override(self):
        mac = ("--plan", "--plan-memory-gib", 4)
        # The default capacity does not fit on 4 GiB: kept, with a warning.
        out, r = self.server(self.q35, *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((out["starts"], out["models"][0]["action"],
                          out["models"][0]["capacity"]), (True, "warn", 65536))
        self.assertIn("warning: q35 does not fit", r.stderr)
        # An explicit one stops the start.
        out, r = self.server(self.q35, "--capacity", 65536, *mac)
        self.assertEqual(r.returncode, 1)
        self.assertEqual((out["starts"], out["models"][0]["action"]), (False, "refuse"))
        self.assertIn("q35 does not fit: it needs", r.stderr)
        self.assertNotIn("warning: q35", r.stderr)
        out, r = self.server(self.q35, "--capacity", 65536, "--allow-overcommit", *mac)
        self.assertEqual(r.returncode, 0)
        self.assertEqual((out["starts"], out["allow_overcommit"], out["models"][0]["action"]),
                         (True, True, "warn"))
        # An alternate that cannot fit never stops the start; a switch refuses it.
        out, r = self.server(self.nem, "--alt-model", f"big={self.q35}", "--capacity",
                             "big=131072", *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([m["action"] for m in out["models"]], ["load", "refuse"])
        self.assertIn("warning: big does not fit", r.stderr)

    def test_capacity_max_and_limits(self):
        mac = ("--plan", "--plan-memory-gib", 16, "--plan-gpu-family", 10)
        out, r = self.server(self.q35, "--capacity", "max", *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = out["models"][0]
        self.assertEqual((plan["capacity"], plan["capacity_source"], plan["action"]),
                         (plan["max_capacity_fits"], "explicit", "load"))
        self.assertIn(f"--capacity max is {plan['capacity']} positions", r.stderr)
        gem = self.root / "gem"
        mp.write_model(gem, mp.GEMMA, mp.TENSORS)
        _, r = self.server(gem, "--capacity", 40000, *mac)
        self.assertEqual(r.returncode, 2)
        self.assertIn("the model's maximum of 32768 positions", r.stderr)
        for bad in ("most", "63", "-1", "8k"):
            _, r = self.server(gem, "--capacity", bad, *mac)
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("64 or more, or max", r.stderr)
        # A value for every model is lowered on an alternate that allows less; a
        # value naming the alternate stops the start.
        alt = (self.nem, "--alt-model", f"small={gem}")
        out, r = self.server(*alt, "--capacity", 65536, *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([m["capacity"] for m in out["models"]], [65536, 32768])
        self.assertIn("small opens with 32768", r.stderr)
        _, r = self.server(*alt, "--capacity", "small=65536", *mac)
        self.assertEqual(r.returncode, 2)

    def test_plan_options_need_plan(self):
        _, r = self.server(self.q35, "--plan-memory-gib", 16)
        self.assertEqual(r.returncode, 2)
        self.assertIn("require --plan", r.stderr)
        _, r = self.server(self.q35, "--plan", "--plan-memory-gib", "0")
        self.assertEqual(r.returncode, 2)

    def test_this_mac_and_unreadable_alternates(self):
        missing = self.root / "missing"
        out, r = self.server(self.nem, "--alt-model", f"gone={missing}", "--plan")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(out["hardware_known"])
        self.assertTrue(out["hardware"]["measured"])
        self.assertGreater(out["hardware"]["working_set"], 0)
        gone = out["models"][1]
        self.assertEqual((gone["planned"], gone["action"], gone["capacity"]), (False, "load", 65536))

    def test_qwen4_live_settings(self):
        if not (Path(QWEN4, "config.json").exists() and Path(DFLASH, "config.json").exists()):
            self.skipTest("no Qwen4 and DFlash2 checkpoints")
        mac = ("--plan", "--plan-memory-gib", 64, "--plan-gpu-family", 10)
        # A named BF16 primary with an explicit capacity beside the global NVFP4
        # default, and the same checkpoint as an NVFP4 alternate without one.
        out, r = self.server(QWEN4, "--model-name", "main", "--kv-cache", "nvfp4", "--dflash",
                             DFLASH, "--alt-model", f"alt={QWEN4}", "--alt-dflash",
                             f"alt={DFLASH}", "--kv-cache", "main=bf16", "--capacity",
                             "main=131072", "--chunk", 2048, *mac)
        self.assertEqual(r.returncode, 0, r.stderr)
        main, alt = out["models"]
        self.assertEqual((main["capacity"], main["capacity_source"], main["kv"], main["drafts"],
                          main["verdict"]), (131072, "explicit", "bf16", "dflash2", "fits"))
        self.assertEqual((alt["capacity"], alt["capacity_source"], alt["kv"], alt["drafts"]),
                         (131072, "default", "nvfp4", "dflash2"))
        self.assertGreater(main["kv_bytes"], alt["kv_bytes"])
        for flag in ("--no-autotune", ("--optimize", "memory")):
            flag = (flag,) if isinstance(flag, str) else flag
            out, r = self.server(QWEN4, "--kv-cache", "nvfp4", *flag, *mac)
            self.assertEqual(out["models"][0]["capacity"], 65536, flag)
        # Without --kv-cache, QUENCH_KV_CACHE=nvfp4 selects NVFP4 for Qwen4 and
        # with it the 131,072-position default; unset, BF16 and 65,536.
        env = dict(os.environ, QUENCH_KV_CACHE="nvfp4")
        out, r = self.server(QWEN4, *mac, env=env)
        self.assertEqual((out["models"][0]["kv"], out["models"][0]["capacity"]), ("nvfp4", 131072))
        env.pop("QUENCH_KV_CACHE")
        out, r = self.server(QWEN4, *mac, env=env)
        self.assertEqual((out["models"][0]["kv"], out["models"][0]["capacity"]), ("bf16", 65536))
        # No GPU family given, or one older than the family the 131,072
        # default was measured on: 65,536. A newer family keeps the default.
        out, r = self.server(QWEN4, "--kv-cache", "nvfp4", "--plan", "--plan-memory-gib", 64)
        self.assertEqual(out["models"][0]["capacity"], 65536)
        for family, capacity in ((7, 65536), (9, 65536), (10, 131072), (11, 131072)):
            out, r = self.server(QWEN4, "--kv-cache", "nvfp4", "--plan", "--plan-memory-gib", 64,
                                 "--plan-gpu-family", family)
            self.assertEqual(out["models"][0]["capacity"], capacity, family)


NEMOCHONK = Path(os.environ.get("QUENCH_TEST_NEMOCHONK",
                                str(Path.home() / "models/NemoChonk-95B-A7B-KS33mg-quench")))
QWEN3_TTS_GIB = 4.26  # Qwen3-TTS 1.7B-Base's admission plan (docs/qwen3-tts.md)


@unittest.skipUnless((NEMOCHONK / "quench_nemochonk.json").exists(), "no converted NemoChonk checkpoint")
class NemoChonkPlan(unittest.TestCase):
    """The converted NemoChonk checkpoint as an alternate on the 48 GiB M5 Max
    (simulated: 36 GiB working set; the real one is 37.44 GiB). Reads only
    safetensors headers."""
    MAC = ("--memory-gib", 48, "--gpu-family", 10)

    def test_plan_matches_the_engine(self):
        plan = cli(NEMOCHONK, *self.MAC, code=0)
        self.assertEqual((plan["family"], plan["capacity"], plan["chunk"], plan["kv"], plan["drafts"]),
                         ("mistral_large5", 65536, 2048, "bf16", "copy"))
        # Metal bytes at open, measured with build/plan_probe on the converted
        # checkpoint with the server's options (copied drafts on). The planner
        # also counts small page-alignment overheads.
        self.assertEqual(plan["scratch"], 480788480)
        self.assertLess(abs(plan["total"] - 36538466304) / 36538466304, 0.001, plan["total"])
        self.assertEqual((plan["action"], plan["verdict"]), ("load", "tight"))

    def test_experts_go_to_the_ssd_only_when_needed(self):
        whole = cli(NEMOCHONK, *self.MAC, code=0)
        self.assertNotIn("experts", whole)
        small = cli(NEMOCHONK, "--memory-gib", 24, "--gpu-family", 9, code=0)
        self.assertEqual((small["action"], small["verdict"]), ("load", "tight"))
        self.assertLessEqual(small["total"], small["working_set"] * 7 // 8)
        self.assertLess(small["experts"], small["expert_total"])
        self.assertGreater(small["experts"], 9 * GIB)
        # The user can keep all experts, or fewer than would fit.
        refused = cli(NEMOCHONK, "--memory-gib", 24, "--gpu-family", 9, "--expert-memory", "all", code=0)
        self.assertEqual((refused["action"], refused["verdict"]), ("warn", "does not fit"))
        fewer = cli(NEMOCHONK, *self.MAC, "--expert-memory", 20, code=0)
        self.assertEqual((fewer["experts"], fewer["verdict"]), (20 * GIB, "fits"))
        self.assertLess(fewer["total"], whole["total"] - 9 * GIB)

    def test_embedding_pages_stop_at_capacity(self):
        # This conversion has 1,536 code bytes and two 96-byte scale/bias
        # rows per ID. Only the IDs of one chunk need space on the device.
        small = cli(NEMOCHONK, *self.MAC, "--capacity", 128, code=0)
        large = cli(NEMOCHONK, *self.MAC, "--capacity", 2048, code=0)
        self.assertEqual((small["chunk"], large["chunk"]), (2048, 2048))
        self.assertEqual(small["weights"], large["weights"])
        # State includes the page rounding for scratch. On these two
        # shapes that is the gap to the next whole 16 KiB page.
        page = 16384

        def state(plan):
            return plan["state"] - (-plan["scratch"] % page)

        def pages(rows):
            return sum((rows * stride + page - 1) // page for stride in (1536, 96, 96))

        self.assertEqual(state(large) - state(small), (pages(2048) - pages(128)) * page)

    def test_score_storage_is_bounded(self):
        short = cli(NEMOCHONK, *self.MAC, code=0)
        full = cli(NEMOCHONK, *self.MAC, "--capacity", 131072, code=0)
        self.assertEqual(full["capacity"], 131072)
        self.assertEqual(full["scratch"], short["scratch"])
        self.assertEqual(full["total"] - short["total"], full["kv_bytes"] - short["kv_bytes"])

    def test_no_room_for_qwen3_tts(self):
        # Qwen3-TTS's own admission (allocated + plan <= working set) cannot
        # pass beside NemoChonk, so /v1/audio/speech with qwen3-tts gets 503
        # while NemoChonk is the active chat model.
        plan = cli(NEMOCHONK, *self.MAC, code=0)
        self.assertGreater(plan["total"] + QWEN3_TTS_GIB * GIB, plan["working_set"])
        self.assertGreater(plan["total"] + QWEN3_TTS_GIB * GIB, 40200896512)  # the real M5 Max
        # Switching to NemoChonk while Qwen3-TTS is resident does not fit; the
        # server then unloads speech (chat_fit) and decides again.
        plan = cli(NEMOCHONK, *self.MAC, "--resident-gib", QWEN3_TTS_GIB, "--switch", code=1)
        self.assertEqual((plan["action"], plan["fit"]), ("refuse", "does not fit"))
        self.assertIn("other lanes hold 4.26 GiB", plan["message"])


if __name__ == "__main__":
    unittest.main()
