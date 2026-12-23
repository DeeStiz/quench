"""Run inside a Quench exclusive window with the Qwen4 target and drafter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve the GPU with quench-build first")
    model, draft = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory(dir="build") as home:
        env = dict(os.environ, HOME=str(Path(home).resolve()))

        def run(*args, fail=False):
            result = subprocess.run(args, env=env, capture_output=True, text=True)
            if fail:
                assert result.returncode, result.stdout
                return
            assert not result.returncode, result.stderr
            return json.loads(result.stdout)

        def generate(*args):
            return run("build/quench-generate", model, "--ids", "279", "6511", "314",
                       "6124", "--tokens", "32", *args)

        def equal(a, b):
            assert a["generated_ids"] == b["generated_ids"]
            assert a["mtp"] == b["mtp"]

        run("build/quench", "tune", "--json", "--show", fail=True)
        base = generate("--no-autotune", "--mtp", "0")
        run("build/quench", "tune", "--json", "--show", fail=True)
        equal(base, generate("--mtp", "0"))
        cache, = Path(home, ".quench/tuning").glob("*.json")
        profile = run("build/quench", "tune", "--json", "--show")
        assert len(profile["groups"]) == 23
        for key, value in (("key", "other GPU"), ("groups", [999] * 23), ("groups", None)):
            cache.write_text(json.dumps(dict(profile, **{key: value})))
            run("build/quench", "tune", "--json", "--show", fail=True)
        cache.write_text("{")
        equal(base, generate("--mtp", "0"))
        assert run("build/quench", "tune", "--json", "--show")["key"] == profile["key"]
        for options in (["--mtp", "1", "--experimental-batch-verify"],
                        ["--dflash", draft, "--dflash-max-rows", "4", "--kv-cache", "nvfp4"]):
            equal(generate("--no-autotune", *options), generate(*options))
        assert generate("--optimize", "memory", "--chunk", "2", "--mtp", "0")["chunk"] == 2
        run("build/quench-generate", model, "--ids", "1", "--optimize", "unknown", fail=True)
        run("build/quench-generate", model, "--ids", "1", "--mtp", "1", "--dflash", draft, fail=True)
        # An explicit format must win over the legacy environment variable
        # in both model-profile lookup and graph selection.
        env["QUENCH_KV_CACHE"] = "nvfp4"
        run("build/quench", "tune", "--json", "--show", "--kv-cache", "bf16")
        for options, precision in (([], "nvfp4"), (["--kv-cache", "bf16"], "bf16"),
                                   (["--masked-attention"], "bf16")):
            p = subprocess.run(["build/quench-generate", model, "--ids", "279", "6511",
                                "--tokens", "4", "--mtp", "0", "--explain", *options],
                               env=env, capture_output=True, text=True, check=True)
            plan, = [json.loads(line) for line in p.stderr.splitlines() if line.startswith("{")]
            assert plan["kv_cache"] == precision, plan
        print("Profile recovery, opt-out, manual flags and generated IDs passed")


if __name__ == "__main__":
    main()
