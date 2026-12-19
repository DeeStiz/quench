"""Check Glimmer's recorded-output benchmark against ordinary stream requests."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        sys.exit("requires an exclusive Quench GPU window")
    model = str(Path(sys.argv[1]))
    prompt = json.loads(subprocess.check_output(
        ["build/chat_cli", model], text=True,
        input=json.dumps(dict(messages=[dict(role="user", content="What is a ring buffer?")],
                              reasoning_effort="xhigh")) + "\n"))["ids"]
    with subprocess.Popen(["build/stream_cli"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as cli:
        def call(**kwargs):
            cli.stdin.write(json.dumps(kwargs) + "\n")
            cli.stdin.flush()
            return json.loads(cli.stdout.readline())

        assert call(open=dict(model=model, metallib="build/stages.metallib",
                              capacity=2048, chunk=256))["opened"]
        args = dict(ids=prompt, max_tokens=12, reuse=False,
                    sampling=dict(temperature=1, top_p=0.95, top_k=64, seed=42))
        natural = call(**args)["out"]
        same = call(**args, follow_ids=natural)
        assert same["out"] == natural == [s[0] for s in same["steps"]]
        assert [s[3] for s in same["steps"]] == sorted(s[3] for s in same["steps"])
        assert all(s[1:3] == [0, 0] for s in same["steps"])

        # Change an early token. The sink must report the original draw and
        # feed the replacement back into the engine, including the live KV.
        changed = natural.copy()
        changed[1] = (changed[1] + 1) % 10000
        forced = call(**args, follow_ids=changed)
        assert forced["out"] == changed
        assert [s[0] for s in forced["steps"][:2]] == natural[:2]
        resume = call(ids=prompt + changed, max_tokens=1, reuse=True)
        assert resume["reused"] == len(prompt) + len(changed) - 1
        for path in [[], natural[:-1], [False] * 12, [-1] * 12, [202048] * 12]:
            assert "error" in call(**args, follow_ids=path)
        assert "error" in call(**args, follow_ids=natural, stop_after=1)
        assert "error" in call(**args, follow_ids=natural, fixed=True)
        assert "error" in call(**args, follow_ids=natural, stops=[200008])
        cli.stdin.close()
        assert cli.wait() == 0
    print("Glimmer recorded-output replay passed")


if __name__ == "__main__":
    main()
