"""Compare Glimmer prefill, including partial tiles and wrapped KV, with a reference build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def compare(build, model, ids, chunk):
    def call(**kwargs):
        proc.stdin.write(json.dumps(kwargs) + "\n")
        proc.stdin.flush()
        result = json.loads(proc.stdout.readline())
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    with subprocess.Popen([build / "stream_cli"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        assert call(open=dict(model=str(model), capacity=16384,
                              metallib=str(build / "stages.metallib"), chunk=chunk))["opened"]
        length = 0
        rows = []
        scratch = None
        for size in (15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 255, 256,
                     257, 511, 1023, 1024, 1025, 1055, 1056, 1087, 1088, 2048, 2049,
                     65, 129, 2048):
            length += size
            result = call(ids=ids[:length], max_tokens=1, reuse=True, logits=True)
            assert result["reused"] == length - size
            assert len(result["logits"]) == 202048 * 4
            if scratch is None:
                scratch = result["scratch"]
            assert scratch == result["scratch"]
            rows.append((result["out"], hashlib.sha256(result["logits"].encode()).digest()))
        proc.stdin.close()
        assert proc.wait() == 0
    return rows, scratch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    if os.environ.get("QUENCH_SLOT") != "exclusive":
        parser.error("run in a Quench GPU window")
    prompt = dict(messages=[dict(role="user", content="A Glimmer prefix.\n" * 5000)],
                  reasoning_effort="xhigh")
    ids = json.loads(subprocess.check_output(
        [args.build / "chat_cli", args.model], input=json.dumps(prompt) + "\n", text=True))["ids"]
    assert len(ids) >= 16384
    for chunk in (256, 2048):
        before, old = compare(args.reference, args.model, ids, chunk)
        after, new = compare(args.build, args.model, ids, chunk)
        for i, (expected, result) in enumerate(zip(before, after, strict=True)):
            assert expected == result, ("next ID or logits", chunk, i)
        print(f"chunk {chunk} matched {len(after)} IDs and full logit rows, scratch {old} to {new}")


if __name__ == "__main__":
    main()
