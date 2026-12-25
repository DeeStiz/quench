"""Qwen3.8 27B with its DFlash2 draft against plain decoding, on the GPU.

  python tests/qwen35_draft_test.py MODEL DRAFT BUILD_DIR [bench|state]

A verify block runs the kernels of one-row steps, so every drafted reply must
have the IDs of the plain one. bench: step times, then decode speed on several
prompts. state: reused, parked and paused conversations, and replies that end
on the last position.
"""
from pathlib import Path
import subprocess
import sys

from lfm3_state_test import Engine

ROOT = Path(__file__).resolve().parents[1]
EOS = 248046
CAPACITY = 4096
SAMPLING = {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence": 0.0, "seed": 7}


def prompts(model):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{model}/tokenizer.json")
    source = (ROOT / "src/scratch_pool.c").read_text()

    def chat(text, think=False):
        head = "<think>\n" if think else "<think>\n\n</think>\n\n"
        return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{head}").ids
    return tok, {
        "code": chat("Write a Python class for an LRU cache with get, put and a max size, "
                     "with type hints and unit tests."),
        "bug": chat(f"Review this C file for bugs and explain what each function does:\n\n{source[:6000]}"),
        "math": chat("A train leaves at 9:40 and arrives at 13:05, stopping twice for 12 minutes. "
                     "It covers 287 km. What is its average speed while moving?", True),
        "prose": chat("Write a short story about a lighthouse keeper who finds a letter."),
        "json": chat("List the planets as JSON with name, radius_km, moons and a one-line note."),
        "shell": chat("Write a bash script that backs up a folder with rsync, keeps seven daily "
                      "copies and logs failures.", True),
    }


def bench(model, draft, build):
    _, cases = prompts(model)
    text = "".join(" ".join(map(str, ids)) + "\n" for ids in cases.values())
    return subprocess.run([f"{build}/qwen35_draft_bench", model, draft, f"{build}/stages.metallib",
                           "2048"], input=text, text=True).returncode


def session(engine, tok, cases, first=None):
    """The replies of one session. The follow-up quotes the first reply."""
    out = {}

    def run(name, ids, tokens=64, **extra):
        r = engine.send(ids=ids, max_tokens=tokens, stops=[EOS], **extra)
        out[name] = r["out"]
        return r

    a, b = cases["bug"], cases["math"]
    reply = run("first", a, reuse=True)["out"]
    follow = a + (first or reply) + [EOS] + tok.encode(
        "\n<|im_start|>user\nNow say in one paragraph what it does.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids
    reused = [run("live reuse", follow, reuse=True)["reused"]]
    run("other conversation", b, reuse=True, sampling=SAMPLING)
    reused.append(run("parked reuse", follow, reuse=True)["reused"])
    paused = run("paused", a, preempt_at=20, turn_max_bytes=1 << 32)
    assert paused.get("paused"), paused
    run("between", b)
    rest = engine.send(ids=[], max_tokens=64, stops=[EOS], resume_turn=True, turn_max_bytes=1 << 32)
    out["resumed"] = rest["out"] if len(rest["out"]) >= len(reply) else paused["out"] + rest["out"]
    long = (a * (CAPACITY // len(a) + 1))[:CAPACITY]  # past the draft's window
    for n in (2, 3, 9, 40):
        run(f"{n} IDs to the end", long[:CAPACITY + 1 - n], n)
    assert out["resumed"] == out["first"], "the resumed reply differs"
    del out["paused"]  # stops at another ID when drafts are accepted in blocks
    return out, reused, len(a)


def state(model, draft, build):
    tok, cases = prompts(model)
    base = {"model": model, "metallib": f"{build}/stages.metallib", "capacity": CAPACITY,
            "park": 4, "park_bytes": 1 << 32}
    want, failed = None, 0
    for label, options in (("plain", {}), ("dflash2 + copies", {"dflash": draft, "copy_gram": 8})):
        engine = Engine(f"{build}/stream_cli", **base, **options)
        got, reused, least = session(engine, tok, cases, want and want["first"])
        engine.close()
        want = want or got
        for name, ids in got.items():
            ok = ids == want[name]
            failed += not ok
            print(f"{'ok' if ok else 'FAILED':6} {label}, {name}: {len(ids)} IDs", flush=True)
        failed += min(reused) < least // 2
        print(f"       {label}: reused {reused} positions", flush=True)
    return failed


if __name__ == "__main__":
    model, draft, build = sys.argv[1:4]
    runs = [globals()[name] for name in sys.argv[4:]] or [bench, state]
    sys.exit(any([run(model, draft, build) for run in runs]))
