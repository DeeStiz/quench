"""Gemma 4 with its draft model against plain decoding, on the GPU.

  python tests/gemma4_draft_test.py BUILD_DIR WORK_DIR [--dry-run] [--seconds N] ITEM...

ITEM is one of
  bench:MODEL:DRAFT[:TOKENS[:PROMPTS]]  step times and decode speed (tests/gemma4_draft_bench.c),
                                        then the draft's logits against FP32 on the CPU
  state:MODEL:DRAFT     reused, parked and paused conversations, a cache that
                        wraps, and replies that end on the last position
  server:MODEL:DRAFT    the same replies from quench-server with and without the draft,
                        one of them about a picture if the model reads any
  same:MODEL:BUILD_DIR  without a draft, the IDs and speed of another build
A checked token runs the arithmetic of a one-row step, so each reply with drafts must
have the IDs of the plain one. No item starts after N seconds (default 480).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import gemma4_images_test as images
from lfm3_state_test import Engine

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path.home() / "models"
STOPS = [1, 106, 50]
CAPACITY = 4096
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "presence": 0.0, "seed": 7}
PORT = 8791


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODELS / "gemma-4-e2b-it-4bit/tokenizer.json"))  # all sizes share it


def prompts():
    tok = tokenizer()
    source = (ROOT / "src/scratch_pool.c").read_text()

    def chat(text, think=False):
        head = "<|turn>system\n<|think|>\n<turn|>\n" if think else ""
        return tok.encode(f"<bos>{head}<|turn>user\n{text}<turn|>\n<|turn>model\n",
                          add_special_tokens=False).ids
    return tok, {
        "review": chat(f"Review this C file for bugs and explain what each function does:\n\n{source[:6000]}"),
        "code": chat("Write a Python class for an LRU cache with get, put and a max size, "
                     "with type hints and unit tests."),
        "prose": chat("Write a short story about a lighthouse keeper who finds a letter."),
        "math": chat("A train leaves at 9:40 and arrives at 13:05, stopping twice for 12 minutes. "
                     "It covers 287 km. What is its average speed while moving?", True),
        "json": chat("List the planets as JSON with name, radius_km, moons and a one-line note."),
    }


def bench(a, model, draft, tokens="160", count="5"):
    _, cases = prompts()
    text = "".join(" ".join(map(str, ids)) + "\n" for ids in list(cases.values())[:int(count)])
    dump = a.work / f"{Path(model).name}.dump"
    if a.dry_run:
        return 0
    command = [f"{a.build}/gemma4_draft_bench", model, draft, f"{a.build}/stages.metallib", tokens, dump]
    status = subprocess.run(command, input=text, text=True, timeout=a.left()).returncode
    a.after.append([sys.executable, "-I", ROOT / "tests/gemma4_draft_reference.py", dump, draft_file(draft)])
    return status


def draft_file(folder):
    files = sorted(Path(folder).glob("mtp-*.gguf"))
    return files[0] if files else folder


def session(engine, tok, cases, first=None):
    """The replies of one session. The follow-up quotes the first reply."""
    out = {}

    def run(name, ids, tokens=64, **extra):
        r = engine.send(ids=ids, max_tokens=tokens, stops=STOPS, **extra)
        out[name] = r["out"]
        return r

    a, b = cases["review"], cases["code"]
    reply = run("first", a, reuse=True)["out"]
    reused = [run("same prompt", a, reuse=True)["reused"]]
    follow = a + (first or reply) + tok.encode(
        "<turn|>\n<|turn>user\nNow say in one paragraph what it does.<turn|>\n<|turn>model\n",
        add_special_tokens=False).ids
    reused.append(run("live reuse", follow, reuse=True)["reused"])
    run("other conversation", b, reuse=True, sampling=SAMPLING)
    reused.append(run("parked reuse", follow, reuse=True)["reused"])
    paused = run("paused", a, preempt_at=20, turn_max_bytes=1 << 32)
    assert paused.get("paused"), paused
    run("between", b)
    rest = engine.send(ids=[], max_tokens=64, stops=STOPS, resume_turn=True, turn_max_bytes=1 << 32)
    out["resumed"] = rest["out"] if len(rest["out"]) >= len(reply) else paused["out"] + rest["out"]
    long = (a * (CAPACITY // len(a) + 1))[:CAPACITY]  # past the window and its ring
    for n in (2, 3, 9, 40):
        run(f"{n} IDs to the end", long[:CAPACITY + 1 - n], n)
    run("a long reply past the ring", long[:1100], 320, sampling=SAMPLING)
    assert out["resumed"] == out["first"], "the resumed reply differs"
    del out["paused"]  # stops at another ID when drafts are accepted in blocks
    return out, reused, len(a)


def state(a, model, draft):
    tok, cases = prompts()
    if a.dry_run:
        return 0
    base = {"model": model, "metallib": f"{a.build}/stages.metallib", "capacity": CAPACITY,
            "chunk": 256, "park": 4, "park_bytes": 1 << 32}
    want, failed = None, 0
    for label, options in (("plain", {"plain": True}), ("drafts and copies", {"dflash": draft, "copy_gram": 8}),
                           ("drafts of 3", {"dflash": draft, "dflash_max_rows": 4, "copy_gram": 0})):
        engine = Engine(f"{a.build}/stream_cli", **base, **options)
        got, reused, least = session(engine, tok, cases, want and want["first"])
        engine.close()
        want = want or got
        wrong = [name for name, ids in got.items() if ids != want[name]]
        for name in wrong:
            at = next((i for i, (x, y) in enumerate(zip(got[name], want[name])) if x != y), "the end")
            print(f"       {name}: {len(got[name])} IDs, {len(want[name])} plain ones, apart from {at}")
        failed += len(wrong) + (min(reused) < least // 2)
        print(f"{'FAILED' if wrong else 'ok':6} {label}: {len(got)} replies, {sum(map(len, got.values()))} IDs, "
              f"reused {reused} positions{', different: ' + ', '.join(wrong) if wrong else ''}", flush=True)
    return failed


def ask(path, body=None):
    request = Request(f"http://127.0.0.1:{PORT}/v1/{path}", body and json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as r:
        return json.load(r)


def server(a, model, draft):
    if a.dry_run:
        return 0
    replies = []
    for options in ([], ["--dflash", draft]):
        log = open(a.work / f"server-{len(replies)}.log", "w")
        process = subprocess.Popen([f"{a.build}/quench-server", model, "--port", str(PORT), *options],
                                   stdout=log, stderr=log)
        try:
            for _ in range(240):
                try:
                    info = ask("models")["data"][0]["quench"]
                    break
                except OSError:
                    assert process.poll() is None, "quench-server ended"
                    time.sleep(0.25)
            turns, texts, seconds = [], [], time.time()
            for text in ("Write a Python function that merges two sorted lists.",
                         "Now write three unit tests for it."):
                turns.append({"role": "user", "content": text})
                r = ask("chat/completions", {"messages": turns, "max_tokens": 200, "temperature": 0})
                texts.append(r["choices"][0]["message"]["content"])
                turns.append({"role": "assistant", "content": texts[-1]})
            r = ask("chat/completions", {"messages": turns[:1], "max_tokens": 120, "seed": 5, "temperature": 0.8})
            texts.append(r["choices"][0]["message"]["content"])
            if "image_input" in info["capabilities"]:
                about = images.user(images.picture(images.shapes()),
                                    "Describe this picture, then write a Python function that draws it.")
                r = ask("chat/completions", {"messages": [about], "max_tokens": 200, "temperature": 0})
                texts.append(r["choices"][0]["message"]["content"])
            print(f"       server {options and 'with the draft' or 'without'}: draft_mode {info.get('draft_mode')}, "
                  f"capabilities {info['capabilities']}, {len(texts)} replies in {time.time() - seconds:.2f} s", flush=True)
            replies.append((info.get("draft_mode"), texts))
        finally:
            process.terminate()
            process.wait(30)
    ok = replies[0][1] == replies[1][1] and all(replies[0][1]) and [m for m, _ in replies] == ["copy", "mtp"]
    print(f"{'ok' if ok else 'FAILED':6} server replies", flush=True)
    return not ok


def same(a, model, other):
    _, cases = prompts()
    if a.dry_run:
        return not Path(other, "quench-generate").is_file()
    ids, speeds = [], {a.build: [], other: []}
    for build in (a.build, other, other, a.build):
        out = subprocess.run([f"{build}/quench-generate", model, "--tokens", "128", "--ids-stdin", "--metallib",
                              f"{build}/stages.metallib"], input=json.dumps(cases["review"]),
                             capture_output=True, text=True)
        assert not out.returncode, out.stderr
        r = json.loads(out.stdout.strip().splitlines()[-1])
        ids.append(r["generated_ids"])
        speeds[build].append((round(r["decode_tokens_s"], 1), r["scratch_bytes"]))
    ok = all(i == ids[0] for i in ids)
    print(f"{'ok' if ok else 'FAILED':6} without a draft: this build {speeds[a.build]}, the other {speeds[other]} "
          f"(tok/s, scratch), {'same' if ok else 'DIFFERENT'} IDs", flush=True)
    return not ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("build")
    p.add_argument("work", type=Path)
    p.add_argument("items", nargs="+")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--seconds", type=float, default=480)
    a = p.parse_args()
    a.after, failed, start = [], 0, time.time()
    a.left = lambda: a.seconds + 100 - (time.time() - start)
    a.work.mkdir(parents=True, exist_ok=True)
    needed = ["gemma4_draft_bench", "stream_cli", "quench-server", "quench-generate", "stages.metallib"]
    for item in a.items:
        kind, *args = item.split(":")
        needed += args[:2] if kind != "same" else args
        if time.time() - start > a.seconds:
            print(f"SKIPPED {item}", flush=True)
            failed += 1
            continue
        print(f"== {item} ({time.time() - start:.0f} s)", flush=True)
        try:
            failed += globals()[kind](a, *args) != 0
        except (Exception, SystemExit) as error:  # the other items still have their window
            failed += 1
            print(f"FAILED {item}: {error!r}", flush=True)
    if a.dry_run:
        missing = [n for n in needed if not Path(a.build, n).exists()]  # an absolute path stays one
        print("missing:" if missing else "nothing is missing", *missing)
        return len(missing)
    print(f"GPU work took {time.time() - start:.0f} s", flush=True)
    (a.work / "after.json").write_text(json.dumps([[str(x) for x in c] for c in a.after]))
    return failed


if __name__ == "__main__":
    sys.exit(main())
