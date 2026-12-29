"""Inkling-2's DSpark drafts from GGUF and its image input, on the GPU.

  python tests/inkling2_gpu_test.py MLX_MODEL GGUF_MODEL [--baseline QUENCH_GENERATE] [--dry]
      [--only drafts,reuse,baseline,memory,encoder,server] [--limit SECONDS]

Needs an exclusive GPU window (docs/benchmarks.md), numpy and Pillow. One run of about
six minutes checks that

- the GGUF model gives the same greedy IDs with DSpark, with copies alone and without
  drafts, and how fast each is;
- they stay the same after reuse, a cancelled reply, parking and a paused turn;
- the MLX model gives the IDs and draft counts of an earlier build (--baseline);
- the encoder gives the same features on the GPU as on the CPU;
- a server describes images with both files, the GGUF model found through --models-dir,
  and text conversations survive them.

--dry does everything that needs no GPU: files, prompts, images and expected counts.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import urllib.request

import numpy as np

from inkling2_vision_oracle import CASES, drawing
from server_test import post, stream

ROOT = Path(__file__).resolve().parents[1]
PORT = 18431
TOKENS = 320
failures = []
processes = []


def check(name, ok, detail=""):
    print("ok  " if ok else "FAIL", name, detail, flush=True)
    if not ok:
        failures.append(name)


def render(model, conversations, effort="none"):
    lines = "".join(json.dumps({"messages": m, "reasoning_effort": effort}) + "\n"
                    for m in conversations)
    out = subprocess.run([ROOT / "build/chat_cli", model], input=lines, text=True, check=True,
                         capture_output=True).stdout
    return [json.loads(line)["ids"] for line in out.splitlines()]


def user(text):
    return [{"role": "user", "content": text}]


def prompts(model):
    code = (ROOT / "src/scratch_pool.c").read_text()[:5000]
    plain = render(model, [
        user("Explain in four paragraphs how a refrigerator moves heat from cold to warm."),
        user(f"```c\n{code}\n```\nRepeat this file, but rename every variable `i` to `index`.")])
    return {"prose": plain[0], "code": plain[1],
            "thinking": render(model, [user("A train leaves at 14:35 and arrives at 18:10, with "
                                            "two stops of 12 minutes. How long does it move?")],
                               "medium")[0]}


class Engine:
    def __init__(self, model, **options):
        self.p = subprocess.Popen([ROOT / "build/stream_cli"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        processes.append(self.p)
        assert self.send({"open": {"model": str(model), "capacity": 8192, "chunk": 1024,
                                   "metallib": str(ROOT / "build/stages.metallib"),
                                   **options}})["opened"]

    def send(self, command):
        self.p.stdin.write(json.dumps(command) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def run(self, ids, tokens, **options):
        r = self.send({"ids": ids, "max_tokens": tokens, **options})
        assert "error" not in r, r
        return r

    def close(self):
        self.send({"close": True})
        self.p.stdin.close()
        self.p.wait()


MODES = {"dspark": {}, "copies": {"no_dspark": True}, "plain": {"plain": True}}


def compare(judge, name, prompt, got, want, detail="", exact=False):
    """Steps of other widths round differently, so greedy replies may part where two IDs
    score nearly the same. judge, an engine without drafts, scores both there."""
    ok = got == want
    if not ok:
        at = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), None)
        detail += f"; parts at {at} of {len(want)}"
        if at is not None and not exact:
            row = judge.run(prompt + want[:at], 1, logits=True)["logits"]
            row = np.frombuffer(bytes.fromhex(row), ">u2").astype(np.uint32) << 16
            row = row.view(np.float32)
            a, b, best = row[got[at]], row[want[at]], row.max()
            ok = best - min(a, b) <= .5
            detail += f", where the scores are {a:.3f} and {b:.3f}, best {best:.3f}"
    check(name, ok, detail)


def drafts(model, texts):
    got = {}
    for mode in (*MODES, *reversed(MODES)):  # each mode early and late
        e = Engine(model, **MODES[mode])
        for name, ids in texts.items():
            got.setdefault((name, mode), []).append(e.run(ids, TOKENS, measure=True))
        e.close()
    judge = Engine(model, plain=True)
    for name in texts:
        want = got[name, "plain"][0]["out"]
        for mode in MODES:
            runs = got[name, mode]
            speeds = [(r["generated"] - 1) / r["decode_s"] for r in runs]
            check(f"{name}, {mode}, twice", runs[0]["out"] == runs[1]["out"])
            compare(judge, f"{name}, {mode}", texts[name], runs[0]["out"], want,
                    f"{speeds[0]:.1f} and {speeds[1]:.1f} tokens/s, drafts accepted "
                    f"{runs[0]['accepted']} of {runs[0]['proposed']}")
    judge.close()


def reuse(model, texts):
    """Kept state is the same wherever it was kept, and a reply that starts from it is the
    one of a fresh engine, up to ties."""
    filler = render(model, [user((ROOT / "docs/adding-a-model.md").read_text()[:9000] +
                                 "\nSummarise this in three sentences.")])[0]
    more = texts["prose"]
    assert len(filler) > 1200
    e = Engine(model, park=4, park_bytes=4 << 30)
    first = e.run(filler, 96, reuse=True)
    longer = filler + first["out"][:-1] + more
    live = e.run(longer, 96, reuse=True)
    again = e.run(filler, 96, reuse=True)
    cut = e.run(longer, 96, reuse=True, stop_after=7)
    after = e.run(longer, 96, reuse=True)
    other = e.run(texts["code"], 96, reuse=True)
    back = e.run(longer + after["out"][:-1] + more, 96, reuse=True)
    paused = e.run(texts["prose"], 160, preempt_at=30)
    between = e.run(texts["thinking"], 64)
    resumed = e.run(texts["prose"], 160, resume_turn=True)
    e.close()
    # The same conversation, parked before it goes on.
    e = Engine(model, park=4, park_bytes=4 << 30)
    once = e.run(filler, 96, reuse=True)
    e.run(texts["code"], 96, reuse=True)
    parked = e.run(longer, 96, reuse=True)
    e.close()
    fresh = Engine(model)
    want_first = fresh.run(filler, 96)
    want_longer = fresh.run(longer, 96)
    tail = longer + after["out"][:-1] + more
    want_back = fresh.run(tail, 96)
    want_other = fresh.run(texts["code"], 96)
    want_paused = fresh.run(texts["prose"], 160)
    want_between = fresh.run(texts["thinking"], 64)
    fresh.close()
    judge = Engine(model, plain=True)

    def same(name, prompt, got, want, reused, exact=False):
        counts = [(r["accepted"], r["proposed"]) for r in (got, want)]
        check(f"{name}: reused {got['reused']}", (got["reused"] > 0) == reused)
        compare(judge, name, prompt, got["out"], want["out"], "drafts %d/%d, expected %d/%d"
                % (*counts[0], *counts[1]), exact)
        if exact:
            check(f"{name}: draft counts", counts[0] == counts[1])
    same("fresh prompt", filler, first, want_first, False, True)
    same("live conversation", longer, live, want_longer, True)
    same("prompt again", filler, again, first, True, True)
    same("the prompt once more", filler, once, first, False, True)
    same("parked as live", longer, parked, live, True, True)
    check("parked as live: reused", parked["reused"] == live["reused"])
    check("cancelled reply", cut["out"] == after["out"][:len(cut["out"])])
    same("exact prompt after live", longer, after, live, True, True)
    same("another conversation", texts["code"], other, want_other, False, True)
    same("parked conversation", tail, back, want_back, True)
    joined = paused["out"] + resumed["out"]
    whole = resumed["out"] if len(resumed["out"]) >= 160 else joined
    check("paused turn", 30 <= len(paused["out"]) < 160 and whole[:160] == want_paused["out"],
          f"paused at {len(paused['out'])}, then {len(resumed['out'])}")
    check("the turn between", between["out"] == want_between["out"])
    judge.close()


def against(baseline, model, texts):
    """The same IDs and draft counts as an earlier build."""
    for name in ("prose", "code"):
        for mode in ([], ["--no-dspark"]):
            results = []
            for binary in (baseline, ROOT / "build/quench-generate"):
                out = subprocess.run([binary, model, "--ids-stdin", "--tokens", str(TOKENS), *mode],
                                     input=json.dumps(texts[name]), text=True, check=True,
                                     capture_output=True).stdout
                results.append(json.loads(out.splitlines()[-1]))
            old, new = results
            keys = [k for k in old if k in new and not isinstance(old[k], float)
                    and any(w in k for w in ("id", "mtp", "copy", "draft", "accept", "propos"))
                    and not k.endswith("_s")]
            assert keys
            check(f"MLX {name} {' '.join(mode) or 'dspark'} as before",
                  all(old[k] == new[k] for k in keys),
                  "same " + ", ".join(k for k in keys if old[k] == new[k]))


def memory(model, texts):
    plan = json.loads(subprocess.run(
        [ROOT / "build/quench", "check", model, "--capacity", "8192", "--chunk", "1024", "--json"],
        check=True, capture_output=True, text=True).stdout)
    plan = plan["total"] - plan["media"]  # this prompt has no picture
    e = Engine(model)
    used = e.run(texts["code"], 32, measure=True)["metal_bytes"]
    e.close()
    check("the memory plan", abs(used / plan - 1) < .01,
          f"{plan / 2**30:.3f} GiB planned, {used / 2**30:.3f} measured")


def png(image):
    out = io.BytesIO()
    image.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def encoder(model, folder):
    for name in ("wide", "tall", "large"):
        url = Path(folder) / "url.json"
        url.write_text(json.dumps([png(CASES[name])]))
        rows, times = [], []
        for backend in ("metal", "cpu"):
            out = Path(folder) / backend
            printed = subprocess.run([ROOT / "build/lfm3_vision_cli", model, "url", url, out,
                                      Path(folder) / "pixels", backend], check=True, text=True,
                                     capture_output=True).stdout.splitlines()
            bits = np.fromfile(out, np.uint16).astype(np.uint32) << 16
            rows.append(bits.view(np.float32))
            times.append(printed[-1])
        off = np.linalg.norm(rows[0] - rows[1]) / np.linalg.norm(rows[1])
        check(f"encoder, {name}, {Path(model).name}", off < .005,
              f"{printed[0]} tokens, GPU {times[0]}, CPU {times[1]}, differ by {off:.5f}")


def ask(image, text):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(image)}},
                                         {"type": "text", "text": text}]}]


QUESTION = "Describe this drawing in two sentences. Which number is written on it?"


def conversation(texts_from):
    page = (ROOT / "docs/adding-a-model.md").read_text()[:9000]
    return user(f"{page}\nRemember the code word 'heron'. Name one step from this page.")


def expected_tokens(model, image, text):
    ids = render(model, [ask(image, text)])[0]
    assert ids.count(200054) == 1
    return len(ids) - 1 + -(-image.width // 40) * -(-image.height // 40)


class Server:
    def __init__(self, *arguments):
        self.log = open(ROOT / "build/scratch/inkling2-server.log", "ab")
        self.p = subprocess.Popen([ROOT / "build/quench-server", *map(str, arguments), "--port",
                                   str(PORT), "--park", "4"], stdout=self.log, stderr=self.log)
        processes.append(self.p)
        self.base = f"http://127.0.0.1:{PORT}/v1"
        for _ in range(240):
            if self.p.poll() is not None:
                raise SystemExit("the server stopped: build/scratch/inkling2-server.log")
            try:
                urllib.request.urlopen(self.base + "/models", timeout=2).read()
                return
            except OSError:
                time.sleep(.5)
        raise SystemExit("the server did not start")

    def ask(self, model, messages, tokens=600):  # it reasons before it answers
        status, body = post(self.base, {"model": model, "messages": messages, "temperature": 0,
                                        "reasoning_effort": "none", "max_tokens": tokens})
        assert status == 200, body[:400]
        reply = json.loads(body)
        usage = reply["usage"]
        return (reply["choices"][0]["message"]["content"] or "", usage["prompt_tokens"],
                usage["prompt_tokens_details"]["cached_tokens"])

    def close(self):
        self.p.terminate()
        self.p.wait(60)
        self.log.close()


def found(gguf, folder):
    """Options that let the server find the GGUF model, with its companions, in a folder."""
    root = Path(folder).resolve() / "found"
    if not root.exists():
        root.mkdir()
        subprocess.run(["cp", "-Rc", gguf, root / "gguf"], check=True)  # an APFS clone, no copy
    return "--models-dir", root


def server(mlx, gguf, folder):
    names = {"mlx": mlx, "gguf": gguf}
    replies, talk = {}, conversation(None)
    s = Server(mlx, "--model-name", "mlx", *found(gguf, folder))
    try:
        listed = {m["id"]: m["quench"]["capabilities"] for m in
                  json.loads(urllib.request.urlopen(s.base + "/models").read())["data"]}
        for name, model in names.items():
            check(f"{name}: the model list", {"image_input", "dspark"} <= set(listed[name]))
            for case in ("square", "wide", "tall", "clear"):
                text, count, cached = s.ask(name, ask(CASES[case], QUESTION))
                replies[name, case] = text
                want = expected_tokens(model, CASES[case], QUESTION)
                seen = "47" in text or case in ("tall", "clear") and "house" in text.lower()
                check(f"{name}: {case} image", seen and count == want and not cached,
                      f"{count} tokens, {want} expected: {text!r}")
            # The same IDs and other pixels.
            twin = drawing(320, 320)
            twin.paste((20, 20, 20), (0, 0, 320, 320))
            text, _, cached = s.ask(name, ask(twin, QUESTION))
            check(f"{name}: another image of that size", "47" not in text and not cached, repr(text))
            first, _, _ = s.ask(name, talk)
            follow = talk + [{"role": "assistant", "content": first}] + user("What is the code word?")
            straight, count, cached = s.ask(name, follow)
            check(f"{name}: a conversation goes on", cached > 1024 and "heron" in straight.lower(),
                  f"{cached} of {count} cached: {straight!r}")
            again, _, cached = s.ask(name, ask(CASES["square"], QUESTION))
            check(f"{name}: the first image again", again == replies[name, "square"] and not cached)
            resumed, _, cached = s.ask(name, follow)
            check(f"{name}: the conversation after an image", cached > 1024 and resumed == straight,
                  f"{cached} cached")
            history = ask(CASES["square"], QUESTION) + [{"role": "assistant", "content": again}]
            text, _, _ = s.ask(name, history + user("What colour is the house? One word."))
            check(f"{name}: a question about an earlier image", "red" in text.lower(), repr(text))
            two = ask(CASES["square"], "")
            two[0]["content"][1:] = ask(twin, "Which of the two images is all black, the first or "
                                              "the second? One word.")[0]["content"]
            text, _, _ = s.ask(name, two)
            check(f"{name}: two images", "second" in text.lower(), repr(text))
            reply = stream(s.base, {"model": name, "messages": ask(CASES["large"], QUESTION),
                                    "temperature": 0, "reasoning_effort": "none", "max_tokens": 600})
            check(f"{name}: a large image, streamed", "47" in reply[1],
                  f"{reply[4]['prompt_tokens']} tokens, first text after {reply[5]:.2f} s")
    finally:
        s.close()
    s = Server(gguf, "--model-name", "gguf", "--no-dspark")
    try:
        listed = json.loads(urllib.request.urlopen(s.base + "/models").read())["data"][0]
        check("--no-dspark: the model list", "dspark" not in listed["quench"]["capabilities"])
        for case in ("square", "wide", "tall"):
            text, _, _ = s.ask("gguf", ask(CASES[case], QUESTION))
            with_drafts = replies["gguf", case]
            at = next((i for i, (a, b) in enumerate(zip(text, with_drafts)) if a != b), None)
            check(f"gguf: {case} image without DSpark", "47" in text or case == "tall",
                  "the same reply" if text == with_drafts else f"parts at character {at}: {text!r}")
    finally:
        s.close()


class OutOfTime(BaseException):
    """Not an Exception, so that no stage goes on."""


def out_of_time(*_):
    raise OutOfTime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mlx"), parser.add_argument("gguf")
    parser.add_argument("--baseline"), parser.add_argument("--dry", action="store_true")
    parser.add_argument("--only")
    parser.add_argument("--limit", type=int, default=600, help="seconds until it stops itself")
    a = parser.parse_args()
    texts = prompts(a.gguf)
    assert texts == prompts(a.mlx), "the two files render prompts differently"
    print({k: len(v) for k, v in texts.items()}, "prompt tokens")
    for name in ("build/stream_cli", "build/stages.metallib", "build/quench-generate",
                 "build/quench-server", "build/lfm3_vision_cli"):
        assert (ROOT / name).exists(), name
    for stop in (signal.SIGALRM, signal.SIGTERM):
        signal.signal(stop, out_of_time)
    signal.alarm(a.limit)
    if a.dry:
        for case in ("square", "wide", "tall", "clear"):
            print(case, [expected_tokens(m, CASES[case], QUESTION) for m in (a.mlx, a.gguf)])
        print(len(render(a.gguf, [conversation(None)])[0]), "tokens in the conversation")
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
            plan = subprocess.run([ROOT / "build/quench-server", a.mlx, *found(a.gguf, folder), "--plan"],
                                  check=True, capture_output=True, text=True).stdout
        for m in json.loads(plan)["models"]:
            assert m["media"] and m["drafts"] == "dspark+copy" and m["action"] == "load", m
            print(m["id"], m["role"], m["drafts"], f"{m['total'] / 2**30:.2f} GiB")
        return
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
        stages = [("drafts", lambda: drafts(a.gguf, texts)), ("reuse", lambda: reuse(a.gguf, texts)),
                  ("baseline", lambda: a.baseline and against(a.baseline, a.mlx, texts)),
                  ("memory", lambda: memory(a.gguf, texts)),
                  ("encoder", lambda: [encoder(m, folder) for m in (a.mlx, a.gguf)]),
                  ("server", lambda: server(a.mlx, a.gguf, folder))]
        for name, stage in stages:
            if a.only and name not in a.only.split(","):
                continue
            start = time.monotonic()
            try:
                stage()
            except Exception as e:  # the others still say something
                check(name, False, repr(e))
            print(f"-- {name}: {time.monotonic() - start:.0f} s", flush=True)
    raise SystemExit(f"{len(failures)} failed: {failures}" if failures else 0)


if __name__ == "__main__":
    try:
        main()
    except OutOfTime:
        raise SystemExit("stopped at the time limit or by a signal")
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
