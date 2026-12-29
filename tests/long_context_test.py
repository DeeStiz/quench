"""Check a model near the end of a long context, against mlx-lm on the same files.

  quench-build gpu --consumers-paused -- \\
    python3.15 tests/long_context_test.py OUT.json MODEL [MODEL ...]

One conversation answers at --middle positions, just past the first limit of 131,200, and
again at --capacity, so the whole length is read only once. Each prompt is made of this
repository's own docs and source with codes hidden in it, and asks for two: one near the
start and one past the old limit. A separate short prompt shows how far the two engines'
scores are apart before length matters. mlx-lm reads the same prompts and Quench's replies,
so both score the same tokens. It skips the last prompt when that would leave too little of
--limit, after which everything stops. --dry-run builds the prompts, plans the memory and
checks that mlx-lm knows the model, without the GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
MLX_PYTHON = Path.home() / ".local/share/omlx-python315/0.8.5/bin/python"
FACTS = {"Marrow Lighthouse": "48213", "Tilden Observatory": "90576",
         "Harrow Quarry": "31764", "Selby Viaduct": "65028"}
LIMITS = {"QD_READ_LIMIT": "48213", "QD_WRITE_LIMIT": "90576",
          "QD_QUEUE_LIMIT": "31764", "QD_BATCH_LIMIT": "65028"}
ASK = ("\n\nSeveral access codes appear in the notes above. Reply with only the code of the {}, "
       "a comma, and the code of the {}.")
OLD_LIMIT = 131200


def mlx_child(model, dry):
    """mlx-lm's scores for each prompt's reply, in its own process and interpreter."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model
    if dry:
        mx.set_default_device(mx.cpu)
        load_model(Path(model), lazy=True)
        return
    net, _ = load_model(Path(model))
    cache, held, spent = None, [], 0.0
    for line in sys.stdin:
        r = json.loads(line)
        ids, start = r["ids"], time.perf_counter()
        if not held or ids[:len(held)] != held:
            cache, held, spent = make_prompt_cache(net), [], 0.0
        elif time.time() + 1.6 * spent > r["until"]:
            break
        for i in range(len(held), len(ids) - 1, 2048):
            net(mx.array([ids[i:min(i + 2048, len(ids) - 1)]]), cache=cache)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
        rows, feed = [], ids[-1]
        for token in r["out"]:
            row = net(mx.array([[feed]]), cache=cache)[0, -1].astype(mx.float32)
            mx.eval(row)
            rows.append(np.array(row))
            if len(rows) == 1:
                spent += time.perf_counter() - start
            feed = token
        held = ids + r["out"][:-1]
        np.save(r["save"], np.stack(rows))
        print(json.dumps({"first_id_s": spent}), flush=True)


def corpus():
    names = sorted((ROOT / "docs").rglob("*.md")) + sorted((ROOT / "src").glob("*.c"))
    return "".join(f.read_text(errors="replace") for f in names)


def prompt(model, chat_cli, text, length, facts, asked, *, source=False):
    """The longest prompt of at most length IDs, and where each fact ends in it."""
    def render(chars, upto=None):
        parts, at = [], 0
        for name, share in facts:
            cut = text.find("\n", int(chars * share)) + 1
            fact = (f"\n#define {name} {LIMITS[name]}\n" if source else
                    f"The access code of the {name} is {FACTS[name]}.\n")
            parts += [text[at:cut], fact]
            at = cut
            if upto == name:
                return "".join(parts)
        ask = ("\n\nRead the #define lines above. Return the numeric values of {} and {}, "
               "in that order. Reply with only two numbers separated by a comma." if source else ASK)
        return "".join(parts) + text[at:chars] + ask.format(*asked)

    def ids(contents):
        lines = "".join(json.dumps({"messages": [{"role": "user", "content": c}],
                                    "enable_thinking": False}) + "\n" for c in contents)
        done = subprocess.run([chat_cli, model], input=lines, text=True, capture_output=True,
                              check=True)
        return [json.loads(line)["ids"] for line in done.stdout.splitlines()]

    chars, best = int(length * 3), []
    for _ in range(8):
        got = ids([render(chars)])[0]
        if len(best) < len(got) <= length:
            best, size = got, chars
        if length - 64 <= len(got) <= length:
            break
        chars = min(len(text), int(chars * (length - 24) / len(got)))
    assert length - 512 <= len(best) <= length, (len(best), length)
    if source:
        return render(size)
    ends = ids([render(size, name) for name, _ in facts])
    return best, {name: len(i) for (name, _), i in zip(facts, ends)}


def scores(quench, reference, out):
    """How far Quench's scores are from the reference's over one reply."""
    import numpy as np

    def log_softmax(x):
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    width = min(quench.shape[1], reference.shape[1])
    q, r = (log_softmax(x[:, :width].astype(np.float64)) for x in (quench, reference))
    kl = (np.exp(r) * (r - q)).sum(-1)
    chosen = np.arange(len(out)), np.array(out)
    return {"same_first_choice": int((q.argmax(-1) == r.argmax(-1)).sum()), "ids": len(out),
            "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
            "max_logprob_gap": float(np.abs(q[chosen] - r[chosen]).max())}


def plan(build, model, a, prompt_ids):
    done = subprocess.run([build / "quench", "check", model, "--capacity", str(a.capacity),
                           "--plain", "--json", "--kv-cache", a.kv, "--prompt", str(prompt_ids),
                           "--tokens", str(a.tokens)], capture_output=True, text=True)
    if done.returncode > 1:
        raise SystemExit(done.stderr)
    return json.loads(done.stdout)


def check(model, a, text, work, until, mlx_until, use_mlx):
    import numpy as np
    name, build, chat = Path(model).name, a.build, a.build / "chat_cli"
    first, second, third, last = FACTS
    half = len(text) // 2  # the second turn continues with other text
    early = [(first, 0.02), (third, 0.03)]
    short, short_at = prompt(model, chat, text, a.short, [(first, 0.02), (second, 0.95)],
                             (first, second))
    middle, middle_at = prompt(model, chat, text, a.middle, [*early, (second, 0.95)],
                               (first, second))
    size = a.capacity - 2 * a.tokens + 1 - len(middle)
    tail, tail_at = prompt(model, chat, text[half:] + text[:half], size, [(last, 0.95)],
                           (third, last))
    assert middle_at[second] > OLD_LIMIT, middle_at
    tail = tail[1:] if tail[0] == 2 else tail  # Gemma's start of text belongs only at the start
    where = [short_at, middle_at, {third: middle_at[third], last: len(middle) + tail_at[last]}]
    asked = [(first, second), (first, second), (third, last)]
    planned = plan(build, model, a, a.capacity - a.tokens)
    row = {"model": name, "kv": a.kv, "capacity": a.capacity, "planned_bytes": planned["total"],
           "planned_fit": planned["fit"]}
    print(f"{name}: prompts of {len(short)}, {len(middle)} and about "
          f"{len(middle) + a.tokens + len(tail)} IDs, facts end at {where}, plan "
          f"{planned['total'] / 2**30:.2f} GiB, {planned['fit']}", flush=True)
    mlx_cmd = [a.mlx_python, "-I", __file__, "--mlx-child", model]
    if a.dry_run:
        if use_mlx:
            subprocess.run([*mlx_cmd, "--dry-run"], check=True, timeout=120)
        return row

    lines = [{"open": {"model": str(model), "metallib": str(build / "stages.metallib"),
                       "capacity": a.capacity, "chunk": 2048, "kv_cache": a.kv, "plain": True}}]
    prompts, got = [short, middle], []
    with open(work / "stderr", "w+") as err:
        cli = subprocess.Popen([build / "stream_cli"], stdin=subprocess.PIPE, text=True,
                               stdout=subprocess.PIPE, stderr=err)
        stop = threading.Timer(max(1, until - time.time()), cli.kill)
        stop.start()
        try:
            for i in range(3):
                if i == 2:
                    prompts.append(middle + got[1]["out"] + tail)
                lines.append({"ids": prompts[i], "max_tokens": a.tokens, "reuse": i > 0,
                              "measure": True, "dump": str(work / f"{name}-{i}.bin")})
                cli.stdin.write("".join(json.dumps(x) + "\n" for x in lines))
                cli.stdin.flush()
                lines = []
                while line := cli.stdout.readline():
                    x = json.loads(line)
                    if "out" in x or "error" in x:
                        break
                if not line and got:
                    print(f"{name}: stopped at the time limit in prompt {i}", flush=True)
                    row["error"] = "stopped at the time limit"
                    break
                if not line or "error" in x:
                    err.seek(0)
                    raise SystemExit(f"{name}: prompt {i} failed: {line} {err.read()[-2000:]}")
                got.append(x)
                print(f"{name}: {len(prompts[i])} IDs, reused {x.get('reused')}, first ID after "
                      f"{x['first_id_s']:.1f} s", flush=True)
            if "error" not in row:
                cli.stdin.write('{"close": true}\n')
                cli.stdin.close()
                cli.wait(60)
        finally:
            stop.cancel()
            cli.kill()
            cli.wait()
    asks = [{"ids": ids, "out": g["out"], "save": str(work / f"{name}-{i}.npy"),
             "until": mlx_until} for i, (ids, g) in enumerate(zip(prompts, got))]
    times = []
    if use_mlx:
        try:
            mlx = subprocess.run(mlx_cmd, input="".join(json.dumps(x) + "\n" for x in asks),
                                 text=True, capture_output=True,
                                 timeout=max(1, until - time.time()))
            out = mlx.stdout
            if mlx.returncode:
                print(f"{name}: mlx-lm failed: {mlx.stderr[-1500:]}", flush=True)
        except subprocess.TimeoutExpired as stopped:
            out = (stopped.stdout or b"").decode()
            print(f"{name}: mlx-lm stopped at the time limit", flush=True)
        times = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    times += [{}] * (3 - len(times))
    decode = "".join(json.dumps({"parse": g["out"], "reasoning": False}) + "\n" for g in got)
    replies = [json.loads(x) for x in subprocess.run([chat, model], input=decode, text=True,
               capture_output=True, check=True).stdout.splitlines()]
    spent = 0.0
    for i, key in enumerate(("short", "middle", "long")[:len(got)]):
        ids, g, t = prompts[i], got[i], times[i]
        # Inkling-2 reasons even when asked not to, and may name the codes only there.
        said = (replies[i].get("reasoning") or "") + (replies[i]["content"] or "")
        spent = g["first_id_s"] + (spent if g["reused"] else 0.0)
        result = {"prompt_ids": len(ids), "reused": g["reused"], "facts_end": where[i],
                  "reply": said, "found": [FACTS[n] in said for n in asked[i]],
                  "first_id_s": g["first_id_s"], "whole_prompt_s": spent,
                  "decode_ids_s": (len(g["out"]) - 1) / g["decode_s"] if g["decode_s"] else None,
                  "metal_bytes": g["metal_bytes"], "thermal": g["thermal"],
                  "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                  "mlx_whole_prompt_s": t.get("first_id_s")}
        if t:
            bits = np.fromfile(work / f"{name}-{i}.bin", np.uint16)
            quench = (bits.astype(np.uint32) << 16).view(np.float32).reshape(len(g["out"]), -1)
            result |= scores(quench, np.load(asks[i]["save"]), g["out"])
        row[key] = result
        print(json.dumps(result), flush=True)
    print(f"{name}: Metal {got[-1]['metal_bytes'] / 2**30:.3f} GiB, planned "
          f"{row['planned_bytes'] / 2**30:.3f}", flush=True)
    return row


def qualify_kv(a, text, until):
    """Compare cold, greedy server replies, including the IDs hidden by chat parsing."""
    sys.path.insert(0, str(ROOT / "tests"))
    from server_queue_http_test import Server

    model, = a.models
    binary = a.build / "quench-server"
    flags = ["--no-autotune", "--chunk", "2048", "--prefill", "bf16"]

    def plan_mode(mode):
        cmd = [binary, model, *flags, "--capacity", str(a.capacity), "--plan", "--kv-cache", mode]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise SystemExit(result.stderr)
        report = json.loads(result.stdout)
        plan = report["models"][0]
        if not plan.get("kv_profile_key") or plan["kv"] != mode or plan["verdict"] != "fits":
            raise SystemExit(f"{mode} needs a supported Qwen3.5 checkpoint and room for the trial")
        return plan, report["hardware"]["memory"]

    bf16, memory = plan_mode("bf16")
    q8, _ = plan_mode("q8")
    identity = bf16["kv_profile_key"]
    if q8["kv_profile_key"] != identity or q8["total"] >= bf16["total"]:
        raise SystemExit("BF16 and Q8 plans do not match")
    names = list(LIMITS)
    facts = list(zip(names, (0.04, 0.45, 0.62, 0.90)))
    lengths = (2048, a.capacity // 2, a.capacity - 64)
    requests, expected = [], []
    for length, (i, j) in zip(lengths, [(1, 0), (3, 2), (0, 3)]):
        content = prompt(model, a.build / "chat_cli", text, length, facts, (names[i], names[j]),
                         source=True)
        requests.append({"messages": [{"role": "user", "content": content}], "max_tokens": 64,
                         "temperature": 0, "enable_thinking": False})
        expected.append([LIMITS[names[i]], LIMITS[names[j]]])
    print(f"{model.name}: BF16 and Q8 planned, retrieval targets {lengths}", flush=True)
    if a.dry_run:
        return

    trials = [{} for _ in lengths]
    with tempfile.TemporaryDirectory(prefix="quench-kv-") as work:
        for mode in ("bf16", "q8"):
            folder = Path(work) / mode
            with Server(binary, model, *flags, "--kv-cache", mode, "--no-reuse", "--record",
                        folder, token_ms=None, log_dir=work, capacity=a.capacity) as server:
                for trial, request, want in zip(trials, requests, expected):
                    status, _, body, _ = server.post("/v1/chat/completions", request,
                                                     timeout=max(1, until - time.time()))
                    if status != 200:
                        raise SystemExit(f"{mode}: HTTP {status}: {body.get('error')}")
                    choice = body["choices"][0]
                    answer = choice["message"]["content"] or ""
                    ok = choice["finish_reason"] == "stop" and [s.strip() for s in answer.split(",")] == want
                    trial["retrieved"] = trial.get("retrieved", True) and ok
                server.until("recording to finish", lambda q: not q["running"])
            recording, = folder.glob("*.jsonl")
            _, settings, *turns = map(json.loads, recording.read_text().splitlines())
            engine = settings["model"]
            if (engine["kv_cache"], engine["capacity"], engine["chunk"], engine["prefill"]) != (
                    mode, a.capacity, 2048, "bf16"):
                raise SystemExit(f"unexpected {mode} engine settings")
            for trial, row, length in zip(trials, turns, lengths, strict=True):
                turn = row["turn"]
                n = turn["prompt_tokens"]
                if (not length - 512 <= n <= length or turn["reused"] or not turn["output"]
                        or turn["finish"] != "stop"):
                    raise SystemExit(f"invalid {mode} trial at {n} IDs")
                for field in ("prompt_tokens", "prompt_hash"):
                    if trial.setdefault(field, turn[field]) != turn[field]:
                        raise SystemExit("BF16 and Q8 saw different prompts")
                trial[mode] = turn["output"]
            if plan_mode(mode)[0]["kv_profile_key"] != identity:
                raise SystemExit("model or build changed during qualification")
        for t in trials:
            print(f"{t['prompt_tokens']} IDs: retrieved={t['retrieved']} parity={t['bf16'] == t['q8']}")
        if not all(t["retrieved"] and t["bf16"] == t["q8"] for t in trials):
            raise SystemExit("Q8 not qualified; no profile written")
        profile = Path(work) / "profile.json"
        profile.write_text(json.dumps({"key": identity, "trials": trials}) + "\n")
        # Simulate less free memory, not a second allocation, to exercise automatic Q8.
        elsewhere = (memory * 7 / 8 - (bf16["total"] + q8["total"]) / 2 * 8 / 7) / 2**30
        with Server(binary, model, *flags, "--kv-profile", profile, "--record", Path(work) / "auto",
                    token_ms=None, log_dir=work, capacity=a.capacity,
                    QUENCH_OTHER_APPS_GIB=str(elsewhere)) as server:
            meta = server.get("/v1/models")[1]["data"][0]["quench"]
            if meta["kv_cache"] != "q8" or meta["kv_retrieval_tokens"] != trials[-1]["prompt_tokens"]:
                raise SystemExit("catalog disagrees with the qualified Q8 plan")
            status, _, body, _ = server.post("/v1/models/load", {"model": "stub",
                                                                "context_length": a.capacity // 2})
            if status != 400 or "--kv-profile" not in body["error"]["message"]:
                raise SystemExit("profiled server did not reject a context change")
            status, _, body, _ = server.post("/v1/chat/completions", requests[0])
            if status != 200 or body["choices"][0]["finish_reason"] != "stop":
                raise SystemExit("profiled server did not answer")
            server.until("recording to finish", lambda q: not q["running"])
        recording, = (Path(work) / "auto").glob("*.jsonl")
        header, settings, turn = map(json.loads, recording.read_text().splitlines())
        if ("stub=q8" not in header["args"] or "--kv-profile" in header["args"] or
                settings["model"]["kv_cache"] != "q8" or turn["turn"]["output"] != trials[0]["bf16"]):
            raise SystemExit("automatic Q8 did not reproduce the matched control")
        with a.out.open("x") as out:
            out.write(profile.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--capacity", type=int, default=262144)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--short", type=int, default=8192)
    p.add_argument("--kv", choices=("bf16", "nvfp4", "q8", "k8v4"))
    p.add_argument("--qualify-kv", action="store_true", help="write a local Qwen3.5 Q8 profile")
    p.add_argument("--build", type=Path, default=ROOT / "build")
    p.add_argument("--mlx-python", type=Path, default=MLX_PYTHON)
    p.add_argument("--no-mlx", type=int, default=0, metavar="N",
                   help="the last N models only have to find the facts")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--middle", type=int, default=140000)
    p.add_argument("--limit", type=float, default=540, help="seconds for everything")
    p.add_argument("--each", type=float, default=170, help="seconds to keep for a later model")
    a = p.parse_args()
    until, rows, text = time.time() + a.limit, [], corpus()
    if a.qualify_kv:
        if len(a.models) != 1 or a.capacity < 8192 or a.kv or a.tokens != 64 or a.out.exists():
            p.error("--qualify-kv needs one model, capacity >= 8192, default KV/tokens and a new file")
        return qualify_kv(a, text, until)
    a.kv = a.kv or "bf16"
    with tempfile.TemporaryDirectory(prefix="quench-long-") as work:
        for i, model in enumerate(a.models):
            left = len(a.models) - i - 1
            try:
                rows.append(check(model, a, text, Path(work), until, until - left * a.each,
                                  left >= a.no_mlx))
            except (SystemExit, OSError, subprocess.SubprocessError) as error:
                print(f"{model.name}: not finished: {error}", flush=True)
                rows.append({"model": model.name, "error": str(error)})
            a.out.write_text(json.dumps(rows, indent=1) + "\n")
    if any("error" in r for r in rows):
        raise SystemExit("a model did not finish")
    if not a.dry_run and not all(all(r["long"]["found"] + r["middle"]["found"]) for r in rows):
        raise SystemExit("a fact was not found")


if sys.argv[1:2] == ["--mlx-child"]:
    mlx_child(sys.argv[2], "--dry-run" in sys.argv)
elif __name__ == "__main__":
    main()
