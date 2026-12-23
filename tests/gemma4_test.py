"""Isolated native, MLX-LM and HTTP checks for Gemma 4 Unified. Run from repo root."""
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
from tokenizers import Tokenizer


if os.environ.get("QUENCH_SLOT") != "exclusive":
    sys.exit("requires quench-build gpu --consumers-paused in a drained window")
model = Path(sys.argv[1]).resolve()
model_cfg = json.loads((model / "config.json").read_text())
is_unified = model_cfg.get("model_type") == "gemma4_unified"
stops = [1, 106, 50]
question = "What is 2+2? Reply with only the number."
tok = Tokenizer.from_file(str(model / "tokenizer.json"))


def prompt(text):
    return tok.encode("<bos><|turn>user\n" + text +
                      "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
                      add_special_tokens=False).ids


cases = [prompt(question), prompt("What is the capital of France? Just the city name."),
         prompt("Copy these words exactly: red green blue orange pink yellow"),
         prompt(" oak" * 1160 + "\n" + question)]


def reference(output):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from importlib.metadata import version
    print("reference", version("mlx-lm"), mx.__version__, flush=True)
    net, _ = load_model(model)
    rows = {}
    for i, ids in enumerate(cases):
        cache = net.make_cache()
        x = mx.array([ids])
        out = []
        for j in range(8):
            logits = net(x, cache=cache)[0, -1]
            if not j:
                rows[str(i)] = np.array(logits.astype(mx.float32))
            token = mx.argmax(logits).item()
            out.append(token)
            if token in stops:
                break
            x = mx.array([[token]])
        rows[f"ids{i}"] = out
        print("MLX", len(ids), out, tok.decode(out), flush=True)
    np.savez(output, **rows)


def native():
    opts = dict(model=str(model), metallib="build/stages.metallib", capacity=1536, chunk=128)
    req = dict(ids=cases[0], max_tokens=8, stops=stops)
    commands = [dict(open=dict(opts, kv_cache="nvfp4")), dict(open=opts)]
    for ids in cases:
        commands.extend([dict(req, ids=ids, max_tokens=1, logits=True),
                         dict(req, ids=ids)])
    sample = dict(req, sampling=dict(temperature=1, top_p=.95, top_k=64, seed=17))
    commands += [dict(req, ids=cases[-1], splits=[1023, 1025, 1129]),
                 dict(req, fixed=True, max_tokens=32), dict(req, stop_after=1),
                 dict(req, ids=[262144]), dict(req, max_tokens=1536),
                 sample, sample, dict(req, reuse=True),
                 dict(req, sampling=dict(temperature=1, top_p=1, top_k=1)), dict(close=True)]
    proc = sp.run(["build/stream_cli"], input="".join(json.dumps(c) + "\n" for c in commands),
                  text=True, stdout=sp.PIPE, timeout=180, check=True)
    results = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(results) == len(commands) and [r["opened"] for r in results[:2]] == [False, True], results[:2]
    rows, predictions = [], []
    for i, ids in enumerate(cases):
        first, full = results[2+i*2:4+i*2]
        assert "error" not in first, first
        print("native", len(ids), full, tok.decode(full.get("out", [])), flush=True)
        assert first["out"] == full["out"][:1]
        predictions.append(full["out"])
        words = np.frombuffer(bytes.fromhex(first["logits"]), dtype=">u2")
        rows.append((words.astype(np.uint32) << 16).view(np.float32))
    split, fixed, cancel, invalid, capacity, a, b, retry, top, closed = results[-10:]
    assert split["out"] == predictions[-1], split
    assert len(predictions[2]) >= 6, predictions[2]
    assert len(fixed["out"]) == 32 and fixed["out"][:len(predictions[0])] == predictions[0]
    assert cancel["out"] == predictions[0][:1]
    assert "error" in invalid and "error" in capacity
    assert a["out"] == b["out"] and top["out"] == retry["out"] == predictions[0]
    assert retry["reused"] == retry["proposed"] == 0 and closed["closed"]
    cli = json.loads(sp.check_output(
        ["build/quench-generate", str(model), "--tokens", "32", "--ids", *map(str, cases[0])],
        timeout=45))
    assert cli["mtp_depth"] == 0 and cli["generated_ids"] == fixed["out"]
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        config = json.loads((model / "config.json").read_text())
        config["text_config"]["sliding_window"] = 4096
        (Path(tmp) / "config.json").write_text(json.dumps(config))
        bad = sp.run(["build/quench-generate", tmp, "--ids", "2"], capture_output=True,
                     text=True, timeout=10)
        want_err = f"expected Gemma 4{' Unified' if is_unified else ''} text settings"
        assert bad.returncode and want_err in bad.stderr, bad
    return rows, predictions


def media_tools(request, caps):
    import base64
    import hashlib

    def data(filename, digest):
        raw = Path("build", filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        return base64.b64encode(raw).decode()

    cases = []
    if "image_input" in caps:
        dog = data("dog.jpg", "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a")
        cases.append((dict(type="image_url", image_url=dict(url="data:image/jpeg;base64,"+dog)),
                      "What animal is in this photo? Use one word.", ("dog", "samoyed", "canine")))
    if "audio_input" in caps:
        speech = data("jfk.wav", "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e")
        cases.append((dict(type="input_audio", input_audio=dict(data=speech, format="wav")),
                      "Transcribe the following English speech verbatim. Output only the transcript on one line, with no commentary.",
                      ("ask not what your country can do for you",)))
    if "video_input" in caps:
        movie = data("flower.mp4", "0cd83d944a6ca7822b4a8306cecc60a36e859b041f6702c6a1ad9ead78924451")
        cases.append((dict(type="video_url", video_url=dict(url="data:video/mp4;base64,"+movie)),
                      "What is the main subject of this video? Answer in one short sentence.", ("flower", "bloom", "bee")))
    failed = []
    for part, text, keys in cases:
        try:
            parts = [part, dict(type="text", text=text)]
            if part["type"] == "input_audio":
                parts.reverse()
            with request(messages=[dict(role="user", content=parts)],
                         max_tokens=96) as response:
                r = json.load(response)
        except HTTPError as err:
            print(part["type"],err.code,err.read()[:200],flush=True)
            failed.append(part["type"])
            continue
        answer = r["choices"][0]["message"]["content"] or ""
        print(part["type"], r["usage"]["prompt_tokens"], answer, flush=True)
        words = " ".join(answer.lower().replace(",", " ").replace("\n"," ").split())
        if not any(key in words for key in keys):
            failed.append(part["type"])
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    tools = [dict(type="function", function=dict(name="get_weather",
             description="Get the current weather in a city",
             parameters=dict(type="object",properties=dict(city=dict(type="string")),required=["city"])))]
    messages = [dict(role="user", content="Use get_weather to check the weather in Paris.")]
    with request(messages=messages, tools=tools, max_tokens=64) as response:
        r = json.load(response)
    print("call",r,flush=True)
    message = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    call, = message["tool_calls"]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city":"Paris"}
    with request(messages=messages,tools=tools,max_tokens=64,stream=True) as response:
        chunks = [json.loads(line[6:])["choices"][0] for line in response
                  if line.startswith(b"data: {")]
    assert chunks[-1]["finish_reason"] == "tool_calls"
    parts = [tc for ch in chunks for tc in ch["delta"].get("tool_calls",[])]
    assert parts[0]["function"] == call["function"],parts
    messages.extend([message, dict(role="tool",tool_call_id=call["id"],content="Sunny, 23 degrees Celsius.")])
    with request(messages=messages,tools=tools,max_tokens=56) as response:
        r = json.load(response)
    print("tool result",r,flush=True)
    assert "23" in r["choices"][0]["message"]["content"]
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    assert not failed, failed


def speculation():
    opts = dict(model=str(model),metallib="build/stages.metallib",capacity=1536,chunk=128)
    req = dict(ids=cases[2],max_tokens=16,stops=stops,reuse=True)
    sample = dict(req, sampling=dict(temperature=.5,top_p=.95,top_k=40,seed=43))
    follow = dict(req,ids=cases[2][:-3]+cases[1])
    rows = [req,req,follow,dict(req,stop_after=5),req,sample,dict(follow,reuse=False)]
    outputs = []
    for gram in (0,2):
        commands = [dict(open=dict(opts,copy_gram=gram)),*rows,dict(close=True)]
        proc = sp.run(["build/stream_cli"], input="".join(json.dumps(c)+"\n" for c in commands),
                      text=True,stdout=sp.PIPE,timeout=60,check=True)
        results = [json.loads(line) for line in proc.stdout.splitlines()][1:-1]
        print("speculation",gram,[(r["reused"],r["proposed"],r["accepted"],r["out"]) for r in results],flush=True)
        assert results[1]["reused"] == len(cases[2])
        assert results[2]["reused"] == len(cases[2])-3
        assert results[2]["out"] == results[6]["out"] and results[6]["reused"] == 0
        assert results[3]["out"] == results[0]["out"][:5]
        assert results[4]["out"] == results[0]["out"] == results[1]["out"]
        if gram:
            assert 0 < results[0]["accepted"] < results[0]["proposed"]
        outputs.append([r["out"] for r in results])
    assert outputs[0] == outputs[1]
    # Exceed the sliding ring, then branch behind the oldest remaining KV.
    long = dict(req,ids=cases[-1],max_tokens=4)
    fork = dict(req,ids=cases[-1][:19]+cases[0])
    rows = [dict(open=dict(opts,copy_gram=2)), long, long, fork, dict(fork,reuse=False)]
    proc = sp.run(["build/stream_cli"],input="".join(json.dumps(c)+"\n" for c in rows),
                  text=True,stdout=sp.PIPE,timeout=60,check=True)
    _,cold,warm,rolled,plain = map(json.loads,proc.stdout.splitlines())
    assert not cold["reused"] and warm["reused"] == len(cases[-1])
    assert warm["out"] == cold["out"]
    assert rolled["shared"] >= 19 and not rolled["reused"]
    assert rolled["out"] == plain["out"]
    cli = json.loads(sp.check_output(["build/quench-generate",str(model),"--copy-drafts","2",
                     "--tokens","7","--ids",*map(str,cases[2])],timeout=40))
    print("fixed copy",cli["mtp"],flush=True)
    assert cli["generated_ids"] == outputs[0][0] and cli["mtp"]["copy_accepted"] > 0


def attention_tiles():
    """Check full and wrapped KV, padded queries, multi-KV-head layouts and bidirectional image spans."""
    from qwen35_ops_test import Device, U32, bf16_float
    rng = np.random.default_rng(7361)
    dev = Device("build/stage_device.dylib", "build/stages.metallib")
    try:
        # (d, past, count, n_heads, kv_heads, legacy_zero_params)
        shapes = [
            (256, 0, 17, 16, 8, True),
            (256, 2143, 45, 16, 8, True),
            (512, 0, 31, 16, 1, True),
            (512, 3011, 33, 16, 1, True),
            # 26B-A4B global (16 Q heads, 2 KV heads)
            (512, 3011, 33, 16, 2, False),
            # 31B Dense local (32 Q, 16 KV) and global (32 Q, 4 KV)
            (256, 2143, 45, 32, 16, False),
            (512, 3011, 33, 32, 4, False),
        ]
        for d, past, count, n_heads, heads, legacy in shapes:
            local = d == 256
            slots = min(past + count, 1023 + count) if local else past + count
            def random(shape, scale=1.):
                a = rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
                return (a.view(np.uint32) >> 16).astype(np.uint16)
            q = random((count, n_heads, d), d**-.5)
            k, v = [random((slots, heads, d)) for _ in range(2)]
            ends = np.zeros(count, dtype=np.uint32)
            ends[2:17] = past + 17
            out = dev.buffer(nbytes=q.nbytes)
            buffers = (U32 * 5)(dev.buffer(q), dev.buffer(k), dev.buffer(v), out, dev.buffer(ends))
            params = (U32 * 8)(past, count, slots) if legacy else (U32 * 8)(past, count, slots, n_heads, heads)
            name = b"gemma_local_prefill" if local else b"gemma_global_prefill"
            assert dev.lib.stage_op_with_read_mask(name, buffers, 5, params, n_heads,
                                                   (count+15)//16, 1, d//4, 23) == 0
            assert dev.lib.stage_run_range(0, 1) >= 0
            dev.lib.stage_truncate_ops(0)
            got = bf16_float(dev.read(out, np.uint16)).reshape(q.shape)
            assert np.isfinite(got).all()
            q, k, v = map(bf16_float, (q, k, v))
            # Include the last row of each tile and the unaligned tail.
            for row in sorted({0, 2, 15, 16, count-1}):
                last = past + row + 1
                lower = max(0, last-1024) if local else 0
                upper = max(last, int(ends[row])) if local else last
                indices = np.arange(lower, upper) % slots
                for h in sorted({0, 1, 7, 8, n_heads - 1}):
                    kv = h * heads // n_heads
                    score = k[indices, kv] @ q[row, h]
                    prob = np.exp(score - score.max())
                    expected = (prob / prob.sum()) @ v[indices, kv]
                    np.testing.assert_allclose(got[row, h], expected, rtol=.01, atol=.003)
            if not local and past:
                for rows, parts in [(1, 256), (8, 24), (15, 17)]:
                    partial = dev.buffer(nbytes=rows * n_heads * parts * 514 * 4)
                    args = (U32 * 4)(*buffers[:3], partial)
                    p_parts = (U32 * 8)(past, parts) if legacy else (U32 * 8)(past, parts, n_heads, heads)
                    p_merge = (U32 * 8)(parts) if legacy else (U32 * 8)(parts, n_heads)
                    assert dev.lib.stage_op_with_read_mask(
                        b"gemma_global_parts", args, 4, p_parts,
                        n_heads, parts, rows, 32, 7) == 0
                    assert dev.lib.stage_op_with_read_mask(
                        b"gemma_global_merge", (U32 * 2)(partial, out), 2,
                        p_merge, n_heads, rows, 1, 256, 1) == 0
                    assert dev.lib.stage_run_range(0, 2) >= 0
                    dev.lib.stage_truncate_ops(0)
                    merged = bf16_float(dev.read(out, np.uint16)).reshape(q.shape)
                    np.testing.assert_allclose(merged[:rows], got[:rows], rtol=.015, atol=.003)
                    # Also verify GQA-grouped global decode kernel
                    group = n_heads // heads
                    assert dev.lib.stage_op_with_read_mask(
                        b"gemma_global_gqa_parts", args, 4,
                        (U32 * 8)(past, parts, n_heads, heads),
                        heads, parts, rows, group * 32, 7) == 0
                    assert dev.lib.stage_op_with_read_mask(
                        b"gemma_global_merge", (U32 * 2)(partial, out), 2,
                        (U32 * 8)(parts, n_heads), n_heads, rows, 1, 256, 1) == 0
                    assert dev.lib.stage_run_range(0, 2) >= 0
                    dev.lib.stage_truncate_ops(0)
                    gqa_merged = bf16_float(dev.read(out, np.uint16)).reshape(q.shape)
                    np.testing.assert_allclose(gqa_merged[:rows], got[:rows], rtol=.015, atol=.003)
            if local and past:
                # Verify partitioned GQA-grouped sliding decode (causal, no image spans)
                for rows, parts in [(1, 16), (8, 4), (15, 2)]:
                    partial = dev.buffer(nbytes=rows * n_heads * parts * 258 * 4)
                    args = (U32 * 4)(*buffers[:3], partial)
                    group = n_heads // heads
                    assert dev.lib.stage_op_with_read_mask(
                        b"gemma_local_gqa_parts", args, 4,
                        (U32 * 8)(past, parts, slots, n_heads, heads),
                        heads, parts, rows, group * 32, 7) == 0
                    assert dev.lib.stage_op_with_read_mask(
                        b"gemma_local_merge", (U32 * 2)(partial, out), 2,
                        (U32 * 8)(parts, n_heads), n_heads, rows, 1, 128, 1) == 0
                    assert dev.lib.stage_run_range(0, 2) >= 0
                    dev.lib.stage_truncate_ops(0)
                    loc_got = bf16_float(dev.read(out, np.uint16)).reshape(q.shape)
                    for row in range(rows):
                        last = past + row + 1
                        indices = np.arange(max(0, last - 1024), last) % slots
                        for h in sorted({0, 1, 7, 8, n_heads - 1}):
                            kv = h * heads // n_heads
                            score = k[indices, kv] @ q[row, h]
                            prob = np.exp(score - score.max())
                            expected = (prob / prob.sum()) @ v[indices, kv]
                            np.testing.assert_allclose(loc_got[row, h], expected, rtol=.015, atol=.003)
            print("attention passed", d, past, count, f"{n_heads}/{heads}", flush=True)
    finally:
        dev.lib.stage_close()


def long_prompt(request):
    # Simulate a large OpenCode transcript without using private chat data.
    text = "".join(f"Depot {i:04d} has {(i*73+19)%10000:04d} units.\n" for i in range(2400))
    args = dict(stream=True, stream_options={"include_usage": True}, max_tokens=16)
    question = text + "How many units does depot 0105 have? Return only the integer."
    args["messages"] = [dict(role="user", content=question)]
    # Cancel after one chunk, then resubmit the identical request. If
    # prefill ran to completion, the cold retry below would be a cache hit.
    with request(**args) as r:
        assert next(line for line in r if line.startswith(b": prefill ")).startswith(b": prefill 2048/")
    for repeat in (False, True):
        began = time.monotonic()
        progress, answer, usage, first = [], "", None, None
        with request(**args) as r:
            for line in r:
                if line.startswith(b": prefill "):
                    progress.append(tuple(map(int, line.split()[-1].split(b"/"))))
                    continue
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event["choices"]:
                    answer += choice["delta"].get("content") or ""
                    if first is None and answer:
                        first = time.monotonic() - began
            else:
                raise AssertionError("stream ended before [DONE]")
        n = usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print("long", n, cached, repr(answer), "first content", first, flush=True)
        assert 35000 <= n <= 55000 and answer.strip() == "7684"
        assert cached == (n if repeat else 0)
        assert progress == ([] if repeat else [(pos, n) for pos in range(2048, n, 2048)])


def http():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    server = sp.Popen(["build/quench-server", str(model), "--host", "127.0.0.1", "--port",
                       str(port), "--capacity", "65536" if "--long" in sys.argv else "2048",
                       "--strict-model"])
    try:
        for _ in range(300):
            assert server.poll() is None, server.returncode
            try:
                with urlopen(base + "/v1/models", timeout=5) as response:
                    info = json.load(response)["data"][0]
                break
            except URLError:
                time.sleep(.1)
        else:
            raise RuntimeError("server did not start")
        print(info, flush=True)
        assert info["id"] == model.name and info["quench"]["kv_cache"] == "bf16"
        caps = set(info["quench"]["capabilities"])
        if is_unified:
            assert caps == {"chat","sampling","prefix_reuse","parking","copies",
                            "tools","image_input","video_input","audio_input",
                            "repetition_penalty","structured_outputs"}, caps
        else:
            assert {"chat","sampling","prefix_reuse","parking","copies","tools"} <= caps, caps
            assert "audio_input" not in caps and "video_input" not in caps, caps
        assert info["quench"]["draft_mode"] == "copy"

        def request(**extras):
            body = dict(model=model.name, messages=[dict(role="user", content=question)],
                        temperature=0, max_tokens=8)
            body.update(extras)
            return urlopen(base + "/v1/chat/completions", json.dumps(body).encode(), timeout=30)

        if "--long" in sys.argv:
            long_prompt(request)
            return

        with request() as response:
            choice = json.load(response)["choices"][0]
            assert choice["finish_reason"] == "stop" and choice["message"]["content"].strip() == "4", choice
        with request(stream=True) as response:
            events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
            assert events[-1] == b"[DONE]"
            pieces = [json.loads(line)["choices"][0]["delta"] for line in events[:-1]]
            assert "".join(p.get("content", "") for p in pieces).strip() == "4", pieces
        with request(enable_thinking=True, max_tokens=24) as response:
            message = json.load(response)["choices"][0]["message"]
            assert message.get("reasoning_content") and "<|channel>" not in message["reasoning_content"], message
        if "--features" in sys.argv:
            media_tools(request, caps)
        for params in [dict(tools=[{}]),
                       dict(messages=[dict(role="user",content=[dict(type="video_url",video_url="https://example.org/v.mp4")])]),
                       dict(messages=[dict(role="user",content=[dict(type="input_audio",input_audio=dict(data="QUJD",format="wav"))])]),
                       dict(messages=[dict(role="user", content=[dict(type="image_url")])])]:
            try:
                with request(**params):
                    raise AssertionError("invalid request accepted")
            except HTTPError as e:
                assert e.code == 400, e.code
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except sp.TimeoutExpired:
            server.kill()
            server.wait()


if "--long" in sys.argv:
    attention_tiles()
    http()
elif "--features" in sys.argv:
    http()
    speculation()
    print("Gemma media, tools, reuse and copy checks passed")
elif len(sys.argv) == 3:
    reference(sys.argv[2])
else:
    rows, generated = native()
    with tempfile.TemporaryDirectory(dir="build") as d:
        output = Path(d) / "reference.npz"
        sp.run([sys.executable, __file__, str(model), output], timeout=180, check=True)
        with np.load(output) as data:
            for i, row in enumerate(rows):
                ref = data[str(i)]
                cosine = row @ ref / (np.linalg.norm(row) * np.linalg.norm(ref))
                print("prompt", i, "cosine", cosine, "max error", abs(row-ref).max(), flush=True)
                assert cosine > .99 and generated[i] == data[f"ids{i}"].tolist()
    http()
    print("Gemma 4 native generation, MLX-LM parity fixtures and HTTP checks passed")
