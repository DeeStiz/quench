"""Model-free directory discovery and OpenCode HTTP tests on the scripted engine."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from chat_grammar_test import TEMPLATE, write_gemma, write_tokenizer
import model_plan_test as mp  # takes argv[1], skips adapter checks for tiny weights
from server_queue_http_test import Server, chat, write_model


def checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    write_model(path)
    text = {**mp.QWEN35["text_config"], "max_position_embeddings": 262144}
    mp.write_model(path, {**mp.QWEN35, "text_config": text}, [("language_model.w", "BF16", [64])])


def ids(server, route="/v1/models"):
    status, body, _ = server.get(route)
    assert status == 200, (status, body)
    names = [m["id"] for m in body["data"]]
    assert len(names) == len(set(names)), names
    return set(names)


def wait_for(server, names):
    deadline = time.monotonic() + 8
    while (actual := ids(server)) != names:
        if time.monotonic() > deadline:
            raise AssertionError((actual, names, server.log()))
        time.sleep(0.1)


def load(server, name, expected=200):
    status, _, body, _ = server.post("/v1/models/load", {"model": name})
    assert status == expected, (status, body)
    if status == 200:
        assert body["model"]["quench"]["active"], body
        assert body["model"]["id"] == name.removeprefix("quench/"), body
    return body


def choose(server, name, context, expected=200):
    status, _, body, _ = server.post("/v1/models/load", {"model": name, "context_length": context})
    assert status == expected, (status, body)
    if status == 200:
        listed = server.get(f"/v1/models/{name}")[1]
        assert listed["context_length"] == body["model"]["context_length"], (listed, body)
    return body


def contexts(server):
    """A client chooses how much context a model has, until the server restarts."""
    own = {name: server.get(f"/v1/models/{name}")[1] for name in ("stub", "one")}
    fits = own["one"]["quench"]["memory"]["max_capacity_fits"]
    suggested = own["one"]["quench"]["recommended_context"]
    assert 0 < suggested <= fits, own
    for name in ("one", "stub"):  # a discovered model and the primary
        load(server, name)
        got = choose(server, name, 20480)
        assert got["changed"] and got["model"]["context_length"] == 20480, got
        assert "warning" not in got, got
        assert not choose(server, name, 20480)["changed"]
    # Choices outlast a switch, also one that a chat request makes.
    for name in ("one", "stub"):
        assert server.get(f"/v1/models/{name}")[1]["context_length"] == 20480
        assert load(server, name)["model"]["context_length"] == 20480
    long = [dict(role="user", content="a" * 30000)]
    status, _, reply, _ = server.post("/v1/chat/completions",
                                     {**chat("", 3), "model": "stub", "messages": long})
    assert status == 400 and reply["error"]["code"] == "context_length_exceeded", reply
    choose(server, "stub", 40960)
    status, _, reply, _ = server.post("/v1/chat/completions",
                                     {**chat("", 3), "model": "stub", "messages": long})
    assert status == 200, reply
    got = choose(server, "one", "max")
    assert got["model"]["context_length"] == fits, (got, fits)
    assert ("warning" in got) == (fits > suggested), got
    # A refused choice leaves the model as it was.
    for bad in (0, 1023, -5, 1.5, True, None, "most", [4096], 262145):
        choose(server, "one", bad, 400)
    assert server.get("/v1/models/one")[1]["context_length"] == fits
    assert "maximum of 262144" in choose(server, "one", 262145, 400)["error"]["message"]
    for name, was in own.items():
        assert choose(server, name, "auto")["model"]["context_length"] == was["context_length"]
    status, _, body, _ = server.post("/v1/models/load", {"model": "one", "capacity": 4096})
    assert status == 400, body


def refused_contexts(root):
    """A context that does not open leaves the model running at the one before."""
    with Server(mp.RUNNER, root / "primary", "--models-dir", str(root),
                QUENCH_STUB_MAX_CAPACITY="100000") as server:
        wait_for(server, ids(server) | {"one"})
        for name, own in (("stub", 8192), ("one", 65536)):
            load(server, name)
            choose(server, name, 20480)
            for word in (150000, "max"):
                choose(server, name, word, 500)
                now = server.get(f"/v1/models/{name}")[1]
                assert now["context_length"] == 20480 and now["quench"]["active"], now
                status, _, reply, _ = server.post("/v1/chat/completions",
                                                 {**chat("test", 3), "model": name})
                assert status == 200, reply
            choose(server, name, "auto")
            assert server.get(f"/v1/models/{name}")[1]["context_length"] == own


def busy_mac(root):
    """Other apps' memory stops a client from choosing more context, not less."""
    if sys.platform != "darwin":
        return
    with Server(mp.RUNNER, root / "primary", "--models-dir", str(root),
                QUENCH_OTHER_APPS_GIB="1000") as server:
        wait_for(server, ids(server) | {"one"})
        load(server, "one")
        error = choose(server, "one", 131072, 503)["error"]
        assert error["code"] == "insufficient_memory" and "other apps hold" in error["message"]
        assert server.get("/v1/models/one")[1]["context_length"] == 65536
        for context in (20480, "auto", "max"):
            choose(server, "one", context)
        assert server.get("/v1/models/one")[1]["context_length"] == 65536


def kv_profile(base, primary):
    """Run both controls and the automatic selection through the real HTTP path."""
    if sys.platform != "darwin":
        return
    build = base / "trial"
    build.mkdir()
    shutil.copy2(mp.RUNNER, build / "quench-server")
    (build / "chat_cli").symlink_to(mp.RUNNER.with_name("chat_cli"))
    (build / "stages.metallib").write_bytes(b"fixture")
    script = base / "answers"
    profile = base / "profile.json"
    cmd = [sys.executable, Path(__file__).with_name("long_context_test.py"), profile,
           primary, "--build", build, "--capacity", "8192", "--qualify-kv"]
    env = dict(os.environ, QUENCH_STUB_SCRIPT=str(script), QUENCH_STUB_TOKEN_MS="0")
    for middle in ("31764,65028", "65028,31764"):
        answers = ["90576,48213", middle, "48213,65028"]
        script.write_text("".join(",".join(map(str, answer.encode())) + ",258\n" for answer in answers))
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
        if middle == "31764,65028":
            assert r.returncode == 1 and "Q8 not qualified" in r.stderr, (r.stdout, r.stderr)
            assert not profile.exists()
        else:
            assert r.returncode == 0, (r.stdout, r.stderr)
            assert len(json.loads(profile.read_text())["trials"]) == 3


def run(base):
    root = base / "drop here"
    primary = root / "primary"
    checkpoint(primary)
    kv_profile(base, primary)
    checkpoint(root / "vendor" / "one")
    checkpoint(root / "stub")  # collision with the primary's alias
    checkpoint(root / ".hidden")
    checkpoint(root / "unfinished")
    (root / "unfinished/model.safetensors").write_bytes(b"partial")
    checkpoint(root / "unknown")
    (root / "unknown/config.json").write_text('{"model_type":"other"}')
    checkpoint(root / "broken")
    (root / "broken/tokenizer.json").write_text("bad")
    checkpoint(root / "ace")
    (root / "ace/loop").mkdir()
    checkpoint(base / "external")
    (root / "external").symlink_to(base / "external")
    checkpoint(root / "linked")
    shard = root / "linked/model.safetensors"
    shard.unlink()
    shard.symlink_to(base / "external/model.safetensors")
    checkpoint(root / "bad-adapter")
    (root / "bad-adapter/loopres_adapter").symlink_to(base / "external")
    checkpoint(root / "bad-companion")
    (root / "bad-companion/companions").mkdir()
    (root / "bad-companion/companions/linked.gguf").symlink_to(base / "external/model.safetensors")
    checkpoint(root / "private")
    checkpoint(root / "vendor" / "private")
    flags = ["--models-dir", str(root), "--cache-tokenizers"]
    # Exercise the planner and the HTTP server on identical synthetic bytes.
    plan = subprocess.run([mp.RUNNER, primary, "--model-name", "stub", *flags,
                           "--plan", "--plan-memory-gib", "48", "--plan-gpu-family", "10"],
                          check=True, capture_output=True, text=True)
    rows = json.loads(plan.stdout)["models"]
    assert [(m["id"], m["role"]) for m in rows] == [
        ("stub", "primary"), ("private", "discovered"), ("one", "discovered")], rows
    assert f"offering {root}/private, not {root}/vendor/private" in plan.stderr, plan.stderr
    small = subprocess.run([mp.RUNNER, primary, "--model-name", "stub", *flags,
                            "--plan", "--plan-memory-gib", "1", "--plan-gpu-family", "10"],
                           check=True, capture_output=True, text=True)
    assert [m["id"] for m in json.loads(small.stdout)["models"]] == ["stub"]
    refused_contexts(root)
    busy_mac(root)
    with Server(mp.RUNNER, primary, *flags) as server:
        names = {"stub", "one", "private"}  # one of the two folders named private
        wait_for(server, names)
        gateway = "/v1/opencode/models"
        assert ids(server, gateway) == names
        found = server.get("/v1/models/one")[1]
        assert found["quench"]["active"] is False
        assert found["quench"]["discovered"] is True
        assert found["quench"]["kv_cache"] == "bf16"
        assert found["quench"]["model_max_context"] == 262144  # the model's own, not the server's
        entry = next(m for m in server.get(gateway)[1]["data"] if m["id"] == "one")
        assert entry["context_length"] == found["context_length"] == 65536
        assert entry["top_provider"]["max_completion_tokens"] == 16384
        assert entry["architecture"] == {"input_modalities": ["text"], "output_modalities": ["text"]}
        assert "tools" in entry["supported_parameters"]
        switch = {"mandatory": False, "default_enabled": False,
                  "supported_efforts": ["high", "none"], "default_effort": "none"}
        assert {"reasoning", "reasoning_effort"} <= set(entry["supported_parameters"]), entry
        assert entry["reasoning"] == found["reasoning"] == switch, (entry, found)
        assert found["quench"]["thinking"] == {"kind": "switch", "efforts": ["high", "none"],
                                               "default": "none", "can_disable": True}, found
        assert entry["pricing"]["prompt"] == "0"
        codex_catalog(server, names)
        stub = server.get("/v1/models/stub")[1]["quench"]
        assert stub["active"] and stub["prefill"] == "bf16", stub
        assert "prefill" not in found["quench"], found
        assert load(server, "quench/one")["changed"]
        assert f"vendor/one park_bytes={8 << 30}\n" in server.log()
        assert not load(server, "one")["changed"]
        contexts(server)
        load(server, "one")
        # The offered copy goes, and the other takes over.
        assert server.log().count("two folders are named private") == 1, server.log()
        shutil.rmtree(root / "private")
        assert ids(server) == names
        assert load(server, "private")["changed"]
        assert f"{root}/vendor/private" in server.log().split("two folders are named private")[1], server.log()
        assert load(server, "one")["changed"]
        # Finish a shard in place and drop in a new model.
        checkpoint(root / "unfinished")
        checkpoint(root / "two")
        names |= {"two", "unfinished"}
        wait_for(server, names)
        assert ids(server, gateway) == names
        assert server.get("/v1/models/one")[1]["quench"]["active"]
        for name in ["two", "private", "one", "unfinished", "stub"]:
            assert load(server, name)["changed"]
        status, _, reply, _ = server.post("/v1/chat/completions",
                                         {**chat("test", 3), "model": "two"})
        assert status == 200 and reply["model"] == "two", reply
        # A queued request must not load a different model placed at the same path.
        holder = server.hold()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(load, server, "one", 404)
            server.until("queued", lambda q: q["waiting"] == 1)
            (root / "vendor/one").rename(base / "old")
            checkpoint(root / "vendor/one")
            assert ids(server, gateway) == names
            server.release(holder)
            future.result(timeout=10)
        assert load(server, "one")["changed"]
        # An idle checkpoint replaced in place must not keep the old engine.
        (root / "vendor/one").rename(base / "prior")
        checkpoint(root / "vendor/one")
        assert not server.get("/v1/models/one")[1]["quench"]["active"]
        assert load(server, "one")["changed"]
        (root / "vendor/one").rename(base / "removed")
        names.remove("one")
        wait_for(server, names)
        load(server, "one", 404)
        assert server.get("/v1/models/one")[0] == 404
        assert server.post("/v1/chat/completions", {**chat("test", 1), "model": "one"})[0] == 404
        # More than the command line slot count, with no new engine per ID.
        for i in range(17):
            checkpoint(root / f"new-{i}")
            names.add(f"new-{i}")
        wait_for(server, names)
        assert ids(server, gateway) == names
        assert load(server, "new-16")["changed"]
        checkpoint(root / "dust-research-v1-9b")
        renamed = root / "renamed"
        checkpoint(renamed)
        (renamed / "config.json").write_text(json.dumps({
            **mp.QWEN35, "_name_or_path": "Sandflow/dust-research-v1-9b"
        }))
        wait_for(server, names | {"dust-research-v1-9b", "renamed"})
        assert ids(server, gateway) == names
        codex_catalog(server, names)
        root.rename(base / "offline")
        assert server.get(gateway)[0] == 503
        (base / "offline").rename(root)
        assert ids(server, gateway) == names
    with Server(mp.RUNNER, primary, *flags, "--park-gib", "2", "--park-gib", "stub=1") as server:
        assert load(server, "two")["changed"]
        assert f"/two park_bytes={2 << 30}\n" in server.log()
    with Server(mp.RUNNER, primary, "--alt-model", f"special={renamed}") as server:
        assert ids(server) == {"stub", "special"}
        listed = {m["id"]: set(m["quench"]["capabilities"])
                  for m in server.get("/v1/models")[1]["data"]}
        assert listed["stub"] - listed["special"] == {"tools"}, listed  # Dust takes none
        assert listed["special"] - {"int8_prefill"} == {
            "chat", "sampling", "repetition_penalty", "prefix_reuse",
            "parking", "nvfp4", "kv_q8", "copies", "dflash2",
            "ssd_experts", "structured_outputs"}, listed
        assert ids(server, gateway) == {"stub"}
    with Server(mp.RUNNER, primary, "--api-key", "test-only") as server:
        assert server.get("/v1/opencode/models")[0] == 401
        assert server.get("/v1/codex/models?client_version=0.179.0")[0] == 401
    with Server(mp.RUNNER, primary) as server:
        assert ids(server) == ids(server, "/v1/opencode/models") == {"stub"}
        # Compatibility fallback is unchanged without --models-dir.
        assert server.post("/v1/chat/completions", {**chat("test", 1), "model": "other"})[0] == 200


def codex_catalog(server, names):
    """Every model, with the fields Codex 0.179.0 requires and its own instructions."""
    status, body = server.get("/v1/codex/models?client_version=0.179.0")[:2]
    rows = {m["slug"]: m for m in body["models"]}
    context = {m["id"]: m["context_length"] for m in server.get("/v1/models")[1]["data"]}
    assert status == 200 and set(rows) == set(names) and len(rows) == len(body["models"]), rows.keys()
    for name, row in rows.items():
        text = row["base_instructions"].encode()
        # The Git blob ID of prompt.md at rust-v0.179.0: unchanged to the byte.
        assert hashlib.sha1(b"blob %d\0" % len(text) + text).hexdigest() == \
            "907ff8b877026871b088f01f4366cea36e1f02cd"
        assert {k: row[k] for k in CODEX_FALLBACK} == CODEX_FALLBACK, row
        assert row["context_window"] == row["max_context_window"] == context[name], row
        assert row["input_modalities"] == ["text"]
    return rows


# Required by Codex, with the values that it uses for a model it doesn't know.
CODEX_FALLBACK = {
    "shell_type": "unified_exec", "supported_in_api": True, "priority": 99, "support_verbosity": False,
    "truncation_policy": {"mode": "bytes", "limit": 10000}, "experimental_supported_tools": [],
    "visibility": "list",
}


# The families whose lists differ in kind: (tokenizer, template, quench.thinking,
# mandatory, supported_efforts, default_effort).
THINKING = [
    ("qwen4", None, "levels", False, ["xhigh", "high", "low", "none"], "high"),
    ("muse_glimmer", None, "levels", True, ["xhigh", "high", "medium", "low"], "xhigh"),
    ("nemotron_h", None, "switch", False, ["high", "none"], "high"),
    ("qwen3", TEMPLATE + "<think>\n", "always", True, [], None),
    ("llama", None, "never", None, None, None),
]


def nemo_heads(base):
    """A model with an MTP head lists it and keeps its prompts, whether or not it drafts with it."""
    from nemochonk_gguf_test import SETTINGS, manifest, write_sparse
    from nemochonk_mtp_test import write_companion

    primary = base / "primary"
    checkpoint(primary)
    for name in ("nano", "nano-fast"):
        (base / name).mkdir()
        write_sparse(base / name / "nano.gguf", SETTINGS, manifest())
    write_companion(base / "nano-fast")
    with Server(mp.RUNNER, primary, "--nemo-mtp", "nano-fast=2",
                "--alt-model", f"nano={base / 'nano'}", "--alt-model", f"nano-fast={base / 'nano-fast'}",
                "--alt-model", f"nano-fast-copy={base / 'nano-fast'}") as server:
        caps = {m["id"]: set(m["quench"]["capabilities"]) for m in server.get("/v1/models")[1]["data"]}
        assert "mtp" not in caps["nano"] and "prefix_reuse" in caps["nano"], caps
        for name in ("nano-fast", "nano-fast-copy"):
            assert {"mtp", "prefix_reuse", "parking"} <= caps[name], caps


def gemma_drafts(base):
    """A Gemma 4 found in the folder drafts with the model in its companions, where that is the default."""
    primary, root = base / "primary", base / "models"
    checkpoint(primary)
    for name, size, companion in (("gguf", "E2B", "E2B"), ("gguf-alone", "E2B", None),
                                  ("gguf-other-size", "E2B", "E4B"), ("mlx", "E2B", "E2B")):
        if name == "mlx":
            mp.write_model(root / name, *mp.gemma4_release(size, {"group_size": 64, "bits": 4}, lambda module: 4))
        else:
            mp.write_gemma4_gguf(root / name, size)
        config = root / name / "config.json"
        kept = config.read_text() if config.exists() else None
        write_gemma(root / name, True)
        config.write_text(kept) if kept else config.unlink()
        if companion:
            mp.write_model(root / name / "companions", *mp.gemma4_draft(companion))
    out = subprocess.run([mp.RUNNER, primary, "--models-dir", str(root), "--plan", "--plan-memory-gib", "48",
                          "--plan-gpu-family", "10"], check=True, capture_output=True, text=True).stdout
    rows = {m["id"]: m for m in json.loads(out)["models"] if m["role"] == "discovered"}
    drafts = {name: m["drafts"] for name, m in rows.items()}
    assert drafts == {"gguf": "mtp", "gguf-alone": "copy", "gguf-other-size": "copy", "mlx": "copy"}, drafts
    assert rows["gguf"]["draft_weights"] and not rows["gguf-alone"]["draft_weights"], rows
    with Server(mp.RUNNER, primary, "--models-dir", str(root)) as server:
        listed = {m["id"]: m["quench"] for m in server.get("/v1/models")[1]["data"]}
        assert listed["gguf"].get("dflash_max_rows") == 8, listed["gguf"]
        assert "dflash_max_rows" not in listed["gguf-alone"], listed["gguf-alone"]


def prompt_precision(base):
    """int8_prefill is listed only where the GPU has the integer units it needs."""
    primary = base / "primary"
    checkpoint(primary)
    flags = []
    for family in ("qwen4", "muse_glimmer", "qwen3", "inkling2"):
        (base / family).mkdir()
        write_tokenizer(base / family, family)
        flags += ["--alt-model", f"{family}={base / family}"]
    hardware = json.loads(subprocess.run([mp.RUNNER, primary, "--plan"], capture_output=True,
                                         text=True).stdout)["hardware"]
    for family in (hardware["apple_family"], 9, 7):
        with Server(mp.RUNNER, primary, *flags, QUENCH_GPU_FAMILY=str(family)) as server:
            listed = {m["id"]: m["quench"]["capabilities"] for m in server.get("/v1/models")[1]["data"]}
        able = min(family, hardware["apple_family"]) >= 10
        assert "int8_prefill" not in listed["inkling2"], listed
        for name in ("stub", "qwen4", "muse_glimmer", "qwen3"):
            assert ("int8_prefill" in listed[name]) == able, (family, name, listed[name])


def thinking(base):
    """The options of models that aren't open, and what a chat does with an effort."""
    primary = base / "primary"
    checkpoint(primary)
    flags = []
    for family, template, *_ in THINKING:
        root = base / family
        root.mkdir()
        write_tokenizer(root, family)
        if template:
            (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
        flags += ["--alt-model", f"{family}={root}"]
    with Server(mp.RUNNER, primary, *flags) as server:
        listed = {m["id"]: m for m in server.get("/v1/models")[1]["data"]}
        catalog = {m["id"]: m for m in server.get("/v1/opencode/models")[1]["data"]}
        codex = codex_catalog(server, ["primary" if "primary" in listed else "stub", *(f[0] for f in THINKING)])
        for family, _, kind, mandatory, efforts, default in THINKING:
            one, other = listed[family], catalog[family]
            levels = codex[family]["supported_reasoning_levels"]
            assert [e["effort"] for e in reversed(levels)] == (efforts or []), levels
            assert all(e["description"] for e in levels), levels
            assert codex[family]["default_reasoning_level"] == default, codex[family]
            own = {"kind": kind, "efforts": efforts or [], "default": default, "can_disable": mandatory is False}
            assert one["quench"]["thinking"] == own, one
            assert server.get(f"/v1/models/{family}")[1].get("reasoning") == one.get("reasoning")
            assert one.get("reasoning") == other.get("reasoning"), (one, other)
            named = {"reasoning", "reasoning_effort"} & set(other["supported_parameters"])
            assert len(named) == {"never": 0, "always": 1}.get(kind, 2), other
            if kind == "never":
                assert "reasoning" not in one, one
                continue
            says = one["reasoning"]
            assert says["mandatory"] == mandatory and says["supported_efforts"] == efforts, says
            assert says.get("default_effort") == default, says
        for family, _, kind, mandatory, *_ in THINKING:
            for more in [{"reasoning_effort": "medium"}, {"reasoning_effort": "max", "enable_thinking": True},
                         {"reasoning_effort": "none"}, {"enable_thinking": False}]:
                off = more.get("reasoning_effort") == "none" or more.get("enable_thinking") is False
                status, _, reply, _ = server.post("/v1/chat/completions", {**chat("x", 2), "model": family, **more})
                assert status == (400 if off and mandatory else 200), (family, more, status, reply)
                if status == 400:
                    assert "always reasons" in reply["error"]["message"], reply


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        thinking(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        nemo_heads(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        prompt_precision(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        gemma_drafts(Path(tmp).resolve())
    print("Directory discovery, OpenCode catalog, queue and model switches passed")
