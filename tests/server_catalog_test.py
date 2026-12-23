"""Model-free directory discovery and OpenCode HTTP tests on the scripted engine."""
import concurrent.futures
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import model_plan_test as mp  # takes argv[1], skips adapter checks for tiny weights
from server_queue_http_test import Server, chat, write_model


def checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    write_model(path)
    mp.write_model(path, mp.QWEN35, [("language_model.w", "BF16", [64])])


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


def run(base):
    root = base / "drop here"
    primary = root / "primary"
    checkpoint(primary)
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
    checkpoint(root / "private")
    checkpoint(root / "vendor" / "private")
    flags = ["--models-dir", str(root), "--cache-tokenizers"]
    # Exercise the planner and the HTTP server on identical synthetic bytes.
    plan = subprocess.run([mp.RUNNER, primary, "--model-name", "stub", *flags,
                           "--plan", "--plan-memory-gib", "48", "--plan-gpu-family", "10"],
                          check=True, capture_output=True, text=True)
    rows = json.loads(plan.stdout)["models"]
    assert [(m["id"], m["role"]) for m in rows] == [("stub", "primary"), ("one", "discovered")], rows
    small = subprocess.run([mp.RUNNER, primary, "--model-name", "stub", *flags,
                            "--plan", "--plan-memory-gib", "1", "--plan-gpu-family", "10"],
                           check=True, capture_output=True, text=True)
    assert [m["id"] for m in json.loads(small.stdout)["models"]] == ["stub"]
    with Server(mp.RUNNER, primary, *flags) as server:
        names = {"stub", "one"}
        wait_for(server, names)
        gateway = "/v1/opencode/models"
        assert ids(server, gateway) == names
        found = server.get("/v1/models/one")[1]
        assert found["quench"]["active"] is False
        assert found["quench"]["discovered"] is True
        assert found["quench"]["kv_cache"] == "bf16"
        entry = next(m for m in server.get(gateway)[1]["data"] if m["id"] == "one")
        assert entry["context_length"] == found["context_length"] == 65536
        assert entry["top_provider"]["max_completion_tokens"] == 16384
        assert entry["architecture"] == {"input_modalities": ["text"], "output_modalities": ["text"]}
        assert "tools" in entry["supported_parameters"]
        assert "reasoning" in entry["supported_parameters"]
        assert entry["pricing"]["prompt"] == "0"
        stub = server.get("/v1/models/stub")[1]["quench"]
        assert stub["active"] and stub["prefill"] == "bf16", stub
        assert "prefill" not in found["quench"], found
        assert load(server, "quench/one")["changed"]
        assert f"vendor/one park_bytes={8 << 30}\n" in server.log()
        assert not load(server, "one")["changed"]
        # Finish a shard in place, drop in a new model, and clear a duplicate.
        checkpoint(root / "unfinished")
        checkpoint(root / "two")
        shutil.rmtree(root / "vendor" / "private")
        names |= {"two", "unfinished", "private"}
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
        root.rename(base / "offline")
        assert server.get(gateway)[0] == 503
        (base / "offline").rename(root)
        assert ids(server, gateway) == names
    with Server(mp.RUNNER, primary, *flags, "--park-gib", "2", "--park-gib", "stub=1") as server:
        assert load(server, "two")["changed"]
        assert f"/two park_bytes={2 << 30}\n" in server.log()
    with Server(mp.RUNNER, primary, "--alt-model", f"special={renamed}") as server:
        assert ids(server) == {"stub", "special"}
        assert ids(server, gateway) == {"stub"}
    with Server(mp.RUNNER, primary, "--api-key", "test-only") as server:
        assert server.get("/v1/opencode/models")[0] == 401
    with Server(mp.RUNNER, primary) as server:
        assert ids(server) == ids(server, "/v1/opencode/models") == {"stub"}
        # Compatibility fallback is unchanged without --models-dir.
        assert server.post("/v1/chat/completions", {**chat("test", 1), "model": "other"})[0] == 200


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
    print("Directory discovery, OpenCode catalog, queue and model switches passed")
