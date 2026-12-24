"""Exercise the embedding API over a scripted Quench engine. No device or weights."""

import base64
import json
import struct
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from server_queue_http_test import Server, chat, write_model


def main(binary, library, bad_abi_library=None):
    with tempfile.TemporaryDirectory(dir="build", prefix="embed-http-") as tmp:
        root = Path(tmp).resolve()
        model = root / "model"
        model.mkdir()
        write_model(model)
        marker = root / "stub.litertlm"
        flags = ["--embedding-lane-lib", library, "--embedding-model", f"vectors={marker}"]
        path = "/v1/embeddings"
        body = dict(model="vectors", input="apple")

        with socket.socket() as probe:  # the default port may be in use
            probe.bind(("127.0.0.1", 0))
            port = str(probe.getsockname()[1])

        def reject(flags, phrase):
            p = subprocess.run([binary, str(model), "--port", port, "--model-name", "stub", *flags],
                               capture_output=True, text=True, timeout=20)
            assert p.returncode > 0 and phrase in p.stderr, p.stderr

        reject([*flags, "--embedding-model", "again=x"], "only one")
        reject([*flags[:-1], "stub=x"], "duplicate model name")
        reject([*flags[:-1], "vectors=missing.litertlm"], "unavailable fixture")
        reject(["--embedding-model", "vectors=x", "--embedding-lane-lib", str(root / "absent")],
               "cannot load")
        for invalid in ("", "name=", "=file", "x" * 256 + "=file", "name=" + "y" * 4096):
            reject(["--embedding-model", invalid], "expected --embedding-model")
        # A plan must neither dlopen nor probe a non-LLM checkpoint.
        plan = subprocess.run([binary, str(model), "--plan", "--embedding-model",
                               str(root / "missing.litertlm"), "--embedding-lane-lib",
                               str(root / "absent")], capture_output=True, text=True, timeout=20)
        assert json.loads(plan.stdout)["embedding"] == dict(
            model="missing.litertlm", planned=False, validated=False), plan.stderr
        assert "excluded from LLM plans" in plan.stderr
        with Server(binary, model) as s:
            assert s.post(path, body)[0] == 404
            assert len(s.get("/v1/models")[1]["data"]) == 1
        if bad_abi_library:
            # A lane built for another ABI is refused; the server keeps serving.
            with Server(binary, model, "--embedding-lane-lib", bad_abi_library,
                        "--embedding-model", f"vectors={marker}") as s:
                assert "embedding lane disabled" in s.log(), s.log()
                assert "ABI mismatch" in s.log(), s.log()
                assert s.post(path, body)[0] == 404
                assert len(s.get("/v1/models")[1]["data"]) == 1
                assert s.post("/v1/chat/completions", chat("hi", 2))[0] == 200
        with Server(binary, model, *flags) as s:
            catalog = s.get("/v1/models")[1]["data"]
            meta = s.get("/v1/models/vectors")[1]
            assert meta in catalog and meta["quench"]["dimensions"] == 768
            assert s.post("/v1/models/load", {"model": "vectors"})[2]["changed"] is False
            assert s.post("/v1/chat/completions", dict(chat("hi", 2), model="vectors"))[0] == 400
            assert s.post(path, dict(body, model="stub"))[0] == 404
            assert s.post(path, dict(body, model=str(marker)))[0] == 404
            for extra in [{"input": x} for x in ("", [], [1, 2], ["a", None], "a\0b",
                                                 ["a"] * 33, "x" * 32769, ["x" * 32768] * 8)] + [
                    {"dimensions": 0}, {"dimensions": 1024}, {"dimensions": "128"},
                    {"encoding_format": None}, {"encoding_format": "int8"}, {"model": 0},
                    {"input": ["a", "overflow"]}]:
                status, _, result, _ = s.post(path, dict(body, **extra))
                assert status == 400 and "data" not in result, (status, result)
            status, _, result, _ = s.post(path, dict(body, input=["a", "failure"]))
            assert status == 500 and "private" not in str(result) and "data" not in result
            assert s.post(path, body)[2]["data"][0]["embedding"] == [0.] * 97 + [1.] + [0.] * 670
            for dim in (128, 256, 512, 768):
                for encoding in ("float", "base64"):
                    inputs = ["banana", "avocado", "釜山"]
                    status, _, result, _ = s.post(path, dict(body, dimensions=dim, input=inputs,
                                                            encoding_format=encoding))
                    assert status == 200 and result["object"] == "list" and result["model"] == "vectors"
                    assert len(result["data"]) == len(inputs)
                    for idx, row in enumerate(result["data"]):
                        assert row["index"] == idx and row["object"] == "embedding"
                        out = row["embedding"]
                        if encoding == "base64":
                            out = struct.unpack(f"<{dim}f", base64.b64decode(out, validate=True))
                        assert len(out) == dim and sum(out) == 1 and out[inputs[idx].encode()[0] % dim] == 1

            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(s.post, path, dict(body, input="hold"))
                deadline = time.monotonic() + 5
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                try:
                    assert marker.is_file()
                    assert s.post(path, body)[0] == 429
                    assert s.post("/v1/chat/completions", chat("hello", 2))[0] == 200
                finally:
                    marker.unlink(missing_ok=True)
                assert pending.result()[0] == 200
            sock = s.hold()
            try:
                assert s.post(path, body)[0] == 200
                assert s.queue()["running"]
            finally:
                s.release(sock)
        key = root / "key"
        key.write_text("test-key")
        with Server(binary, model, *flags, "--api-key-file", str(key)) as s:
            assert s.post(path, body)[0] == 401
    print("embedding HTTP checks passed")


if __name__ == "__main__":
    assert __debug__
    main(*sys.argv[1:])
