"""Verify the optional LiteRT-LM lane with real weights and a scripted chat model."""

import base64
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

from server_queue_http_test import Server, chat, write_model


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def main(binary, weights):
    if not __debug__ or os.environ.get("QUENCH_SLOT") != "exclusive":
        raise SystemExit("Use quench-build gpu and enable Python assertions")
    pairs = (
        ("Where is the Eiffel Tower?", "Paris is home to the Eiffel Tower in France."),
        ("Why do leaves turn red in autumn?", "In the fall, leaves lose chlorophyll and reveal red pigments."),
        ("How can I reverse a list in Python?", "Use items[::-1] to copy a Python list in reverse order."),
        ("¿Cómo se alimentan las ballenas?", "Las ballenas filtran el kril del agua para alimentarse."),
    )
    with tempfile.TemporaryDirectory(dir="build", prefix="embed-gpu-") as tmp:
        model = Path(tmp).resolve() / "chat"
        model.mkdir()
        write_model(model)
        with Server(binary, model, "--embedding-model", f"vectors={weights}") as server:
            def vectors(texts, size, encoding):
                status, _, response, _ = server.post("/v1/embeddings", dict(
                    model="vectors", input=texts, dimensions=size, encoding_format=encoding))
                assert status == 200, response
                result = []
                for idx, item in enumerate(response["data"]):
                    assert item["index"] == idx
                    values = item["embedding"]
                    if encoding == "base64":
                        values = struct.unpack(f"<{size}f", base64.b64decode(values, validate=True))
                    assert len(values) == size and abs(dot(values, values) - 1) < 1e-3
                    result.append(values)
                assert len(result) == len(texts)
                return result

            inputs = ([f"task: search result | query: {q}" for q, _ in pairs] +
                      [f"title: none | text: {d}" for _, d in pairs])
            full = vectors(inputs, 768, "float")
            for size in (128, 256, 512, 768):
                rows = vectors(inputs, size, "base64")
                for x, y in zip(rows, full, strict=True):
                    prefix = y[:size]
                    assert dot(x, prefix) / math.sqrt(dot(prefix, prefix)) > 0.999
                for i, q in enumerate(rows[:len(pairs)]):
                    scores = [dot(q, doc) for doc in rows[len(pairs):]]
                    assert scores.index(max(scores)) == i, (size, i, scores)
                print(f"{size} dimensions: unit norm, matching prefix and {len(pairs)} retrieval pairs")
            # The pinned text encoder counts two special tokens and "earth".
            # This fills its 1,024-token signature. One more token must fail
            # the entire batch, even if a shorter input was already encoded.
            limit = "earth" + " sky" * 1021
            vectors([limit], 128, "float")
            status, _, response, _ = server.post("/v1/embeddings", {
                "model": "vectors", "input": ["ok", limit + " sky"]})
            assert status == 400 and "data" not in response, (status, str(response)[:100])
            # A much longer second item must also leave the handle usable.
            status, _, response, _ = server.post("/v1/embeddings", {
                "model": "vectors", "input": ["ok", "1 " * 16000]})
            assert status == 400 and "data" not in response, (status, str(response)[:100])
            assert dot(vectors([inputs[0]], 768, "float")[0], full[0]) > 0.999
            assert server.post("/v1/chat/completions", chat("hello", 3))[0] == 200


if __name__ == "__main__":
    main(*sys.argv[1:])
