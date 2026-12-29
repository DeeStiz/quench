"""Image edits and transcriptions through the real HTTP path, with stub lanes in
place of the models: no model and no GPU.

    make server-media-http-test
    python3.15 tests/server_media_http_test.py build/quench-server-stub \\
        build/stub_image_lane.dylib build/stub_voice_lane.dylib

A field that would change the result is followed or refused by name, and a
picture is not started for a client that left.
"""
import base64
import contextlib
import json
import os
import socket
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

import server_queue_http_test as base
from server_queue_http_test import Server, check, read_all, write_model

BOUNDARY = "----quench-test"


def form(*fields):
    """(name, value) pairs; bytes are sent as a file."""
    body = b""
    for name, value in fields:
        file = isinstance(value, bytes)
        body += (f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"'
                 + (f'; filename="{name}.bin"\r\nContent-Type: application/octet-stream' if file else "")
                 + "\r\n\r\n").encode() + (value if file else value.encode()) + b"\r\n"
    return body + f"--{BOUNDARY}--\r\n".encode()


def connect(server, path, body, kind=f"multipart/form-data; boundary={BOUNDARY}"):
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=30)
    sock.sendall(f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {kind}\r\n"
                 f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    return sock


def ask(server, path, body, **kind):
    with contextlib.closing(connect(server, path, body, **kind)) as sock:
        head, _, rest = read_all(sock).partition(b"\r\n\r\n")
    return int(head.split()[1]), head.decode(), rest


def gray_png(width, height):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = zlib.compress(bytes((width + 7) // 8 + 1) * height)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 1, 0, 0, 0, 0))
            + chunk(b"IDAT", rows) + chunk(b"IEND", b""))


def edits(server):
    image, prompt = ("image", b"PNG"), ("prompt", "make it blue")

    def edit(*fields):
        status, _, body = ask(server, "/v1/images/edits", form(*fields))
        return status, json.loads(body)

    status, reply = edit(image, prompt)
    check("an edit", status == 200 and base64.b64decode(reply["data"][0]["b64_json"]) == b"prompt=12 image=3",
          (status, reply))
    status, reply = edit(("image[]", b"PNG"), prompt, ("n", "1"), ("response_format", "b64_json"), ("mask", ""),
                         ("stream", "false"), ("background", "auto"), ("output_format", "png"), ("quality", "high"),
                         ("user", "me"), ("size", "512x512"))
    check("fields that ask for what it does anyway", status == 200, (status, reply))
    status, reply = edit(("image", gray_png(8064, 6048)), prompt)
    check("a 48-megapixel picture", status == 200, (status, reply))
    status, reply = edit(("image", gray_png(10000, 5001)), prompt)
    check("a larger one is refused", status == 400 and "50 megapixels" in reply["error"]["message"], (status, reply))
    status, reply = edit(image, prompt, ("seed", "42"))
    check("the seed is used", status == 200 and reply["quench"]["seed"] == 42, (status, reply))
    status, reply = edit(image, ("prompt", "x" * 8192))
    check("the longest prompt", status == 200
          and base64.b64decode(reply["data"][0]["b64_json"]).startswith(b"prompt=8192 "), (status, reply))
    for name, fields in {
        "mask": [("mask", b"PNG")], "n=1": [("n", "2")], "seed": [("seed", "-1")], "one image": [image],
        "stream": [("stream", "true")], "background": [("background", "transparent")],
        "output_format": [("output_format", "webp")], "size": [("width", "512")],
        "response_format": [("response_format", "url")],
    }.items():
        status, reply = edit(image, prompt, *fields)
        check(f"refused by name: {fields[0][0]}", status == 400 and name in reply["error"]["message"],
              (status, reply))
    status, reply = edit(image, ("prompt", "x" * 8193))
    check("a prompt is never cut", status == 400 and "8192" in reply["error"]["message"], (status, reply))
    status, reply = edit(prompt)
    check("no image", status == 400 and "image and prompt" in reply["error"]["message"], (status, reply))


def transcripts(server):
    sound = ("file", b"RIFF\x04\x00\x00\x00WAVE")

    def hear(*fields):
        return ask(server, "/v1/audio/transcriptions", form(sound, *fields))

    for fields in ([], [("response_format", "json"), ("language", "en"), ("prompt", ""), ("temperature", "0")],
                   [("language", "en-US")], [("language", "English")]):
        status, _, body = hear(*fields)
        check(f"a transcript with {fields}", status == 200 and json.loads(body)["text"] == "hello there",
              (status, body))
    status, head, body = hear(("response_format", "text"))
    check("a transcript as text", status == 200 and "Content-Type: text/plain" in head and body == b"hello there",
          (status, head, body))
    for name, value in (("response_format", "srt"), ("response_format", "verbose_json"), ("language", "de"),
                        ("prompt", "Names: Ada"), ("stream", "true"), ("timestamp_granularities[]", "word")):
        status, _, body = hear((name, value))
        check(f"refused by name: {name}={value}", status == 400 and name in json.loads(body)["error"]["message"],
              (status, body))
    said = {"audio_b64": base64.b64encode(sound[1]).decode()}
    for extra, want in (({"language": "en", "stream": False, "prompt": None}, 200), ({"language": "fr"}, 400),
                        ({"stream": True}, 400)):
        status, _, body = ask(server, "/v1/audio/transcriptions", json.dumps({**said, **extra}).encode(),
                              kind="application/json")
        check(f"the same fields in JSON: {extra}", status == want, (status, body))


def abandoned(server):
    first = connect(server, "/v1/images/edits", form(("image", b"PNG"), ("prompt", "first")))
    deadline = time.monotonic() + 10
    while "stub: picture first" not in server.log() and time.monotonic() < deadline:
        time.sleep(0.01)
    connect(server, "/v1/images/edits", form(("image", b"PNG"), ("prompt", "nobody"))).close()
    connect(server, "/v1/images/generations", b'{"prompt": "nobody"}', kind="application/json").close()
    half = connect(server, "/v1/images/edits", form(("image", b"PNG"), ("prompt", "half")))
    half.shutdown(socket.SHUT_WR)
    with contextlib.closing(first), contextlib.closing(half):
        check("the first picture", read_all(first).startswith(b"HTTP/1.1 200 OK"))
        raw = read_all(half)
        check("a half-closed client gets its picture", b"HTTP/1.1 200 OK" in raw, raw[:200])
    while server.log().count("the client left") < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    log = server.log()
    check("no picture is started for a client that left", "stub: picture nobody" not in log
          and log.count("the client left") == 2, log)


def resized_after_eviction(server):
    """A new context is planned like any other when a media lane closed the chat model."""
    status, _, body = ask(server, "/v1/images/edits", form(("image", b"PNG"), ("prompt", "first")))
    check("a picture closes the chat model", status == 200 and "evicted LLM lane" in server.log(), body[:200])
    status, _, reply, _ = server.post("/v1/models/load", {"model": "stub", "context_length": 16384})
    check("the chat model opens at the new context", status == 200 and reply["model"]["context_length"] == 16384
          and "now holds 16384 tokens" in server.log(), reply)


def main():
    binary, image, voice = (str(Path(arg).resolve()) for arg in sys.argv[1:4])
    Path("build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="build", prefix="media-http-") as tmp:
        model = Path(tmp).resolve() / "stub-model"
        model.mkdir()
        write_model(model)
        flags = ["--image-lane-lib", image, "--image-model", f"pictures={model}",
                 "--voice-lane-lib", voice, "--asr-model", f"ears={model}"]
        with Server(binary, model, *flags) as server:
            edits(server)
            transcripts(server)
        with Server(binary, model, *flags, "--gpu-budget-gib", "0") as server:
            resized_after_eviction(server)
        os.environ["QUENCH_STUB_IMAGE_MS"] = "700"
        with Server(binary, model, *flags) as server:
            abandoned(server)
    if base.failures:
        raise SystemExit(f"{base.failures} check(s) failed")
    print("server media over HTTP: passed")


if __name__ == "__main__":
    main()
