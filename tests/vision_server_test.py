"""Run on an idle Qwen4 server with two distinct, legible PNG/JPEG files.

python3.15 tests/vision_server_test.py http://127.0.0.1:8090/v1 \
    a.jpg "phrase in a" b.png "different phrase in b"
"""
import base64
import json
from pathlib import Path
import sys

from server_test import post, stream


def message(path):
    data = Path(path).read_bytes()
    mime = "png" if data.startswith(b"\x89PNG") else "jpeg"
    uri = f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": "Transcribe the visible text in this screenshot. "
         "Start with the warning or main message. Use the exact words."},
    ]}


def read(base, path, streaming):
    body = {"messages": [message(path)], "max_tokens": 210,
            "enable_thinking": False, "temperature": 0, "presence_penalty": 0}
    if streaming:
        _, text, calls, _, usage, _ = stream(base, body)
        assert not calls
    else:
        status, response = post(base, body)
        assert status == 200, response[:240]
        data = json.loads(response)
        text = data["choices"][0]["message"]["content"]
        usage = data["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    return " ".join(text.casefold().split())


def main(base, first, label1, second, label2):
    for url in ["file:///invalid", "https://example.invalid/", "data:image/png;base64,AA=="]:
        part = {"type": "image_url", "image_url": {"url": url}}
        assert post(base, {"messages": [{"role": "user", "content": [part]}]})[0] == 400
    for kind in ("audio", "audio_url", "video", "video_url"):
        part = {"type": kind, kind: {"url": "https://example.invalid/unsupported"}}
        body = {"messages": [{"role": "user", "content": [part]}], "max_tokens": 1}
        status, raw = post(base, body)
        assert status == 400 and json.loads(raw)["error"]["type"] == "invalid_request_error"
    sample = message(first)
    sample["content"] = sample["content"][:1] * 5
    assert post(base, {"messages": [sample]})[0] == 400
    a = read(base, first, False)
    b = read(base, second, True)
    assert label1.casefold() in a and label2.casefold() in b and a != b
    assert read(base, first, False) == a
    both = message(first)
    both["content"].insert(1, message(second)["content"][0])
    status, data = post(base, {"messages": [both], "max_tokens": 2,
                               "temperature": 0, "enable_thinking": False})
    assert status == 200, data[:240]
    assert json.loads(data)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    status, data = post(base, {"messages": [{"role": "user", "content": "Reply only with HELLO."}],
                               "temperature": 0, "enable_thinking": False, "max_tokens": 20})
    assert status == 200 and "hello" in json.loads(data)["choices"][0]["message"]["content"].lower()
    print("Image validation, transcription, stream, repeat and text recovery passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
