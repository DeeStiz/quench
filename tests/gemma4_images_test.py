"""Pictures through a real server, for every Gemma 4 size and file format.

  QUENCH_SLOT=exclusive python3.15 tests/gemma4_images_test.py SERVER MODEL... [--save FILE]

MODEL is an MLX folder, or a GGUF one with companions/mmproj-*.gguf. The pictures
are drawn here, plus build/dog.jpg, build/jfk.wav and build/flower.mp4 when
present (docs/google-models.md#reproducing-the-checks). --save writes the replies
as JSON, to compare two builds. Loads each model on the GPU: use an exclusive window.
"""
import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zlib

import numpy as np

DIGITS = {"1": "010110010010111", "2": "111001111100111", "4": "101101111001001", "7": "111001010010010"}


def png(pixels):
    height, width, _ = pixels.shape
    rows = np.concatenate([np.zeros((height, 1), np.uint8), pixels.reshape(height, -1)], 1)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes())) + chunk(b"IEND", b""))


def number(text, cell=40):
    """Black digits on white, much wider than high."""
    out = np.full((7 * cell, (4 * len(text) + 1) * cell, 3), 255, np.uint8)
    for i, digit in enumerate(text):
        for k, on in enumerate(DIGITS[digit]):
            if on == "1":
                y, x = 1 + k // 3, 1 + 4 * i + k % 3
                out[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell] = 0
    return png(out)


def shapes():
    """A red circle above a blue square, higher than wide."""
    y, x = np.mgrid[0:960, 0:480]
    out = np.full((960, 480, 3), 255, np.uint8)
    out[(y - 240) ** 2 + (x - 240) ** 2 < 150 ** 2] = 220, 20, 20
    out[(abs(y - 720) < 140) & (abs(x - 240) < 140)] = 20, 40, 220
    return png(out)


FILLER = " ".join(f"Item {i} is in box {i * 7 % 50}." for i in range(180))
SECOND = "What does the second picture show? Answer briefly."
# Case: the parts of its message, "sign" and "shapes" being the pictures, and what
# its reply has to name. tests/gemma4_reply_oracle.py asks the same in 32 bits.
CASES = {
    "number": (["sign", "Which number is written here? Reply with the digits only."], "4271"),
    # The order of two pictures in one message counts. The small models call the
    # shapes a flag, in 32 bits too.
    "two pictures": (["shapes", "sign", SECOND], "4271|number|digit"),
    "the other order": (["sign", "shapes", SECOND], "circle|square|flag"),
    # The picture starts in the second prompt chunk. E4B writes 42771, in 32 bits
    # too, and 26B-A4B in 4 bits talks about the items instead, so any reply passes.
    "after a long text": ([FILLER, "sign", "Which number does the picture show? Digits only."],),
}


def pictures():
    return {"sign": number("4271"), "shapes": shapes()}


def picture(data):
    kind = "png" if data.startswith(b"\x89PNG") else "jpeg"
    return {"type": "image_url",
            "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(data).decode()}}


def user(*parts):
    return {"role": "user", "content": [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]}


def ask(base, messages, stream=False, tokens=80):
    body = {"messages": messages, "temperature": 0, "max_tokens": tokens, "enable_thinking": False,
            "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    request = Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        if not stream:
            reply = json.load(response)
            return reply["choices"][0]["message"]["content"], reply["usage"]
        events = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
    text = "".join(c["delta"].get("content") or "" for e in events for c in e.get("choices", []))
    return text, next(e["usage"] for e in events if e.get("usage"))


def refused(base, part):
    try:
        ask(base, [user(part, "What is this?")])
    except HTTPError as error:
        assert error.code == 400, error.code
        return error.read().decode()
    raise AssertionError("the server took it")


class Server:
    def __init__(self, binary, model, *options):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.log = tempfile.TemporaryFile("w+")
        self.process = subprocess.Popen([binary, model, "--port", str(port), "--capacity", "8192", *options],
                                        stdout=self.log, stderr=subprocess.STDOUT)

    def __enter__(self):
        try:
            for _ in range(900):
                if self.process.poll() is not None:
                    self.log.seek(0)
                    raise RuntimeError("the server stopped: " + self.log.read()[-2000:])
                try:
                    with urlopen(self.base + "/v1/models", timeout=5) as response:
                        self.info = json.load(response)["data"][0]
                    return self
                except URLError:
                    time.sleep(0.1)
            raise RuntimeError("the server did not start")
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def check(server, model):
    replies, wrong, base = {}, [], server.base
    unified = "12b" in Path(model).name.lower()
    caps = set(server.info["quench"]["capabilities"])
    assert "image_input" in caps and ("audio_input" in caps) == ("video_input" in caps) == unified, caps

    def case(name, messages, *words, **options):
        start = time.monotonic()
        text, usage = ask(base, messages, **options)
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(f"  {name}: {usage['prompt_tokens']} tokens, {cached} cached, "
              f"{time.monotonic() - start:.2f} s: {text!r}", flush=True)
        replies[name] = text
        low = text.lower().replace(",", "")
        if not all(any(w in low for w in word.split("|")) for word in words):
            print(f"  WRONG: expected {words}", flush=True)
            wrong.append(name)
        return text, cached

    case("text", [user("What is 2+2? Reply with only the number.")], "4")
    drawn = {name: picture(data) for name, data in pictures().items()}
    question = [user(drawn["shapes"], "Which shapes are in this picture, from top to bottom, "
                                      "and which colour has each?")]
    # The 12B calls this red pink in 4 bits, as it did before GGUF projectors.
    text, cached = case("shapes", question, "red|pink", "circle", "blue", "square")
    assert cached == 0 and 0 <= text.lower().find("circle") < text.lower().find("square")
    # The next turn still has the picture. A request with media is read from the start.
    question += [{"role": "assistant", "content": text}, user("Which of the two is blue? One word.")]
    case("next turn", question, "square")
    for name, (parts, *words) in CASES.items():
        case(name, [user(*(drawn.get(part, part) for part in parts))], *words, stream=name == "two pictures")
    if (dog := Path("build/dog.jpg")).exists():
        case("dog", [user(picture(dog.read_bytes()), "What animal is in this photo? One word.")],
             "dog|samoyed|canine")
    sound, film = Path("build/jfk.wav"), Path("build/flower.mp4")
    if sound.exists() and film.exists():
        audio = {"type": "input_audio", "input_audio": {
            "format": "wav", "data": base64.b64encode(sound.read_bytes()).decode()}}
        video = {"type": "video_url", "video_url": {
            "url": "data:video/mp4;base64," + base64.b64encode(film.read_bytes()).decode()}}
        if unified:
            case("sound", [user("Transcribe the following English speech verbatim. Output only the "
                                "transcript on one line, with no commentary.", audio)],
                 "ask not what your country can do for you")
            case("video", [user(video, "What is the main subject of this video? One short sentence.")],
                 "flower|bloom|bee")
        else:
            assert "audio" in refused(base, audio) and "video" in refused(base, video)
    case("text again", [user("What is 2+2? Reply with only the number.")], "4")
    assert replies["text again"] == replies["text"]
    return replies, wrong


def main(binary, *models):
    assert os.environ.get("QUENCH_SLOT") == "exclusive", "needs an exclusive GPU window"
    save = None
    if "--save" in models:
        at = models.index("--save")
        save, models = models[at + 1], models[:at] + models[at + 2:]
    replies, failed = {}, []
    for model in models:
        start = time.monotonic()
        print(Path(model).name, flush=True)
        try:
            with Server(binary, model) as server:
                replies[Path(model).name], wrong = check(server, model)
                failed += [f"{Path(model).name}: {name}" for name in wrong]
        except (AssertionError, RuntimeError, HTTPError) as error:
            print(f"  FAILED: {error!r}", flush=True)
            failed.append(Path(model).name)
        print(f"  {time.monotonic() - start:.0f} s", flush=True)
        if save:
            Path(save).write_text(json.dumps(replies, indent=1))
    assert not failed, failed
    print("Pictures were described correctly by every model")


if __name__ == "__main__":
    main(*sys.argv[1:])
