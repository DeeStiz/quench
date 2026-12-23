#!/usr/bin/env python3.15
"""Record commands in a real terminal and draw the recording as an animated SVG.

    tools/terminal_capture.py record OUT.cast 'quench list' 'quench run MODEL "..."'
    tools/terminal_capture.py draw IN.cast OUT.svg

`record` types each command into bash and saves what the terminal shows, and when,
as an asciicast v2 file. `draw` plays it once at its real speed and then stands
still. A viewer that asks for less motion, or cannot animate, sees the last frame.
"""

import argparse
import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import termios
import time
from xml.sax.saxutils import escape

COLS, ROWS = 88, 60
PROMPT = "$ "
KEY_SECONDS = 0.035  # between typed characters
PAUSE_SECONDS = 0.7  # before a command is typed
FRAME_SECONDS = 1 / 30
LIMIT_SECONDS = 60

FONT, ADVANCE, LINE, PAD = 14, 8.4, 20, 20
COLOURS = {"text": "#E2E8F0", "dim": "#94A3B8", "prompt": "#F97316", "typed": "#F8FAFC"}


def record(path, commands):
    start = time.monotonic()
    pid, terminal = pty.fork()
    if pid == 0:
        os.environ.update(TERM="xterm-256color", PS1=PROMPT, BASH_SILENCE_DEPRECATION_WARNING="1")
        os.execv("/bin/bash", ["bash", "--noprofile", "--norc", "-i"])
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
    events = []

    def watch(quiet, until_prompt=False):
        """Collect output until it has been quiet for that long, at a prompt if asked."""
        while True:
            if select.select([terminal], [], [], quiet)[0]:
                data = os.read(terminal, 65536).decode("utf-8", "replace")
                events.append([round(time.monotonic() - start, 4), "o", data])
            elif not until_prompt or events and events[-1][2].endswith(PROMPT):
                return
            elif time.monotonic() - start > LIMIT_SECONDS:
                os.kill(pid, signal.SIGHUP)
                raise SystemExit(f"no prompt after {LIMIT_SECONDS} seconds; last output: {events[-1:]}")

    watch(0.3, until_prompt=True)
    for command in commands:
        watch(PAUSE_SECONDS)
        for key in command:
            os.write(terminal, key.encode())
            watch(KEY_SECONDS)
        os.write(terminal, b"\n")
        watch(0.3, until_prompt=True)
    os.kill(pid, signal.SIGHUP)  # an interactive bash ignores SIGTERM
    os.close(terminal)
    os.waitpid(pid, 0)
    with open(path, "w", encoding="utf-8") as out:
        head = {"version": 2, "width": COLS, "height": ROWS, "timestamp": int(time.time())}
        out.writelines(json.dumps(line) + "\n" for line in [head, *events])


def play(path):
    """Return the screen as rows of (character, style, time shown)."""
    with open(path, encoding="utf-8") as cast:
        head, *events = map(json.loads, cast)
    rows, row, col, style, begin = [[]], 0, 0, "text", None
    for at, _, data in events:
        begin = at if begin is None else begin
        for part in re.findall(r"\x1b\[[0-9;?]*[A-Za-z]|[^\x1b]", data):
            if part == "\x1b[2m":
                style = "dim"
            elif part in ("\x1b[0m", "\x1b[m"):
                style = "text"
            elif part[0] == "\x1b" and part[-1] in "hl":
                pass  # a mode switch draws nothing
            elif part[0] == "\x1b":
                raise SystemExit(f"this drawing does not know the terminal code {part!r}")
            elif part == "\n":
                row += 1
            elif part == "\r":
                col = 0
            elif part >= " ":
                if col == head["width"]:
                    row, col = row + 1, 0
                while len(rows) <= row:
                    rows.append([])
                line = rows[row]
                line += [(" ", style, 0)] * (col - len(line))
                line[col : col + 1] = [(part, style, at - begin)]
                col += 1
    while rows and not "".join(c for c, *_ in rows[-1]).strip(PROMPT + " "):
        rows.pop()
    return head["width"], rows


def draw(source, target):
    cols, rows = play(source)
    width, height = round(cols * ADVANCE + 2 * PAD), len(rows) * LINE + 2 * PAD
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "<style>",
        f"text{{font:{FONT}px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
        "animation:show 1ms backwards}",
        "@keyframes show{from{opacity:0}}",
        "@media (prefers-reduced-motion:reduce){text{animation:none}}",
        *(f".{name}{{fill:{colour}}}" for name, colour in COLOURS.items()),
        "</style>",
        f'<rect x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="10" fill="#0F172A" stroke="#334155"/>',
    ]
    for y, line in enumerate(rows):
        command = "".join(c for c, *_ in line[: len(PROMPT)]) == PROMPT
        runs = []
        for x, (char, style, at) in enumerate(line):
            if command:
                style = "prompt" if x < len(PROMPT) else "typed"
            frame = round(at / FRAME_SECONDS)
            if runs and runs[-1][1:3] == [style, frame]:
                runs[-1][3] += char
            else:
                runs.append([x, style, frame, char])
        for x, style, frame, chars in runs:
            for words in re.finditer(r"\S+(?: \S+)*", chars):  # wider gaps are drawn by position
                out.append(
                    f'<text class="{style}" x="{PAD + (x + words.start()) * ADVANCE:.1f}" y="{PAD + y * LINE + FONT}" '
                    f'textLength="{len(words[0]) * ADVANCE:.1f}" style="animation-delay:{frame * FRAME_SECONDS:.2f}s">'
                    f"{escape(words[0])}</text>"
                )
    out.append("</svg>")
    with open(target, "w", encoding="utf-8") as svg:
        svg.write("\n".join(out) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_subparsers(dest="action", required=True)
    recorder = action.add_parser("record")
    recorder.add_argument("cast")
    recorder.add_argument("commands", nargs="+")
    drawer = action.add_parser("draw")
    drawer.add_argument("cast")
    drawer.add_argument("svg")
    args = parser.parse_args()
    if args.action == "record":
        record(args.cast, args.commands)
    else:
        draw(args.cast, args.svg)


if __name__ == "__main__":
    main()
