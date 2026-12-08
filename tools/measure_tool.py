"""Measure the frozen 64K request on an isolated local oMLX server."""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from urllib.request import Request, urlopen

REQUEST_SHA256 = "9e69b52150ecda829cb621cea71c593592400634e3ecdf50cf20922d0c8e4ae0"


def measure(port, key, body):
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if digest != REQUEST_SHA256:
        raise ValueError("request differs from the frozen 64K workload")
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        data=json.dumps(body).encode(),
    )
    request_started_unix_ns = time.time_ns()
    start = time.monotonic()
    first = usage = finish = None
    text, calls = [], {}
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    text.append(delta["content"])
                for fragment in delta.get("tool_calls", []):
                    received = time.monotonic()
                    call = calls.setdefault(
                        fragment["index"], {"name": "", "arguments": ""}
                    )
                    function = fragment.get("function", {})
                    for field in call:
                        call[field] += function.get(field) or ""
                    if first is None:
                        first = received
                finish = choice.get("finish_reason") or finish
    end = time.monotonic()
    if first is None or text or len(calls) != 1 or finish != "tool_calls":
        raise ValueError("expected a single tool call and no visible text")
    call = next(iter(calls.values()))
    if call["name"] != "lookup_inventory" or json.loads(call["arguments"]) != {
        "station": "Cedar"
    }:
        raise ValueError(f"wrong tool call: {call}")
    if not usage or usage["prompt_tokens"] != 65536:
        raise ValueError(f"incorrect usage: {usage}")
    return {
        "input_sha256": digest,
        "request_started_unix_ns": request_started_unix_ns,
        "ttft_s": first - start,
        "wall_s": end - start,
        "usage": usage,
        "call": call,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--archive", type=Path, help="reserve a dated run directory")
    parser.add_argument("--backend", choices=("omlx", "native"), default="omlx")
    parser.add_argument("--revision", help="exact serving engine revision")
    parser.add_argument("--checkpoint", help="served checkpoint identifier")
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    body = json.loads(args.request.read_bytes())
    key = args.key_file.read_text().strip()
    if (args.archive is None) == (args.output is None):
        parser.error("provide exactly one output file or --archive")
    if args.archive is not None:
        if not args.revision or not args.checkpoint:
            parser.error("--archive requires --revision and --checkpoint")
        now = datetime.now(UTC)
        args.archive.mkdir(parents=True, exist_ok=True)
        folder = Path(
            mkdtemp(dir=args.archive, prefix=f"{now:%Y%m%dT%H%M%SZ}-{args.backend}-")
        )
        print(folder, flush=True)
        (folder / "run.json").write_text(
            json.dumps(
                {
                    "started_utc": now.isoformat(),
                    "kind": "server",
                    "backend": args.backend,
                    "engine_revision": args.revision,
                    "checkpoint": args.checkpoint,
                    "request_sha256": REQUEST_SHA256,
                },
                indent=2,
            )
            + "\n"
        )
        args.output = folder / "client.jsonl"
    else:
        folder = None
    completed = False
    try:
        with args.output.open("x") as f:
            for mode in ("cold", "warm"):
                result = measure(args.port, key, body)
                cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
                if (mode == "cold" and cached != 0) or (mode == "warm" and cached <= 0):
                    raise ValueError(
                        f"unexpected prefix cache state for {mode}: {cached}"
                    )
                print(json.dumps({"mode": mode, **result}), file=f, flush=True)
        completed = True
    finally:
        if folder is not None:
            (folder / "outcome.json").write_text(
                json.dumps(
                    {
                        "finished_utc": datetime.now(UTC).isoformat(),
                        "status": "finished" if completed else "incomplete",
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
