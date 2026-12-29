"""Time four coding requests on chat models of a running Quench server.

    python3.15 tools/coding_bench.py results.jsonl MODEL [MODEL ...] [--url URL] [--effort default]

Every model gets the same greedy requests (low effort unless overridden): write a
module, edit a whole file, find a planted bug in two C files, then write a test
for it in the same conversation. The files come from a fixed commit, so later
runs send the same text. Replies are saved but not run or graded. The server
log has the decode speed and the accepted drafts of each request.
"""

import argparse
import json
import subprocess
import time
import urllib.request

COMMIT = "73c682adfb0ae517b880ec4fb73475c9cd7e0b54"
RIGHT = "q->waiting[i].turn < q->waiting[best].turn"
LIMITS = {"write": 2500, "edit": 3500, "fix": 1500, "test": 1200}

WRITE = """Write a Python 3 module with a class TTLCache(capacity, ttl, clock=time.monotonic).
- put(key, value) stores a value for ttl seconds. Writing an existing key replaces the value and restarts its time.
- get(key, default=None) returns the value, or the default when the key is missing or expired. A successful get makes the key the most recently used, but does not extend its time.
- When the cache is full, put removes expired entries first, then the least recently used one.
- len(cache) counts only entries that have not expired.
- A capacity below 1 or a ttl of 0 or less raises ValueError.
Add unittest tests with a fake clock in the same file. Reply with one Python code block and nothing else."""
EDIT = """Here is tools/terminal_capture.py:

```python
{}```

Rename the function record to record_session everywhere it is called. Add an option --limit SECONDS to the record command, default 60, and pass it to record_session as a parameter in place of the constant LIMIT_SECONDS, which goes away. Change nothing else. Reply with the complete file in one Python code block and nothing else."""
FIX = """Two files of a C server follow.

src/logit_sampler.c:
```c
{}```

src/server_queue.c:
```c
{}```

Bug report: when several clients wait, the one that joined the round last runs first, and clients that have waited longest starve. Find the bug. Explain the cause in two or three sentences, then give the corrected function in one C code block."""
TEST = "Now write one C test function that would have caught this, using only the sq_ functions and assert. Reply with one C code block and nothing else."


def source(path):
    return subprocess.run(["git", "show", f"{COMMIT}:{path}"], check=True, capture_output=True, text=True).stdout


def prompts():
    queue = source("src/server_queue.c")
    assert queue.count(RIGHT) == 1
    return {
        "write": WRITE,
        "edit": EDIT.format(source("tools/terminal_capture.py")),
        "fix": FIX.format(source("src/logit_sampler.c"), queue.replace(RIGHT, RIGHT.replace("<", ">"))),
        "test": TEST,
    }


def ask(url, model, messages, limit, effort="low"):
    body = {
        "model": model, "messages": messages, "max_tokens": limit, "temperature": 0,
        "reasoning_effort": effort, "stream": True, "stream_options": {"include_usage": True},
    }
    if effort == "default":
        del body["reasoning_effort"]
    request = urllib.request.Request(
        url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    reply = {"first_s": None, "answer_s": None, "finish": None, "usage": None, "reasoning": "", "text": ""}
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            reply["usage"] = event.get("usage") or reply["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                text, reasoning = delta.get("content") or "", delta.get("reasoning_content") or ""
                now = round(time.monotonic() - start, 3)
                if text or reasoning:
                    reply["first_s"] = reply["first_s"] or now
                if text:
                    reply["answer_s"] = reply["answer_s"] or now
                reply["text"] += text
                reply["reasoning"] += reasoning
                reply["finish"] = choice.get("finish_reason") or reply["finish"]
    return reply | {"total_s": round(time.monotonic() - start, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--effort", choices=["default", "none", "low", "medium", "high", "xhigh"],
                        default="low", help="send low unless specified, use 'default' for the server profile")
    args = parser.parse_args(argv)
    tasks = prompts()
    with open(args.output, "x", encoding="utf-8") as output:
        for model in args.models:
            ask(args.url, model, [{"role": "user", "content": "Say ok."}], 8, args.effort)  # loads the model
            messages = []
            for task, prompt in tasks.items():
                if task != "test":
                    messages = []
                messages.append({"role": "user", "content": prompt})
                reply = ask(args.url, model, messages, LIMITS[task], args.effort)
                messages.append({"role": "assistant", "content": reply["text"]})
                output.write(json.dumps({"model": model, "task": task, "effort": args.effort} | reply) + "\n")
                output.flush()
                print(f"{model} {task}: {reply['usage']['prompt_tokens']} in, {reply['usage']['completion_tokens']} out, "
                      f"first {reply['first_s']} s, answer {reply['answer_s']} s, total {reply['total_s']} s, {reply['finish']}")


if __name__ == "__main__":
    main()
