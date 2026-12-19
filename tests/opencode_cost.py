"""Count local chat prompt components without printing request content."""
import copy
import json
from pathlib import Path
import re
import subprocess
import sys


def render(model, request):
    keys = ("messages", "tools", "reasoning_effort", "quench_compact_tools")
    body = {k: request[k] for k in keys if k in request}
    raw = subprocess.check_output(["build/chat_cli", model], text=True, input=json.dumps(body)+"\n")
    return json.loads(raw)["ids"]


def profile(model, request, other):
    # Use marginal costs in a fixed order. The tokenizer can join across boundaries.
    body = copy.deepcopy(request)
    system, user = body["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    assert isinstance(system["content"], str) and isinstance(user["content"], str)
    ids = render(model, body)
    stats = {"total": len(ids), "tools": len(body["tools"])}
    if other:
        peer = render(model, other)
        stats["shared_prefix"] = next((i for i, (a, b) in enumerate(zip(ids, peer))
                                       if a != b), min(len(ids), len(peer)))
    previous = len(ids)

    def record(key):
        nonlocal previous
        n = len(render(model, body))
        stats[key] = previous - n
        previous = n

    for tool in body["tools"]:
        if "description" in tool["function"]:
            tool["function"]["description"] = ""
    record("descriptions")
    del body["tools"]
    record("tool_schemas_and_template")
    system["content"] = re.sub(r"(?ms)^<!-- build-agent-rules SHA256 [0-9a-f]{64} -->\r?\n"
                               r".*?^<!-- /build-agent-rules -->\r?$", "", system["content"])
    record("build_rules")
    for tag in ("available_skills", "env"):
        system["content"] = re.sub(f"<{tag}>.*?</{tag}>", "", system["content"], flags=re.S)
        record(tag)
    system["content"] = re.sub(r"(?ms)^# Code Mode\n.*?(?=^Use the skill tool)", "",
                               system["content"], count=1)
    record("code_mode")
    body["messages"].pop(0)
    record("remaining_system")
    stats["user_and_framing"] = previous
    return stats


if __name__ == "__main__":
    model = sys.argv[1]
    requests = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]
    if not 1 <= len(requests) <= 2:
        raise SystemExit("usage: opencode_cost.py MODEL_DIR REQUEST.json [PEER.json]")
    for compact in (False, True):
        for req in requests:
            req["quench_compact_tools"] = compact
        print(json.dumps(dict(compact=compact, **profile(model, requests[0],
                                                        requests[1] if len(requests) > 1 else None))))
