"""Exercise the real CPU-only System One server, including non-chat routing."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

model = Path(sys.argv[1])
config = json.loads((model / "config.json").read_text())
if config["architectures"] != ["NemotronForDecision"]:
    raise ValueError("only the CPU Decision checkpoint can run in this test")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def api(path, body=None, expected=200):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/{path}", data,
                                 {"Content-Type": "application/json"})
    try:
        response = urllib.request.urlopen(req, timeout=240)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        result = json.load(response)
        assert response.status == expected, (response.status, result)
        return result


proc = subprocess.Popen(["build/quench-server", model, "--model-name", "decision",
                         "--port", str(port)])
try:
    for _ in range(200):
        assert proc.poll() is None, "server exited"
        try:
            models = api("models")["data"]
            break
        except urllib.error.URLError:
            time.sleep(.1)
    else:
        raise TimeoutError("Decision startup")
    assert models == [api("models/decision")]
    assert models[0]["quench"]["capabilities"] == ["systemone"]
    api("chat/completions", {"model": "decision", "messages": []}, 400)
    question = {"type": "noul", "instructions": "Does the ticket need urgent attention?"}
    request = {"model": "decision", "state": "The service is down and all users are affected.",
               "questions": {"urgent": question}}
    api("systemone", dict(request, model="unknown"), 404)
    api("systemone", dict(request, state="x" * (1 << 20)), 413)
    api("systemone", dict(request, state="1" * 5000), 400)
    api("systemone", dict(request, questions={"bad": dict(question, criteria={"yes": "ok"})}), 400)
    api("systemone", dict(request, questions={"bad": dict(question, type="score", criteria=["a"])}), 400)
    api("systemone", dict(request, read_kwargs={"decision_attention_layout": "causal"}), 400)
    urgent = api("systemone", request)
    print("Outage", urgent, flush=True)
    assert urgent["usage"] == {"input_tokens": 138, "output_tokens": 0}
    assert urgent["answers"]["urgent"]["noul"] > .8

    request["state"] = {"ticket": "Everything is working. Just sending a thank-you note. No action needed."}
    request["read_kwargs"] = {"decision_attention_layout": "state_sees_no_questions"}
    request["questions"].update({
        "route": {"type": "choice", "instructions": "Which team should receive this?",
                  "criteria": {"incident": "Emergency response", "feedback": "Compliments"}},
        "severity": {"type": "score", "instructions": "Rate the impact on users.",
                     "criteria": ["None", "Partial service loss", "All users blocked"]},
    })
    answers = api("systemone", request)["answers"]
    print("Thank-you", answers)
    assert answers["urgent"]["noul"] < .2
    assert answers["route"]["choice"] == "feedback"
    assert answers["severity"]["score"] < .5
    for key in ("route", "severity"):
        a = answers[key]
        assert abs(sum(a["probabilities"].values()) - 1) < 1e-6
        assert 0 <= a["confidence"] <= 1
finally:
    proc.terminate()
    proc.wait(timeout=10)
