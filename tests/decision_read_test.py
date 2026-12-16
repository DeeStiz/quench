"""Exercise the real System One server, including non-chat routing."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

metal = sys.argv[2:] == ["--metal"]
if metal and os.environ.get("QUENCH_SLOT") != "exclusive":
    raise SystemExit("use the guarded decision-gpu-test in an exclusive window")
device = "metal" if metal else "cpu"
model = Path(sys.argv[1])
config = json.loads((model / "config.json").read_text())
if config["architectures"] != ["NemotronForDecision"]:
    raise ValueError("only the Decision checkpoint can run in this test")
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
                         *([] if metal else ["--decision-device", "cpu"]), "--port", str(port)])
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
    assert models[0]["quench"]["device"] == device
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
    assert api("models/decision")["quench"]["active"] == (not metal)
    urgent = api("systemone", request)
    print("Outage", urgent, flush=True)
    assert urgent["usage"] == {"input_tokens": 138, "output_tokens": 0}
    assert api("models/decision")["quench"]["active"]
    # Compare with Accelerate controls. Different dot-product reduction orders
    # can cross activation quantization boundaries in later layers.
    assert abs(urgent["answers"]["urgent"]["noul"] - .99872327) < .02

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
    assert abs(answers["urgent"]["noul"] - .00153320) < .02
    assert answers["route"]["choice"] == "feedback"
    assert abs(answers["route"]["probabilities"]["feedback"] - .99876888) < .02
    assert abs(answers["severity"]["score"] - .00288231) < .02
    for key in ("route", "severity"):
        a = answers[key]
        assert abs(sum(a["probabilities"].values()) - 1) < 1e-6
        assert 0 <= a["confidence"] <= 1
finally:
    proc.terminate()
    proc.wait(timeout=10)

if metal:
    # Only one Metal owner at a time. Exercise the CLI after server shutdown,
    # including the longer-input submission schedule and an invalid library.
    body = json.dumps({"model": "decision", "state": "1" * 3850,
                       "questions": {"urgent": question}}).encode()
    cli = ["build/quench-decision", model, "--device", "metal"]
    result = json.loads(subprocess.check_output(cli, input=body, timeout=240))
    assert 512 < result["usage"]["input_tokens"] <= 4096
    assert 0 <= result["answers"]["urgent"]["noul"] <= 1
    bad = subprocess.run([*cli, "--metallib", "/dev/null"], input=body,
                         capture_output=True, timeout=30)
    assert bad.returncode == 1 and b"cannot open Metal library" in bad.stderr, bad.stderr
