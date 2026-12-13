"""Probe BASE/v1 [--no-dspark] on an isolated --strict-model --cache-tokenizers
server. Use nem as primary, ink and qw as alternates and missing as a broken path.
"""
import json
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server_test import post, stream


def catalog(base, active):
    with urlopen(base + "/models", timeout=20) as response:
        models = {m["id"]: m["quench"] for m in json.load(response)["data"]}
    assert [name for name, m in models.items() if m["active"]] == [active], models
    for name, extra in (("nem", set()), ("ink", {"dspark"}), ("qw", {"dflash2", "mtp"})):
        assert ({"chat", "sampling", "prefix_reuse", "parking", "nvfp4"} | extra
                <= set(models[name]["capabilities"])), models
        assert ("draft_mode" in models[name]) == (name == active)
    if active == "ink" and "--no-dspark" in sys.argv[2:]:
        assert models[active]["draft_mode"] == "copy", models[active]
    print(active, models[active], flush=True)


def load(base, body, expected=200):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = Request(base + "/models/load", data=data,
                      headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urlopen(request, timeout=120) as r:
            status, result = r.status, json.load(r)
    except HTTPError as e:
        status, result = e.code, json.load(e)
    assert status == expected, (status, result)
    return result, time.monotonic() - start


def main(base):
    catalog(base, "nem")
    for invalid in (b'{', b'{"model":"nem","model":"ink"}', {}, {"model": None}, {"model": ""}, {"model": "nem", "extra": True},
                    {"model": "nem\x00other"}):
        load(base, invalid, 400)
    load(base, {"model": "/unknown"}, 404)
    load(base, {"model": "missing"}, 500)
    catalog(base, "nem")
    body = {"messages": [{"role": "user", "content": "What is 2+2?"}],
            "temperature": 0, "max_tokens": 8, "enable_thinking": False}
    # A rejected request must not evict the current engine.
    for invalid in (dict(max_tokens=0), dict(temperature=1e50), dict(stop=[""])):
        status, text = post(base, dict(body, model="ink", **invalid))
        assert status == 400 and json.loads(text)["error"]["type"] == "invalid_request_error"
    catalog(base, "nem")
    for bad in ("unknown", "", None):
        status, text = post(base, dict(body, model=bad), timeout=30)
        assert status == 404 and json.loads(text)["error"]["code"] == "model_not_found", text
    catalog(base, "nem")
    status, text = post(base, body, timeout=30)
    assert status == 200 and json.loads(text)["model"] == "nem", text
    subprocess.run([sys.executable, "tests/nemotron_h_server_test.py", base, "nem",
                    "--broken-model", "missing"], check=True)
    # Compare the full greedy response across visits. Time the second switch
    # from the client's request through the first nonempty streamed delta.
    expected = {}
    for model in ("ink", "qw", "nem"):
        status, text = post(base, dict(body, model="quench/" + model), timeout=120)
        assert status == 200 and json.loads(text)["model"] == "quench/" + model, text
        choice = json.loads(text)["choices"][0]
        message = choice["message"]
        expected[model] = (message.get("reasoning_content") or "",
                           message.get("content") or "", choice["finish_reason"])
        catalog(base, model)
    for model in ("ink", "qw", "nem"):
        reasoning, content, calls, finish, usage, first = stream(
            base, dict(body, model="quench/" + model))
        assert first is not None and not calls and usage, (model, first, calls, usage)
        assert (reasoning, content, finish) == expected[model], (model, content, expected)
        print(f"{model} switch to first delta {first:.3f} s", flush=True)
        catalog(base, model)

    # Explicit selection changes when loading happens. Account for that time
    # separately and compare the first request with the implicit switch.
    for model in ("ink", "qw", "nem"):
        selected, elapsed = load(base, {"model": "quench/" + model})
        assert selected["changed"] and selected["model"]["id"] == model, selected
        assert selected["model"]["quench"]["active"] and selected["load_s"] >= 0
        reasoning, content, calls, finish, usage, first = stream(base, dict(body, model=model))
        assert first is not None and not calls and usage, (model, first, calls, usage)
        assert (reasoning, content, finish) == expected[model], (model, content, expected)
        print(f"{model} explicit load {elapsed:.3f} s, first delta after load {first:.3f} s, "
              f"combined {elapsed + first:.3f} s", flush=True)
        same, _ = load(base, {"model": model})
        assert not same["changed"], same
        status, raw = post(base, dict(body, model=model))
        assert status == 200, raw
        detail = json.loads(raw)["usage"]
        assert detail["prompt_tokens_details"]["cached_tokens"] == detail["prompt_tokens"], detail
        catalog(base, model)


if __name__ == "__main__":
    main(sys.argv[1])
