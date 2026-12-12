"""Probe BASE/v1 [--no-dspark] on an isolated --strict-model --cache-tokenizers
server. Use nem as primary, ink and qw as alternates and missing as a broken path.
"""
import json
import subprocess
import sys
from urllib.request import urlopen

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


def main(base):
    catalog(base, "nem")
    body = {"messages": [{"role": "user", "content": "What is 2+2?"}],
            "temperature": 0, "max_tokens": 8, "enable_thinking": False}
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


if __name__ == "__main__":
    main(sys.argv[1])
