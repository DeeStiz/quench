"""Prompts from the chat templates of real checkpoints (src/chat_template.c)
against transformers' apply_chat_template(): the text and the token IDs.

Usage: python tests/chat_template_models_test.py [--renderers] build/chat_cli MODEL...

This reads tokenizers and templates, not weights, and passes over models
without a chat template. --renderers also lists where the renderer that Quench
has for a family today (src/chat_*.c) gives another prompt than the template.

The IDs differ from the reference's in one intended way: the name of a control
token inside a message, such as <think>, stays text.
"""
import copy
import difflib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import transformers

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a \"city\" <now>",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "Such as Zürich"},
        "days": {"type": "integer", "default": 3},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"]}}}
PING = {"type": "function", "function": {
    "name": "ping", "description": "Checks the connection",
    "parameters": {"type": "object", "properties": {}}}}
TOOLS = [WEATHER, PING]


def message(role, content=None, **more):
    return {"role": role, **({} if content is None else {"content": content}), **more}


def call(name, arguments, ident):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


USER = message("user", "What is the weather in Zürich?")
SYSTEM = message("system", "You are brief.")
ASK = call("get_weather", '{"city": "Zürich", "days": 2}', "call_1")
RESULT = message("tool", '{"celsius": 21.5}', tool_call_id="call_1", name="get_weather")
CASES = {
    "question": {"messages": [USER]},
    "system message": {"messages": [SYSTEM, USER]},
    "developer message": {"messages": [message("developer", "You are brief."), USER]},
    "spaces": {"messages": [message("system", " \n Be brief. \n"),
                            message("user", "\n  Hi  \n\n")]},
    "characters": {"messages": [message(
        "user", "cafe\u0301 日本語 🎉👩\u200d💻 12345678 + 3.14?\tI'll we've\r\n\n"
                "  x = {'a': [1, 2]};")]},
    "template syntax": {"messages": [
        message("user", "{{ messages }} {% if x %} {# c #} &amp; <b>")]},
    "turns": {"messages": [USER, message("assistant", "Sunny."), message("user", "And Bern?")]},
    "reasoning": {"messages": [
        USER, message("assistant", "Sunny.", reasoning_content="They want the weather."),
        message("user", "And Bern?")]},
    "reasoning in the text": {"messages": [
        USER, message("assistant", "<think>\nThey want the weather.\n</think>\n\nSunny."),
        message("user", "And Bern?")]},
    "parts": {"messages": [message("user", [{"type": "text", "text": "What is "},
                                            {"type": "text", "text": "this?"}])]},
    "null values": {"messages": [
        USER,
        message("assistant", "Sunny.", tool_calls=None, reasoning_content=None, refusal=None),
        message("user", "And Bern?", name=None)]},
    "tools": {"messages": [USER], "tools": TOOLS},
    "system message and tools": {"messages": [SYSTEM, USER], "tools": TOOLS},
    "call": {"messages": [USER, message("assistant", "", tool_calls=[ASK]), RESULT],
             "tools": TOOLS},
    "call without content": {"messages": [
        USER, message("assistant", tool_calls=[call("ping", "", "call_1")]), RESULT],
        "tools": TOOLS},
    "reasoning and calls": {"messages": [
        SYSTEM, USER,
        message("assistant", reasoning_content="I need the tool.", tool_calls=[ASK]), RESULT,
        message("assistant", "21.5 °C."), message("user", "Thanks. Ping?"),
        message("assistant", reasoning_content="Another tool.",
                tool_calls=[call("ping", "{}", "call_2")]),
        message("tool", "pong", tool_call_id="call_2", name="ping")], "tools": TOOLS},
    "two calls": {"messages": [
        USER, message("assistant", "Both.", tool_calls=[ASK, call("ping", "{}", "call_2")]),
        RESULT, message("tool", "pong", tool_call_id="call_2", name="ping")], "tools": TOOLS},
    "finished": {"messages": [USER, message("assistant", "Sunny.")],
                 "add_generation_prompt": False},
    "two users": {"messages": [USER, message("user", "Well?")]},
}
VARIABLES = [{}, {"enable_thinking": False}, {"enable_thinking": True, "reasoning_effort": "low"}]


def requests():
    for name, case in CASES.items():
        for variables in VARIABLES:
            yield name, case, variables


def as_the_template_sees_it(messages, template, form):
    """The changes that src/chat_template.c makes, apart from the null values
    that transformers drops as well. A message without content gets an empty one
    in form 1, and arguments are JSON text in form 2."""
    messages = copy.deepcopy(messages)
    for m in messages:
        if m["role"] == "developer" and not re.search("""['"]developer['"]""", template):
            m["role"] = "system"
        if isinstance(m.get("content"), list):
            m["content"] = "".join(part["text"] for part in m["content"])
        if form and m.get("content") is None:
            m["content"] = ""
        for c in m.get("tool_calls") or []:
            arguments = c["function"]["arguments"] or "{}"
            c["function"]["arguments"] = arguments if form == 2 else json.loads(arguments)
        if m.get("reasoning_content"):
            m["reasoning"] = m["thinking"] = m["reasoning_content"]
    return messages


def reference(tokenizer, case, variables):
    """(text, None), or (None, reason) when the template turns the request down."""
    why = None
    for form in range(3):
        messages = as_the_template_sees_it(case["messages"], tokenizer.chat_template, form)
        try:
            return tokenizer.apply_chat_template(
                messages, tools=case.get("tools"), tokenize=False,
                add_generation_prompt=case.get("add_generation_prompt", True), **variables), None
        except Exception as e:  # whatever Jinja2, Python or the template raises
            why = why or f"{type(e).__name__}: {e}"
    return None, why


def ask(cli, model, lines):
    run = subprocess.run([cli, str(model)], input="".join(json.dumps(x) + "\n" for x in lines),
                         capture_output=True, text=True, encoding="utf-8")
    answers = [json.loads(line) for line in run.stdout.split("\n") if line]
    if run.returncode or len(answers) != len(lines):
        raise SystemExit(f"{model.name}: exit {run.returncode}\n{run.stderr[-2000:]}")
    return answers


def control_names_stay_text(cli, model, tokenizer, now):
    """Asks about the control tokens of the prompt itself."""
    encode = lambda messages, **more: tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False, **more)
    control = set(tokenizer.added_tokens_decoder)
    names = [tokenizer.added_tokens_decoder[i].content for i in dict.fromkeys(encode([USER]))
             if i in control]
    messages = [message("user", f"What do {' and '.join(names)} do?")]
    [answer] = ask(cli, model, [{"messages": messages, "template": {}, "now": now}])
    want, got = encode(messages, sanitize_control_tokens=True), answer.get("ids", [])
    # The reference splits the text at the names, so only the control tokens
    # and the text have to agree.
    if [i for i in got if i in control] != [i for i in want if i in control] or \
            tokenizer.decode(got) != tokenizer.decode(want):
        return [("control tokens in a message", {}, want, answer)]
    return []


def difference(want, got):
    lines = difflib.unified_diff(want.split("\n"), got.split("\n"), "want", "got", lineterm="", n=0)
    return "\n".join("    " + line for line in list(lines)[2:14])


def check(cli, model, tokenizer, now):
    lines = [{**case, "template": variables, "now": now} for _, case, variables in requests()]
    names = [token.content for token in tokenizer.added_tokens_decoder.values()]
    failures = []
    refused = as_text = 0
    for (name, case, variables), answer in zip(requests(), ask(cli, model, lines)):
        text, why = reference(tokenizer, case, variables)
        no_tools = "doesn't take tools" in answer.get("error", "")
        if text is None or no_tools:
            # The reference drops tools that its template has no place for.
            refused += 1
            if "error" not in answer or (no_tools and "tools" not in case):
                failures.append((name, variables, why, answer))
        elif answer.get("text") != text:
            failures.append((name, variables, text, answer))
        else:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            typed = any(n in json.dumps(case["messages"], ensure_ascii=False) for n in names)
            if answer["ids"] == ids:
                continue
            if typed and tokenizer.decode(answer["ids"]) == text:
                as_text += 1
            else:
                at = next((i for i, (a, b) in enumerate(zip(ids, answer["ids"])) if a != b),
                          min(len(ids), len(answer["ids"])))
                pieces = [tokenizer.convert_ids_to_tokens(x[at:at + 6])
                          for x in (ids, answer["ids"])]
                failures.append((name, variables, f"IDs at {at}: {pieces[0]}", f"{pieces[1]}"))
    failures += control_names_stay_text(cli, model, tokenizer, now)
    print(f"{model.name}: {len(lines) - refused} prompts ({as_text} with a control token's name "
          f"kept as text), {refused} refused, {len(failures)} different")
    for name, variables, want, got in failures[:6]:
        print(f"  {name} {variables}")
        if isinstance(got, dict) and "text" in got and isinstance(want, str):
            print(difference(want, got["text"]))
        else:
            print(f"    want {want!r}\n    got  {got!r}"[:1500])
    return len(failures)


def renderer_requests():
    """The same requests in the form of both, with the settings that the server
    decides on. A template ignores variables it doesn't know."""
    for thinking in (False, True):
        for preserve in (False, True):
            settings = {"enable_thinking": thinking, "preserve_thinking": preserve}
            for name, case in CASES.items():
                yield (f"{name} (thinking {thinking}, preserve {preserve})", {**case, **settings},
                       {**case, "template": {**settings, "truncate_history_thinking": not preserve}})


def compare_renderers(cli, model):
    """Lists where today's renderer and the template disagree."""
    cases = list(renderer_requests())
    today = ask(cli, model, [asked for _, asked, _ in cases])
    template = ask(cli, model, [asked for _, _, asked in cases])
    if all("no known chat format" in answer.get("error", "") for answer in today):
        return
    same_text = same_ids = 0
    groups = {}
    for (name, _, _), want, got in zip(cases, template, today):
        if "text" in want and want == got:
            same_text += 1
            same_ids += 1
            continue
        if "text" in want and want["text"] == got.get("text"):
            same_text += 1
            shown = "    the same text with other IDs"
        elif "text" in want and "text" in got:
            shown = difference(want["text"], got["text"])
        else:
            shown = "\n".join(f"    {side}: {answer.get('error', 'renders')}"
                              for side, answer in (("template", want), ("today", got)))
        groups.setdefault(shown, []).append(name)
    print(f"{model.name}: today's renderer gives the same text for {same_text} of {len(cases)} "
          f"requests, and the same IDs for {same_ids}")
    for shown, names in groups.items():
        print(f"  {', '.join(names)}\n{shown}")


def main():
    arguments = sys.argv[1:]
    renderers = "--renderers" in arguments
    cli, *models = [a for a in arguments if a != "--renderers"]
    failed = checked = 0
    for model in map(Path, models):
        try:
            tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(model)
        except (OSError, ValueError):
            continue  # not a tokenizer.json
        if not tokenizer.chat_template:
            continue
        checked += 1
        failed += check(cli, model, tokenizer, int(time.time()))
        if renderers:
            compare_renderers(cli, model)
    if failed or not checked:
        raise SystemExit(f"{failed} prompts differ in {checked} models")
    print(f"chat templates: ok ({checked} models)")


if __name__ == "__main__":
    main()
