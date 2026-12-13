"""Run isolated OpenCode-style repair sessions with real C builds and assertions."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from reasoning_server_test import ask, user


def tool(name, description, *fields):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "required": list(fields),
                           "properties": {f: {"type": "string"} for f in fields}}}}


TOOLS = [tool("glob", "List files by pattern", "pattern"),
         tool("read", "Read a source file", "path"),
         tool("edit", "Replace one exact substring", "path", "oldString", "newString"),
         tool("shell", "Run a command", "command"),
         tool("grep", "Search files", "pattern")]


def build(directory, source, oracle):
    # Only the return expression varies. Permit a single arithmetic expression
    # with one unsigned variable, no statements, directives, calls or comments.
    expr = source.removeprefix("unsigned f(unsigned n) { return ").removesuffix("; }")
    if (source != "unsigned f(unsigned n) { return " + expr + "; }" or
            not re.fullmatch(r"[n0-9uU ()+/%&|<>-]{1,120}", expr) or
            any(x in expr for x in ("//", "++", "--", "n("))):
        raise ValueError("edit outside fixture grammar")
    file = directory / "check.c"
    file.write_text(source + "\nint main(void) { for (unsigned n=0; n<=65536; n++) "
                    "if (f(n) != (" + oracle + ")) return 1; return 0; }\n")
    binary = directory / "check"
    result = subprocess.run(["clang", "-std=c17", "-Werror", str(file), "-o", str(binary)],
                            capture_output=True, timeout=20)
    if result.returncode:
        return "Compilation failed"
    return ("65537 tests passed" if subprocess.run([str(binary)], timeout=5).returncode == 0
            else "Test failed")


def session(directory, mode, name, goal, bug, oracle, lookup):
    path = "src/" + name
    source = "unsigned f(unsigned n) { return " + bug + "; }"
    assert build(directory, source, oracle) == "Test failed"
    first = ("glob with pattern **/" + name if lookup == "glob" else
             "shell with command rg --files -g " + name)
    messages = user(f"Fix {name}. {goal} Inputs are 0 through 65536. First use {first}, "
                    "then read the returned path, edit only the arithmetic return expression "
                    "using n and integer literals, then use shell command make test. "
                    "Use one tool per turn. Finish by reporting the passing count.")
    start = time.monotonic()
    for stage in (lookup, "read", "edit", "shell", "report"):
        msg, stats = ask(messages, tools=TOOLS, reasoning_budget=mode)
        print(json.dumps(dict(task=name, mode=mode, stage=stage, **stats)), flush=True)
        if mode == "steps":
            assert stats["step"] == ("lookup" if stage == "read" else "full")
        calls = msg.get("tool_calls") or []
        if stage == "report":
            assert not calls and "65537" in (msg.get("content") or "").replace(",", "")
            break
        assert len(calls) == 1 and calls[0]["function"]["name"] == stage
        args = json.loads(calls[0]["function"]["arguments"])
        if len(messages) == 1:
            assert args == ({"pattern": "**/" + name} if lookup == "glob" else
                            {"command": "rg --files -g " + name})
            result = path
        elif stage == "read":
            assert args == {"path": path}
            result = source
        elif stage == "edit":
            old = args["oldString"]
            assert args["path"] == path and old and source.count(old) == 1
            source = source.replace(old, args["newString"])
            result = "Applied"
        else:
            assert args == {"command": "make test"}
            result = build(directory, source, oracle)
            assert result == "65537 tests passed", result
        messages.extend([msg, {"role": "tool", "tool_call_id": calls[0]["id"], "content": result}])
    print(json.dumps(dict(task=name, mode=mode, elapsed=round(time.monotonic()-start, 3))), flush=True)


if __name__ == "__main__":
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve GPU first")
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        for mode in ("unlimited", "steps"):
            session(Path(tmp), mode, "pages.c", "Return pages needed for n bytes at 4096 bytes per page.",
                    "n / 4096", "n / 4096 + (n % 4096 != 0)", "glob")
            session(Path(tmp), "steps" if mode == "unlimited" else "unlimited", "ring.c",
                    "Return the next circular index modulo 31.", "(n + 1) & 30", "(n + 1) % 31", "shell")
