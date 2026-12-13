"""Replay a local OpenCode catalog on a two-file repair. Never execute shell calls."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from reasoning_server_test import ask


def test_files(root, files):
    # The model can fix the spelling and change one unsigned arithmetic
    # expression. All includes, declarations and the test runner are fixed.
    header = files["pages.h"].strip()
    assert header in ("#define PAGE_BYTE 4096u", "#define PAGE_BYTES 4096u")
    impl = files["pages.c"].strip()
    match = re.fullmatch(r'#include "pages.h"\s+unsigned pages\(unsigned n\)\s*'
                         r'\{\s*return ((?:PAGE_BYTES|[n0-9uU ()+/%-]){1,120});\s*\}', impl)
    assert match and not any(op in impl for op in ("//", "++", "--"))
    (root / "pages.h").write_text(header + "\n")
    (root / "pages.c").write_text(impl + """
int main(void) {
  for (unsigned n = 0; n <= 65536; ++n)
    if (pages(n) != n / 4096 + (n % 4096 != 0)) return 1;
  return 0;
}
""")
    binary = root / "check"
    build = subprocess.run(["clang", "-std=c17", "-Werror", "pages.c", "-o", "check"],
                           cwd=root, capture_output=True, text=True, timeout=20)
    if build.returncode:
        assert "undeclared identifier 'PAGE_BYTES'" in build.stderr
        return build.stderr
    if subprocess.run([str(binary.resolve())], timeout=5).returncode:
        return "Regression failed. Check page rounding on partial pages."
    return "65537 tests passed"


def run(root, request, compact):
    files = {"pages.h": "#define PAGE_BYTE 4096u",
             "pages.c": '#include "pages.h"\nunsigned pages(unsigned n) { return n / PAGE_BYTES; }'}
    messages = [m for m in request["messages"] if m["role"] == "system"]
    assert len(messages) == 1
    messages.append(dict(role="user", content=(
        "Repair the page counter for inputs 0 through 65536 bytes. Use relative paths. "
        "Read pages.h then pages.c. Run make test. Fix the compiler error by renaming "
        "the header macro to PAGE_BYTES only. Run make test again. Then correct the return "
        "expression in pages.c using PAGE_BYTES and unsigned arithmetic to round up. "
        "Run make test once more and report the passing count. Use one tool per response. "
        "Use read, edit and shell only. This is a standalone exercise.")))
    start = time.monotonic()
    for action in ("pages.h", "pages.c", "compile", "pages.h", "regress", "pages.c", "verify", "report"):
        msg, stats = ask(messages, tools=request["tools"], reasoning_budget="steps",
                         quench_compact_tools=compact)
        print(json.dumps(dict(compact=compact, action=action, **stats)), flush=True)
        assert stats["step"] == "full" and not stats["closed"] and stats["finish"] != "length"
        calls = msg.get("tool_calls") or []
        if action == "report":
            assert not calls and "65537" in (msg.get("content") or "").replace(",", "")
            break
        assert len(calls) == 1
        fn = calls[0]["function"]
        args = json.loads(fn["arguments"])
        if action in files:
            assert args["path"] == action
            if len(messages) in (2, 4):
                assert fn["name"] == "read"
                result = files[action]
            else:
                assert fn["name"] == "edit"
                old = args["oldString"]
                assert old and files[action].count(old) == 1
                files[action] = files[action].replace(old, args["newString"])
                result = "Applied"
        else:
            assert fn["name"] == "shell" and args["command"] == "make test", fn["name"]
            result = test_files(root, files)
            assert {"compile": "undeclared identifier", "regress": "Regression failed",
                    "verify": "65537 tests passed"}[action] in result
        messages.extend([msg, dict(role="tool", tool_call_id=calls[0]["id"], content=result)])
    print(json.dumps(dict(compact=compact, elapsed=round(time.monotonic()-start, 3))), flush=True)


if __name__ == "__main__":
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve GPU first")
    request = json.loads(Path(sys.argv[2]).read_text())
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        mode = sys.argv[3]
        assert mode in ("original", "compact")
        run(Path(tmp), request, mode == "compact")
