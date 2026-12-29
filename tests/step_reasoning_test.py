"""Exclusive HTTP comparison on small repair workflows. Never run generated commands."""
import ast
import json
import operator
import os
import sys

from reasoning_server_test import ask, user

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
       ast.BitAnd: operator.and_, ast.BitOr: operator.or_}


def evaluate(node, values):
    """Interpret only bounded integer expressions from the proposed edit."""
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 2**32:
        return node.value
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Invert)):
        value = evaluate(node.operand, values)
        return -value if isinstance(node.op, ast.USub) else ~value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](evaluate(node.left, values), evaluate(node.right, values))
    raise ValueError("unexpected expression")


def check(expression, cases):
    if not isinstance(expression, str) or len(expression) > 256:
        return False
    try:
        tree = ast.parse(expression.strip(), mode="eval").body
        return all(evaluate(tree, values) == expected for values, expected in cases)
    except (ValueError, SyntaxError, ArithmeticError, RecursionError):
        return False


def tool(name, field, description):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {field: {"type": "string"}},
                           "required": [field]}}}


READ = tool("read", "path", "Read a file from the listing.")
EDIT = tool("replace_expression", "expression", "Replace the return expression. Use Python integer arithmetic only.")


def history(name, args, result):
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": name, "content": result}]


def argument(message, name, field):
    calls = message.get("tool_calls", [])
    if len(calls) == 1 and calls[0]["function"]["name"] == name:
        return json.loads(calls[0]["function"]["arguments"]).get(field)
    return None


def run(name, task, source, cases, mode):
    path = "src/" + name + ".py"
    messages = user(f"Fix {name}.py. {task} First read the matching source file. "
                    "Then call replace_expression with just the corrected Python expression, no return statement. "
                    "After tests pass, report the number of passing cases in one sentence.")
    messages += history("glob", {"pattern": "src/*.py"}, "src/log.py\n" + path + "\nsrc/utils.py")
    replies = {}

    def turn(phase, tools, step):
        msg, stats = ask(messages, tools=tools, reasoning_budget=mode)
        print(json.dumps(dict(task=name, phase=phase, mode=mode, **stats)), flush=True)
        assert stats["finish"] != "length"
        if mode == "steps":
            assert stats["step"] == step and stats["budget"] == {
                "full": 0, "navigation": 96, "tests_passed": 256}[step]
        replies[phase] = msg
        return msg

    read = turn("locate", [READ], "navigation")
    assert argument(read, "read", "path") == path
    messages += history("read", {"path": path}, source)
    edit = turn("edit", [EDIT], "full")
    expression = argument(edit, "replace_expression", "expression")
    assert check(expression, cases), (name, mode, "failed functional checks")
    messages += history("replace_expression", {"expression": expression}, "Applied")
    messages += history("run_tests", {}, f"{len(cases)} tests passed")
    report = turn("report", [], "tests_passed")
    assert str(len(cases)) in (report.get("content") or "").replace(",", "")
    # Counterfactual: same task after a reverted edit and an observed failing test.
    messages = messages[:-4] + history("run_tests", {}, "1 failed, 9 passed. Old implementation still present. Retry the edit.")
    repaired = turn("failure", [EDIT], "full")
    assert check(argument(repaired, "replace_expression", "expression"), cases)
    return replies


def main():
    if os.getenv("QUENCH_SLOT") != "exclusive":
        raise SystemExit("reserve GPU first")
    if sys.argv[2:] == ["--selection-only"]:
        return selection()
    assert not check("f()", [({}, 0)])
    assert not check("n // 4096", [({"n": 1}, 1)])
    tasks = [
        ("pages", "Return the number of 4096-byte pages needed for n bytes, n >= 0.",
         "def pages(n):\n    return n // 4096",
         [({"n": n}, (n + 4095) // 4096) for n in range(0, 65537)]),
        ("ring", "Return the next index in a circular buffer of positive capacity cap. "
         "The capacity need not be a power of two.",
         "def ring(i, cap):\n    return (i + 1) & (cap - 1)",
         [({"i": i, "cap": size}, (i + 1) % size) for size in range(1, 129) for i in range(size)]),
    ]
    for i, task in enumerate(tasks):
        modes = ["unlimited", "steps"] if not i else ["steps", "unlimited"]
        a, b = [run(*task, mode) for mode in modes]
        for phase in ("edit", "failure"):
            for key in ("content", "reasoning_content"):
                assert a[phase].get(key) == b[phase].get(key)
            assert argument(a[phase], "replace_expression", "expression") == argument(
                b[phase], "replace_expression", "expression")
    selection()
    print("Step workflow checks passed")


def selection():
    # Additional file selection probes.
    # Force a genuine choice among plausible module names, with no writes
    # or shell available. Require the exact file, including directory.
    files = ["cache", "fault", "frame", "page", "pte", "queue", "ring",
             "scheduler", "slab", "spinlock", "start", "timer", "tlb"]
    listing = "\n".join(f"src/{module}.{ext}" for module in files for ext in ("h", "c"))
    regressions = []
    for idx, (role, target) in enumerate([
        ("translation lookaside buffer invalidation", "tlb"),
        ("page table entry encoding", "pte"),
        ("fixed-size object slab allocator", "slab"),
        ("circular buffer wraparound", "ring"),
    ]):
        goal = (f"Locate the implementation of {role}. The project uses conventional "
                "short module names. Consider the plausible alternatives and check "
                "implementation versus header before selecting. Make exactly one "
                "read call for the best matching C source. Do not edit files.")
        messages = user(goal) + history("glob", {"pattern": "src/*"}, listing)
        for offset in (0, 10, 20):
            pair = {}
            seed = 42 + idx + offset
            for mode in (["steps", "unlimited"] if (idx + offset // 10) % 2 else ["unlimited", "steps"]):
                msg, stats = ask(messages, tools=[READ], reasoning_budget=mode,
                                 temperature=0.6, seed=seed)
                path = argument(msg, "read", "path")
                ok = path == f"src/{target}.c"
                pair[mode] = ok
                print(json.dumps(dict(task=target, phase="select", mode=mode, ok=ok,
                                      path=path, seed=seed, **stats)), flush=True)
            if not pair["steps"]:
                regressions.append((target, seed, pair["unlimited"]))
    assert not regressions, regressions


if __name__ == "__main__":
    main()
