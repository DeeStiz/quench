"""Small on-disk repairs. Interpret only bounded integer expressions, never run project code."""
import ast
from dataclasses import dataclass
from itertools import combinations, product
import operator
import re
from typing import Callable


def tool(name, description, *fields):
    schema = dict(type="object", properties={key: {"type": "string"} for key in fields},
                  required=list(fields), additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


TOOLS = [
    tool("read_file", "Read one project file by its relative path.", "path"),
    tool("replace_line", "Replace one return line after reading the file. Include indentation "
         "in old and new, without line endings.", "path", "old", "new"),
    tool("run_tests", "Run the project's public tests on the current files."),
]


@dataclass(frozen=True)
class Function:
    name: str
    args: tuple
    bug: str
    examples: tuple
    domain: tuple
    oracle: Callable
    conflict: str = ""

    def source(self, line):
        return f"def {self.name}({', '.join(self.args)}):\n{line}\n"


@dataclass(frozen=True)
class Task:
    split: str
    issue: str
    functions: dict

    @property
    def files(self):
        return {path: f.source("    return " + f.bug) for path, f in self.functions.items()}

    @property
    def prompt(self):
        return (f"{self.issue} Project files: {', '.join(self.functions)}. "
                "Change only return lines. Use Python integer expressions with arguments, "
                "integer literals, + - * // % &, comparisons, and/or, conditional expressions "
                "or two-argument min/max.")


# Enumerate the declared domains. Public diagnostics show only a few examples.
_INTERVALS = tuple(combinations(range(9), 2))
_TIMES = tuple((sent, now, delay) for sent in range(17) for now in range(sent, 17)
               for delay in range(9))
TASKS = {
    "cartons": Task("calibration", "Fix the minimum number of cartons needed to pack all items. "
                    "Empty orders need none. Items range from 0 to 31, capacity from 1 to 8.", {
        "src/packing.py": Function(
            "cartons", ("items", "capacity"), "items // capacity",
            ((0, 4), (8, 4), (9, 4), (2, 1)), tuple(product(range(32), range(1, 9))),
            lambda items, capacity: len(range(0, items, capacity))),
    }),
    "overlap": Task("calibration", "Fix double booking detection. Return a boolean indicating "
                    "whether two nonempty bookings share any time. Checkout and the next check-in "
                    "may coincide. All endpoints are integer hours from 0 to 8.", {
        "src/calendar.py": Function(
            "overlap", ("start", "end", "other_start", "other_end"),
            "start <= other_end and other_start <= end",
            ((1, 3, 3, 5), (4, 6, 2, 4), (2, 4, 1, 5), (0, 1, 4, 8)),
            tuple(a + b for a, b in product(_INTERVALS, repeat=2)),
            lambda a, b, c, d: bool(set(range(a, b)).intersection(range(c, d)))),
    }),
    "cursor": Task("heldout", "A ring buffer skips slots on some sizes. Fix the next write "
                   "index so every slot is visited in order before wrapping. Size ranges from "
                   "1 to 32, and head is a valid zero-based index.", {
        "src/buffer.py": Function(
            "advance", ("head", "size"), "(head + 1) & (size - 1)",
            ((0, 1), (0, 3), (2, 3), (3, 8)), tuple((i, n) for n in range(1, 33) for i in range(n)),
            lambda head, size: 0 if head == size - 1 else head + 1,
            conflict="(1 + head) & (size - 1)"),
    }),
    "retry": Task("heldout", "Fix retry scheduling and the status display. A job is ready "
                  "as soon as its delay has elapsed. Show seconds left, never negative. "
                  "All times are integer seconds with 0 <= sent <= now <= 16 and 0 <= delay <= 8.", {
        "src/worker.py": Function(
            "ready", ("sent", "now", "delay"), "now > sent + delay",
            ((2, 4, 2), (3, 4, 2), (1, 6, 2)), _TIMES,
            lambda sent, now, delay: now in range(sent + delay, 17)),
        "src/status.py": Function(
            "remaining", ("sent", "now", "delay"), "sent + delay - now",
            ((2, 4, 2), (3, 4, 2), (1, 6, 2)), _TIMES,
            lambda sent, now, delay: len(range(now, sent + delay))),
    }),
}


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.BitAnd: operator.and_}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def expression(line, args):
    """Validate every branch before writing. No imports, dynamic calls or Python evaluation."""
    match = re.fullmatch(r"    return ([a-z_0-9 +*/%&<>=!(),-]{1,120})", line)
    if not match:
        raise ValueError("expected one indented return line with a short integer expression")
    tree = ast.parse(match[1].strip(), mode="eval")

    def parse(node):
        if isinstance(node, ast.Name) and node.id in args:
            return operator.itemgetter(args.index(node.id))
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value <= 65536:
            return lambda values: node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x = parse(node.operand)
            return lambda values: -x(values)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op, x, y = _BINARY[type(node.op)], parse(node.left), parse(node.right)
            return lambda values: op(x(values), y(values))
        if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            ops = [_COMPARE[type(op)] for op in node.ops]
            terms = list(map(parse, [node.left, *node.comparators]))

            def compare(values):
                left = terms[0](values)
                for i, op in enumerate(ops, 1):
                    right = terms[i](values)
                    if not op(left, right):
                        return False
                    left = right
                return True
            return compare
        if isinstance(node, ast.BoolOp):
            terms = list(map(parse, node.values))
            stop = isinstance(node.op, ast.Or)

            def combine(values):
                for term in terms:
                    result = term(values)
                    if bool(result) == stop:
                        break
                return result
            return combine
        if isinstance(node, ast.IfExp):
            test, yes, no = parse(node.test), parse(node.body), parse(node.orelse)
            return lambda values: yes(values) if test(values) else no(values)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("min", "max") and len(node.args) == 2 and not node.keywords):
            op = min if node.func.id == "min" else max
            x, y = map(parse, node.args)
            return lambda values: op(x(values), y(values))
        raise ValueError("unsupported expression or unknown argument")

    return parse(tree.body)


class Project:
    """One fresh project per trajectory. Only the named files are accessible."""

    def __init__(self, task, root):
        self.task = task
        self.root = root.resolve()
        (self.root / "src").mkdir(parents=True)
        self.read = set()
        self.conflicts = set()
        self.checked = False
        for path, source in task.files.items():
            (self.root / path).write_text(source, encoding="utf-8")

    def _check(self, public):
        count = 0
        for path, f in self.task.functions.items():
            source = (self.root / path).read_text(encoding="utf-8")
            line = source.split("\n")[1]
            if f.source(line) != source:
                return False, f"{path}: invalid file structure"
            evaluate = expression(line, f.args)
            for values in f.examples if public else f.domain:
                expected = f.oracle(*values)
                try:
                    actual = evaluate(values)
                except ZeroDivisionError:
                    return False, f"{path}: {f.name}{values} divided by zero"
                if type(actual) is not type(expected) or actual != expected:
                    return False, f"{path}: {f.name}{values} expected {expected}, got {actual}"
                count += 1
        return True, f"{count} passed"

    def passed(self):
        return self._check(public=False)[0]

    def call(self, name, args):
        if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
            return False, "expected an object of string arguments"
        if name == "run_tests" and not args:
            self.checked, result = self._check(public=True)
            return True, result if self.checked else "FAIL " + result
        path = args.get("path")
        if path not in self.task.functions:
            return False, "unknown project path"
        file = self.root / path
        source = file.read_text(encoding="utf-8")
        if name == "read_file" and set(args) == {"path"}:
            self.read.add(path)
            return True, source
        if name != "replace_line" or set(args) != {"path", "old", "new"}:
            return False, "unknown tool or invalid arguments"
        f = self.task.functions[path]
        if path not in self.read or f.source(args["old"]) != source:
            return False, "read the file and match the return line exactly, including indentation"
        try:
            expression(args["new"], f.args)
        except (ValueError, SyntaxError):
            return False, "invalid return line or unsupported expression"
        # Simulate an editor racing the first valid patch. Preserve the original bug.
        if f.conflict and path not in self.conflicts:
            self.conflicts.add(path)
            self.read.remove(path)
            file.write_text(f.source("    return " + f.conflict), encoding="utf-8")
            self.checked = False
            return False, "file changed since read, read it again before retrying"
        file.write_text(f.source(args["new"]), encoding="utf-8")
        self.checked = False
        return True, "1 line replaced"
