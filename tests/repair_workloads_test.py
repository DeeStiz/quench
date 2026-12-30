"""Exercise each extended workflow through the real grader with scripted tool calls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import repair_bench as bench
from repair_tasks import EXTENDED_TASKS, Project, TASKS, expression


# One solution per file in declaration order. The grader accepts other solutions
# by comparing their behavior with the independent oracles on the whole domain.
FIXES = {
    "cartons": ("(items + capacity - 1) // capacity",),
    "overlap": ("max(start, other_start) < min(end, other_end)",),
    "cursor": ("(head + 1) % size",),
    "retry": ("now - sent >= delay", "max(0, sent + delay - now)"),
    "timezone": ("(hour + offset) % 24",),
    "permissions": ("granted & requested == requested",),
    "thermostat": ("temp <= 18 or (was_on == 1 and temp < 22)",),
    "rounding": ("(cents + 4 + (cents // 10 & 1)) // 10",),
    "night_shift": ("(hour - start) % 24 < (end - start) % 24",),
    "volume": ("min(100, max(0, requested))",),
    "alignment": ("-length % alignment",),
    "median": ("a + b + c - min(a, min(b, c)) - max(a, max(b, c))",),
    "tariff": ("max(units - 5, 0) * 3 + max(units - 12, 0) * 5",),
    "distribution": ("(items + workers - 1 - worker) // workers",),
    "wiring": ("row * width + (width - 1 - x if row % 2 else x)",
               "width - 1 - index % width if index // width % 2 else index % width"),
    "wallet": ("balance >= price", "balance - price if balance >= price else balance"),
    "leap_year": ("year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
                  "29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28"),
    "nibbles": ("channel * 16 + level", "byte // 16", "byte % 16"),
    "clip": ("min(size, max(0, offset))", "max(0, min(size, offset + width) - max(0, offset))"),
    "ticks": ("(after - before) % 16",),
    "quotient": ("value // divisor if value * divisor >= 0 else -(-value // divisor)",),
    "samples": ("max(0, (stop - start + stride - 1) // stride)",),
    "tournament": ("teams * (teams - 1) // 2",),
    "dispatch": ("7 - day if day >= 4 else 1",),
    "bounce": ("frames - 1 - max(tick % (2*frames-2) - frames + 1, frames - 1 - tick % (2*frames-2))",),
}


def trajectory(name, repair):
    task = EXTENDED_TASKS[name]
    test = ("run_tests", {})
    steps = [test]
    for i, ((path, fn), fix) in enumerate(zip(task.functions.items(), FIXES[name], strict=True)):
        read = ("read_file", {"path": path})

        def edit(old, new):
            return "replace_line", dict(path=path, old="    return " + old, new="    return " + new)

        steps.append(read)
        old = fn.bug
        if fn.conflict:
            steps.extend([edit(old, fix), read])
            old = fn.conflict
        if i == 0:
            # Exercise a failed test after a valid edit, including a real retry
            # on the positive path. No expected output in this suite is 65536.
            steps.extend([edit(old, "65536"), test])
            if not repair:
                continue
            steps.append(read)
            old = "65536"
        steps.append(edit(old, fix))
    steps.extend([test, "FIXED"])

    def send(data):
        index = (len(json.loads(data)["messages"]) - 1) // 2
        item = steps[index]
        if item == "FIXED":
            message = dict(role="assistant", content=item)
            finish = "stop"
        else:
            tool, args = item
            fn = dict(name=tool, arguments=json.dumps(args))
            message = dict(role="assistant", tool_calls=[dict(id=str(index), type="function", function=fn)])
            finish = "tool_calls"
        return json.dumps(dict(choices=[dict(message=message, finish_reason=finish)]))

    return bench.run_task(name, {}, send)


class Workloads(unittest.TestCase):
    def test_all_repairs_and_retries(self):
        self.assertEqual(list(EXTENDED_TASKS), list(FIXES))
        self.assertGreaterEqual(len(FIXES), 25)
        self.assertEqual(list(FIXES)[:4], list(TASKS))
        for name, task in EXTENDED_TASKS.items():
            with self.subTest(case=name):
                result = trajectory(name, True)
                self.assertTrue(result["passed"], result)
                self.assertFalse(result["first_check_passed"])
                self.assertEqual(result["checks"], 3)
                self.assertEqual(result["calls"] - result["valid_calls"],
                                 sum(bool(f.conflict) for f in task.functions.values()))
                missed = trajectory(name, False)
                self.assertEqual(missed["reason"], "no passing tests on final edit")
                self.assertFalse(missed["passed"])

    def test_domains_and_refactors(self):
        for name, task in EXTENDED_TASKS.items():
            for path, fn in task.functions.items():
                with self.subTest(case=name, path=path):
                    self.assertTrue(set(fn.examples) < set(fn.domain))
                    original = expression("    return " + fn.bug, fn.args)
                    if task.arithmetic_only:
                        for args in fn.domain:
                            self.assertEqual(original(args), fn.oracle(*args))
                    else:
                        self.assertTrue(any(original(args) != fn.oracle(*args) for args in fn.examples))
                    if fn.conflict:
                        raced = expression("    return " + fn.conflict, fn.args)
                        for args in fn.domain:
                            self.assertEqual(raced(args), original(args))

    def test_reproduce_before_patch(self):
        for name, task in EXTENDED_TASKS.items():
            if not task.reproduce:
                continue
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                p = Project(task, Path(tmp))
                path = next(iter(task.functions))
                _, source = p.call("read_file", dict(path=path))
                edit = dict(path=path, old=source.splitlines()[1], new="    return " + FIXES[name][0])
                self.assertFalse(p.call("replace_line", edit)[0])
                self.assertEqual(p.call("read_file", dict(path=path)), (True, source))
                self.assertFalse(p.passed())


if __name__ == "__main__":
    unittest.main()
