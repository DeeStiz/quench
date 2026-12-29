"""Exercise the fixture tools and their independent checks with no model."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from repair_tasks import Project, TASKS


FIXES = {
    "cartons": {"src/packing.py": ("(items + capacity - 1) // capacity", "-(-items // capacity)")},
    "overlap": {"src/calendar.py": ("start < other_end and other_start < end",
                                    "max(start, other_start) < min(end, other_end)")},
    "cursor": {"src/buffer.py": ("(head + 1) % size", "0 if head + 1 == size else head + 1")},
    "retry": {
        "src/worker.py": ("now >= sent + delay", "now - sent >= delay"),
        "src/status.py": ("max(0, sent + delay - now)", "sent + delay - now if now < sent + delay else 0"),
    },
}


class RepairTasks(unittest.TestCase):
    def project(self, name):
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=build)
        self.addCleanup(tmp.cleanup)
        return Project(TASKS[name], Path(tmp.name))

    def edit(self, project, path, expression):
        ok, source = project.call("read_file", dict(path=path))
        self.assertTrue(ok)
        args = dict(path=path, old=source.splitlines()[1], new="    return " + expression)
        if path == "src/buffer.py":
            self.assertFalse(project.call("replace_line", args)[0])
            self.assertFalse(project.call("replace_line", args)[0])
            ok, refreshed = project.call("read_file", dict(path=path))
            self.assertTrue(ok)
            self.assertNotEqual(source, refreshed)
            self.assertFalse(project.call("replace_line", args)[0])
            args["old"] = refreshed.splitlines()[1]
        self.assertEqual(project.call("replace_line", args)[0], True)
        self.assertIn(args["new"] + "\n", (project.root / path).read_text())
        self.assertFalse(project.checked)

    def test_two_repairs_each(self):
        self.assertEqual(set(TASKS), set(FIXES))
        self.assertEqual({k for k, t in TASKS.items() if t.split == "heldout"}, {"retry", "cursor"})
        for name, task in TASKS.items():
            for option in (0, 1):
                with self.subTest(name=name, option=option):
                    p = self.project(name)
                    self.assertFalse(p.passed())
                    self.assertTrue(p.call("run_tests", {})[0])
                    self.assertFalse(p.checked)
                    for path, fixes in FIXES[name].items():
                        self.assertIn(path, task.prompt)
                        self.assertFalse(p.passed())
                        self.edit(p, path, fixes[option])
                    self.assertTrue(p.passed())
                    self.assertFalse(p.checked)
                    self.assertTrue(p.call("run_tests", {})[0])
                    self.assertTrue(p.checked)

    def test_public_checks_are_insufficient(self):
        p = self.project("cartons")
        self.edit(p, "src/packing.py", "0 if items == 31 else (items + capacity - 1) // capacity")
        self.assertTrue(p.call("run_tests", {})[0])
        self.assertTrue(p.checked)
        self.assertFalse(p.passed())
        self.edit(p, "src/packing.py", "capacity // items")
        self.assertIn("divided by zero", p.call("run_tests", {})[1])
        self.assertFalse(p.checked)
        self.assertFalse(p.passed())

    def test_boolean_is_not_a_count(self):
        p = self.project("overlap")
        self.edit(p, "src/calendar.py", "1 if start < other_end and other_start < end else 0")
        self.assertFalse(p.passed())

    def test_reject_bad_calls_without_writing(self):
        p = self.project("cartons")
        path = "src/packing.py"
        args = dict(path=path, old="    return items // capacity", new="    return 1")
        for name, invalid in [("read_file", dict(path="../src/packing.py")),
                              ("read_file", dict(path=[path])), ("read_file", {"path": path, "x": ""}),
                              ("run_tests", {"cmd": "exit"}), ("run_tests", []),
                              ("shell", dict(path=path)), ("replace_line", args)]:
            self.assertFalse(p.call(name, invalid)[0])
        before = p.call("read_file", dict(path=path))
        self.assertEqual(before, (True, TASKS["cartons"].files[path]))
        self.assertFalse(p.call("replace_line", dict(args, old=args["old"].strip()))[0])
        for invalid in ["items\n    return 1", "items; pass", "items # comment", "other",
                        "open(0)", "items if 1 else open(0)", "items ** 999", "1 << 100",
                        "min(items, x=0)", "min(*items)", "1+" * 80 + "2", "(", "0.1"]:
            bad = dict(args, new="    return " + invalid)
            self.assertFalse(p.call("replace_line", bad)[0], invalid)
        self.assertEqual(p.call("read_file", dict(path=path)), before)


if __name__ == "__main__":
    unittest.main()
