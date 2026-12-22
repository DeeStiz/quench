"""Where quench-server looks for lane libraries and quench-media.

Someone else's folder may hold a build/ of its own. A server started inside it
must not run what is there: only the path the user gave and the folder of the
program itself count.

    $PY tests/server_paths_test.py build/server_paths_cli build/planted_lane.dylib
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PLANTED = Path(sys.argv.pop(2)).resolve()
CLI = Path(sys.argv.pop(1)).resolve()
LIBRARY = "quench_planted_lane.dylib"


class Lookup(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        # Resolved, because macOS keeps temporary folders behind a link.
        root = Path(scratch.name).resolve()
        self.here, self.install = root / "downloaded", root / "install"
        for folder in self.here, self.here / "build", self.install:
            folder.mkdir()

    def plant(self, folder):
        shutil.copy(PLANTED, folder / LIBRARY)
        shutil.copy("/bin/ls", folder / "quench-media")

    def run_cli(self, *args, program=CLI):
        return subprocess.run([program, *map(str, args)], cwd=self.here, text=True, capture_output=True,
                              timeout=60)

    def assertRefused(self, out):
        self.assertNotIn("planted code ran", out.stderr)
        self.assertEqual((out.returncode, out.stdout), (1, ""), out.stderr)

    def test_the_current_folder_is_not_searched(self):
        self.plant(self.here)
        self.plant(self.here / "build")
        for program in self.install / "quench-server", "quench-server", "":
            with self.subTest(program=program):
                out = self.run_cli("library", "", program)
                self.assertRefused(out)
                self.assertIn("run `make build/quench_planted_lane.dylib`", out.stderr)
                out = self.run_cli("media", "", program)
                self.assertRefused(out)
                self.assertIn("cannot find quench-media", out.stderr)

    def test_beside_the_program(self):
        self.plant(self.install)
        out = self.run_cli("library", "", self.install / "quench-server")
        self.assertEqual((out.returncode, out.stderr), (0, "planted code ran\n"))
        out = self.run_cli("media", "", self.install / "quench-server")
        self.assertEqual((out.returncode, out.stdout), (0, f"{self.install}/quench-media\n"))

    def test_the_path_the_user_gave(self):
        self.plant(self.install)
        self.plant(self.here / "build")
        out = self.run_cli("library", f"build/{LIBRARY}", self.install / "quench-server")
        self.assertEqual((out.returncode, out.stderr), (0, "planted code ran\n"))
        out = self.run_cli("media", "build/quench-media", self.install / "quench-server")
        self.assertEqual((out.returncode, out.stdout), (0, "build/quench-media\n"))
        # A wrong path is an error, not a reason to look elsewhere.
        self.assertRefused(self.run_cli("library", "missing/lane.dylib", self.install / "quench-server"))
        self.assertRefused(self.run_cli("media", "missing/quench-media", self.install / "quench-server"))

    def test_the_program_finds_itself(self):
        # Started by a relative path, through a link and from PATH.
        link = self.here / "quench-server"
        link.symlink_to(CLI)
        for program in os.path.relpath(CLI, self.here), "./quench-server", link:
            out = self.run_cli("program", program=program)
            self.assertEqual((out.returncode, out.stdout), (0, f"{CLI}\n"), program)
        out = subprocess.run(["quench-server", "program"], cwd="/", text=True, capture_output=True,
                             env={"PATH": str(self.here)}, timeout=60)
        self.assertEqual((out.returncode, out.stdout), (0, f"{CLI}\n"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
