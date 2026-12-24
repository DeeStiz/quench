"""Check VERSION formatting and --version output for Quench executables."""

from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO = Path(__file__).resolve().parent.parent
BINARIES = [Path(p).resolve() for p in sys.argv[1:]]
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$")


class VersionTests(unittest.TestCase):
    def test_version_file(self):
        version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
        self.assertRegex(version, SEMVER_RE, f"invalid VERSION: {version!r}")

    def test_binaries_report_version(self):
        version = (REPO / "VERSION").read_text(encoding="utf-8").strip()
        self.assertTrue(BINARIES, "pass at least one executable path")
        for binary in BINARIES:
            name = binary.name
            flags = ["--version", "-V"]
            if name == "quench":
                flags.append("version")
            pattern = re.compile(
                rf"^{re.escape(name)} {re.escape(version)}(?: \([0-9a-f]{{7,40}}(?:-dirty)?\))?$"
            )
            for flag in flags:
                with self.subTest(binary=name, flag=flag):
                    res = subprocess.run(
                        [str(binary), flag],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(res.stderr, "")
                    self.assertRegex(res.stdout.strip(), pattern)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
