"""Check the texts that go out with a release: archive README, Homebrew formula and release notes."""

import ast
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_files  # noqa: E402

SHA256 = "0123456789abcdef" * 4
COMMIT = "0123456789ab"
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#)[^)]*\)")
VERSION = release_files.version()
ARCHIVE = f"/releases/download/v{VERSION}/quench-v{VERSION}-macos-arm64.tar.gz"


class ReleaseFilesTests(unittest.TestCase):
    def test_changelog_describes_this_version(self):
        text = release_files.changes(release_files.read("CHANGELOG.md"), VERSION)
        self.assertGreater(len(text), 100)
        self.assertNotRegex(text, r"(?m)^## ")

    def test_section_ends_at_the_next_version(self):
        changelog = "# Changelog\n\nIntro.\n\n## 0.10.0\n\nTen.\n\n### New\n\n- A\n\n## 0.1.0\n\nOne.\n"
        self.assertEqual(release_files.changes(changelog, "0.10.0"), "Ten.\n\n### New\n\n- A")
        self.assertEqual(release_files.changes(changelog, "0.1.0"), "One.")
        with self.assertRaises(SystemExit):
            release_files.changes(changelog, "0.1")

    def test_links_point_at_the_tag(self):
        text = "[a](docs/a.md#b) [c](#here) [d](https://example.com/x) [e](mailto:x@example.com) `f(x)`"
        base = f"https://github.com/DeeStiz/quench/blob/v{VERSION}"
        self.assertEqual(release_files.with_full_links(text),
                         text.replace("docs/a.md#b", f"{base}/docs/a.md#b"))

    def test_notes_and_readme_work_outside_the_repository(self):
        notes = release_files.notes(SHA256, COMMIT)
        for text in (notes, release_files.readme()):
            self.assertIsNone(RELATIVE_LINK.search(text))
        self.assertIsNone(release_files.PLACEHOLDER.search(notes))
        self.assertIn(ARCHIVE, notes)
        self.assertIn(SHA256, notes)
        self.assertIn(f"quench {VERSION} ({COMMIT})", notes)

    def test_formula_names_this_archive(self):
        formula = release_files.formula(SHA256)
        self.assertIsNone(release_files.PLACEHOLDER.search(formula))
        self.assertIn(ARCHIVE, formula)
        self.assertIn(f'sha256 "{SHA256}"', formula)

    def test_archive_has_the_images_its_readme_shows(self):
        rules = (ROOT / "mk/release.mk").read_text(encoding="utf-8")
        images = re.findall(r'(?:src|srcset)="(docs/assets/[^"]+)"', release_files.readme())
        self.assertTrue(images)
        for image in images:
            self.assertIn(image, rules)

    def test_archive_includes_the_calibration_imports(self):
        rules = release_files.read("mk/release.mk").replace("\\\n", " ")
        listed = re.search(r"^RELEASE_CALIBRATION := (.*)$", rules, re.M)
        self.assertIsNotNone(listed)
        self.assertIn('@cp $(RELEASE_CALIBRATION) "$(RELEASE_DIR)/tools/"', rules)
        self.assertIn('libexec.install Dir["*"]', release_files.formula(SHA256))
        # Check that every startup dependency is bundled or in the standard library.
        needed = set()
        pending = ["tools/calibrate_coding.py"]
        while pending:
            path = pending.pop()
            if path in needed:
                continue
            needed.add(path)
            for stmt in ast.parse(release_files.read(path), filename=path).body:
                if isinstance(stmt, ast.Import):
                    imports = [alias.name for alias in stmt.names]
                elif isinstance(stmt, ast.ImportFrom):
                    imports = [stmt.module]
                else:
                    continue
                for module in imports:
                    name = module.split(".")[0]
                    if name not in sys.stdlib_module_names:
                        pending.append(f"tools/{name}.py")
        self.assertEqual(set(listed[1].split()), needed)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_refuses_uncommitted_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            def git(*arguments):
                subprocess.run(["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@example.com",
                                "-c", "commit.gpgsign=false", *arguments], check=True, capture_output=True)
            source = Path(folder, "source")
            with self.assertRaisesRegex(SystemExit, "cannot tell"):
                release_files.check_clean(Path(folder))
            git("init")
            source.write_text("a")
            git("add", "source")
            git("commit", "-m", "a")
            Path(folder, "untracked").write_text("b")
            release_files.check_clean(Path(folder))
            source.write_text("b")
            with self.assertRaisesRegex(SystemExit, "RELEASE_ALLOW_DIRTY"):
                release_files.check_clean(Path(folder))

    def test_release_starts_with_the_clean_check(self):
        rules = (ROOT / "mk/release.mk").read_text(encoding="utf-8")
        recipe = rules[rules.index("\nrelease:\n"):]
        self.assertLess(recipe.index("release_files.py clean"), recipe.index("rm -f"))

    def test_every_fallback_library_is_rebuilt_and_checked(self):
        rules = (ROOT / "mk/release.mk").read_text(encoding="utf-8")
        built = set(re.findall(r"^(build/stages[\w-]*\.metallib)[ :]", (ROOT / "Makefile").read_text(encoding="utf-8")
                               + (ROOT / "mk/tiles.mk").read_text(encoding="utf-8"), re.M))
        self.assertGreaterEqual(len(built), 3)
        listed = re.search(r"^RELEASE_LIBRARIES := (.*)$", rules, re.M)
        self.assertEqual(set(listed[1].split()) if listed else set(), built)
        for use in ("RELEASE_METALLIBS := $(RELEASE_LIBRARIES)", "@cp $(RELEASE_BINS) $(RELEASE_LIBRARIES)"):
            self.assertIn(use, rules)
        self.assertRegex(rules, r"shader_version_test\.py .*\$\(RELEASE_LIBRARIES\)")

    def test_minimum_macos_is_the_same_everywhere(self):
        minimum = re.search(r"^MACOS_MIN \?= (\S+)", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)[1]
        self.assertIn(f'"{minimum}"', release_files.formula(SHA256))
        self.assertIn(f"macOS {minimum} or later", release_files.notes(SHA256, COMMIT))


if __name__ == "__main__":
    unittest.main()
