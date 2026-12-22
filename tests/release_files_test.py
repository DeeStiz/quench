"""Check the texts that go out with a release: archive README, Homebrew formula and release notes."""

from pathlib import Path
import re
import sys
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

    def test_minimum_macos_is_the_same_everywhere(self):
        minimum = re.search(r"^MACOS_MIN \?= (\S+)", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)[1]
        self.assertIn(f'"{minimum}"', release_files.formula(SHA256))
        self.assertIn(f"macOS {minimum} or later", release_files.notes(SHA256, COMMIT))


if __name__ == "__main__":
    unittest.main()
