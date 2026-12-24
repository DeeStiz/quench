"""Write the texts that go out with a release. `make release` calls it (mk/release.mk).

usage: release_files.py readme OUT                          the archive's README
       release_files.py formula ARCHIVE_SHA256 OUT          the Homebrew formula
       release_files.py notes ARCHIVE_SHA256 COMMIT OUT     the text of the GitHub release
       release_files.py clean                               fail if a tracked file has uncommitted changes

The version comes from VERSION and the changes from its section in CHANGELOG.md.
"""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/DeeStiz/quench"
LINK = re.compile(r"(?<=\]\()(?![a-z][a-z0-9+.-]*:|#)([^)\s]+)(?=\))")
PLACEHOLDER = re.compile(r"@([A-Z0-9]+)@")


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def version() -> str:
    return read("VERSION").strip()


def with_full_links(text: str) -> str:
    """Point links into the repository at this version on GitHub, so they work outside a checkout."""
    return LINK.sub(lambda link: f"{REPOSITORY}/blob/v{version()}/{link[1]}", text)


def fill(text: str, **values: str) -> str:
    return PLACEHOLDER.sub(lambda name: values[name[1]], text)


def changes(changelog: str, number: str) -> str:
    """The section of the changelog about one version, without its heading."""
    for section in re.split(r"^## ", changelog, flags=re.MULTILINE)[1:]:
        heading, _, body = section.partition("\n")
        if heading.strip() == number:
            return body.strip()
    raise SystemExit(f"CHANGELOG.md has no section '## {number}', the version in VERSION")


def readme() -> str:
    return with_full_links(read("README.md"))


def formula(sha256: str) -> str:
    return fill(read("packaging/homebrew/quench.rb.in"), VERSION=version(), SHA256=sha256)


def notes(sha256: str, commit: str) -> str:
    text = fill(read("packaging/release-notes.md.in"), VERSION=version(), SHA256=sha256, COMMIT=commit,
                CHANGES=changes(read("CHANGELOG.md"), version()))
    return with_full_links(text)


def check_clean(root: Path = ROOT) -> None:
    """A release must be built from the commit that its programs name."""
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True)
    if status.returncode:
        raise SystemExit(f"cannot tell whether the tree is clean: {status.stderr.strip()}")
    if status.stdout:
        raise SystemExit(f"uncommitted changes:\n{status.stdout}Commit them, or pass RELEASE_ALLOW_DIRTY=1 "
                         "for a test archive.")


def main(arguments: list[str]) -> None:
    if arguments == ["clean"]:
        return check_clean()
    writers = {"readme": (readme, 0), "formula": (formula, 1), "notes": (notes, 2)}
    writer, count = writers.get(arguments[0] if arguments else "", (None, 0))
    if writer is None or len(arguments) != count + 2:
        raise SystemExit(__doc__)
    Path(arguments[-1]).write_text(writer(*arguments[1:-1]), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
