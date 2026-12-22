"""Check the docs: links, anchors, indexes, links to this repository's history,
and that the README's headline figures are in the reports they cite.

`make portable-test` runs this where the whole repository is present.
"""
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GUIDES = sorted(DOCS.rglob("*.md"))
MD_FILES = GUIDES + sorted(path for folder in (ROOT, ROOT / "tests", ROOT / "tools") for path in folder.glob("*.md"))
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
HISTORY_RE = re.compile(r"https://github\.com/DeeStiz/quench/(commit|blob|tree|pull)/([^/#)\s]+)")
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
# The last commit before the first public pull request. Merges up to here name
# pull requests from the private repository, whose numbers were used again.
PRIVATE_END = "f812844"


def slugify(heading: str) -> str:
    heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    heading = heading.replace("`", "").strip().lower()
    heading = re.sub(r"[^\w\s-]", "", heading, flags=re.UNICODE)
    return heading.replace(" ", "-")


def prose(path: Path):
    """Yield (line number, line) outside code blocks."""
    in_code = False
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if line.strip().startswith("```"):
            in_code = not in_code
        elif not in_code:
            yield number, line


def sections(path: Path, cache: dict[Path, dict[str, str]]) -> dict[str, str]:
    """The text under each heading, subsections included, by anchor."""
    if path not in cache:
        found: dict[str, str] = {}
        counts: dict[str, int] = {}
        levels: dict[str, int] = {}
        for _, line in prose(path):
            m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
            if m:
                levels = {anchor: level for anchor, level in levels.items() if level < len(m[1])}
                base = slugify(m[2])
                anchor = f"{base}-{counts[base]}" if base in counts else base
                counts[base] = counts.get(base, 0) + 1
                levels[anchor] = len(m[1])
                found[anchor] = ""
            for anchor in levels:
                found[anchor] += line + "\n"
        cache[path] = found
    return cache[path]


def public_history() -> tuple[list[str], set[str]] | None:
    """Commits and merged pull requests on this branch, or None without a full clone."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout

    if not (ROOT / ".git").exists() or git("rev-parse", "--is-shallow-repository").strip() != "false":
        return None
    merges = git("log", "--merges", "--format=%s", f"{PRIVATE_END}..HEAD")
    return git("rev-list", "HEAD").split(), set(re.findall(r"^Merge pull request #(\d+) ", merges, re.M))


def in_history(kind: str, name: str, history: tuple[list[str], set[str]]) -> bool:
    commits, pulls = history
    if kind == "pull":
        return name in pulls
    return name == "main" or len(name) >= 7 and any(commit.startswith(name) for commit in commits)


def index_of(doc: Path) -> Path:
    """The README that must list a guide: its folder's, or the nearest one above."""
    folder = doc.parent.parent if doc.name == "README.md" else doc.parent
    while not (folder / "README.md").is_file():
        folder = folder.parent
    return folder / "README.md"


def has_figure(text: str, figure: str) -> bool:
    """Whether the text has this number, or one that rounds to it."""
    places = len(figure.partition(".")[2])
    value = float(figure.replace(",", ""))
    return any(abs(float(n.replace(",", "")) - value) <= 0.5001 * 10**-places for n in NUMBER_RE.findall(text))


def main() -> int:
    errors: list[str] = []
    for doc in GUIDES:
        index = index_of(doc)
        if doc != DOCS / "README.md" and f"({doc.relative_to(index.parent)})" not in index.read_text(encoding="utf-8"):
            errors.append(f"{doc.relative_to(ROOT)} is not listed in {index.relative_to(ROOT)}")

    history = public_history()
    cache: dict[Path, dict[str, str]] = {}
    for md in MD_FILES:
        for number, line in prose(md):
            where = f"{md.relative_to(ROOT)}:{number}"
            for kind, name in HISTORY_RE.findall(line) if history else ():
                if not in_history(kind, name, history):
                    errors.append(f"{where}: {kind} {name} is not in the public history. Link a commit that is")
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip().split()[0]
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part, _, anchor = target.partition("#")
                dest = (md.parent / path_part).resolve() if path_part else md
                if not dest.exists():
                    errors.append(f"{where}: missing target {target}")
                elif anchor and dest.suffix == ".md" and anchor not in sections(dest, cache):
                    errors.append(f"{where}: missing anchor {target}")

    speed = tomllib.loads((DOCS / "data" / "speed.toml").read_text(encoding="utf-8"))
    for entry in speed["chat"] + speed["lane"]:
        path, _, anchor = entry["source"].partition("#")
        text = sections(ROOT / path, cache).get(anchor, "") if (ROOT / path).is_file() else ""
        for field in ("workload", "plain", "drafted", "first", "result"):
            for figure in NUMBER_RE.findall(entry.get(field, "")):
                if not has_figure(text, figure):
                    errors.append(f"docs/data/speed.toml: {entry['model']} has {figure}, {entry['source']} does not")

    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        return 1
    print(f"docs link check: {len(MD_FILES)} markdown files, 0 broken links/anchors"
          + ("" if history else ". Links to commits were not checked, this copy lacks the full history"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
