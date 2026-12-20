"""Check internal markdown links, heading anchors, and docs/README.md coverage."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_FILES = sorted(
    list(ROOT.glob("*.md"))
    + list((ROOT / "docs").glob("*.md"))
    + list((ROOT / "tests").glob("*.md"))
)
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def slugify(heading: str) -> str:
    heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
    heading = heading.replace("`", "").strip().lower()
    heading = re.sub(r"[^\w\s-]", "", heading, flags=re.UNICODE)
    return heading.replace(" ", "-")


def anchors_for(path: Path, cache: dict[Path, set[str] | None]) -> set[str] | None:
    if path in cache:
        return cache[path]
    if not path.is_file() or path.suffix != ".md":
        cache[path] = None
        return None
    found: set[str] = set()
    counts: dict[str, int] = {}
    in_code = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
        if not m:
            continue
        base = slugify(m.group(1))
        if base in counts:
            counts[base] += 1
            found.add(f"{base}-{counts[base]}")
        else:
            counts[base] = 0
            found.add(base)
    cache[path] = found
    return found


def main() -> int:
    errors: list[str] = []
    index = ROOT / "docs" / "README.md"
    if not index.is_file():
        errors.append("missing docs/README.md")
    else:
        index_text = index.read_text(encoding="utf-8")
        for doc in sorted((ROOT / "docs").glob("*.md")):
            if doc.name != "README.md" and f"({doc.name})" not in index_text:
                errors.append(f"docs/{doc.name} is not listed in docs/README.md")

    cache: dict[Path, set[str] | None] = {}
    for md in MD_FILES:
        in_code = False
        for lineno, line in enumerate(md.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip().split()[0]
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part, anchor = target.split("#", 1) if "#" in target else (target, None)
                dest = md if path_part == "" else (md.parent / path_part).resolve()
                if not dest.exists():
                    errors.append(f"{md.relative_to(ROOT)}:{lineno}: missing target {target}")
                elif anchor is not None and dest.suffix == ".md":
                    anc = anchors_for(dest, cache)
                    if anc is not None and anchor not in anc:
                        errors.append(f"{md.relative_to(ROOT)}:{lineno}: missing anchor {target}")

    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        return 1
    print(f"docs link check: {len(MD_FILES)} markdown files, 0 broken links/anchors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
