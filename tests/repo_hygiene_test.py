"""Check tracked files for private paths, credentials, and disallowed files.

Runs in `make portable-test` and `scripts/check.sh` with no GPU, server, or
external dependencies. Private machine-specific terms (usernames, hostnames,
internal domains) stay out of this script; place them in an untracked local
denylist at `~/.config/quench/public-denylist.txt` (or set `QUENCH_DENYLIST`).
Each non-empty, non-comment line is matched case-insensitively as a literal
substring, or as a regex when prefixed with `regex:`.
"""

import contextlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
SELF_REL = Path(__file__).resolve().relative_to(REPO).as_posix()

ALLOWED_PLISTS = {
    "src/speech.plist",
    "studio/Info.plist",
}

FORBIDDEN_NAME_RE = re.compile(
    r"(?:^\.claude(?:/|$)|(?:^|/)\.DS_Store$|(?:^|/)\.env(?:\.(?!example$).+)?$|"
    r"\.(?:pem|key|p12|pfx)$|(?:^|/)id_(?:rsa|ed25519)$)",
    re.IGNORECASE,
)

CONTENT_PATTERNS = [
    ("home-path", re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\)")),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("github-token", re.compile(r"\b(?:gh[po]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("hf-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google-key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}")),
]

IGNORED_WALK_DIRS = {".git", "build", "__pycache__"}


def list_repo_files(root: Path) -> list[str]:
    if (root / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            check=False,
            capture_output=True,
        )
        if res.returncode == 0:
            return [p for p in res.stdout.decode("utf-8").split("\0") if p]
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_WALK_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for name in sorted(filenames):
            rel = (rel_dir / name).as_posix() if rel_dir != Path(".") else name
            found.append(rel)
    return found


def load_denylist(path: Path | None = None) -> list[tuple[str, re.Pattern[str]]]:
    if path is None:
        env_path = os.environ.get("QUENCH_DENYLIST")
        path = Path(env_path).expanduser() if env_path else Path.home() / ".config/quench/public-denylist.txt"
    if not path.is_file():
        print(f"No private denylist at {path}. Checked the built-in patterns only.", file=sys.stderr)
        return []
    rules: list[tuple[str, re.Pattern[str]]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("regex:"):
            rules.append((f"denylist:{idx}", re.compile(line[6:], re.IGNORECASE)))
        else:
            rules.append((f"denylist:{idx}", re.compile(re.escape(line), re.IGNORECASE)))
    return rules


def scan_repo(
    root: Path,
    extra_rules: list[tuple[str, re.Pattern[str]]] | None = None,
    skip_paths: set[str] | None = None,
) -> list[str]:
    rules = CONTENT_PATTERNS + (extra_rules or [])
    skipped = skip_paths or set()
    issues: list[str] = []
    for rel in list_repo_files(root):
        if rel in skipped:
            continue
        if FORBIDDEN_NAME_RE.search(rel):
            issues.append(f"{rel}: disallowed path")
            continue
        if rel.lower().endswith(".plist") and rel not in ALLOWED_PLISTS:
            issues.append(f"{rel}: disallowed plist outside allowlist")
            continue
        full = root / rel
        if not full.is_file():
            continue
        data = full.read_bytes()
        if b"\x00" in data[:4096]:
            continue
        text = data.decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in rules:
                if pat.search(line):
                    # Report only the rule label and location, never the matched secret or denylist term.
                    issues.append(f"{rel}:{lineno}: matched {label}")
    return issues


class RepoHygieneTest(unittest.TestCase):
    def test_repository_hygiene(self) -> None:
        issues = scan_repo(REPO, extra_rules=load_denylist(), skip_paths={SELF_REL})
        self.assertEqual(issues, [], "Repository hygiene failures:\n" + "\n".join(issues))

    def test_detects_paths_secrets_and_denylist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".claude").mkdir()
            (root / ".claude/settings.json").write_text("{}\n")
            (root / ".env").write_text("FOO=bar\n")
            (root / ".env.example").write_text("FOO=\n")
            (root / "extra.plist").write_text("<plist/>\n")
            (root / "src").mkdir()
            (root / "src/speech.plist").write_text("<plist/>\n")
            (root / "doc.md").write_text(
                "ok /Users/<name>/models\n"
                "bad /Users/alice/models\n"
                "bad internal-box\n"
                "tok ghp_" + "a" * 24 + "\n"
            )
            deny = root / "deny.txt"
            deny.write_text("# comment\ninternal-box\n")
            issues = scan_repo(root, extra_rules=load_denylist(deny), skip_paths={"deny.txt"})
            self.assertIn(".claude/settings.json: disallowed path", issues)
            self.assertIn(".env: disallowed path", issues)
            self.assertIn("extra.plist: disallowed plist outside allowlist", issues)
            self.assertIn("doc.md:2: matched home-path", issues)
            self.assertIn("doc.md:3: matched denylist:2", issues)
            self.assertIn("doc.md:4: matched github-token", issues)
            self.assertEqual(len(issues), 6, issues)


    def test_says_when_there_is_no_denylist(self) -> None:
        said = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(said):
            self.assertEqual(load_denylist(Path(tmp) / "none"), [])
        self.assertIn("No private denylist", said.getvalue())


if __name__ == "__main__":
    unittest.main()
