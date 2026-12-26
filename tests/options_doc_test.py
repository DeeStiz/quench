"""Every command-line option is in its tool's --help and in the docs.

Reads the sources, so it needs no build. A new option fails here until its help
text and its guide name it, and help cannot name an option that does not exist.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
OPTION = r"--[a-z][a-z0-9-]*"


def text(*paths):
    return "\n".join((ROOT / p).read_text(encoding="utf-8") for p in paths)


def parsed(*paths):
    """Options the parser compares an argument with."""
    return set(re.findall(rf'strcmp\([^,"]+,\s*"({OPTION})"\)', text(*paths)))


def named(body):
    return set(re.findall(rf"(?<![\w-]){OPTION}", body))


def function(path, name):
    """The body of a C function, whose closing brace starts a line."""
    source = text(path)
    start = re.search(rf"^[\w *]*\b{name}\([^;{{]*\{{", source, re.M).start()
    return source[start:source.index("\n}", start)]


COMMON = {"--help"}
# tool: (parser options, help text, guide)
TOOLS = {
    "quench-server": (
        lambda: parsed("src/server_options.c", "src/server_cli.c"),
        lambda: text("src/server_help.c").split("k_help[]")[1].split("};")[0], "docs/server.md"),
    "quench-generate": (
        lambda: parsed("src/generate_main.c", "src/generate_options.c"),
        lambda: function("src/generate_main.c", "help"), "docs/fixed-token-generation.md"),
    "quench run": (
        lambda: set(re.findall(rf'"({OPTION})"', function("src/cli.c", "run_main"))),
        lambda: function("src/cli.c", "run_usage"), "docs/commands.md"),
    # serve also reads some quench-server options, only to plan with them.
    "quench serve": (
        lambda: set(re.findall(rf'"({OPTION})"', function("src/cli.c", "serve_main")))
        - {"--model-name", "--no-dspark", "--chunk", "--kv-cache", "--prefill",
           "--expert-memory", "--nemo-mtp"} | {"--port"},
        lambda: function("src/cli.c", "serve_usage"), "docs/commands.md"),
    "quench bench": (
        lambda: parsed("src/bench.c"),
        lambda: function("src/bench.c", "bench_usage"), "docs/commands.md"),
    "quench check": (
        lambda: parsed("src/check.c"),
        lambda: function("src/check.c", "usage"), "docs/memory-planning.md"),
    "quench tune": (
        lambda: set(re.findall(rf'"({OPTION})"', function("src/tune_device.m", "tune_command"))),
        lambda: function("src/tune_main.c", "main"), "docs/tuning.md"),
}


class OptionDocs(unittest.TestCase):
    def test_options(self):
        for tool, (options, help_text, guide) in TOOLS.items():
            with self.subTest(tool=tool):
                accepted, shown = options() - COMMON, named(help_text()) - COMMON
                self.assertGreater(len(accepted), 3, "the parser's form changed; update this test")
                self.assertEqual(sorted(accepted - shown), [], f"not in {tool} --help")
                self.assertEqual(sorted(shown - accepted - {"--version"}), [],
                                 f"{tool} --help names options it does not accept")
                self.assertEqual(sorted(accepted - named(text(guide))), [], f"not in {guide}")

    def test_server_table(self):
        rows = "\n".join(l.split("|")[1] for l in text("docs/server.md").replace("\\|", "/").splitlines()
                         if l.startswith("| `--"))
        accepted = parsed("src/server_options.c", "src/server_cli.c") - COMMON - {"--version"}
        self.assertEqual(sorted(accepted - named(rows)), [], "not in the docs/server.md option table")

    def test_messages_link_to_guides(self):
        # A release archive has no docs folder: write QD_DOCS "NAME.md" (src/docs_url.h).
        for path in sorted((ROOT / "src").glob("*.[cm]")):
            for number, line in enumerate(text(path).splitlines(), 1):
                with self.subTest(file=path.name, line=number):
                    self.assertNotRegex(re.sub(r"(?<!:)//.*", "", line), r'"[^"]*docs/[\w-]+\.md')

    def test_commands(self):
        shown = re.findall(r'"  ([a-z][a-z-]*)[ \\]', function("src/cli.c", "quench_help"))
        sources = text("src/inspect.c", "src/cli.c")
        self.assertGreater(len(shown), 8)
        for command in shown:
            with self.subTest(command=command):
                self.assertIn(f'"{command}"', sources)
                self.assertIn(f"`quench {command}", text("docs/commands.md"))


if __name__ == "__main__":
    unittest.main()
