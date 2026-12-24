"""Repository standardization, portable sync manifest, CPU goal, and Metal
signature consistency checks (no GPU, no model).

Runs inside `make portable-test` and `scripts/check.sh` so AI agents and
contributors catch missing `mk/portable-files` entries, missing `mk/cpu-goals`
entries, include-guard drift, and Metal kernel signature mismatches before
taking a GPU window or opening a pull request.
"""

from pathlib import Path
import re
import unittest

REPO = Path(__file__).resolve().parent.parent

# Base paths always synced by the build router on remote Linux workers.
ROUTER_BASE = {
    "Makefile",
    "include/stdbit.h",
    "src/checkpoint.c",
    "src/checkpoint.h",
    "src/chat.c",
    "src/chat.h",
    "src/tokenizer.c",
    "src/tokenizer.h",
    "src/unicode_case.h",
    "src/unicode_tables.h",
    "src/inspect.c",
    "src/model_family.c",
    "src/model_family.h",
    "tools/check_accuracy.py",
    "tools/measure_tool.py",
    "tools/benchmark_history.py",
    "tools/bench_prefill_chunks.py",
    "tools/pin_check.py",
    "tools/capture_inputs.py",
    "tools/memory_probe.py",
    "tools/request_timeline.py",
    "tests/stdbit_test.c",
    "tests/loop_test.c",
    "tests/inspect_test.py",
    "tests/tool_timing_test.py",
    "tests/check_accuracy_test.py",
}


def synced_portable_set() -> set[str]:
    synced = set(ROUTER_BASE)
    pf = REPO / "mk/portable-files"
    for raw in pf.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            synced.add(line)
    for p in (REPO / "src").iterdir():
        rel = f"src/{p.name}"
        if p.is_file() and re.fullmatch(r"src/(?:chat|tokenizer)_[a-z0-9_]+\.[ch]", rel):
            synced.add(rel)
    return synced


def local_includes(c_or_h_path: Path) -> list[str]:
    out = []
    text = c_or_h_path.read_text(errors="replace")
    for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', text, re.MULTILINE):
        inc = m.group(1)
        resolved = (c_or_h_path.parent / inc).resolve()
        if resolved.is_file() and resolved.is_relative_to(REPO):
            out.append(str(resolved.relative_to(REPO)))
    return out


class ManifestLintTest(unittest.TestCase):
    def test_headers_use_standard_include_guards(self):
        src_dir = REPO / "src"
        headers = sorted(src_dir.glob("*.h"))
        self.assertGreater(len(headers), 20)
        for h in headers:
            text = h.read_text()
            self.assertNotIn(
                "#pragma once",
                text,
                f"{h.relative_to(REPO)} uses #pragma once; use #ifndef QUENCH_*_H",
            )
            self.assertRegex(
                text,
                r"(?m)^#ifndef\s+QUENCH_[A-Z0-9_]+$",
                f"{h.relative_to(REPO)} is missing a QUENCH_*_H include guard",
            )

    def test_portable_files_exist_and_cover_transitive_includes(self):
        pf = REPO / "mk/portable-files"
        listed = [
            ln.strip()
            for ln in pf.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        for rel in listed:
            self.assertTrue(
                (REPO / rel).is_file(),
                f"mk/portable-files lists non-existent file: {rel}",
            )

        synced = synced_portable_set()
        queue = [
            rel
            for rel in synced
            if rel.endswith((".c", ".h")) and (REPO / rel).is_file()
        ]
        seen = set(queue)
        missing = set()
        while queue:
            cur = queue.pop()
            for inc in local_includes(REPO / cur):
                if inc not in synced:
                    missing.add(f"{cur} -> {inc}")
                elif inc not in seen:
                    seen.add(inc)
                    queue.append(inc)
        self.assertEqual(
            sorted(missing),
            [],
            "C/H files synced for portable-test #include headers missing from mk/portable-files",
        )

    def test_one_file_decides_which_web_pages_read_answers(self):
        """An endpoint that writes its own response head adds connection.cors to it."""
        for path in sorted((REPO / "src").glob("*.[chm]")):
            if path.name != "server_http.c":
                self.assertNotIn(
                    "Access-Control-",
                    path.read_text(errors="replace"),
                    f"{path.relative_to(REPO)}: send connection.cors (src/server_http.h) instead",
                )

    def test_portable_test_goals_in_cpu_goals(self):
        cpu_goals = {
            ln.strip()
            for ln in (REPO / "mk/cpu-goals").read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        # Meta-goals handled directly by quench_remote.py PORTABLE set.
        router_meta = {"test", "loop-test", "accuracy-test", "portable-test"}
        mk_files = [REPO / "Makefile"] + sorted(
            REPO / p
            for p in synced_portable_set()
            if p.startswith("mk/") and p.endswith(".mk")
        )
        portable_prereqs = set()
        for mf in mk_files:
            if not mf.is_file():
                continue
            for m in re.finditer(
                r"^portable-test\s*:\s*(.+)$", mf.read_text(), re.MULTILINE
            ):
                for tok in m.group(1).split():
                    if not tok.startswith(("#", "$")):
                        portable_prereqs.add(tok)
        unchecked = sorted(portable_prereqs - router_meta - cpu_goals)
        self.assertEqual(
            unchecked,
            [],
            f"portable-test prerequisites missing from mk/cpu-goals: {unchecked}",
        )

    def test_shader_commands_name_a_macos_version(self):
        # Without one, the linker marks a library as needing the building Mac's
        # own macOS, and an older one may refuse to load it.
        for mf in [REPO / "Makefile", *sorted((REPO / "mk").glob("*.mk"))]:
            for line in mf.read_text().splitlines():
                if "$(METALC)" in line:
                    with self.subTest(file=mf.name, line=line.strip()):
                        self.assertIn("-mmacosx-version-min=", line)

    def test_every_engine_holds_replies(self):
        # The server lists structured_outputs for every family with a reply grammar.
        engines = [p for p in (REPO / "src").glob("*.c")
                   if re.search(r"qd_adapter_ops qd_\w+_adapter_ops = \{", p.read_text())]
        self.assertGreater(len(engines), 8)
        for path in engines:
            with self.subTest(path.name):
                self.assertRegex(path.read_text(), r"\b(qs_hold|qd_decoder_constrain|qd_rows_pick)\(")
        # src/decoder.c and src/lfm3.c choose their IDs here.
        self.assertRegex((REPO / "src/row_engine.c").read_text(), r"\bqs_hold\(")

    def test_every_family_has_an_engine(self):
        registry = re.sub(r"//.*", "", (REPO / "src/model_family.c").read_text())
        rows = re.findall(r"\.arch = (QD_ARCH_\w+)(.*?)\.capabilities", registry, re.S)
        self.assertGreater(len(rows), 8)
        adapters = (REPO / "src/adapter.c").read_text()
        for arch, row in rows:
            with self.subTest(arch):
                self.assertNotEqual("QD_ENGINE_DECODER" in row, f"[{arch}] = &" in adapters)

    def test_signature_masks_are_well_formed(self):
        synced = synced_portable_set()
        c_files = [
            REPO / p
            for p in sorted(synced)
            if p.startswith("src/") and p.endswith(".c") and (REPO / p).is_file()
        ]
        sig_re = re.compile(
            r'\{\s*"([a-zA-Z0-9_]+)"\s*,\s*(\d+)\s*,\s*([^,}]+)\s*,\s*([^}]+)\}'
        )
        found = 0
        for cf in c_files:
            for m in sig_re.finditer(cf.read_text()):
                name, count_s = m.group(1), m.group(2)
                count = int(count_s)
                self.assertGreaterEqual(count, 1, f"{cf.name}: {name} has 0 buffers")
                self.assertLessEqual(
                    count, 15, f"{cf.name}: {name} exceeds 15 buffer slots ({count})"
                )
                found += 1
        self.assertGreater(found, 200)


if __name__ == "__main__":
    unittest.main()
