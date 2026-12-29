"""Check untrusted tactic answers against *trusted* pinned Lean tasks.

The toolchain, its compiled imports and the corpus are executable inputs.
Only the candidate is untrusted. It enters a tactic as a quoted string,
never as a top-level command or part of the statement.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import textwrap
import time


# Reuse imports but start each file in the same pristine environment. In
# particular, one successful answer must not be usable as a lemma in the next.
# Parsing a complete by-term rejects trailing commands even on malformed input.
_DRIVER = r"""
open Lean Elab
set_option Elab.async false
set_option maxHeartbeats 1500000

elab "quenchAnswer" code:str : tactic => do
  match Parser.runParserCategory (← getEnv) `term ("by\n" ++ code.getString) with
  | .error e => throwError "{e}"
  | .ok stx =>
    unless stx.isOfKind ``Lean.Parser.Term.byTactic do throwError "expected tactics"
    Lean.Elab.Tactic.evalTactic stx[1]

def quenchGrade (source target : String) : Command.CommandElabM (Option String) := do
  let base ← getEnv
  let name := target.toName
  if base.contains name then throwError "name already declared: {target}"
  let (env, messages) ← process source base (← getOptions)
  for msg in messages.toList do
    if msg.severity == .error then return some (← msg.data.toString)
  let some (.thmInfo _) := env.checked.get.find? name | throwError "missing theorem: {target}"
  for ax in ← withEnv env (collectAxioms name) do
    unless [`propext, `Quot.sound, `Classical.choice].contains ax do
      return some s!"forbidden axiom {ax}"
  return none

def quenchReport (index : Nat) (source target : String) : Command.CommandElabM Unit := do
  let err ← quenchGrade source target
  IO.println <| "QCHECK" ++ (toJson (index, err.map fun e => (e.take 1000).toString)).compress

"""

# These exclusions narrow the accepted language. Isolation is provided by
# the OS sandbox, not by filtering Lean text.
_FORBIDDEN = re.compile(
    r'["`«»]|\b(?:sorry|sorryAx|admit|axiom|unsafe|partial|run_\w+|eval_\w+|'
    r'native_decide|bv_decide|set_option|elab|macro|syntax|dbg_trace|quenchAnswer)\b'
    r'|\+\s*native\b|[\x00-\x08\x0b-\x1f\x7f]'
)


def _tactics(candidate):
    if len(candidate) > 16384:
        raise ValueError("Proof too long")
    text = textwrap.dedent(candidate.replace("\r\n", "\n")).strip("\n")
    fence = re.fullmatch(r"```(?:lean4?)?\s*\n(.*)\n```", text.strip(), re.S)
    if fence:
        text = fence[1]
    text = textwrap.dedent(text).strip()
    if text.startswith("by ") or text.startswith("by\n"):
        text = textwrap.dedent(text[2:].strip("\n")).strip()
    if not text:
        raise ValueError("Missing proof tactics")
    if _FORBIDDEN.search(text):
        raise ValueError("Use proof tactics only. No placeholders, metaprograms or native evaluation.")
    return textwrap.indent(text, "  ")


def _quote(text):
    return json.dumps(text, ensure_ascii=False)


def _command(lean, paths):
    """Only expose system libraries, the toolchain and compiled imports."""
    exe = shutil.which(lean)
    if not exe:
        raise OSError(f"Lean executable not found: {lean}")
    exe = Path(exe).resolve(strict=True)
    root = exe.parent.parent
    if exe.parent.name != "bin" or not (root / "lib/lean").is_dir():
        raise ValueError("Use the toolchain's bin/lean executable directly")
    roots = [root, *paths]
    if any(not p.is_dir() or p in (Path("/"), Path.home()) for p in roots):
        raise ValueError("Invalid Lean library directory")
    args = [str(exe), "-j1", "-M8192", "-t0", "--stdin"]
    if sys.platform == "darwin":
        profile = f"""(version 1)
(deny default)
(import "dyld-support.sb")
(allow process-exec (literal {_quote(str(exe))}))
(allow sysctl-read)
(allow file-read-metadata (path-ancestors {_quote(str(exe))}))
(allow file-read* file-map-executable
  (subpath "/System") (subpath "/usr/lib")
  (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/null")
  {' '.join('(subpath ' + _quote(str(p)) + ')' for p in roots)})
"""
        return ["/usr/bin/sandbox-exec", "-p", profile, *args]
    if sys.platform == "linux":
        # Bubblewrap gets a fresh network, PID and mount namespace. No fallback
        # when it is missing or unprivileged user namespaces are disabled.
        cmd = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
        for p in ["/lib", "/lib64", "/usr/lib", "/usr/lib64", "/etc/ld.so.cache"]:
            cmd.extend(["--ro-bind-try", p, p])
        for p in roots:
            cmd.extend(["--ro-bind", str(p), str(p)])
        return [*cmd, "--proc", "/proc", "--remount-ro", "/proc", "--remount-ro", "/", "--", *args]
    raise OSError("No supported Lean sandbox on this platform")


def _verify(source, indices, lean, lean_path, timeout):
    paths = [Path(p).resolve(strict=True) for p in lean_path.split(os.pathsep) if p]
    env = {"LEAN_PATH": os.pathsep.join(map(str, paths)), "LEAN_IMPORT_WORKERS": "1"}
    proc = subprocess.run(_command(lean, paths), input=source.encode(), cwd="/", env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    output = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode:
        raise ValueError(f"Lean sandbox exited {proc.returncode}: {output[-1000:]}")
    results = {}
    for line in output.split("\n"):
        if not line.startswith("QCHECK"):
            continue
        index, error = json.loads(line[6:])
        if (type(index) is not int or index not in indices or index in results
                or (error is not None and not isinstance(error, str))):
            raise ValueError("Invalid checker verdict")
        results[index] = error
    if results.keys() != indices:
        raise ValueError("Missing checker verdict")
    return results


def check_many(tasks, candidates, *, lean="lean", lean_path=None, timeout=90):
    """Return ordered verdicts. Infrastructure errors invalidate a benchmark.

    Timeout applies per group of identical imports. elapsed_s shares the
    process time equally among the tasks in that batch, including imports.
    """
    if not (math.isfinite(timeout) and timeout > 0):
        raise ValueError("Expected positive finite checker timeout")
    if lean_path is None:
        lean_path = os.environ.get("LEAN_PATH", "")
    rows, batches = [], {}
    for index, (task, candidate) in enumerate(zip(tasks, candidates, strict=True)):
        row = dict(passed=False, diagnostic="", elapsed_s=0.0, error=False)
        rows.append(row)
        try:
            code = _tactics(candidate)
        except ValueError as exc:
            row["diagnostic"] = str(exc)
            continue
        prefix = task["prefix"]
        imports = re.match(r"(?:import [\w.]+\n)*", prefix)[0]
        source = (prefix[len(imports):] + " " * task.get("indent", 2)
                  + "quenchAnswer " + _quote(code) + "\n" + task.get("suffix", ""))
        name = task["full_name"]
        batches.setdefault(imports, {})[index] = f"run_cmd quenchReport {index} {_quote(source)} {_quote(name)}\n"
    for imports, commands in batches.items():
        driver = "import Lean\n" + imports + _DRIVER + "".join(commands.values())
        start = time.monotonic()
        try:
            verdicts = _verify(driver, commands.keys(), lean, lean_path, timeout)
        except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
            for i in commands:
                rows[i].update(error=True, diagnostic=str(exc)[:1200])
        else:
            for i, err in verdicts.items():
                rows[i].update(passed=err is None, diagnostic=err or "")
        elapsed = (time.monotonic() - start) / len(commands)
        for i in commands:
            rows[i]["elapsed_s"] = elapsed
    return rows


def main():
    parser = argparse.ArgumentParser(description="Validate trusted Lean task references and repair controls.")
    parser.add_argument("tasks", type=Path)
    parser.add_argument("--lean", default="lean", help="native toolchain bin/lean, not the elan launcher")
    parser.add_argument("--lean-path", help="compiled dependencies, defaults to LEAN_PATH")
    parser.add_argument("--timeout", type=float, default=180, help="seconds per batch")
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if not tasks or len({t["id"] for t in tasks}) != len(tasks):
        parser.error("expected a nonempty corpus with unique task IDs")
    controls = [t for t in tasks if t["category"] == "repair"]
    proofs = [t["reference"] for t in tasks] + [t["broken"] for t in controls]
    checks = check_many(tasks + controls, proofs, lean=args.lean, lean_path=args.lean_path,
                        timeout=args.timeout)
    errors = {r["diagnostic"] for r in checks if r["error"]}
    if errors:
        print("Checker error:", *sorted(errors), sep="\n", file=sys.stderr)
        return 3
    for task, row in zip(tasks, checks):
        if not row["passed"]:
            print(f"{task['id']} ({task['full_name']}): {row['diagnostic']}")
    for task, row in zip(controls, checks[len(tasks):]):
        if row["passed"]:
            print(f"{task['id']} ({task['full_name']}): broken proof passed")
    passed = sum(r["passed"] for r in checks[:len(tasks)])
    failed = sum(not r["passed"] for r in checks[len(tasks):])
    print(f"References accepted {passed}/{len(tasks)}, broken proofs rejected {failed}/{len(controls)}, "
          f"checker {sum(r['elapsed_s'] for r in checks):.3f} s")
    return int(passed != len(tasks) or failed != len(controls))


if __name__ == "__main__":
    sys.exit(main())
