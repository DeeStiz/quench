#!/usr/bin/env bash
# Model-free checks that a cloud session or a fresh clone can run: the C unit
# tests, planner and tokenizer checks and the Python tool tests behind
# `make portable-test`. They need no model, no GPU and no server. GPU checks
# run on the owner's Mac through quench-build (see AGENTS.md).
#
# Ubuntu packages: clang (with -std=c23) make pkg-config libjansson-dev python3 python3-numpy
# Exits non-zero if any dependency is missing or any check fails.
set -euo pipefail
cd "$(dirname "$0")/.."

missing=()
for tool in clang make pkg-config; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
pkg-config --exists jansson 2>/dev/null || missing+=("libjansson-dev")
if command -v clang >/dev/null && ! clang -std=c23 -x c -fsyntax-only /dev/null 2>/dev/null; then
  missing+=("clang with -std=c23")
fi

# The Makefile defaults to the owner's Python 3.15; linked worktrees and other
# machines fall back to the primary checkout's venv or system python3.
python=${PYTHON:-}
if [ -z "$python" ]; then
  common_git=$(git rev-parse --git-common-dir 2>/dev/null || echo "")
  main_venv=""
  if [ -n "$common_git" ]; then
    main_venv="$(cd "$common_git/.." 2>/dev/null && pwd)/build/venv/bin/python3.15"
  fi
  candidates=(build/venv/bin/python3.15)
  if [ -n "$main_venv" ]; then candidates+=("$main_venv"); fi
  candidates+=(python3.15 build/venv/bin/python3 python3)
  for candidate in "${candidates[@]}"; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import numpy' >/dev/null 2>&1; then
      python=$candidate
      break
    fi
  done
  if [ -z "$python" ]; then
    for candidate in "${candidates[@]}"; do
      if command -v "$candidate" >/dev/null 2>&1; then python=$candidate; break; fi
    done
  fi
fi
if [ -z "$python" ]; then
  missing+=("Python 3")
elif ! "$python" -c 'import numpy' >/dev/null 2>&1; then
  missing+=("numpy for $python")
fi

if [ ${#missing[@]} -gt 0 ]; then
  echo "check.sh: missing ${missing[*]}" >&2
  exit 1
fi

jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
make -j"$jobs" PYTHON="$python" portable-test
echo "check.sh: all checks passed"
