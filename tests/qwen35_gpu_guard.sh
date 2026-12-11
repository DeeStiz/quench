#!/bin/sh
# Run a short synthetic GPU test only while the live quench-server listens on
# 127.0.0.1:8090, one GPU test at a time across worktrees, and check that the
# same server process still listens afterwards.
# Usage: tests/qwen35_gpu_guard.sh COMMAND...
# Exit 3: no server before; 4: server gone or replaced after (stop GPU work);
# 5: another GPU test held the lock for 30 minutes.
LOCK="${QUENCH_GPU_LOCK:-$HOME/.hermes/cache/scratch/quench-gpu-test.lock}"
listener() {
  lsof -nP -iTCP:8090 -sTCP:LISTEN 2>/dev/null | awk '$1 ~ /^quench-se/ {print $2; exit}'
}
waited=0
until mkdir "$LOCK" 2>/dev/null; do
  waited=$((waited + 1))
  if [ "$waited" -ge 1800 ]; then
    echo "gpu_guard: lock $LOCK held for 30 min; giving up" >&2
    exit 5
  fi
  sleep 1
done
trap 'rmdir "$LOCK" 2>/dev/null' EXIT INT TERM
before=$(listener)
if [ -z "$before" ]; then
  echo "gpu_guard: no quench-server on 127.0.0.1:8090; not running the GPU test" >&2
  exit 3
fi
"$@"
status=$?
after=$(listener)
if [ "$after" != "$before" ]; then
  echo "gpu_guard: quench-server on 8090 was pid $before before the test and '${after:-none}' after; stop GPU work" >&2
  exit 4
fi
exit $status
