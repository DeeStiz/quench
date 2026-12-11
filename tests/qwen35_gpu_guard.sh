#!/bin/sh
# Synthetic tests require the same exclusive slot as real GPU work. The
# router owns service shutdown and restoration. Keep the cross-worktree lock.
LOCK="${QUENCH_GPU_LOCK:-$HOME/.hermes/cache/scratch/quench-gpu-test.lock}"
isolated() {
  case "$BUILD_ROUTER_PID" in ''|*[!0-9]*|0) return 1;; esac
  [ "$QUENCH_SLOT" = exclusive ] &&
    kill -0 "$BUILD_ROUTER_PID" 2>/dev/null || return 1
  pgrep -x quench-server >/dev/null 2>&1
  [ "$?" -eq 1 ]
}
if ! isolated; then
  echo "gpu_guard: use an approved quench-build gpu window with the server stopped" >&2
  exit 3
fi
waited=0
until mkdir "$LOCK" 2>/dev/null; do
  [ -d "$LOCK" ] || exit 5
  waited=$((waited + 1))
  if [ "$waited" -ge 1800 ]; then
    echo "gpu_guard: lock $LOCK held for 30 min; giving up" >&2
    exit 5
  fi
  sleep 1
done
trap 'rmdir "$LOCK" 2>/dev/null' EXIT INT TERM
isolated || exit 3
"$@"
status=$?
if ! isolated; then
  echo "gpu_guard: isolation lost during test" >&2
  exit 4
fi
exit "$status"
