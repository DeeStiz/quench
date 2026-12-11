#!/bin/sh
# CPU-only. Simulate process discovery, never start an engine.
set -eu
root=$(mktemp -d)
trap 'rm -f "$root/pgrep" "$root/ran" "$root/busy"; rmdir "$root"' EXIT
export PATH="$root:$PATH" QUENCH_GPU_LOCK="$root/lock" BUILD_ROUTER_PID=$$ root
cat > "$root/pgrep" <<'SH'
#!/bin/sh
test -e "$root/busy"
SH
chmod +x "$root/pgrep"
expect() {
  expected=$1
  shift
  status=0
  sh tests/qwen35_gpu_guard.sh "$@" 2>/dev/null || status=$?
  [ "$status" = "$expected" ] && [ ! -e "$QUENCH_GPU_LOCK" ] || exit 1
}
export QUENCH_SLOT=normal
expect 3 touch "$root/ran"
export QUENCH_SLOT=exclusive
touch "$root/busy"
expect 3 touch "$root/ran"
[ ! -e "$root/ran" ]
rm "$root/busy"
expect 0 touch "$root/ran"
[ -e "$root/ran" ]
expect 9 sh -c 'exit 9'
expect 4 touch "$root/busy"
echo "Synthetic guard admission, contention, exit status and loss of isolation passed"
