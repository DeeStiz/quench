#!/bin/sh
# Run a short GPU test only while the live quench-server listens on 8090, and
# check it again afterwards. Usage: tests/qwen35_gpu_guard.sh COMMAND...
check() {
  lsof -nP -iTCP:8090 -sTCP:LISTEN 2>/dev/null | grep -q quench-se
}
if ! check; then
  echo "qwen35_gpu_guard: no quench-server on 127.0.0.1:8090; not running the GPU test" >&2
  exit 3
fi
"$@"
status=$?
if ! check; then
  echo "qwen35_gpu_guard: quench-server no longer listens on 8090 after the test" >&2
  exit 4
fi
exit $status
