#!/bin/bash
# NemoChonk routed-expert layout spike (docs/nemochonk.md#expert-layout).
# GPU work: run only inside quench-build gpu --consumers-paused -- ...
# Usage: tools/nemochonk_expert_layout.sh PYTHON DATA ROUNDS (0: verify only)
set -euo pipefail
PY=$1 DATA=$2 ROUNDS=$3
BIN=build/nemochonk_expert_layout
OUT=$DATA/../results.jsonl
status=0
for mix in 2 3 4 ks33; do
  for layout in a b; do
    "$BIN" verify "$DATA" "$layout" "$mix" "$DATA/../verify_$mix$layout.bin"
    "$PY" -I tools/nemochonk_expert_layout.py check "$DATA" "$DATA/../verify_$mix$layout.bin" "$mix" || status=1
  done
done
[ "$ROUNDS" -gt 0 ] && : > "$OUT"
r=1
while [ "$r" -le "$ROUNDS" ]; do
  # Alternate which layout goes first, one fresh process per run.
  if [ $((r % 2)) -eq 1 ]; then order="a b"; else order="b a"; fi
  for mix in 2 3 4 ks33; do
    for layout in $order; do
      "$BIN" time "$DATA" "$layout" "$mix" | sed "s/^{/{\"round\": $r, /" | tee -a "$OUT"
    done
  done
  r=$((r + 1))
done
exit $status
