#!/usr/bin/env bash
# Sequential queue for the pre-registered trade-theories specs (docs/benchmarks/trade-theories-2026-12-02.md).
# Usage: scripts/run_trade_theories_queue.sh OUT_DIR   (run from the repository root; resumable: rerun to continue)
# Runs experiments/specs/trade-theories/queue.txt in order (control + round 1 -> b -> a -> c -> d), one spec at a
# time, 2 workers, under nice 15 / ionice idle. Before each spec it waits (sleep 120) while the 1-minute load
# average > 9 or MemAvailable < 4 GB. Start/end/wait lines go to OUT_DIR/queue.log; per-spec output to OUT_DIR/logs/.
set -u
OUT=${1:?usage: run_trade_theories_queue.sh OUT_DIR}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SPECS="$ROOT/experiments/specs/trade-theories"
mkdir -p "$OUT/logs"
LOG="$OUT/queue.log"
log() { echo "$(date -Is) $*" >> "$LOG"; }
NICE=(nice -n 15)
if command -v ionice >/dev/null 2>&1; then NICE=(ionice -c3 nice -n 15); fi
log "queue start pid=$$ commit=$(git -C "$ROOT" rev-parse --short HEAD) specs=$(wc -l < "$SPECS/queue.txt")"
while read -r name; do
  [ -z "$name" ] && continue
  while true; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    mem_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    if awk -v l="$load" -v m="$mem_kb" -v lim="${LOAD_MAX:-9}" 'BEGIN {exit !(l > lim || m < 4194304)}'; then
      log "wait $name load=$load mem_available_kb=$mem_kb"
      sleep 120
    else
      break
    fi
  done
  log "start $name load=$load"
  (cd "$ROOT" && PYTHONPATH=src "${NICE[@]}" python -m catan_engine.experiments run "$SPECS/$name.json" \
      --output "$OUT/$name" --workers "${WORKERS:-2}") > "$OUT/logs/$name.log" 2>&1
  status=$?
  log "end $name exit=$status"
done < "$SPECS/queue.txt"
log "queue done"
