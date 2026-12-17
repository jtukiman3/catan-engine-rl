#!/usr/bin/env bash
# Sequential, resumable runner for experiments/specs/trade-bank-p5/queue.txt.
# Usage: WORKERS=2 LOAD_MAX=6 scripts/run_trade_bank_p5_queue.sh OUT_DIR
set -u
OUT=${1:?usage: run_trade_bank_p5_queue.sh OUT_DIR}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SPECS="$ROOT/experiments/specs/trade-bank-p5"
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
  (cd "$ROOT" && PYTHONPATH=src PYTHONHASHSEED=0 "${NICE[@]}" python -m catan_engine.experiments run \
      "$SPECS/$name.json" --output "$OUT/$name" --workers "${WORKERS:-2}") > "$OUT/logs/$name.log" 2>&1
  status=$?
  log "end $name exit=$status"
done < "$SPECS/queue.txt"
log "queue done"
