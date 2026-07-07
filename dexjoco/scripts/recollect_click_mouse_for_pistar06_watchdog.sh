#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_SCRIPT="$SCRIPT_DIR/recollect_click_mouse_for_pistar06.sh"

GPU="${GPU:-0}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-10}"
VALUE_OUT="${VALUE_OUT:-/home/yangrongzheng/Evo-RL/outputs/value_train/click_mouse_pistar06_${EPISODES}_img}"

WATCHDOG_LOG="${WATCHDOG_LOG:-/tmp/click_mouse_pistar06_watchdog.log}"
RUN_LOG="${RUN_LOG:-/tmp/click_mouse_pistar06_run.log}"
IDLE_SECONDS="${IDLE_SECONDS:-60}"
POLL_SECONDS="${POLL_SECONDS:-10}"

mkdir -p "$(dirname "$WATCHDOG_LOG")"
mkdir -p "$(dirname "$RUN_LOG")"

echo "[$(date '+%F %T')] pistar06 watchdog start" | tee -a "$WATCHDOG_LOG"

while true; do
  echo "[$(date '+%F %T')] launch recollect/train worker" | tee -a "$WATCHDOG_LOG"

  GPU="$GPU" \
  PORT="$PORT" \
  SEED="$SEED" \
  EPISODES="$EPISODES" \
  VALUE_OUT="$VALUE_OUT" \
  bash "$RUN_SCRIPT" >> "$RUN_LOG" 2>&1 &

  WORKER_PID=$!
  echo "[$(date '+%F %T')] worker pid=$WORKER_PID" | tee -a "$WATCHDOG_LOG"

  while kill -0 "$WORKER_PID" 2>/dev/null; do
    if [[ ! -f "$RUN_LOG" ]]; then
      sleep "$POLL_SECONDS"
      continue
    fi

    NOW_TS=$(date +%s)
    if stat --version >/dev/null 2>&1; then
      LOG_TS=$(stat -c %Y "$RUN_LOG")
    else
      LOG_TS=$(python3 - <<PY
import os
print(int(os.path.getmtime('$RUN_LOG')))
PY
)
    fi

    IDLE=$((NOW_TS - LOG_TS))
    if (( IDLE > IDLE_SECONDS )); then
      echo "[$(date '+%F %T')] no new output for ${IDLE}s, restarting pid=$WORKER_PID" | tee -a "$WATCHDOG_LOG"
      kill -TERM "$WORKER_PID" 2>/dev/null || true
      sleep 5
      kill -KILL "$WORKER_PID" 2>/dev/null || true
      wait "$WORKER_PID" 2>/dev/null || true
      break
    fi

    sleep "$POLL_SECONDS"
  done

  wait "$WORKER_PID" 2>/dev/null || true

  if [[ -d "$VALUE_OUT" ]] && [[ -n "$(ls -A "$VALUE_OUT" 2>/dev/null || true)" ]]; then
    echo "[$(date '+%F %T')] value output detected at $VALUE_OUT, watchdog exit" | tee -a "$WATCHDOG_LOG"
    exit 0
  fi

  echo "[$(date '+%F %T')] worker exited, relaunching after short delay" | tee -a "$WATCHDOG_LOG"
  sleep 5
done
