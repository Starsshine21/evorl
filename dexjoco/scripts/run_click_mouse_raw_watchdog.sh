#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_ONCE="$SCRIPT_DIR/run_click_mouse_raw_once.sh"

GPU="${GPU:-6}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-200}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/yangrongzheng/Evo-RL/outputs/dexjoco_click_mouse_eval_200_rgb_novideo}"
RAW_DIR="${RAW_DIR:-/home/yangrongzheng/Evo-RL/outputs/dexjoco_click_mouse_raw_200_rgb_novideo}"
CONFIG="${CONFIG:-./configs/rand_obj/click_mouse.yaml}"
WATCHDOG_LOG="${WATCHDOG_LOG:-/tmp/click_mouse_watchdog.log}"
RUN_LOG="${RUN_LOG:-/tmp/click_mouse_eval_run.log}"
IDLE_SECONDS="${IDLE_SECONDS:-60}"
POLL_SECONDS="${POLL_SECONDS:-10}"

mkdir -p "$(dirname "$WATCHDOG_LOG")"
mkdir -p "$(dirname "$RUN_LOG")"

echo "[$(date '+%F %T')] watchdog start" | tee -a "$WATCHDOG_LOG"

while true; do
  echo "[$(date '+%F %T')] launch worker" | tee -a "$WATCHDOG_LOG"

  GPU="$GPU" \
  PORT="$PORT" \
  SEED="$SEED" \
  EPISODES="$EPISODES" \
  OUTPUT_DIR="$OUTPUT_DIR" \
  RAW_DIR="$RAW_DIR" \
  CONFIG="$CONFIG" \
  bash "$RUN_ONCE" >> "$RUN_LOG" 2>&1 &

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

  SUCCESS_FILE=$(ls -1 "$OUTPUT_DIR"/success_rate_*_of_*.txt "$OUTPUT_DIR"/success_rate_*_*.txt 2>/dev/null | tail -n 1 || true)
  if [[ -n "$SUCCESS_FILE" ]]; then
    echo "[$(date '+%F %T')] latest summary: $(basename "$SUCCESS_FILE")" | tee -a "$WATCHDOG_LOG"
    if [[ "$SUCCESS_FILE" == *"_of_${EPISODES}.txt" ]]; then
      COMPLETED=$(basename "$SUCCESS_FILE" | sed -E 's/^success_rate_[0-9]+_([0-9]+)_of_[0-9]+\.txt$/\1/')
      if [[ "$COMPLETED" == "$EPISODES" ]]; then
        echo "[$(date '+%F %T')] target episodes completed, watchdog exit" | tee -a "$WATCHDOG_LOG"
        exit 0
      fi
    fi
  fi

  echo "[$(date '+%F %T')] worker exited or restarted, relaunching after short delay" | tee -a "$WATCHDOG_LOG"
  sleep 5
done
