#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="/home/yangrongzheng/Evo-RL"
DATA_ROOT="${DATA_ROOT:-/share_data/yangrongzheng}"

GPU="${GPU:-5}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-200}"

RAW_DIR="${RAW_DIR:-$DATA_ROOT/dexjoco_click_mouse_raw_${EPISODES}_rgb_novideo_img}"
EVAL_DIR="${EVAL_DIR:-$DATA_ROOT/dexjoco_click_mouse_eval_${EPISODES}_rgb_novideo_img}"
DATASET_DIR="${DATASET_DIR:-$DATA_ROOT/click_mouse_value_train_${EPISODES}_img}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_${EPISODES}_img}"
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_ROOT/value_train/click_mouse_pistar06_${EPISODES}_10k}"
JOB_NAME="${JOB_NAME:-click_mouse_pistar06_${EPISODES}_10k}"

STEPS="${STEPS:-10000}"
SAVE_FREQ="${SAVE_FREQ:-2000}"
LOG_FREQ="${LOG_FREQ:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"

WATCHDOG_LOG="${WATCHDOG_LOG:-/tmp/click_mouse_pistar06_full_watchdog.log}"
RUN_LOG="${RUN_LOG:-/tmp/click_mouse_pistar06_full_run.log}"
IDLE_SECONDS="${IDLE_SECONDS:-60}"
POLL_SECONDS="${POLL_SECONDS:-10}"

mkdir -p "$(dirname "$WATCHDOG_LOG")"
mkdir -p "$(dirname "$RUN_LOG")"

echo "[$(date '+%F %T')] full pipeline watchdog start" | tee -a "$WATCHDOG_LOG"

while true; do
  if [[ -f "$OUTPUT_DIR/checkpoints/010000/pretrained_model/model.safetensors" ]]; then
    echo "[$(date '+%F %T')] final checkpoint detected, watchdog exit" | tee -a "$WATCHDOG_LOG"
    exit 0
  fi

  echo "[$(date '+%F %T')] launch full pipeline worker" | tee -a "$WATCHDOG_LOG"

  GPU="$GPU" \
  PORT="$PORT" \
  SEED="$SEED" \
  EPISODES="$EPISODES" \
  RAW_DIR="$RAW_DIR" \
  EVAL_DIR="$EVAL_DIR" \
  DATASET_DIR="$DATASET_DIR" \
  DATASET_REPO_ID="$DATASET_REPO_ID" \
  OUTPUT_DIR="$OUTPUT_DIR" \
  JOB_NAME="$JOB_NAME" \
  STEPS="$STEPS" \
  SAVE_FREQ="$SAVE_FREQ" \
  LOG_FREQ="$LOG_FREQ" \
  BATCH_SIZE="$BATCH_SIZE" \
  bash "$SCRIPT_DIR/recollect_click_mouse_dataset_only.sh" >> "$RUN_LOG" 2>&1

  GPU="$GPU" \
  RAW_DIR="$RAW_DIR" \
  DATASET_DIR="$DATASET_DIR" \
  DATASET_REPO_ID="$DATASET_REPO_ID" \
  OUTPUT_DIR="$OUTPUT_DIR" \
  JOB_NAME="$JOB_NAME" \
  STEPS="$STEPS" \
  SAVE_FREQ="$SAVE_FREQ" \
  LOG_FREQ="$LOG_FREQ" \
  BATCH_SIZE="$BATCH_SIZE" \
  bash "$SCRIPT_DIR/train_value_pi05_200_with_periodic_eval.sh" >> "$RUN_LOG" 2>&1 &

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

    if [[ -f "$OUTPUT_DIR/checkpoints/010000/pretrained_model/model.safetensors" ]]; then
      echo "[$(date '+%F %T')] final checkpoint detected while worker alive, stopping watchdog" | tee -a "$WATCHDOG_LOG"
      wait "$WORKER_PID" 2>/dev/null || true
      exit 0
    fi

    sleep "$POLL_SECONDS"
  done

  wait "$WORKER_PID" 2>/dev/null || true

  if [[ -f "$OUTPUT_DIR/checkpoints/010000/pretrained_model/model.safetensors" ]]; then
    echo "[$(date '+%F %T')] final checkpoint detected after worker exit, watchdog exit" | tee -a "$WATCHDOG_LOG"
    exit 0
  fi

  echo "[$(date '+%F %T')] worker exited, relaunching after short delay" | tee -a "$WATCHDOG_LOG"
  sleep 5
done
