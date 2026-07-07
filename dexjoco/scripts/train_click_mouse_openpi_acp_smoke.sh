#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/yangrongzheng/Evo-RL"
OPENPI_DIR="$ROOT_DIR/dexjoco/openpi"

RAW_ROOT="${RAW_ROOT:-/share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img}"
ACP_SIDECAR="${ACP_SIDECAR:-/tmp/value_infer_raw_smoke.npz}"
DATA_ROOT="${DATA_ROOT:-/share_data/yangrongzheng/click_mouse}"
WEIGHT_PATH="${WEIGHT_PATH:-/home/yangrongzheng/Evo-RL/click_mouse/pi05_dexjoco_ckpt/click_mouse/params}"
GPU="${GPU:-0}"

STEPS="${STEPS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1}"
LOG_INTERVAL="${LOG_INTERVAL:-1}"

cd "$OPENPI_DIR"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate openpi

export PYTHONPATH="$OPENPI_DIR/packages/openpi-client/src:$ROOT_DIR/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU"
export OPENPI_RAW_NPZ_ROOT="$RAW_ROOT"
export LEROBOT_ACP_SIDECAR_NPZ="$ACP_SIDECAR"
export XLA_PYTHON_CLIENT_PREALLOCATE="false"
export XLA_PYTHON_CLIENT_MEM_FRACTION="0.70"

exec python scripts/train.py click_mouse \
  --fsdp-devices 1 \
  --weight-loader.params-path "$WEIGHT_PATH" \
  --data.root "$DATA_ROOT" \
  --num-train-steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --log-interval "$LOG_INTERVAL" \
  --save-interval "$SAVE_INTERVAL" \
  --overwrite \
  --no-wandb-enabled
