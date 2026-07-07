#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

GPU="${GPU:-0}"
DATASET_DIR="${DATASET_DIR:-/home/yangrongzheng/Evo-RL/outputs/click_mouse_value_train_10_img}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_10_img}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/yangrongzheng/Evo-RL/outputs/value_train/click_mouse_pistar06_10_img}"
JOB_NAME="${JOB_NAME:-click_mouse_pistar06_10_img}"
BATCH_SIZE="${BATCH_SIZE:-16}"

CUDA_VISIBLE_DEVICES="$GPU" lerobot-value-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_DIR" \
  --value.type=pistar06 \
  --value.dtype=bfloat16 \
  --batch_size="$BATCH_SIZE" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --wandb.enable=false
