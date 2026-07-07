#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/yangrongzheng/Evo-RL"
RAW_ROOT="${RAW_ROOT:-/share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img}"
TRAINSAFE_DATASET_DIR="${TRAINSAFE_DATASET_DIR:-/share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe}"
TRAINSAFE_DATASET_REPO_ID="${TRAINSAFE_DATASET_REPO_ID:-local/click_mouse_value_train_200_img_trainsafe}"

RAW_ROOT="$RAW_ROOT" \
BUILD_TRAINSAFE_DATASET=1 \
TRAINSAFE_DATASET_DIR="$TRAINSAFE_DATASET_DIR" \
TRAINSAFE_DATASET_REPO_ID="$TRAINSAFE_DATASET_REPO_ID" \
exec bash "$ROOT_DIR/dexjoco/scripts/train_pi05_with_acp_from_value.sh" "$@"
