#!/usr/bin/env bash
set -euo pipefail

# Fast training script using NPZ data format
# Usage: bash scripts/train_fast.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Config
DATASET_ROOT="${DATASET_ROOT:-/share_data/yangrongzheng/click_mouse_value_train_200_img}"
NPZ_OUTPUT="${NPZ_OUTPUT:-/share_data/yangrongzheng/click_mouse_value_train_200_img.npz}"
ACP_SIDECAR="${ACP_SIDECAR:-}"
CONVERT_ONLY="${CONVERT_ONLY:-0}"

# Training params (same as original)
BATCH_SIZE="${BATCH_SIZE:-2}"
TRAIN_STEPS="${TRAIN_STEPS:-30000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
FSDP_DEVICES="${FSDP_DEVICES:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
EXP_NAME="${EXP_NAME:-click_mouse_fast_npz}"

echo "=== Fast NPZ Training ==="
echo "Dataset root: $DATASET_ROOT"
echo "NPZ output: $NPZ_OUTPUT"
echo "Batch size: $BATCH_SIZE"
echo "Train steps: $TRAIN_STEPS"

# Step 1: Convert LeRobot -> NPZ (if needed)
if [[ ! -f "$NPZ_OUTPUT" ]] || [[ "${FORCE_CONVERT:-0}" == "1" ]]; then
    echo ""
    echo "=== Converting LeRobot -> NPZ ==="
    python scripts/convert_lerobot_to_npz.py \
        --root "$DATASET_ROOT" \
        --output "$NPZ_OUTPUT" \
        ${ACP_SIDECAR:+--acp-sidecar "$ACP_SIDECAR"}
    echo "Conversion done."
fi

if [[ "$CONVERT_ONLY" == "1" ]]; then
    echo "CONVERT_ONLY=1, exiting."
    exit 0
fi

# Step 2: Train with NPZ
echo ""
echo "=== Starting training ==="

export OPENPI_SINGLE_NPZ="$NPZ_OUTPUT"
export OPENPI_ACP_SIDECAR_NPZ="$ACP_SIDECAR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.99

python scripts/train.py click_mouse \
    --exp-name="$EXP_NAME" \
    --num-train-steps="$TRAIN_STEPS" \
    --batch-size="$BATCH_SIZE" \
    --save-interval="$SAVE_INTERVAL" \
    --num-workers="$NUM_WORKERS" \
    --fsdp-devices="$FSDP_DEVICES" \
    --overwrite

echo "=== Training complete ==="
