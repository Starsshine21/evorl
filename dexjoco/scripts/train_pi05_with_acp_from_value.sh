#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

GPU="${GPU:-5}"
DATASET_DIR="${DATASET_DIR:-/share_data/yangrongzheng/click_mouse_value_train_200_img}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_200_img}"
TRAINSAFE_DATASET_DIR="${TRAINSAFE_DATASET_DIR:-}"
TRAINSAFE_DATASET_REPO_ID="${TRAINSAFE_DATASET_REPO_ID:-}"
VALUE_RUN_DIR="${VALUE_RUN_DIR:-/share_data/yangrongzheng/value_train/click_mouse_pistar06_200_10k}"
VALUE_CKPT="${VALUE_CKPT:-10000}"
RAW_ROOT="${RAW_ROOT:-}"
BUILD_TRAINSAFE_DATASET="${BUILD_TRAINSAFE_DATASET:-0}"
PALIGEMMA_TOKENIZER_NAME="${PALIGEMMA_TOKENIZER_NAME:-}"
OPENPI_PALIGEMMA_TOKENIZER_PATH="${OPENPI_PALIGEMMA_TOKENIZER_PATH:-}"

OUTPUT_DIR="${OUTPUT_DIR:-/share_data/yangrongzheng/train/click_mouse_pi05_acp_from_value_200}"
JOB_NAME="${JOB_NAME:-click_mouse_pi05_acp_from_value_200}"

STEPS="${STEPS:-30000}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
EVAL_FREQ="${EVAL_FREQ:-0}"
LOG_FREQ="${LOG_FREQ:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"

POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
PALIGEMMA_VARIANT="${PALIGEMMA_VARIANT:-gemma_2b}"
ACTION_EXPERT_VARIANT="${ACTION_EXPERT_VARIANT:-gemma_300m}"

ACP_INDICATOR_FIELD="${ACP_INDICATOR_FIELD:-complementary_info.acp_indicator}"
ACP_DROPOUT="${ACP_DROPOUT:-0.0}"

VALUE_INFER_OUT="$VALUE_RUN_DIR/value_infer/$VALUE_CKPT"

echo "[pi05] value infer   : $VALUE_INFER_OUT"

if [[ ! -d "$VALUE_INFER_OUT" ]]; then
  echo "[warn] value inference output missing: $VALUE_INFER_OUT"
  echo "[warn] please run lerobot-value-infer first so ACP labels are written before pi05 training"
else
  # Find the ACP sidecar NPZ file in the value inference output
  ACP_SIDECAR_NPZ=$(find "$VALUE_INFER_OUT" -name "*.npz" -type f | head -1)
  if [[ -n "$ACP_SIDECAR_NPZ" ]]; then
    export LEROBOT_ACP_SIDECAR_NPZ="$ACP_SIDECAR_NPZ"
    echo "[pi05] ACP sidecar    : $ACP_SIDECAR_NPZ"
  else
    echo "[warn] no ACP sidecar NPZ found in $VALUE_INFER_OUT"
  fi
fi

echo "[pi05] dataset root  : $DATASET_DIR"
echo "[pi05] dataset repo  : $DATASET_REPO_ID"
if [[ -n "$TRAINSAFE_DATASET_DIR" ]]; then
  echo "[pi05] trainsafe root: $TRAINSAFE_DATASET_DIR"
  echo "[pi05] trainsafe repo: ${TRAINSAFE_DATASET_REPO_ID:-$DATASET_REPO_ID}"
fi
echo "[pi05] value run dir : $VALUE_RUN_DIR"
echo "[pi05] value ckpt    : $VALUE_CKPT"
echo "[pi05] value infer   : $VALUE_INFER_OUT"
echo "[pi05] output dir    : $OUTPUT_DIR"
echo "[pi05] steps         : $STEPS"
if [[ -n "$RAW_ROOT" ]]; then
  echo "[pi05] raw root      : $RAW_ROOT"
fi
if [[ -n "$PALIGEMMA_TOKENIZER_NAME" ]]; then
  echo "[pi05] paligemma tok : $PALIGEMMA_TOKENIZER_NAME"
fi
if [[ -n "$OPENPI_PALIGEMMA_TOKENIZER_PATH" ]]; then
  echo "[pi05] paligemma spm : $OPENPI_PALIGEMMA_TOKENIZER_PATH"
fi

if [[ ! -f "$DATASET_DIR/meta/info.json" ]]; then
  echo "[error] dataset not found: $DATASET_DIR/meta/info.json" >&2
  exit 1
fi

if [[ "$BUILD_TRAINSAFE_DATASET" == "1" ]]; then
  if [[ -z "$RAW_ROOT" ]]; then
    echo "[error] BUILD_TRAINSAFE_DATASET=1 requires RAW_ROOT" >&2
    exit 1
  fi
  if [[ -z "$TRAINSAFE_DATASET_DIR" ]]; then
    echo "[error] BUILD_TRAINSAFE_DATASET=1 requires TRAINSAFE_DATASET_DIR" >&2
    exit 1
  fi
  python dexjoco/scripts/raw_npz_to_lerobot_trainsafe.py \
    --args.raw-root "$RAW_ROOT" \
    --args.dataset-root "$TRAINSAFE_DATASET_DIR" \
    --args.dataset-repo-id "${TRAINSAFE_DATASET_REPO_ID:-$DATASET_REPO_ID}" \
    --args.overwrite
fi

if [[ -n "$TRAINSAFE_DATASET_DIR" ]]; then
  if [[ ! -f "$TRAINSAFE_DATASET_DIR/meta/info.json" ]]; then
    echo "[error] trainsafe dataset not found: $TRAINSAFE_DATASET_DIR/meta/info.json" >&2
    exit 1
  fi
  DATASET_DIR="$TRAINSAFE_DATASET_DIR"
  DATASET_REPO_ID="${TRAINSAFE_DATASET_REPO_ID:-$DATASET_REPO_ID}"
fi

VALUE_CKPT_DIR=$(printf "%06d" "$VALUE_CKPT")

if [[ ! -d "$VALUE_RUN_DIR/checkpoints/$VALUE_CKPT_DIR/pretrained_model" ]]; then
  echo "[error] value checkpoint not found: $VALUE_RUN_DIR/checkpoints/$VALUE_CKPT_DIR/pretrained_model" >&2
  exit 1
fi

if [[ ! -d "$VALUE_INFER_OUT" ]]; then
  echo "[warn] value inference output missing: $VALUE_INFER_OUT"
  echo "[warn] please run lerobot-value-infer first so ACP labels are written before pi05 training"
fi

if [[ -d "$OUTPUT_DIR" ]] && [[ -z "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 2>/dev/null)" ]]; then
  echo "[prep] removing empty output dir: $OUTPUT_DIR"
  rmdir "$OUTPUT_DIR"
fi

if [[ -n "$PALIGEMMA_TOKENIZER_NAME" ]]; then
  export LEROBOT_PALIGEMMA_TOKENIZER_NAME="$OPENPI_PALIGEMMA_TOKENIZER_PATH"
fi
if [[ -n "$OPENPI_PALIGEMMA_TOKENIZER_PATH" ]]; then
  export OPENPI_PALIGEMMA_TOKENIZER_PATH
fi

CUDA_VISIBLE_DEVICES="$GPU" lerobot-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_DIR" \
  --policy.type=pi05 \
  --policy.push_to_hub=false \
  --policy.dtype="$POLICY_DTYPE" \
  --policy.paligemma_variant="$PALIGEMMA_VARIANT" \
  --policy.action_expert_variant="$ACTION_EXPERT_VARIANT" \
  --batch_size="$BATCH_SIZE" \
  --num_workers="$NUM_WORKERS" \
  --steps="$STEPS" \
  --save_checkpoint=true \
  --save_freq="$SAVE_FREQ" \
  --eval_freq="$EVAL_FREQ" \
  --log_freq="$LOG_FREQ" \
  --acp.enable=true \
  --acp.indicator_field="$ACP_INDICATOR_FIELD" \
  --acp.indicator_dropout_prob="$ACP_DROPOUT" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --wandb.enable=false
