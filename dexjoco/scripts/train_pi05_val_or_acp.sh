#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

GPU="${GPU:-0}"
DATASET_DIR="${DATASET_DIR:-/share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe_v2}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_200_img_trainsafe_v2}"

MODE="${MODE:-acp}"
STEPS="${STEPS:-30000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
LOG_FREQ="${LOG_FREQ:-100}"
NUM_WORKERS="${NUM_WORKERS:-4}"
POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
PALIGEMMA_VARIANT="${PALIGEMMA_VARIANT:-gemma_2b}"
ACTION_EXPERT_VARIANT="${ACTION_EXPERT_VARIANT:-gemma_300m}"

ACP_INDICATOR_FIELD="${ACP_INDICATOR_FIELD:-complementary_info.acp_indicator}"
ACP_DROPOUT="${ACP_DROPOUT:-0.0}"

VAL_BETA_KL="${VAL_BETA_KL:-0.01}"
VAL_ADVANTAGE_RATIO="${VAL_ADVANTAGE_RATIO:-0.3}"
VAL_ADVANTAGE_FIELD="${VAL_ADVANTAGE_FIELD:-complementary_info.advantage}"
VAL_Z_GOLD_PATH="${VAL_Z_GOLD_PATH:-}"

if [[ "$MODE" == "acp" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-/share_data/yangrongzheng/train/click_mouse_pi05_acp}"
  JOB_NAME="${JOB_NAME:-click_mouse_pi05_acp}"
elif [[ "$MODE" == "val" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-/share_data/yangrongzheng/train/click_mouse_pi05_val}"
  JOB_NAME="${JOB_NAME:-click_mouse_pi05_val}"
else
  echo "[error] MODE must be 'acp' or 'val', got: $MODE" >&2
  exit 1
fi

echo "[pi05] mode           : $MODE"
echo "[pi05] dataset root   : $DATASET_DIR"
echo "[pi05] steps          : $STEPS"
echo "[pi05] output dir     : $OUTPUT_DIR"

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
  --eval_freq=0 \
  --log_freq="$LOG_FREQ" \
  $(if [[ "$MODE" == "acp" ]]; then
      echo "--acp.enable=true \
  --acp.indicator_field=$ACP_INDICATOR_FIELD \
  --acp.indicator_dropout_prob=$ACP_DROPOUT";
    elif [[ "$MODE" == "val" ]]; then
      echo "--val.enable=true \
  --val.beta_kl=$VAL_BETA_KL \
  --val.advantage_threshold_ratio=$VAL_ADVANTAGE_RATIO \
  --val.advantage_field=$VAL_ADVANTAGE_FIELD \
  $(if [[ -n "$VAL_Z_GOLD_PATH" ]]; then echo "--val.z_gold_path=$VAL_Z_GOLD_PATH"; fi)";
    fi) \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --wandb.enable=false
