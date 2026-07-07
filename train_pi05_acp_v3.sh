#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

# 确保lerobot在PYTHONPATH中
export PYTHONPATH="/home/yangrongzheng/Evo-RL/src:${PYTHONPATH:-}"

# ============ 配置 ============
GPU="${GPU:-6}"

# 数据集 - 使用原始数据集（value inference会写回ACP字段）
DATASET_DIR="/share_data/yangrongzheng/click_mouse_value_train_200_img"
DATASET_REPO_ID="local/click_mouse_value_train_200_img"

# Value model配置
VALUE_RUN_DIR="/share_data/yangrongzheng/value_train/click_mouse_pistar06_200_10k"
VALUE_CKPT="10000"

# 输出目录
OUTPUT_DIR="/share_data/yangrongzheng/train/click_mouse_pi05_acp_from_value_200_v3"
JOB_NAME="click_mouse_pi05_acp_from_value_200_v3"

# 训练参数
STEPS="${STEPS:-30000}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
EVAL_FREQ="${EVAL_FREQ:-0}"
LOG_FREQ="${LOG_FREQ:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"

# 模型参数
POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
PALIGEMMA_VARIANT="${PALIGEMMA_VARIANT:-gemma_2b}"
ACTION_EXPERT_VARIANT="${ACTION_EXPERT_VARIANT:-gemma_300m}"

# ACP配置 - 使用value inference写回的ACP字段
ACP_INDICATOR_FIELD="complementary_info.acp_indicator"
ACP_DROPOUT="${ACP_DROPOUT:-0.0}"

# ============ 检查 ============
echo "============================================"
echo "  Pi05 ACP Training with Value Model"
echo "============================================"
echo "[pi05] dataset root  : $DATASET_DIR"
echo "[pi05] dataset repo  : $DATASET_REPO_ID"
echo "[pi05] value run dir : $VALUE_RUN_DIR"
echo "[pi05] value ckpt    : $VALUE_CKPT"
echo "[pi05] output dir    : $OUTPUT_DIR"
echo "[pi05] steps         : $STEPS"
echo "[pi05] acp indicator : $ACP_INDICATOR_FIELD"
echo "============================================"

# 检查数据集
if [[ ! -f "$DATASET_DIR/meta/info.json" ]]; then
  echo "[error] dataset not found: $DATASET_DIR/meta/info.json" >&2
  exit 1
fi

# 检查value inference输出
VALUE_INFER_OUT="$VALUE_RUN_DIR/value_infer/$VALUE_CKPT"
echo "[pi05] value infer   : $VALUE_INFER_OUT"

if [[ ! -d "$VALUE_INFER_OUT" ]]; then
  echo "[warn] value inference output missing: $VALUE_INFER_OUT"
  echo "[warn] please run lerobot-value-infer first so ACP labels are written before pi05 training"
else
  # 查找ACP sidecar NPZ文件
  ACP_SIDECAR_NPZ=$(find "$VALUE_INFER_OUT" -name "*.npz" -type f | head -1)
  if [[ -n "$ACP_SIDECAR_NPZ" ]]; then
    export LEROBOT_ACP_SIDECAR_NPZ="$ACP_SIDECAR_NPZ"
    echo "[pi05] ACP sidecar    : $ACP_SIDECAR_NPZ"
  else
    echo "[warn] no ACP sidecar NPZ found in $VALUE_INFER_OUT"
    echo "[info] ACP labels may already be written back to the dataset"
  fi
fi

# 检查value checkpoint
VALUE_CKPT_DIR=$(printf "%06d" "$VALUE_CKPT")
if [[ ! -d "$VALUE_RUN_DIR/checkpoints/$VALUE_CKPT_DIR/pretrained_model" ]]; then
  echo "[error] value checkpoint not found: $VALUE_RUN_DIR/checkpoints/$VALUE_CKPT_DIR/pretrained_model" >&2
  exit 1
fi

# 清理空输出目录
if [[ -d "$OUTPUT_DIR" ]] && [[ -z "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 2>/dev/null)" ]]; then
  echo "[prep] removing empty output dir: $OUTPUT_DIR"
  rmdir "$OUTPUT_DIR"
fi

# ============ 开始训练 ============
echo "[pi05] starting training..."
echo ""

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

echo ""
echo "[pi05] training completed!"
echo "[pi05] checkpoints saved to: $OUTPUT_DIR/checkpoints/"
