#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

GPU="${GPU:-0}"
RAW_DIR="${RAW_DIR:-/share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img}"
DATASET_DIR="${DATASET_DIR:-/share_data/yangrongzheng/click_mouse_value_train_200_img}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_200_img}"
OUTPUT_DIR="${OUTPUT_DIR:-/share_data/yangrongzheng/value_train/click_mouse_pistar06_200_10k}"
JOB_NAME="${JOB_NAME:-click_mouse_pistar06_200_10k}"

STEPS="${STEPS:-10000}"
SAVE_FREQ="${SAVE_FREQ:-2000}"
LOG_FREQ="${LOG_FREQ:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"

VALUE_TYPE="${VALUE_TYPE:-pistar06}"
VALUE_DTYPE="${VALUE_DTYPE:-bfloat16}"
LANGUAGE_REPO_ID="${LANGUAGE_REPO_ID:-Qwen/Qwen2.5-0.5B}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-64}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-4}"
ACP_ENABLE="${ACP_ENABLE:-true}"
ACP_N_STEP="${ACP_N_STEP:-50}"
ACP_POSITIVE_RATIO="${ACP_POSITIVE_RATIO:-0.3}"
ACP_FORCE_INTERVENTION_POSITIVE="${ACP_FORCE_INTERVENTION_POSITIVE:-true}"

echo "[train] raw root    : $RAW_DIR"
echo "[train] dataset root: $DATASET_DIR"
echo "[train] dataset repo : $DATASET_REPO_ID"
echo "[train] output dir   : $OUTPUT_DIR"
echo "[train] value type   : $VALUE_TYPE"
echo "[train] language repo: $LANGUAGE_REPO_ID"
echo "[train] total steps  : $STEPS"
echo "[train] save freq    : $SAVE_FREQ"

if [[ ! -f "$DATASET_DIR/meta/info.json" ]]; then
  echo "[prep] local LeRobot dataset missing, converting raw npz first"
  rm -rf "$DATASET_DIR"
  python dexjoco/scripts/raw_npz_to_lerobot.py \
    --args.raw-root "$RAW_DIR" \
    --args.dataset-root "$DATASET_DIR" \
    --args.dataset-repo-id "$DATASET_REPO_ID"
fi

if [[ ! -f "$DATASET_DIR/meta/info.json" ]]; then
  echo "[error] dataset conversion failed: $DATASET_DIR/meta/info.json not found" >&2
  exit 1
fi

if [[ -d "$OUTPUT_DIR" ]] && [[ -z "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 2>/dev/null)" ]]; then
  echo "[prep] removing empty output dir: $OUTPUT_DIR"
  rmdir "$OUTPUT_DIR"
fi

CUDA_VISIBLE_DEVICES="$GPU" lerobot-value-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_DIR" \
  --value.type="$VALUE_TYPE" \
  --value.dtype="$VALUE_DTYPE" \
  --value.language_repo_id="$LANGUAGE_REPO_ID" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --log_freq="$LOG_FREQ" \
  --save_checkpoint=true \
  --save_freq="$SAVE_FREQ" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --wandb.enable=false

CHECKPOINTS_ROOT="$OUTPUT_DIR/checkpoints"
if [[ ! -d "$CHECKPOINTS_ROOT" ]]; then
  echo "[error] checkpoints directory not found: $CHECKPOINTS_ROOT" >&2
  exit 1
fi

for STEP in $(seq "$SAVE_FREQ" "$SAVE_FREQ" "$STEPS"); do
  STEP_REF=$(printf "%06d" "$STEP")
  STEP_DIR="$CHECKPOINTS_ROOT/$STEP_REF"
  STEP_REF_CLI="$STEP"

  if [[ ! -d "$STEP_DIR" ]]; then
    echo "[warn] skip eval because checkpoint is missing: $STEP_DIR"
    continue
  fi

  EVAL_OUT="$OUTPUT_DIR/value_infer/$STEP_REF"
  mkdir -p "$EVAL_OUT"

  echo "[eval] running value inference for checkpoint $STEP_REF"
  CUDA_VISIBLE_DEVICES="$GPU" lerobot-value-infer \
    --dataset.repo_id="$DATASET_REPO_ID" \
    --dataset.root="$DATASET_DIR" \
    --inference.checkpoint_path="$OUTPUT_DIR" \
    --inference.checkpoint_ref="$STEP_REF_CLI" \
    --runtime.device=cuda \
    --runtime.batch_size="$INFER_BATCH_SIZE" \
    --runtime.num_workers="$INFER_NUM_WORKERS" \
    --acp.enable="$ACP_ENABLE" \
    --acp.n_step="$ACP_N_STEP" \
    --acp.positive_ratio="$ACP_POSITIVE_RATIO" \
    --acp.force_intervention_positive="$ACP_FORCE_INTERVENTION_POSITIVE" \
    --viz.enable=false \
    --output_dir="$EVAL_OUT" \
    --job_name="${JOB_NAME}_infer_${STEP_REF}"
done

echo "[done] training and periodic value inference finished"
