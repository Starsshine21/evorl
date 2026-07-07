#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh

GPU="${GPU:-0}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-10}"

RAW_DIR="${RAW_DIR:-/home/yangrongzheng/Evo-RL/outputs/dexjoco_click_mouse_raw_${EPISODES}_rgb_novideo_img}"
EVAL_DIR="${EVAL_DIR:-/home/yangrongzheng/Evo-RL/outputs/dexjoco_click_mouse_eval_${EPISODES}_rgb_novideo_img}"
DATASET_DIR="${DATASET_DIR:-/home/yangrongzheng/Evo-RL/outputs/click_mouse_value_train_${EPISODES}_img}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_${EPISODES}_img}"
VALUE_OUT="${VALUE_OUT:-/home/yangrongzheng/Evo-RL/outputs/value_train/click_mouse_pistar06_${EPISODES}_img}"
JOB_NAME="${JOB_NAME:-click_mouse_pistar06_${EPISODES}_img}"

echo "[1/3] recollect raw rollouts with images"
conda activate dexjoco
cd /home/yangrongzheng/Evo-RL/dexjoco

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/yangrongzheng/Evo-RL/src:/home/yangrongzheng/Evo-RL/dexjoco/dexjoco:/home/yangrongzheng/Evo-RL/dexjoco/openpi/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU"
export OPENPI_ACTION_CHUNK_TIMESTAMP_MODE="${OPENPI_ACTION_CHUNK_TIMESTAMP_MODE:-obs_plus_1}"

python -u -m dexjoco_openpi_client.cli.evaluate \
  --config=./configs/rand_obj/click_mouse.yaml \
  --seed="$SEED" \
  --port="$PORT" \
  --episodes="$EPISODES" \
  --render-mode=rgb_array \
  --no-record-video \
  --host=127.0.0.1 \
  --output="$EVAL_DIR" \
  --raw-rollout-root="$RAW_DIR"

echo "[2/3] convert raw npz to LeRobot dataset"
cd /home/yangrongzheng/Evo-RL
conda activate recap
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/yangrongzheng/Evo-RL/src:${PYTHONPATH:-}"
if [[ -d "$DATASET_DIR" ]] && [[ -f "$DATASET_DIR/meta/info.json" ]]; then
  echo "dataset already exists: $DATASET_DIR (skip convert)"
else
  rm -rf "$DATASET_DIR"
  python dexjoco/scripts/raw_npz_to_lerobot.py \
    --args.raw-root "$RAW_DIR" \
    --args.dataset-root "$DATASET_DIR" \
    --args.dataset-repo-id "$DATASET_REPO_ID"
fi

echo "[3/3] train pistar06 value model"
conda activate recap
CUDA_VISIBLE_DEVICES="$GPU" lerobot-value-train \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_DIR" \
  --value.type=pistar06 \
  --value.dtype=bfloat16 \
  --batch_size=16 \
  --output_dir="$VALUE_OUT" \
  --job_name="$JOB_NAME" \
  --wandb.enable=false
