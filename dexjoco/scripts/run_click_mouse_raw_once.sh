#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dexjoco
cd /home/yangrongzheng/Evo-RL/dexjoco

GPU="${GPU:-6}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-200}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/yangrongzheng/Evo-RL/outputs/dexjoco_click_mouse_eval_200_rgb_novideo}"
RAW_DIR="${RAW_DIR:-/home/yangrongzheng/Evo-RL/outputs/dexjoco_click_mouse_raw_200_rgb_novideo}"
CONFIG="${CONFIG:-./configs/rand_obj/click_mouse.yaml}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/yangrongzheng/Evo-RL/src:/home/yangrongzheng/Evo-RL/dexjoco/dexjoco:/home/yangrongzheng/Evo-RL/dexjoco/openpi/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU"
export OPENPI_ACTION_CHUNK_TIMESTAMP_MODE="${OPENPI_ACTION_CHUNK_TIMESTAMP_MODE:-obs_plus_1}"

python -u -m dexjoco_openpi_client.cli.evaluate \
  --config="$CONFIG" \
  --seed="$SEED" \
  --port="$PORT" \
  --episodes="$EPISODES" \
  --render-mode=rgb_array \
  --no-record-video \
  --host=127.0.0.1 \
  --output="$OUTPUT_DIR" \
  --raw-rollout-root="$RAW_DIR"
