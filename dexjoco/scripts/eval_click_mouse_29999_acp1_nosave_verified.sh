#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/yangrongzheng/Evo-RL"
OPENPI_DIR="$ROOT_DIR/dexjoco/openpi"
DEXJOCO_DIR="$ROOT_DIR/dexjoco"

GPU="${GPU:-7}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-200}"
POLICY_DIR="${POLICY_DIR:-$ROOT_DIR/dexjoco/checkpoints/pi05_ckpts/click_mouse/click_mouse20260708/29999}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/dexjoco_click_mouse_eval_nosave_${EPISODES}_29999_acp1}"
SERVER_LOG="${SERVER_LOG:-/tmp/click_mouse_29999_acp1_server.log}"
EVAL_LOG="${EVAL_LOG:-/tmp/click_mouse_29999_acp1_eval.log}"
DEFAULT_PROMPT="${DEFAULT_PROMPT:-$'Move the mouse to the purple mouse pad and click the left mouse button.\nAdvantage: positive'}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

source ~/miniconda3/etc/profile.d/conda.sh

cd "$OPENPI_DIR"
conda activate openpi
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT_DIR/src:$OPENPI_DIR/packages/openpi-client/src:$OPENPI_DIR/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2
export OPENPI_DEFAULT_PROMPT="$DEFAULT_PROMPT"
python ./scripts/serve_policy.py \
  --port="$PORT" \
  policy:checkpoint \
  --policy.config=click_mouse \
  --policy.dir="$POLICY_DIR" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

sleep 20

cd "$DEXJOCO_DIR"
conda activate dexjoco
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT_DIR/src:$DEXJOCO_DIR/dexjoco:$OPENPI_DIR/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU"
export OPENPI_ACTION_CHUNK_TIMESTAMP_MODE=obs_plus_1
python -u -m dexjoco_openpi_client.cli.evaluate \
  --config=./configs/rand_obj/click_mouse.yaml \
  --seed="$SEED" \
  --port="$PORT" \
  --episodes="$EPISODES" \
  --render-mode=rgb_array \
  --no-record-video \
  --host=127.0.0.1 \
  --output="$OUTPUT_DIR" > "$EVAL_LOG" 2>&1
