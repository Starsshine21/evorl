#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/yangrongzheng/Evo-RL
OPENPI_DIR="$ROOT/dexjoco/openpi"
DEXJOCO_DIR="$ROOT/dexjoco"
CKPT_DIR="$ROOT/dexjoco/checkpoints/pi05_ckpts/click_mouse/click_mouse20260622/29999"
CONFIG_PATH="$DEXJOCO_DIR/configs/rand_obj/click_mouse.yaml"
PORT="${PORT:-8005}"
HOST="${HOST:-127.0.0.1}"
EPISODES="${EPISODES:-20}"
SEED="${SEED:-0}"
GPU="${GPU:-0}"

source ~/miniconda3/etc/profile.d/conda.sh

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

conda activate openpi
cd "$OPENPI_DIR"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/src:$ROOT/dexjoco/openpi/packages/openpi-client/src:$ROOT/dexjoco/openpi/src:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="$GPU" XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 \
python ./scripts/serve_policy.py \
  --port="$PORT" \
  policy:checkpoint \
  --policy.config=click_mouse \
  --policy.dir="$CKPT_DIR" > /tmp/eval_server.log 2>&1 &
SERVER_PID=$!

sleep 15

conda activate dexjoco
cd "$DEXJOCO_DIR"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
export PYTHONPATH="$ROOT/src:$ROOT/dexjoco/dexjoco:$ROOT/dexjoco/openpi/packages/openpi-client/src:${PYTHONPATH:-}"
python scripts/collect_click_mouse_lerobot.py \
  --config="$CONFIG_PATH" \
  --episodes="$EPISODES" \
  --port="$PORT" \
  --host="$HOST" \
  --seed="$SEED" \
  --no-save
