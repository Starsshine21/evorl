#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/yangrongzheng/Evo-RL
OPENPI_DIR="$ROOT/dexjoco/openpi"
DEXJOCO_DIR="$ROOT/dexjoco"
CKPT_DIR="$ROOT/click_mouse/pi05_dexjoco_ckpt/click_mouse"
CONFIG_PATH="$DEXJOCO_DIR/configs/rand_obj/click_mouse.yaml"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/dexjoco_click_mouse_probe_video}"
PORT="${PORT:-8005}"
HOST="${HOST:-127.0.0.1}"
SEED="${SEED:-0}"
GPU="${GPU:-6}"

source ~/miniconda3/etc/profile.d/conda.sh

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

rm -rf "$OUTPUT_DIR"

conda activate openpi
cd "$OPENPI_DIR"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/src:$ROOT/dexjoco/openpi/packages/openpi-client/src:$ROOT/dexjoco/openpi/src:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="$GPU" XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 \
python ./scripts/serve_policy.py \
  --port="$PORT" \
  policy:checkpoint \
  --policy.config=click_mouse \
  --policy.dir="$CKPT_DIR" > /tmp/click_mouse_probe_server.log 2>&1 &
SERVER_PID=$!

sleep 15

conda activate dexjoco
cd "$DEXJOCO_DIR"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
export PYTHONPATH="$ROOT/src:$ROOT/dexjoco/dexjoco:$ROOT/dexjoco/openpi/packages/openpi-client/src:${PYTHONPATH:-}"
python -m dexjoco_openpi_client.cli.evaluate \
  --config="$CONFIG_PATH" \
  --seed="$SEED" \
  --port="$PORT" \
  --episodes=1 \
  --render-mode=rgb_array \
  --host="$HOST" \
  --output="$OUTPUT_DIR"
