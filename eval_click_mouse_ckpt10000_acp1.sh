#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/yangrongzheng/Evo-RL"
OPENPI_DIR="$ROOT_DIR/dexjoco/openpi"
DEXJOCO_DIR="$ROOT_DIR/dexjoco"

GPU="${GPU:-3}"
PORT="${PORT:-8005}"
EPISODES="${EPISODES:-20}"

POLICY_CONFIG="${POLICY_CONFIG:-click_mouse}"
POLICY_DIR="${POLICY_DIR:-$ROOT_DIR/dexjoco/checkpoints/pi05_ckpts/click_mouse/click_mouse20260622/10000}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/dexjoco_click_mouse_eval_ckpt10000_acp1}"

SERVER_LOG="${SERVER_LOG:-/tmp/click_mouse_ckpt10000_acp1_server.log}"
EVAL_LOG="${EVAL_LOG:-/tmp/eval_click_mouse_ckpt10000_acp1.log}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

cd "$OPENPI_DIR"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate openpi

export PYTHONPATH="$OPENPI_DIR/packages/openpi-client/src:$ROOT_DIR/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU"

export OPENPI_DEFAULT_PROMPT="click_mouse
Advantage: positive"
python scripts/serve_policy.py --port="$PORT" policy:checkpoint \
  --policy.config "$POLICY_CONFIG" \
  --policy.dir "$POLICY_DIR" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

sleep 60

cd "$DEXJOCO_DIR"
conda activate dexjoco
MUJOCO_GL=egl PYTHONPATH="$ROOT_DIR/src:$DEXJOCO_DIR/dexjoco:$OPENPI_DIR:${PYTHONPATH:-}" \
python -m dexjoco_openpi_client.cli.evaluate \
  --config=./configs/rand_obj/click_mouse.yaml \
  --seed=0 \
  --port="$PORT" \
  --episodes="$EPISODES" \
  --render-mode=none \
  --no-record-video \
  --host=127.0.0.1 \
  --output="$OUTPUT_DIR" > "$EVAL_LOG" 2>&1

echo "Evaluation complete. Results in $OUTPUT_DIR"
