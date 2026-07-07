#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/yangrongzheng/Evo-RL"
OPENPI_DIR="$ROOT_DIR/dexjoco/openpi"
DEXJOCO_DIR="$ROOT_DIR/dexjoco"

GPU="${GPU:-6}"
PORT="${PORT:-8019}"
EPISODES="${EPISODES:-200}"

POLICY_DIR="${POLICY_DIR:-$ROOT_DIR/dexjoco/checkpoints/pi05_ckpts/click_mouse/click_mouse20260615/9999}"
RAW_DIR="${RAW_DIR:-/share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img_acp1_9999}"
EVAL_DIR="${EVAL_DIR:-/share_data/yangrongzheng/dexjoco_click_mouse_eval_200_rgb_novideo_img_acp1_9999}"
DATASET_DIR="${DATASET_DIR:-/share_data/yangrongzheng/click_mouse_value_train_200_img_acp1_9999}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/click_mouse_value_train_200_img_acp1_9999}"

SERVER_LOG="${SERVER_LOG:-/tmp/click_mouse_9999_acp1_server.log}"
RUN_LOG="${RUN_LOG:-/tmp/click_mouse_9999_acp1_collect.log}"

mkdir -p "$(dirname "$RAW_DIR")" "$(dirname "$EVAL_DIR")" "$(dirname "$DATASET_DIR")"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[server] starting click_mouse 9999 on port $PORT (GPU=$GPU)"
(
  cd "$OPENPI_DIR"
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate openpi
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/dexjoco/openpi/packages/openpi-client/src:$ROOT_DIR/dexjoco/openpi/packages/openpi-client:$ROOT_DIR/dexjoco/openpi/src:${PYTHONPATH:-}"
  export CUDA_VISIBLE_DEVICES="$GPU"
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2
  python ./scripts/serve_policy.py \
    --port="$PORT" \
    policy:checkpoint \
    --policy.config=click_mouse \
    --policy.dir="$POLICY_DIR"
) > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

sleep 5

echo "[collect] verified DexJoCo path with faithful EvoRL ACP positive prompt injection"
(
  cd "$DEXJOCO_DIR"
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate dexjoco
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/dexjoco/dexjoco:$ROOT_DIR/dexjoco/openpi/packages/openpi-client/src:$ROOT_DIR/dexjoco/openpi/packages/openpi-client:${PYTHONPATH:-}"
  export MUJOCO_GL=egl
  export CUDA_VISIBLE_DEVICES="$GPU"
  export OPENPI_ACTION_CHUNK_TIMESTAMP_MODE=obs_plus_1
  export OPENPI_FORCE_ACP_POSITIVE=1
  python -u -m dexjoco_openpi_client.cli.evaluate \
    --config=./configs/rand_obj/click_mouse.yaml \
    --seed=0 \
    --port="$PORT" \
    --episodes="$EPISODES" \
    --render-mode=rgb_array \
    --no-record-video \
    --host=127.0.0.1 \
    --output="$EVAL_DIR" \
    --raw-rollout-root="$RAW_DIR"

  python "$ROOT_DIR/dexjoco/scripts/raw_npz_to_lerobot.py" \
    --args.raw-root "$RAW_DIR" \
    --args.dataset-root "$DATASET_DIR" \
    --args.dataset-repo-id "$DATASET_REPO_ID"
) | tee "$RUN_LOG"

echo "[done] raw root    : $RAW_DIR"
echo "[done] eval root   : $EVAL_DIR"
echo "[done] dataset dir : $DATASET_DIR"
