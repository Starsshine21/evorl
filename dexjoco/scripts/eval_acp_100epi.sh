#!/bin/bash
set -euo pipefail

PASSWORD="bE2IS5qdpHNN"

ROOT_DIR="/home/yangrongzheng/Evo-RL"
OPENPI_DIR="$ROOT_DIR/dexjoco/openpi"
DEXJOCO_DIR="$ROOT_DIR/dexjoco"

# 找到最新的checkpoint
CKPT_DIR=$(ls -td $ROOT_DIR/train/click_mouse_pi05_acp_from_value_200/checkpoints/0*/ 2>/dev/null | head -1)
if [ -z "$CKPT_DIR" ]; then
    echo "No checkpoint found!"
    exit 1
fi
echo "Using checkpoint: $CKPT_DIR"

GPU="${GPU:-6}"
PORT="${PORT:-8019}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-100}"
POLICY_DIR="/home/yangrongzheng/Evo-RL/dexjoco/checkpoints/pi05_ckpts/click_mouse/click_mouse$(date +%Y%m%d)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/dexjoco_click_mouse_eval_acp_${EPISODES}_$(date +%Y%m%d)}"
SERVER_LOG="/tmp/click_mouse_eval_server.log"
EVAL_LOG="/tmp/click_mouse_eval.log"

# 先杀掉GPU 6上的eval.py
echo "Clearing GPU 6..."
for i in $(seq 1 10); do
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i 6 2>/dev/null | \
    while IFS="," read -r pid name; do
        pid=$(echo "$pid" | tr -d " ")
        name=$(echo "$name" | tr -d " ")
        if echo "$name" | grep -q "eval.py"; then
            echo "$PASSWORD" | sudo -S kill "$pid" 2>/dev/null || true
        fi
    done
    sleep 0.5
done

# 复制checkpoint到OpenPI格式
echo "Preparing checkpoint..."
mkdir -p "$POLICY_DIR"
cp -r "$CKPT_DIR/pretrained_model/"* "$POLICY_DIR/" 2>/dev/null || true

source ~/miniconda3/etc/profile.d/conda.sh

# 启动OpenPI policy server
cd "$OPENPI_DIR"
conda activate openpi
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT_DIR/src:$OPENPI_DIR/packages/openpi-client/src:$OPENPI_DIR/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7

echo "Starting policy server on port $PORT..."
python ./scripts/serve_policy.py \
  --port="$PORT" \
  policy:checkpoint \
  --policy.config=click_mouse \
  --policy.dir="$POLICY_DIR" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# 等待服务器启动
echo "Waiting for server to start..."
sleep 30

# 启动评测
cd "$DEXJOCO_DIR"
conda activate dexjoco
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT_DIR/src:$DEXJOCO_DIR/dexjoco:$OPENPI_DIR/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU"
export OPENPI_ACTION_CHUNK_TIMESTAMP_MODE=obs_plus_1
export OPENPI_FORCE_ACP_POSITIVE=1

echo "Starting evaluation with ACP prompt injection..."
python -u -m dexjoco_openpi_client.cli.evaluate \
  --config=./configs/rand_obj/click_mouse.yaml \
  --seed="$SEED" \
  --port="$PORT" \
  --episodes="$EPISODES" \
  --render-mode=rgb_array \
  --no-record-video \
  --host=127.0.0.1 \
  --output="$OUTPUT_DIR" > "$EVAL_LOG" 2>&1

# 清理
echo "Cleaning up..."
kill -TERM "$SERVER_PID" 2>/dev/null || true

echo "Evaluation complete!"
echo "Results: $OUTPUT_DIR"
cat "$OUTPUT_DIR"/success_rate_* 2>/dev/null || echo "No success rate file found"