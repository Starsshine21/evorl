#!/bin/bash
set -euo pipefail

PASSWORD="bE2IS5qdpHNN"

ROOT_DIR="/home/yangrongzheng/Evo-RL"
DEXJOCO_DIR="$ROOT_DIR/dexjoco"

# 找到最新的checkpoint
CKPT_DIR=$(ls -td $ROOT_DIR/train/click_mouse_pi05_acp_from_value_200/checkpoints/0*/ 2>/dev/null | head -1)
if [ -z "$CKPT_DIR" ]; then
    echo "No checkpoint found!"
    exit 1
fi
echo "Using checkpoint: $CKPT_DIR"

GPU="${GPU:-6}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-100}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/dexjoco_click_mouse_eval_acp_${EPISODES}_$(date +%Y%m%d)}"
EVAL_LOG="/tmp/click_mouse_eval_acp.log"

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

source ~/miniconda3/etc/profile.d/conda.sh
cd "$DEXJOCO_DIR"
conda activate dexjoco
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT_DIR/src:$DEXJOCO_DIR/dexjoco:$ROOT_DIR/dexjoco/openpi/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="$GPU"
export OPENPI_ACTION_CHUNK_TIMESTAMP_MODE=obs_plus_1

echo "Starting evaluation with ACP prompt injection..."
python -u -m dexjoco_openpi_client.cli.evaluate \
  --config=./configs/rand_obj/click_mouse.yaml \
  --seed="$SEED" \
  --port=8019 \
  --episodes="$EPISODES" \
  --render-mode=rgb_array \
  --no-record-video \
  --host=127.0.0.1 \
  --output="$OUTPUT_DIR" \
  --policy-checkpoint="$CKPT_DIR/pretrained_model" \
  --acp-positive > "$EVAL_LOG" 2>&1

echo "Evaluation complete!"
echo "Results: $OUTPUT_DIR"
cat "$OUTPUT_DIR"/success_rate_* 2>/dev/null || echo "No success rate file found"