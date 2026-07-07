#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/home/yangrongzheng/Evo-RL}"
PORT="${PORT:-8008}"
SEED="${SEED:-0}"
EPISODES="${EPISODES:-50}"
MODE="${MODE:-rand_obj}"
RENDER_MODE="${RENDER_MODE:-rgb_array}"
HOST="${HOST:-127.0.0.1}"

if [[ "$MODE" == "rand_full" ]]; then
  CONFIG_REL="configs/rand_full/pick_bucket.yaml"
  RAND_FULL_FLAG="--rand-full"
  POLICY_CONFIG="pick_bucket_rand_full"
else
  CONFIG_REL="configs/rand_obj/pick_bucket.yaml"
  RAND_FULL_FLAG=""
  POLICY_CONFIG="pick_bucket"
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$ROOT/dexjoco"
conda activate openpi
export OPENPI_DATA_HOME="$ROOT"
export HF_HOME="$ROOT/.cache/huggingface"
if [[ -n "${OPENPI_PALIGEMMA_TOKENIZER_PATH:-}" ]]; then
  export OPENPI_PALIGEMMA_TOKENIZER_PATH
fi
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python ./openpi/scripts/serve_policy.py \
  --port="$PORT" \
  policy:checkpoint \
  --policy.config="$POLICY_CONFIG" \
  --policy.dir="$ROOT/pi05_model_dexjoco_pick/pi05_dexjoco_ckpt/pick_bucket" \
  > "$ROOT/dexjoco_pick_server_${PORT}.log" 2>&1 &
SERVER_PID=$!

echo "Started policy server PID=$SERVER_PID, waiting for warmup..."
sleep 20

conda activate dexjoco
python -m dexjoco_openpi_client.cli.evaluate \
  --config="./$CONFIG_REL" \
  --seed="$SEED" \
  --port="$PORT" \
  --episodes="$EPISODES" \
  --render-mode="$RENDER_MODE" \
  --host="$HOST" \
  ${RAND_FULL_FLAG}
