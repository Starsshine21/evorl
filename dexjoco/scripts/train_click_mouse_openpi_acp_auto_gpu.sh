#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/yangrongzheng/Evo-RL"
SCRIPT="$ROOT_DIR/dexjoco/scripts/train_click_mouse_openpi_acp_smoke.sh"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found" >&2
  exit 1
fi

BEST_GPU="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | sort -t',' -k2 -nr -k3 -n | head -n1 | cut -d',' -f1 | tr -d ' ')"

echo "[auto-gpu] selected GPU=${BEST_GPU}"
exec env GPU="$BEST_GPU" bash "$SCRIPT"
