#!/bin/bash
nohup bash -c '
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

PASSWORD="bE2IS5qdpHNN"

echo "=========================================="
echo "Step 1: Convert raw data to trainsafe format"
echo "=========================================="
python dexjoco/scripts/raw_npz_to_lerobot_trainsafe.py \
  --args.raw-root /share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img \
  --args.dataset-root /share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe \
  --args.dataset-repo-id local/click_mouse_value_train_200_img_trainsafe \
  --args.source-dataset-root /share_data/yangrongzheng/click_mouse_value_train_200_img \
  --args.overwrite
echo "Step 1 done!"

echo ""
echo "=========================================="
echo "Step 2: Kill any process on GPU 6"
echo "=========================================="
GPU6_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i 6 2>/dev/null || true)
if [ -n "$GPU6_PIDS" ]; then
    for pid in $GPU6_PIDS; do
        echo "Killing PID $pid on GPU 6..."
        echo "$PASSWORD" | sudo -S kill "$pid" 2>/dev/null || true
    done
    sleep 2
    echo "GPU 6 cleared"
else
    echo "GPU 6 is already free"
fi

echo ""
echo "=========================================="
echo "Step 3: Start pi05 training"
echo "=========================================="
export DATASET_DIR=/share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe
export DATASET_REPO_ID=local/click_mouse_value_train_200_img_trainsafe
export OUTPUT_DIR=/share_data/yangrongzheng/train/click_mouse_pi05_acp_from_value_200
export JOB_NAME=click_mouse_pi05_acp_from_value_200
export BATCH_SIZE=2
export NUM_WORKERS=0
export STEPS=30000
export SAVE_FREQ=5000
export ACP_DROPOUT=0.0
export OPENPI_PALIGEMMA_TOKENIZER_PATH=/home/yangrongzheng/.cache/openpi/big_vision/paligemma_tokenizer.model
CUDA_VISIBLE_DEVICES=6 bash dexjoco/scripts/train_pi05_with_acp_from_value.sh

echo "Training finished!"
' > /tmp/train_pi05_full.log 2>&1 &

echo "All steps launched in background, PID: $!"
echo "Log file: /tmp/train_pi05_full.log"
echo "You can safely close this terminal now."
echo ""
echo "Check progress later with: tail -f /tmp/train_pi05_full.log"