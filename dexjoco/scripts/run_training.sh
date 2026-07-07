#!/bin/bash

PASSWORD="bE2IS5qdpHNN"

echo "$(date): Step 1: Convert 200 episodes from raw data"
cd /home/yangrongzheng/Evo-RL && source ~/miniconda3/etc/profile.d/conda.sh && conda activate recap
python dexjoco/scripts/raw_npz_to_lerobot_trainsafe.py \
  --args.raw-root /share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img \
  --args.dataset-root /share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe_v2 \
  --args.dataset-repo-id local/click_mouse_value_train_200_img_trainsafe_v2 \
  --args.source-dataset-root /share_data/yangrongzheng/click_mouse_value_train_200_img \
  --args.overwrite
echo "$(date): Step 1 done!"

echo ""
echo "$(date): Step 2: Kill all eval.py on GPU 6"
for i in $(seq 1 20); do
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
echo "$(date): GPU 6 cleared"

echo ""
echo "$(date): Step 3: Start pi05 training"
export DATASET_DIR=/share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe_v2
export DATASET_REPO_ID=local/click_mouse_value_train_200_img_trainsafe_v2
export OUTPUT_DIR=/share_data/yangrongzheng/train/click_mouse_pi05_acp_from_value_200
export JOB_NAME=click_mouse_pi05_acp_from_value_200
export BATCH_SIZE=2
export NUM_WORKERS=0
export STEPS=30000
export SAVE_FREQ=5000
export ACP_DROPOUT=0.0
export OPENPI_PALIGEMMA_TOKENIZER_PATH=/home/yangrongzheng/.cache/openpi/big_vision/paligemma_tokenizer.model
export CUDA_VISIBLE_DEVICES=6
bash dexjoco/scripts/train_pi05_with_acp_from_value.sh

echo "$(date): Training finished!"