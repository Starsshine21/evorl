#!/bin/bash
nohup bash -c '
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate recap
cd /home/yangrongzheng/Evo-RL

echo "=========================================="
echo "Converting raw dataset to trainsafe format"
echo "=========================================="

python dexjoco/scripts/raw_npz_to_lerobot_trainsafe.py \
  --args.raw-root /share_data/yangrongzheng/dexjoco_click_mouse_raw_200_rgb_novideo_img \
  --args.dataset-root /share_data/yangrongzheng/click_mouse_value_train_200_img_trainsafe \
  --args.dataset-repo-id local/click_mouse_value_train_200_img_trainsafe \
  --args.source-dataset-root /share_data/yangrongzheng/click_mouse_value_train_200_img \
  --args.overwrite

echo "Conversion finished!"
' > /tmp/convert_trainsafe.log 2>&1 &

echo "Conversion launched in background, PID: $!"
echo "Log file: /tmp/convert_trainsafe.log"
echo "Check progress with: tail -f /tmp/convert_trainsafe.log"