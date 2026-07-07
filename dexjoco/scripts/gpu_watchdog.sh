#!/bin/bash
# Watchdog: kill eval.py on GPU 5 and GPU 6 every 2 seconds
# Only kills eval.py, leaves other processes alone

PASSWORD="bE2IS5qdpHNN"

while true; do
    for GPU_ID in 5 6; do
        nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i $GPU_ID 2>/dev/null | \
        while IFS="," read -r pid name; do
            pid=$(echo "$pid" | tr -d " ")
            name=$(echo "$name" | tr -d " ")
            if echo "$name" | grep -q "eval.py"; then
                echo "$(date): Killing eval.py (PID $pid) on GPU $GPU_ID" >> /tmp/gpu_watchdog.log
                echo "$PASSWORD" | sudo -S kill "$pid" 2>/dev/null || true
            fi
        done
    done
    sleep 2
done