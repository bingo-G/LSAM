#!/usr/bin/env bash
# =============================================================================
# run_gpu_multi_video.sh — score a batch of videos on GPU
#
# Usage:
#   conda activate lsam
#
#   # Mode A (default): single GPU + parallel DataLoader workers
#   bash scripts/run_gpu_multi_video.sh
#
#   # Mode B: multi-GPU data parallelism via torchrun (videos are split
#   # across GPUs; results are gathered and written by rank 0)
#   MODE=ddp GPUS=0,1 bash scripts/run_gpu_multi_video.sh
#
# The manifest is a CSV with columns:
#   dis_path,ref_path,width,height,bitdepth,pixel_format,video_id[,mos]
# (dis_path and ref_path are required; see README section 2.2).
# Both modes produce identical scores.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${MODE:-single}                   # single | ddp
GPUS=${GPUS:-0}                        # "0" or comma list for ddp, e.g. "0,1"
MANIFEST=${MANIFEST:-/path/to/pairs.csv}
CKPT=${CKPT:-weights/lsam.pth}
OUTPUT=${OUTPUT:-outputs/multi_video_scores.csv}
NUM_WORKERS=${NUM_WORKERS:-8}          # DataLoader workers per process

if [ "$MODE" = "ddp" ]; then
    NPROC=$(awk -F',' '{print NF}' <<< "$GPUS")
    CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node="$NPROC" \
        --master_port="${MASTER_PORT:-29500}" infer.py \
        --manifest "$MANIFEST" \
        --eval_ckpt "$CKPT" \
        --output "$OUTPUT" \
        --batch_size 1 --num_workers "$NUM_WORKERS"
else
    FIRST_GPU=${GPUS%%,*}
    CUDA_VISIBLE_DEVICES=$FIRST_GPU python infer.py \
        --manifest "$MANIFEST" \
        --eval_ckpt "$CKPT" \
        --output "$OUTPUT" \
        --batch_size 1 --num_workers "$NUM_WORKERS"
fi

echo "done -> $OUTPUT"
