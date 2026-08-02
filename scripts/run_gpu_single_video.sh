#!/usr/bin/env bash
# =============================================================================
# run_gpu_single_video.sh — score a single (reference, distorted) pair on GPU
#
# Usage:
#   conda activate lsam
#   bash scripts/run_gpu_single_video.sh
#
# Edit the variables below (or override via environment) to point at your
# own videos. For container formats (mp4/mkv/y4m/...) geometry is
# auto-probed and --width/--height/--bitdepth/--pixel_format can be omitted.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${GPU:-0}                          # GPU index to use
DIS=${DIS:-/path/to/distorted.yuv}     # distorted video
REF=${REF:-/path/to/reference.yuv}     # pristine reference video
WIDTH=${WIDTH:-1920}
HEIGHT=${HEIGHT:-1080}
BITDEPTH=${BITDEPTH:-10}
PIXFMT=${PIXFMT:-yuv420p10le}
CKPT=${CKPT:-weights/lsam.pth}
OUTPUT=${OUTPUT:-outputs/single_video_scores.csv}

CUDA_VISIBLE_DEVICES=$GPU python infer.py \
    --dis "$DIS" --ref "$REF" \
    --width "$WIDTH" --height "$HEIGHT" \
    --bitdepth "$BITDEPTH" --pixel_format "$PIXFMT" \
    --eval_ckpt "$CKPT" \
    --output "$OUTPUT" \
    --batch_size 1 --num_workers 2

echo "done -> $OUTPUT"
