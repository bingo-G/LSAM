#!/usr/bin/env bash
# =============================================================================
# run_cpu_single_video.sh — score a single (reference, distorted) pair on CPU
#
# Usage:
#   conda activate lsam
#   bash scripts/run_cpu_single_video.sh
#
# Notes:
#   * --cpu forces CPU inference (CUDA is hidden before torch is imported).
#   * On CPU the compute parallelism comes from intra-op threading; set the
#     thread count explicitly via THREADS (default 32). Leaving it unset
#     lets PyTorch grab every core, which is usually NOT faster.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

THREADS=${THREADS:-32}                 # intra-op thread count
DIS=${DIS:-/path/to/distorted.yuv}
REF=${REF:-/path/to/reference.yuv}
WIDTH=${WIDTH:-1920}
HEIGHT=${HEIGHT:-1080}
BITDEPTH=${BITDEPTH:-10}
PIXFMT=${PIXFMT:-yuv420p10le}
CKPT=${CKPT:-weights/lsam.pth}
OUTPUT=${OUTPUT:-outputs/single_video_scores_cpu.csv}

OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS python infer.py --cpu \
    --dis "$DIS" --ref "$REF" \
    --width "$WIDTH" --height "$HEIGHT" \
    --bitdepth "$BITDEPTH" --pixel_format "$PIXFMT" \
    --eval_ckpt "$CKPT" \
    --output "$OUTPUT" \
    --batch_size 1 --num_workers 2

echo "done -> $OUTPUT"
