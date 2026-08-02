#!/usr/bin/env bash
# =============================================================================
# run_cpu_multi_video.sh — score a batch of videos on CPU
#
# Usage:
#   conda activate lsam
#
#   # Mode A (default): one process, multi-threaded (videos run one by one,
#   # each video parallelised internally across THREADS cores)
#   bash scripts/run_cpu_multi_video.sh
#
#   # Mode B: multi-process data parallelism via torchrun (videos are split
#   # across processes, each with its own thread pool)
#   MODE=multiproc NPROC=2 THREADS=16 bash scripts/run_cpu_multi_video.sh
#
# Keep NPROC x THREADS <= number of physical cores. Both modes produce
# identical scores.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${MODE:-singleproc}               # singleproc | multiproc
NPROC=${NPROC:-2}                      # processes for multiproc mode
THREADS=${THREADS:-32}                 # intra-op threads per process
MANIFEST=${MANIFEST:-/path/to/pairs.csv}
CKPT=${CKPT:-weights/lsam.pth}
OUTPUT=${OUTPUT:-outputs/multi_video_scores_cpu.csv}

if [ "$MODE" = "multiproc" ]; then
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    torchrun --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-29501}" \
        infer.py --cpu \
        --manifest "$MANIFEST" \
        --eval_ckpt "$CKPT" \
        --output "$OUTPUT" \
        --batch_size 1 --num_workers 2
else
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS python infer.py --cpu \
        --manifest "$MANIFEST" \
        --eval_ckpt "$CKPT" \
        --output "$OUTPUT" \
        --batch_size 1 --num_workers 2
fi

echo "done -> $OUTPUT"
