# LSAM — Layer- and Spatially Adaptive Degradation Modeling for Transformer-based Compressed Video Quality Assessment

LSAM is a full-reference video quality assessment (VQA) model. Given a
distorted video and its pristine reference, it predicts a video quality
score.

---

## 1. Install

See [`INSTALL.md`](INSTALL.md) for the full guide. TL;DR:

```bash
conda create -n lsam python=3.10 -y
conda activate lsam
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
sudo apt install -y ffmpeg   # or: conda install -c conda-forge ffmpeg
```

Target environment: **Python 3.10 · CUDA 12.1 · PyTorch 2.1.0**.

Download the released checkpoint from Google Drive and place it in
`weights/`:

```
weights/
└── lsam.pth              # full model state_dict (~400 MB)
```

Download link: <https://drive.google.com/file/d/1kSbLw6WzfL5YHTiPAPsTfyyTKfz1uUoU/view?usp=sharing>

`lsam.pth` is a complete state_dict — no separate Perception-Encoder download
is required.

---

## 2. Quick start

Supported inputs: raw YUV, and containers `mp4` / `mkv` / `mov` / `y4m` /
`webm`. Reference and distorted videos should be a matched pair (same
sequence). Raw YUV **must** be given width, height, bit depth and pixel
format; containers are decoded with probed geometry.

All examples below work for a single pair or a manifest.

### 2.1 Score a single (reference, distorted) pair

Raw YUV — pass geometry explicitly:

```bash
python infer.py \
    --eval_ckpt weights/lsam.pth \
    --ref /data/refs/seq_1080p.yuv \
    --dis /data/dis/seq_1080p_QP22.yuv \
    --width 1920 --height 1080 --bitdepth 10 --pixel_format yuv420p10le \
    --output outputs/result.csv
```

4K example:

```bash
python infer.py \
    --eval_ckpt weights/lsam.pth \
    --ref /data/refs/seq_2160p.yuv \
    --dis /data/dis/seq_2160p_QP37.yuv \
    --width 3840 --height 2160 --bitdepth 10 --pixel_format yuv420p10le \
    --output outputs/result.csv
```

Container video — decode geometry is auto-probed. You may still pass
`--width` / `--height` (and they will be written into the result CSV):

```bash
python infer.py --eval_ckpt weights/lsam.pth \
    --ref /data/refs/seq.mp4 \
    --dis /data/dis/seq_QP22.mp4 \
    --output outputs/result.csv
```

### 2.2 Batch mode — explicit manifest CSV

For full control, provide a manifest:

```csv
dis_path,ref_path,width,height,bitdepth,pixel_format,video_id,mos
/data/dis/seq_1080p_QP22.yuv,/data/refs/seq_1080p.yuv,1920,1080,10,yuv420p10le,seq_qp22,9.5
/data/dis/seq_2160p_QP37.yuv,/data/refs/seq_2160p.yuv,3840,2160,10,yuv420p10le,seq4k_qp37,5.8
```

Required columns: `dis_path` and `ref_path`. For raw YUV, also set
`width`, `height`, `bitdepth` and `pixel_format`. `video_id` and `mos`
are optional (`mos` is only used if you want correlations printed at the
end).

```bash
python infer.py --eval_ckpt weights/lsam.pth \
    --manifest pairs.csv --output outputs/scores.csv
```

### 2.3 Batch driver script

`scripts/run_batch.sh` shows one common batch-run recipe (manifest mode with
sensible defaults for `num_workers` and `batch_size`). Copy and edit for your
own layout:

```bash
bash scripts/run_batch.sh weights/lsam.pth pairs.csv outputs/scores.csv
```

### 2.4 Inference modes

Exactly one of the following. `--full_video` and `--per_frame` cannot be
combined. Default (neither flag) is sparse-clip scoring.

| Mode | Flag | What it does |
|------|------|----------------|
| **A — sparse clips (default)** | *(neither flag)* | `num_clips_test` clips (YAML default **5**); override with `--num_clips_test N` |
| **B — full-video tiles** | `--full_video` | Consecutive T-frame tiles over the whole video (last tile rolls back if the tail is shorter than T). Ignores `--num_clips_test` |
| **C — per-frame windows** | `--per_frame` | A center window of length T for each target frame (`--frame_stride`). Ignores `--num_clips_test` |

**Mode A (default).** Sparse-clip scoring. Use fewer clips for short videos
or cheaper runs; use more on longer videos for denser temporal coverage.
Videos shorter than T frames are padded to one clip.

**Mode B.** Every frame is covered. Videos shorter than T get a single
padded clip. Decode is lazy (`--tile_chunk_size`, default 4): only one
chunk of clips is in host/GPU memory at a time. If you run out of GPU
memory (typical on long 4K), lower `--tile_chunk_size` (try `2` or `1`).
Re-running with the same `--output` path resumes and skips finished
videos.

**Mode C.** Each target frame is scored from a T-frame window centered on
it (windows clamp at the ends; no loop padding unless the video itself is
shorter than T). `--frame_stride N` scores every N-th frame; the last
frame is always included. Same chunking and resume behaviour as Mode B.
A per-frame score table is written next to `--output`; the video-level
`pred` is the mean of those frame scores.

```bash
# Mode A: denser sampling on a long video (8 clips)
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --num_clips_test 8 --parallel_clips

# Mode B: full-video tiles
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --full_video --tile_chunk_size 4

# Mode C: per-frame windows (stride=2 for speed)
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --per_frame --frame_stride 2 --tile_chunk_size 4
```

### 2.5 Parallel execution

A single GPU with DataLoader workers is the usual setup for Mode A
(workers overlap reading/decoding with the model forward):

```bash
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --num_workers 8
```

For large batches, shard the video list across GPUs with `torchrun` —
rank 0 writes the merged CSV:

```bash
torchrun --nproc_per_node=4 infer.py --manifest pairs.csv \
    --eval_ckpt weights/lsam.pth --output outputs/scores.csv
```

**Intra-video clip parallelism (optional).** By default clips of one video
are scored serially on GPU. `--parallel_clips` folds those clips into the
batch dimension (Mode A: all `num_clips_test` clips; Mode B/C: the clips
inside each `--tile_chunk_size` chunk). Scores match the serial path;
peak VRAM is higher. Prefer serial when memory is tight.

```bash
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --parallel_clips

python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --no_parallel_clips
```

On 1080p with 5 clips, nvidia-smi process peak is roughly **~2.4 GB
(serial)** vs **~7.0 GB (`--parallel_clips`)**. 4K needs more; with
`--full_video` / `--per_frame`, peak memory tracks `--tile_chunk_size`
(and `--parallel_clips` within the chunk), not the full video length.

**CPU.** Pass `--cpu`. Set the thread count explicitly (32 is a good
default; letting PyTorch grab every core is usually not faster):

```bash
OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 python infer.py --cpu \
    --manifest pairs.csv --eval_ckpt weights/lsam.pth --output outputs/scores.csv
```

CPU runs can additionally split videos across processes (keep
`processes × threads` within your physical cores):

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 torchrun --nproc_per_node=2 \
    infer.py --cpu --manifest pairs.csv \
    --eval_ckpt weights/lsam.pth --output outputs/scores.csv
```

Ready-to-edit wrappers live in `scripts/`
(`run_gpu_single_video.sh`, `run_gpu_multi_video.sh`,
`run_cpu_single_video.sh`, `run_cpu_multi_video.sh`).

**Memory footprint.** A 1080p pair needs roughly **2.5 GB** of GPU memory
in the default serial-clip path (per GPU process), or roughly **7 GB**
with `--parallel_clips` (5 clips). Host RAM is a few GB and grows with
`--num_workers`. CPU-only runs use roughly 3 GB of host RAM per process.

---

## 3. Output

`infer.py` writes a per-video CSV at `--output` (default:
`outputs/inference_results.csv`) with the following columns:

| column       | meaning                                            |
|--------------|----------------------------------------------------|
| `video_id`   | as supplied (or `basename(dis_path)`)              |
| `mos`        | from the manifest, or `0` if not supplied          |
| `pred`       | model quality prediction                           |
| `height` / `width` | resolution metadata                          |

With `--per_frame`, a per-frame score CSV is also written in the same
directory.

---

## 4. Repository layout

```
LSAM/
├── README.md                  # this file
├── INSTALL.md                 # install guide
├── requirements.txt
├── infer.py                   # main CLI (single pair / manifest)
├── configs/
│   └── lsam.yaml              # released model configuration
├── scripts/
│   ├── run_batch.sh           # example batch runner
│   ├── run_gpu_single_video.sh
│   ├── run_gpu_multi_video.sh # single-GPU workers / multi-GPU torchrun
│   ├── run_cpu_single_video.sh
│   └── run_cpu_multi_video.sh # single-process threads / multi-process
├── src/                       # data pipeline, models, engine, utils
├── perception_models/         # Meta Perception Encoder (own LICENSE)
├── weights/                   # drop lsam.pth here (see weights/README.md)
└── outputs/                   # default output directory
```

---

## 5. License and acknowledgements

* The LSAM code in this repository is released for research use.
* `perception_models/` bundles Meta's Perception Encoder implementation and
  is governed by its own `LICENSE.PE` / `LICENSE.PLM` files.
