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

### 2.1 Score a single (reference, distorted) pair

Raw YUV — pass geometry explicitly (width / height / bit depth / pixel
format):

```bash
python infer.py \
    --eval_ckpt weights/lsam.pth \
    --ref /data/refs/BasketballDrive_1920x1080_50fps_10bit.yuv \
    --dis /data/dis/HM/BasketballDrive_QP22.yuv \
    --width 1920 --height 1080 --bitdepth 10 --pixel_format yuv420p10le \
    --output outputs/result.csv
```

4K example:

```bash
python infer.py \
    --eval_ckpt weights/lsam.pth \
    --ref /data/refs/TiergartenParkway_3840x2160_60fps_10bit.yuv \
    --dis /data/dis/VTM/TiergartenParkway_QP37.yuv \
    --width 3840 --height 2160 --bitdepth 10 --pixel_format yuv420p10le \
    --output outputs/result.csv
```

Container video (mp4 / mkv / mov / y4m / webm) — geometry is auto-probed, no
manual `--width` / `--height` needed:

```bash
python infer.py --eval_ckpt weights/lsam.pth \
    --ref /data/refs/BasketballDrive.mp4 \
    --dis /data/dis/BasketballDrive_QP22.mp4 \
    --output outputs/result.csv
```

### 2.2 Batch mode — two directories

When you have parallel `ref` and `dis` directories, LSAM auto-pairs by
sequence name (the trailing `_QP<NN>` suffix on the distorted filename is
stripped to look up the reference):

```bash
python infer.py \
    --eval_ckpt weights/lsam.pth \
    --ref_dir /data/refs --dis_dir /data/dis \
    --output outputs/scores.csv
```

Pairing precedence (first hit wins):

1. **Exact stem match** — `dis: HM/BasketballDrive_QP22.yuv` → strip `_QP22`
   → `BasketballDrive` → look up `refs/BasketballDrive*` by stem.
2. **Sequence prefix match** — try `BasketballDrive` against any ref whose
   stem starts with `BasketballDrive`.

Distorted files whose reference cannot be located emit a warning and are
skipped (the count is reported at the end).

### 2.3 Batch mode — explicit manifest CSV

For full control, provide a manifest:

```csv
dis_path,ref_path,width,height,bitdepth,pixel_format,video_id,mos
/data/dis/HM/BasketballDrive_QP22.yuv,/data/refs/BasketballDrive_1920x1080_50fps_10bit.yuv,1920,1080,10,yuv420p10le,bd_qp22,9.5
/data/dis/VTM/Tango_QP37.yuv,/data/refs/Tango_3840x2160_60fps_10bit.yuv,3840,2160,10,yuv420p10le,tango_qp37,5.8
```

Required column: `dis_path`. Everything else is optional.

```bash
python infer.py --eval_ckpt weights/lsam.pth \
    --manifest pairs.csv --output outputs/scores.csv
```

### 2.4 Batch driver script

`scripts/run_batch.sh` shows one common batch-run recipe (manifest mode with
sensible defaults for `num_workers` and `batch_size`). Copy and edit for your
own layout:

```bash
bash scripts/run_batch.sh weights/lsam.pth pairs.csv outputs/scores.csv
```

### 2.5 Parallel execution

All input modes (single pair / dir-pair / manifest) support the following
run styles, and they all produce **identical scores** — batching, worker
counts, thread counts, multi-process runs and intra-video clip parallelism
do not change the predictions.

**GPU (default).** A single GPU with parallel DataLoader workers is the
recommended setup; workers overlap YUV reading/decoding with model forward:

```bash
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --num_workers 8
```

For large batches, scale across GPUs with `torchrun` — the video list is
sharded across ranks and rank 0 writes the merged CSV:

```bash
torchrun --nproc_per_node=4 infer.py --manifest pairs.csv \
    --eval_ckpt weights/lsam.pth --output outputs/scores.csv
```

**Intra-video multi-clip parallelism (optional).** By default each video’s
`num_clips_test` clips (5 in `configs/lsam.yaml`) are scored **serially**
on GPU to keep peak memory low. Pass `--parallel_clips` to fold those clips
into the batch dimension and run **one** model forward per video instead.
Scores match the serial path; GPU preprocess still rebuilds each clip
identically before the batched forward.

The clip count is **configurable** — override via `--num_clips_test N` or
edit `num_clips_test` in the YAML. Use fewer clips for short videos (or
faster / cheaper runs); use more clips on longer videos to sample denser
temporal coverage and capture quality at a finer time granularity. Both the
serial and `--parallel_clips` paths honor the same `N`; with parallelism
enabled, peak VRAM scales roughly with `N`.

```bash
# e.g. denser sampling on a long video (8 clips) + clip-parallel forward
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --num_clips_test 8 --parallel_clips

# enable (also: HMF_VQA_PARALLEL_CLIPS=1)
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --parallel_clips

# force serial (default)
python infer.py --manifest pairs.csv --eval_ckpt weights/lsam.pth \
    --output outputs/scores.csv --no_parallel_clips
```

On 1080p FR with 5 clips, nvidia-smi process peak is roughly **~2.4 GB
(serial)** vs **~7.0 GB (`--parallel_clips`)**. Prefer serial when VRAM is
tight or `num_clips_test` is large (8/16). Ignored when the model uses
`cross_clip_temporal` (that path already consumes all clips jointly).

**CPU.** Pass `--cpu` to run without CUDA. Compute parallelism comes from
intra-op threading — set the thread count explicitly (32 is a good default;
letting PyTorch grab every core is usually not faster):

```bash
OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 python infer.py --cpu \
    --manifest pairs.csv --eval_ckpt weights/lsam.pth --output outputs/scores.csv
```

CPU runs can additionally use multi-process data parallelism (videos split
across processes; keep `processes x threads` within your physical cores):

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 torchrun --nproc_per_node=2 \
    infer.py --cpu --manifest pairs.csv \
    --eval_ckpt weights/lsam.pth --output outputs/scores.csv
```

Ready-to-edit wrappers for all four styles live in `scripts/`
(`run_gpu_single_video.sh`, `run_gpu_multi_video.sh`,
`run_cpu_single_video.sh`, `run_cpu_multi_video.sh`).

**Memory footprint.** Scoring a 1080p pair needs roughly **2.5 GB** of GPU
memory in the default serial-clip path (per GPU process), or roughly
**7 GB** with `--parallel_clips` (5 clips). Host RAM is a few GB and grows
with `--num_workers` (each worker prefetches decoded frames). CPU-only runs
use roughly 3 GB of host RAM per process.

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

---

## 4. Repository layout

```
LSAM/
├── README.md                  # this file
├── INSTALL.md                 # install guide
├── requirements.txt
├── infer.py                   # main CLI (single / dir-pair / manifest)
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
