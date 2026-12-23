# GTX 770 test

Can bighome's GeForce GTX 770 (Kepler GK104, compute capability 3.0, 2 GB, NVIDIA driver 470) train an
EfficientViT-SAM-XL0 segmenter, and embed for the frozen DINOv3 ViT-B/16 head, and how fast against bighome's Ryzen 7 2700X? Written and run 2026-12-21: **yes, it trains** (results below).

## Why the environment is this old

| Piece | Version | Why |
|---|---|---|
| Driver | 470 (installed on the host) | The last NVIDIA driver for Kepler |
| CUDA toolkit | 10.2 | The last that compiles for compute capability 3.0; CUDA 11 removed it |
| Host compiler | gcc 8 (conda-forge) | CUDA 10.2's nvcc refuses newer gcc |
| cmake | 3.22 | cmake 4 breaks the old build |
| cuDNN | 8.2 for CUDA 10.2 (conda-forge) | NVIDIA's support matrix lists compute capability 3.0 for CUDA 10.2 |
| Python | 3.10 | torch 1.10–1.13 support no newer Python |
| torch | 1.13.1, else 1.12.1, else 1.10.2, built from source with `TORCH_CUDA_ARCH_LIST=3.0`, `USE_NCCL=0`, `USE_DISTRIBUTED=0` | No released torch wheel has sm_30 kernels. 1.13.1 is the newest that may still build with CUDA 10.2; 1.12.1 is the newest with a reported CUDA 10.2 build on Ubuntu 24.04 (for a 3.5 card); 1.10.2 is the only version reported for 3.0 |
| torchvision | 0.14.1 / 0.13.1 / 0.11.3, matching torch, built from source without its CUDA ops | torch 1.13's extension builder refuses arch 3.0; the bench uses only torchvision's transforms, plain torch code that runs on the GPU anyway |
| setuptools | <70 | torchvision 0.14 and torch 1.13's extension builder import `pkg_resources`, which newer setuptools drops |
| numpy | 1.26 | torch 1.x is built against numpy 1 |
| timm | 0.9.16 for XL0; 1.0.30 for DINOv3, from a side folder (`$GT/timm-1.0.30`) on `PYTHONPATH` | 0.9.16 is imported by the vendored EfficientViT; 1.0.30 is the main project's pin and has DINOv3, and runs on torch 1.13 unchanged. The side folder leaves the XL0 results' environment as measured |

Stop rule (owner, 2026-12-21): if none of the three torch versions builds and passes `check_gpu.py`, stop and report
the errors; no patching of torch beyond what `build_torch.sh` sets.

The CPU reference runs twice: in the same torch 1.x environment (same code and library, so the GPU-vs-CPU ratio is
fair), and in torch 2.14.0 CPU, the main project's (`setup_modern_cpu.sh`), which is what the card has to beat.

The environment that recorded runs use is [`gpu_env/`](../../gpu_env/pyproject.toml) (ML-46), built from the two packages
made here; `$GT` below is this test's own.

## Running it

Everything installs under `$GT` (default `~/gpu_tests/gtx770`) as the host's ordinary user, with no root and no
system packages. The code, the XL0 weights and the photos are synced to `~/gpu_tests/code` in the repository's
layout. Every step runs the host's CPU flat out (the torch build about 45 minutes), so run it only when nothing else uses
the host.

From this laptop, at the repository root:

```bash
# once: the photos, from the main environment (200 train + 20 val)
python -m gpu_tests.export_photos --labels pass18 --n 220
# once: the DINOv3 inputs, from the main environment (1,024 val patches; about 10 minutes)
python -m gpu_tests.export_patches --n 1024
# the code, the vendored EfficientViT, the weights, the photos and the patches
rsync -a --relative gpu_tests third_party/efficientvit/efficientvit \
  models_pretrained/efficientvit_sam/efficientvit_sam_xl0.pt outputs/gpu_tests/photos outputs/gpu_tests/dino_patches \
  bighome:gpu_tests/code/
```

The DINOv3 weights are read from the host's checkout (`~/coffee-vision/models_pretrained/dinov3/`, OPS-39), or from
`$DINO_WEIGHTS`.

On the host (each through `scripts/remote_launch.sh` with workdir `~/gpu_tests/code`, venv `~/gpu_tests/gtx770`
once step 1 has written its `bin/activate`, and this test's own log and status files):

```bash
bash gpu_tests/gtx770_test/setup_toolchain.sh      # 1: micromamba, the env, the CUDA 10.2 toolkit
bash gpu_tests/gtx770_test/build_torch.sh 1.13.1   # 2: torch + torchvision; on failure 1.12.1, then 1.10.2
bash gpu_tests/gtx770_test/setup_modern_cpu.sh     # 3: the torch 2.14 CPU reference
bash gpu_tests/gtx770_test/run_bench.sh            # 4: XL0: cuda, cpu8, cpu16, modern8, modern16
bash gpu_tests/gtx770_test/run_dino.sh             # 5: DINOv3: dino_cuda, dino_cpu8, dino_modern8, dino_modern16, dino_compare
```

Threads: 8 is the main CPU reference and the GPU run's CPU-side count, bighome's count for runs
(`docs/agents/remote-sweeps.md`, OPS-39 P5: torch's default there, one per physical core, about 10% faster than 16
at embedding DINOv3); 16 is measured as well, since XL0 is a different model. The host's CPU settings change its
numbers (since 2026-12-21: firmware 6254, frequency boost reading disabled, RAM at 3,466 MT/s), so a comparison
holds only between runs under the same settings.

Results come home with
`rsync -a bighome:gpu_tests/code/gpu_tests/gtx770_test/results/ gpu_tests/gtx770_test/results/`.

## Results

### XL0 segmenter

Run 2026-12-21 on bighome, alone on the host, under the CPU settings above. Raw numbers: [results/](results/)
(`<run>.json`, and `cuda_gpu_log.csv`, the card's temperature and memory every 5 s).

**Build.** torch 1.13.1, the first candidate, built for sm_30 in about 42 minutes (8 jobs) and passed
`check_gpu.py`: cuDNN 8.2.1 conv2d and matmul agree with the CPU to about 1e-6, and backward runs. Three fixes on
the way, all in the scripts now and none a torch patch: the CUDA runfile's cuBLAS needs `--librarypath` without
root; the wheels need `PYTORCH_BUILD_VERSION` / `BUILD_VERSION`; torchvision builds without CUDA ops (see the
table). The installed torch reports `1.13.0a0+git49444c3`: the first build's version string, kept when the wheel
was repackaged under the right name; the source is the `v1.13.1` tag.

**Speed**, seconds per image (median; 8 CPU threads unless noted):

| Mode | GTX 770 | CPU, torch 1.13 | CPU, torch 2.14 (main project) | GTX 770 vs torch 2.14 CPU |
|---|---|---|---|---|
| Encode, batch 1 | 0.40 | 1.44 | 1.51 | 3.8× |
| Encode, batch 2 / 4 / 8 | 0.42 / out of memory / out of memory | 1.55 / 1.58 / 1.63 | 1.51 / 1.57 / 1.60 | |
| Train step, frozen encoder, batch 8 (`seg_finetune`'s way) | 0.45 (encoder 0.40, decoder 0.05) | 1.62 | 1.60 | 3.6× |
| Train step, whole model, batch 2 | out of memory | 4.59 | 4.71 | |
| Training, 200 photos × 3 epochs, frozen encoder | 0.47 (93 s per epoch) | not run | 1.39 (278 s per epoch) | 3.0× |

16 threads is 6–14% slower than 8 in every CPU mode, in both torch versions (`cpu16.json`, `modern16.json`), as
with DINOv3. torch 1.13 and torch 2.14 are within a few percent of each other on the CPU.

**It learns the same.** Validation IoU over the 3 epochs, GPU 0.340 → 0.781 → 0.960 → 0.969, torch 2.14 CPU
0.340 → 0.781 → 0.960 → 0.969 (equal to 3 decimals; same seed and data).

**Limits.** 2 GB is the ceiling: the encoder fits one or two 1024×1024 photos at a time (peak 1.46 GB at 2), so
fine-tuning the encoder does not fit even at batch 2; only the frozen-encoder recipe the main project uses does
(peak 0.8 GB). The card peaked at 70 °C over the 6-minute run; driver 470 reports no clocks, power or
utilization for it.

**Read for the main project:** for frozen-encoder training, the card is about 3× the 2700X running the main
project's torch, with the encoder's forward pass as almost all of the time. It runs only in this separate
Python 3.10 / torch 1.13 environment, which the main pipeline (Python 3.12, `imagecodecs` pin) cannot use as is.

### DINOv3 ViT-B/16 (the frozen head's backbone)

Run 2026-12-21, 20:23–20:45, alone on the host, under the same CPU settings (`results/dino_*.json`; the card's log:
`dino_cuda_gpu_log.csv`). The inputs: the first 1,024 patches of seed 123's val split (219 photos), through the fit's
eval transform at 224; the first 512 are the set OPS-39 P5 timed. The val split comes in class order, so these hold 7
classes: the head's accuracy below checks that devices agree, and is not comparable with the project's.

**Speed**, ms per patch (median of the timed set; 8 CPU threads unless noted):

| | GTX 770 | CPU, torch 1.13 | CPU, torch 2.14 (main project) | GTX 770 vs torch 2.14 CPU |
|---|---|---|---|---|
| Embed, batch 1 / 8 | 45.2 / 32.6 | 128.4 / 117.4 | 123.7 / 121.0 | 2.7× / 3.7× |
| Embed, batch 32 (the fit's) / 64 | 31.8 / 31.6 | 130.6 / 138.3 | 124.0 / 133.1 | 3.9× / 4.2× |
| The fit end to end, 1,024 patches at 32, then the head | 32.6 s + 1.0 s head | 134.2 s + 1.0 s | 128.8 s + 1.2 s | 3.9× |
| Training the last 2 blocks + a linear head (14.2 M parameters), batch 8 | 42.5 | 154.6 | 154.0 | 3.6× |
| The same at batch 16 / 32 | 41.7 / 40.6 | | | |
| Training the whole backbone (85.6 M), batch 8 | out of memory | 354.8 | 353.8 | |

torch 2.14 at 124.0 ms matches OPS-39 P5's 120.5 ms on this host. 16 threads is 22% slower than 8 at batch 32
(151.4 ms, `dino_modern16.json`). Peak card memory: 0.60 GB embedding at batch 32, 0.87 GB at 64, 1.37 GB training
the last 2 blocks at batch 32; the whole backbone runs out at batch 8 (its weights, gradients and AdamW state alone
are about 1.4 GB). The card peaked at 61 °C.

**It computes the same.** The card's embeddings against the main project's (torch 2.14 CPU, `dino_compare.json`):
cosine similarity at least 0.99999999996 over the 1,024 patches, the largest difference 3.5e-6 of the largest value;
torch 1.13 on the CPU is as close (3.1e-6). That is closer than two CPUs come to each other
(`docs/agents/experiments.md`: cosine ≥ 0.9999998). The head fitted on them scores the same on all three: val
accuracy 0.8248, macro-F1 0.835 (508 patches, 109 photos). The fine-tune losses agree to 4 decimals across devices.

**Read for the main project:** the fit's time is its embedding (exp303: 8,087 s of training views against 92 s of
fitting). At 31.8 against 124.0 ms, a fit's 6,600 training patches × 8 views would embed in about 28 minutes rather
than about 1.8 hours on this host, if the CPU keeps up: each view is augmented on the CPU (`head_augment`), which
this test did not run. `fit_frozen_head` does not run in this environment as it is: besides the photo decoder
(OPS-40 §2), it uses `enum.StrEnum`, Python 3.11's. Training the backbone is not done (ADR 0006), and only its last
blocks would fit in 2 GB.
