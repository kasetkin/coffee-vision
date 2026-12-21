# GPU tests

Can a given NVIDIA card train this project's segmenter, or embed for its frozen DINOv3 head, and how fast compared
with the CPU? One folder per card,
`<card>_test/`, each with its own environment: these tests share nothing with the main project's locked environment
(`pyproject.toml`, `uv.lock`), so an old card can use whatever old torch, CUDA and Python it needs. Model quality is
not compared here, only whether training runs and how fast.

| File | What |
|---|---|
| `xl0_bench.py` | The benchmark every card runs: EfficientViT-SAM-XL0 at 1024, float32; the frozen encoder alone, the production training step (frozen encoder, trained mask decoder), full fine-tuning, and a short training run. Python >= 3.10, torch >= 1.10; imports nothing from `coffeecv`. |
| `dinov3_bench.py` | The same for the frozen-head fit's DINOv3 ViT-B/16 at 224, float32: embedding as the fit embeds, the fit end to end (embeddings, then a linear head on the CPU), training the last blocks or the whole backbone, and a comparison of two runs' embeddings. Needs timm with DINOv3 (1.0.30); imports nothing from `coffeecv`. |
| `check_gpu.py` | A torch build's quick check on a card: matmul, cuDNN convolution and a backward pass, against the CPU. |
| `export_photos.py` | Run once in the main environment: real training photos and their masks as PNG at the 1024 frame, into `outputs/gpu_tests/photos/` (gitignored, never committed; training split only, pixels only). |
| `export_patches.py` | Run once in the main environment: real DINOv3 inputs, val patches of seed 123 through the fit's eval transform, into `outputs/gpu_tests/dino_patches/` (gitignored, never committed; never the test split). |
| `gtx770_test/` | GeForce GTX 770 (Kepler, compute capability 3.0, 2 GB): torch 1.x built from source with CUDA 10.2. |

## Adding a card

1. Make `<card>_test/` with scripts that build its environment and a `run_bench.sh`; copy `gtx770_test/` and
   change what the card needs. A card of compute capability 7.5 (Turing) or newer can use current torch wheels,
   so its setup is a `pip install`, not a build.
2. Run `check_gpu.py`, then `xl0_bench.py` and `dinov3_bench.py` on the card and on the host's CPU in the same environment, and on the
   CPU in the main project's torch, so every card's numbers sit next to the same CPU reference.
3. Commit the scripts, `results/*.json` and a results section in the card's README.

The photos and weights reach a test host by rsync (`gtx770_test/README.md`); a host needs no checkout of the
repository.
