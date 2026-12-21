#!/usr/bin/env bash
# gpu_tests/gtx770_test: the DINOv3 ViT-B/16 measurements (gpu_tests/dinov3_bench.py), after setup_toolchain.sh,
# build_torch.sh and setup_modern_cpu.sh. Run from the synced code folder, as run_bench.sh. Usage: run_dino.sh [run ...]:
#   dino_cuda      old env (torch 1.13, CUDA 10.2) on the GTX 770, 8 CPU threads: embed, head, ft
#   dino_cpu8      old env on the CPU, 8 threads: embed, head, ft at batch 8
#   dino_modern8   modern env (torch 2.14 CPU, as the main project) on 8 threads: embed, head, ft at batch 8
#   dino_modern16  modern env on 16 threads: embed
#   dino_compare   the head runs' embeddings against dino_modern8's (the main project's)
# Default: all five, in that order. The old env takes timm 1.0.30 (the main project's pin, which has DINOv3) from a
# side folder on PYTHONPATH, so its own timm 0.9.16, which the XL0 results were measured with, stays as it was.
# Weights: $DINO_WEIGHTS, else the host's checkout's (~/coffee-vision, OPS-39), else this folder's. Results:
# gpu_tests/gtx770_test/results/<run>.json, the card's log every 5 s: results/dino_cuda_gpu_log.csv; the embeddings
# (2 x 6 MB, not committed): $GT/emb/. Run alone on the host.
set -euo pipefail

GT="${GT:-$HOME/gpu_tests/gtx770}"
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
RES="$CODE/gpu_tests/gtx770_test/results"
PATCHES="$CODE/outputs/gpu_tests/dino_patches"
OLD="$GT/env/bin/python"
NEW="$GT/env-modern/bin/python"
TIMM_SIDE="$GT/timm-1.0.30"
EMB="$GT/emb"
rel=models_pretrained/dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
if [ -z "${DINO_WEIGHTS:-}" ]; then
  if [ -f "$HOME/coffee-vision/$rel" ]; then DINO_WEIGHTS="$HOME/coffee-vision/$rel"; else DINO_WEIGHTS="$CODE/$rel"; fi
fi
export LD_LIBRARY_PATH="$GT/cuda-10.2/lib64:$GT/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
mkdir -p "$RES" "$EMB"
cd "$CODE"
[ -d "$TIMM_SIDE/timm" ] || "$OLD" -m pip install --no-deps --target "$TIMM_SIDE" timm==1.0.30
runs=("$@")
[ ${#runs[@]} -gt 0 ] || runs=(dino_cuda dino_cpu8 dino_modern8 dino_modern16 dino_compare)

old() {   # <run name> <dinov3_bench args...>: the old env, with the side folder's timm
  local name="$1"; shift
  echo "== $(date -Is) $name"
  PYTHONPATH="$TIMM_SIDE" "$OLD" gpu_tests/dinov3_bench.py --patches "$PATCHES" --weights "$DINO_WEIGHTS" \
    --out "$RES/$name.json" "$@"
}
new() {
  local name="$1"; shift
  echo "== $(date -Is) $name"
  "$NEW" gpu_tests/dinov3_bench.py --patches "$PATCHES" --weights "$DINO_WEIGHTS" --out "$RES/$name.json" "$@"
}

for run in "${runs[@]}"; do
  case "$run" in
    dino_cuda)
      nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu \
        --format=csv -l 5 > "$RES/dino_cuda_gpu_log.csv" &
      smi=$!
      old dino_cuda --device cuda --threads 8 --emb-out "$EMB/dino_cuda.npy" || { kill "$smi"; exit 1; }
      kill "$smi"
      ;;
    dino_cpu8) old dino_cpu8 --device cpu --threads 8 --ft-batches 8 --emb-out "$EMB/dino_cpu8.npy" ;;
    dino_modern8) new dino_modern8 --device cpu --threads 8 --ft-batches 8 --emb-out "$EMB/dino_modern8.npy" ;;
    dino_modern16) new dino_modern16 --device cpu --threads 16 --modes embed ;;
    dino_compare)
      echo "== $(date -Is) dino_compare"
      "$NEW" gpu_tests/dinov3_bench.py --out "$RES/dino_compare.json" \
        --compare "$EMB/dino_modern8.npy" "$EMB/dino_cuda.npy" "$EMB/dino_cpu8.npy"
      ;;
    *) echo "unknown run $run" >&2; exit 2 ;;
  esac
done
echo "== $(date -Is) done: ${runs[*]}"
