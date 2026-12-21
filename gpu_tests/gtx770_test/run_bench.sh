#!/usr/bin/env bash
# gpu_tests/gtx770_test, step 4 of 4: the measurements. Run from the synced code folder ($CODE, which has the repo's
# layout: gpu_tests/, third_party/efficientvit/, models_pretrained/efficientvit_sam/efficientvit_sam_xl0.pt,
# outputs/gpu_tests/photos/). Usage: run_bench.sh [run ...], runs from:
#   cuda       old env (torch 1.x, CUDA 10.2) on the GTX 770, 8 CPU threads: every mode
#   cpu8       old env on the CPU, 8 threads: encode, step, full
#   cpu16      old env on the CPU, 16 threads: encode, step, full
#   modern8    modern env (torch 2.14 CPU, as the main project) on 8 threads: every mode
#   modern16   modern env on 16 threads: encode, step, full
# Default: all five, in that order. 8 threads is the main CPU reference: bighome's count for runs (remote-sweeps.md,
# OPS-39 P5: torch's default there, one per physical core, about 10% faster than 16 at embedding DINOv3); 16 is
# measured too, since XL0 is another model. Results: gpu_tests/gtx770_test/results/<run>.json; the GPU's temperature, clocks,
# power and memory every 5 s while the cuda run lasts: results/cuda_gpu_log.csv.
# Run alone on the host: anything else running skews the timings.
set -euo pipefail

GT="${GT:-$HOME/gpu_tests/gtx770}"
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
RES="$CODE/gpu_tests/gtx770_test/results"
PHOTOS="$CODE/outputs/gpu_tests/photos"
OLD="$GT/env/bin/python"
NEW="$GT/env-modern/bin/python"
export LD_LIBRARY_PATH="$GT/cuda-10.2/lib64:$GT/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
mkdir -p "$RES"
cd "$CODE"
runs=("$@")
[ ${#runs[@]} -gt 0 ] || runs=(cuda cpu8 cpu16 modern8 modern16)

bench() {   # <python> <run name> <xl0_bench args...>
  local py="$1" name="$2"; shift 2
  echo "== $(date -Is) $name"
  "$py" gpu_tests/xl0_bench.py --photos "$PHOTOS" --out "$RES/$name.json" "$@"
}

for run in "${runs[@]}"; do
  case "$run" in
    cuda)
      OMP_NUM_THREADS=8 "$OLD" gpu_tests/check_gpu.py
      nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu \
        --format=csv -l 5 > "$RES/cuda_gpu_log.csv" &
      smi=$!
      bench "$OLD" cuda --device cuda --threads 8 || { kill "$smi"; exit 1; }
      kill "$smi"
      ;;
    cpu8) bench "$OLD" cpu8 --device cpu --threads 8 --modes encode,step,full ;;
    cpu16) bench "$OLD" cpu16 --device cpu --threads 16 --modes encode,step,full ;;
    modern8) bench "$NEW" modern8 --device cpu --threads 8 ;;
    modern16) bench "$NEW" modern16 --device cpu --threads 16 --modes encode,step,full ;;
    *) echo "unknown run $run" >&2; exit 2 ;;
  esac
done
echo "== $(date -Is) done: ${runs[*]}"
