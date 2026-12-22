#!/usr/bin/env bash
# Run a program in the GTX 770's environment (gpu_env/setup.sh):
#     gpu_env/run.sh python gpu_tests/check_gpu.py
# The one place its library path is set: CUDA, cuDNN and MKL are the conda environment's.
set -euo pipefail
GPU_ENV="${GPU_ENV:-$HOME/coffee-vision-gpu}"
[ -x "$GPU_ENV/venv/bin/python" ] || { echo "no GPU environment at $GPU_ENV: run gpu_env/setup.sh" >&2; exit 1; }
export PATH="$GPU_ENV/venv/bin:$PATH" LD_LIBRARY_PATH="$GPU_ENV/conda/lib"
exec "$@"
