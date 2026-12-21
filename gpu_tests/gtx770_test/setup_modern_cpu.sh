#!/usr/bin/env bash
# gpu_tests/gtx770_test, step 3 of 4: the modern-CPU reference environment, $GT/env-modern: Python 3.12 with the
# CPU torch the main project trains on (uv.lock: torch 2.14.0, torchvision 0.29.1), so its numbers are what the
# 770 competes with on this host. Needs setup_toolchain.sh's micromamba.
set -euo pipefail

GT="${GT:-$HOME/gpu_tests/gtx770}"
HERE="$(cd "$(dirname "$0")" && pwd)"
exec > >(tee -a "$GT/logs/setup_modern_cpu.log") 2>&1
echo "== $(date -Is) setup_modern_cpu, GT=$GT"
export MAMBA_ROOT_PREFIX="$GT/mamba"
if [ ! -x "$GT/env-modern/bin/python" ]; then
  "$GT/bin/micromamba" create -y -p "$GT/env-modern" -c conda-forge --override-channels python=3.12 pip
fi
py="$GT/env-modern/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0" "torchvision==0.29.1"
"$py" -m pip install numpy pillow pyyaml tqdm "segment-anything==1.0" "timm==1.0.30"
cd "$HERE"
"$py" ../check_gpu.py --cpu-only
echo "== modern CPU env ready"
