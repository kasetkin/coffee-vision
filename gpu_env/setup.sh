#!/usr/bin/env bash
# Build the GTX 770's environment on bighome from committed files (ticket ML-46 P2), as the ordinary user, no root:
#   $GPU_ENV/conda   toolchain-linux-64.txt, every package by URL and md5: Python 3.10, the CUDA 10.2 run-time
#                    libraries, cuDNN 8.2.1, MKL (and the compilers gpu_tests/gtx770_test/build_torch.sh uses)
#   $GPU_ENV/venv    gpu_env/uv.lock, the Python packages, on that Python
# Needs gpu_env/wheels/ (pyproject.toml says where copies are), uv, and the NVIDIA 470 driver. Run it again to bring
# an environment to the committed files; it changes nothing on one already there.
#     bash gpu_env/setup.sh
# CONDA_PKGS_DIRS may name an existing micromamba package cache, to download nothing twice.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
GPU_ENV="${GPU_ENV:-$HOME/coffee-vision-gpu}"
MAMBA_VERSION=2.10.0
MAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
LOCK="$HERE/toolchain-linux-64.txt"
export PATH="$HOME/.local/bin:$PATH"

(cd "$HERE/wheels" && sha256sum --quiet -c ../wheels.sha256) || { echo "gpu_env/wheels/ is not wheels.sha256's" >&2; exit 1; }
mkdir -p "$GPU_ENV/bin"
mamba="$GPU_ENV/bin/micromamba"
if [ ! -x "$mamba" ]; then
  curl -fsSL "https://micro.mamba.pm/api/micromamba/linux-64/$MAMBA_VERSION" | tar -xj -C "$GPU_ENV" bin/micromamba
fi
echo "$MAMBA_SHA256  $mamba" | sha256sum --quiet -c

# The lock the conda environment was made from sits beside it: another lock makes it anew.
if ! cmp -s "$LOCK" "$GPU_ENV/conda.lock.txt"; then
  rm -f "$GPU_ENV/conda.lock.txt"
  MAMBA_ROOT_PREFIX="$GPU_ENV/mamba" "$mamba" create -y -q -p "$GPU_ENV/conda" --file "$LOCK"
  cp "$LOCK" "$GPU_ENV/conda.lock.txt"
fi

UV_PROJECT_ENVIRONMENT="$GPU_ENV/venv" uv sync --locked --project "$HERE" --python "$GPU_ENV/conda/bin/python"
echo "ready: $GPU_ENV"
