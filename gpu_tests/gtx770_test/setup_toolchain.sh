#!/usr/bin/env bash
# gpu_tests/gtx770_test, step 1 of 4: the toolchain for building torch for compute capability 3.0, in user space
# (no root, no system packages). Everything lands under $GT:
#   $GT/bin/micromamba   conda-forge's package manager
#   $GT/env              Python 3.10, gcc/g++ 8 (CUDA 10.2's newest host compiler), cmake 3.22 (cmake 4 breaks the
#                        old build), MKL, cuDNN 8.2 with the CUDA 10.2 runtime libraries
#   $GT/cuda-10.2        the CUDA 10.2 toolkit (nvcc, headers), no driver: the host's 470 driver stays as it is
# Needs the NVIDIA 470 driver already installed (nvidia-smi works) and about 15 GB of disk.
# Idempotent: a step whose result exists is skipped.
# DOWNLOAD_ONLY=1: fetch micromamba, the conda packages (into its cache, not linked) and the CUDA runfile, then stop:
# network, little CPU, so it can run while the host is busy.
set -euo pipefail
DOWNLOAD_ONLY="${DOWNLOAD_ONLY:-0}"

GT="${GT:-$HOME/gpu_tests/gtx770}"
CUDA_RUN=cuda_10.2.89_440.33.01_linux.run
CUDA_URL="https://developer.download.nvidia.com/compute/cuda/10.2/Prod/local_installers/$CUDA_RUN"
mkdir -p "$GT"/{bin,downloads,src,wheels,logs,tmp}
exec > >(tee -a "$GT/logs/setup_toolchain.log") 2>&1
echo "== $(date -Is) setup_toolchain, GT=$GT"

nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

if [ ! -x "$GT/bin/micromamba" ]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$GT" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$GT/mamba"
"$GT/bin/micromamba" --version

# numpy 1.26: torch 1.x is built against numpy 1 (numpy 2 needs a source patch); this env needs nothing newer.
# setuptools <70: torchvision 0.14 and torch 1.13's extension builder import pkg_resources, which newer setuptools drops.
# sysroot 2.17: the glibc headers gcc compiles against. The solver otherwise picks 2.39, newer than CUDA 10.2's
# headers know; 2.17 is what conda's toolchains of CUDA 10.2's time used (the binaries still run on a newer glibc).
SPECS=(python=3.10 "gcc_linux-64=8" "gxx_linux-64=8" "sysroot_linux-64=2.17" "cmake=3.22" ninja "numpy=1.26" pyyaml typing_extensions
       "setuptools<70" cffi requests six astunparse psutil "mkl=2021.4" "mkl-include=2021.4"
       "cudatoolkit=10.2" "cudnn=8.2" pillow tqdm git)
if [ "$DOWNLOAD_ONLY" = 1 ]; then
  "$GT/bin/micromamba" create -y --download-only -p "$GT/env-download-check" -c conda-forge --override-channels "${SPECS[@]}"
  [ -f "$GT/downloads/$CUDA_RUN" ] || curl -fL -o "$GT/downloads/$CUDA_RUN" "$CUDA_URL"
  echo "== downloads ready"
  exit 0
fi
if [ ! -x "$GT/env/bin/python" ]; then
  "$GT/bin/micromamba" create -y -p "$GT/env" -c conda-forge --override-channels "${SPECS[@]}"
fi
"$GT/bin/micromamba" list -p "$GT/env" | grep -E '^\s*(python|gcc_linux-64|gxx_linux-64|cmake|numpy|mkl|cudnn|cudatoolkit) '

if [ ! -x "$GT/cuda-10.2/bin/nvcc" ]; then
  [ -f "$GT/downloads/$CUDA_RUN" ] || curl -fL -o "$GT/downloads/$CUDA_RUN" "$CUDA_URL"
  sha256sum "$GT/downloads/$CUDA_RUN"
  # --override: skip the installer's own compiler check (the build uses the env's gcc 8 explicitly).
  # --librarypath: 10.2 installs cuBLAS to /usr/lib/x86_64-linux-gnu and /usr/include whatever --toolkitpath says;
  # without root it then fails ("Install of libcublas-dev failed") and rolls the whole toolkit back.
  sh "$GT/downloads/$CUDA_RUN" --silent --toolkit --toolkitpath="$GT/cuda-10.2" --librarypath="$GT/cuda-10.2-libs" \
    --override --no-man-page --no-drm --tmpdir="$GT/tmp"
fi
"$GT/cuda-10.2/bin/nvcc" --version | tail -2

# cuBLAS sits in --librarypath (its headers are in the toolkit too); the build looks for it in the toolkit's lib64.
for f in "$GT"/cuda-10.2-libs/lib64/libcublas*; do ln -sfn "$f" "$GT/cuda-10.2/lib64/$(basename "$f")"; done
for f in "$GT"/cuda-10.2-libs/lib64/stubs/libcublas*; do ln -sfn "$f" "$GT/cuda-10.2/lib64/stubs/$(basename "$f")"; done
ls "$GT"/cuda-10.2/lib64/libcublas.so.10 "$GT"/cuda-10.2/include/cublas_v2.h
ls "$GT"/env/lib/libcudnn.so.8* >/dev/null

# For scripts/remote_launch.sh, which sources <venv>/bin/activate: pass $GT as its venv argument.
cat > "$GT/bin/activate" <<EOF2
export GT="$GT"
export PATH="$GT/cuda-10.2/bin:$GT/env/bin:\$PATH"
export LD_LIBRARY_PATH="$GT/cuda-10.2/lib64:$GT/env/lib:\${LD_LIBRARY_PATH:-}"
EOF2
echo "== toolchain ready"
