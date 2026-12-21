#!/usr/bin/env bash
# gpu_tests/gtx770_test, step 2 of 4: build torch and torchvision from source for compute capability 3.0 (sm_30)
# with CUDA 10.2, into $GT/env. Usage: build_torch.sh [1.13.1|1.12.1|1.10.2]
#
# The ladder (gpu_tests/gtx770_test/README.md): 1.13.1 first, then 1.12.1, then 1.10.2; stop at the first that builds
# and passes gpu_tests/check_gpu.py. No patching of torch's source beyond what is listed here.
# Takes hours on all cores: run it only when nothing else uses the host. MAX_JOBS, default 8: one compile job per
# physical core; it also bounds the RAM nvcc takes, less per job here than in a release build since only sm_30 is
# compiled (15 GiB RAM, 15.9 GB swap as margin; a job killed for memory is resumed by rerunning, ninja keeps the rest). FETCH_ONLY=1: clone the sources and stop (network and a little CPU: git unpacks
# with at most 2 threads), so it can run while the host is busy.
set -euo pipefail
FETCH_ONLY="${FETCH_ONLY:-0}"

V="${1:-1.13.1}"
case "$V" in
  1.13.1) TV=0.14.1 ;;
  1.12.1) TV=0.13.1 ;;
  1.10.2) TV=0.11.3 ;;
  *) echo "unknown torch version $V (1.13.1, 1.12.1 or 1.10.2)" >&2; exit 2 ;;
esac
GT="${GT:-$HOME/gpu_tests/gtx770}"
HERE="$(cd "$(dirname "$0")" && pwd)"
exec > >(tee -a "$GT/logs/build_torch_$V.log") 2>&1
echo "== $(date -Is) build torch $V + torchvision $TV, GT=$GT"

export PATH="$GT/cuda-10.2/bin:$GT/env/bin:$PATH"
export CONDA_PREFIX="$GT/env" CMAKE_PREFIX_PATH="$GT/env"
export CC="$GT/env/bin/x86_64-conda-linux-gnu-gcc" CXX="$GT/env/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export CUDA_HOME="$GT/cuda-10.2" CUDA_PATH="$GT/cuda-10.2"
export CUDNN_INCLUDE_DIR="$GT/env/include" CUDNN_LIB_DIR="$GT/env/lib" CUDNN_LIBRARY="$GT/env/lib/libcudnn.so"
export TORCH_CUDA_ARCH_LIST="3.0" USE_CUDA=1 USE_CUDNN=1
# NCCL's newer kernels are what reportedly break sm_30 builds from 1.11 on; one GPU needs neither it nor distributed.
# Kineto needs CUPTI, which a CUDA 10.2 runfile install leaves off the library path; profiling is not needed.
export USE_NCCL=0 USE_DISTRIBUTED=0 USE_KINETO=0 BUILD_TEST=0 USE_ROCM=0 USE_MKLDNN=1
export MAX_JOBS="${MAX_JOBS:-8}"
# Without these the wheels are named from version.txt (torch 1.13.0a0+git…, torchvision 0.14.1a0+…), which the
# version-pinned pip installs below do not match.
export PYTORCH_BUILD_VERSION="$V" PYTORCH_BUILD_NUMBER=1 BUILD_VERSION="$TV"
export LD_LIBRARY_PATH="$GT/cuda-10.2/lib64:$GT/env/lib:${LD_LIBRARY_PATH:-}"
src="$GT/src/pytorch-$V"
vsrc="$GT/src/vision-$TV"
GIT=(git -c pack.threads=2 -c index.threads=2)
if [ ! -d "$src/.git" ]; then
  "${GIT[@]}" clone --depth 1 --branch "v$V" https://github.com/pytorch/pytorch "$src"
fi
# Separate from the clone, so an interrupted fetch resumes here instead of re-cloning.
"${GIT[@]}" -C "$src" submodule update --init --recursive --depth 1 --jobs 4 \
  || "${GIT[@]}" -C "$src" submodule update --init --recursive --jobs 4   # a pinned commit a shallow fetch cannot reach
if [ ! -d "$vsrc/.git" ]; then
  "${GIT[@]}" clone --depth 1 --branch "v$TV" https://github.com/pytorch/vision "$vsrc"
fi
if [ "$FETCH_ONLY" = 1 ]; then
  du -sh "$src" "$vsrc"
  echo "== $(date -Is) sources for torch $V and torchvision $TV fetched"
  exit 0
fi
"$CC" --version | head -1
nvcc --version | tail -1
if ! ls "$GT/wheels"/torch-"$V"*.whl >/dev/null 2>&1; then
  (cd "$src" && rm -rf dist && python setup.py bdist_wheel && cp dist/torch-*.whl "$GT/wheels/")
fi
python -m pip install --no-deps --force-reinstall "$GT/wheels"/torch-"$V"*.whl

# torchvision without its CUDA ops: torch 1.13's extension builder refuses arch 3.0 ("Unknown CUDA arch"), and the
# bench uses only torchvision's transforms, plain torch code that runs on the GPU through torch's own sm_30 kernels.
# Hiding the GPU makes its setup.py take the CPU-only path.
if ! ls "$GT/wheels"/torchvision-"$TV"*.whl >/dev/null 2>&1; then
  (cd "$vsrc" && rm -rf dist build && CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 python setup.py bdist_wheel && cp dist/torchvision-*.whl "$GT/wheels/")
fi
python -m pip install --no-deps --force-reinstall "$GT/wheels"/torchvision-"$TV"*.whl

# The bench's other needs. timm: the vendored EfficientViT imports it (one augmentation module); 0.9.16 still
# supports torch 1.x, and XL0 never calls it.
python -m pip install --no-deps "segment-anything==1.0" "timm==0.9.16"

cd "$HERE"
python ../check_gpu.py
echo "== $(date -Is) torch $V ready"
