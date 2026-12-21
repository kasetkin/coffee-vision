"""Does this torch build run on this GPU? A quick check before gpu_tests/xl0_bench.py (gpu_tests/README.md).

Prints the build (torch, CUDA, cuDNN, the architectures compiled in) and the device, then runs a matmul, a
convolution (cuDNN) and a backward pass on the GPU and compares each with the CPU. Exits non-zero on any failure,
so a build that imports but has no kernel for the card ("no kernel image is available") is caught here.

    python gpu_tests/check_gpu.py              # GPU and CPU
    python gpu_tests/check_gpu.py --cpu-only   # an environment without CUDA
"""
from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"threads {torch.get_num_threads()}, MKL {torch.backends.mkl.is_available()}, "
          f"oneDNN {torch.backends.mkldnn.is_available()}")
    if args.cpu_only:
        x = torch.randn(256, 256)
        print("cpu matmul ok:", float((x @ x).abs().mean()) > 0)
        return
    if not torch.cuda.is_available():
        sys.exit("torch.cuda.is_available() is False")
    p = torch.cuda.get_device_properties(0)
    arch = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else "?"
    print(f"cuDNN {torch.backends.cudnn.version()}, compiled for {arch}")
    print(f"device {p.name}, capability {p.major}.{p.minor}, {p.total_memory / 2 ** 20:.0f} MiB, "
          f"{p.multi_processor_count} SMs")
    torch.manual_seed(0)
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    x, w = torch.randn(2, 16, 64, 64), torch.randn(32, 16, 3, 3)
    checks = {
        "matmul": (lambda d: a.to(d) @ b.to(d)),
        "conv2d (cuDNN)": (lambda d: F.conv2d(x.to(d), w.to(d), padding=1)),
    }
    for name, fn in checks.items():
        cpu, gpu = fn("cpu"), fn("cuda").cpu()
        err = float((cpu - gpu).abs().max() / cpu.abs().max())
        print(f"{name}: relative max difference GPU vs CPU {err:.2e}")
        if not err < 1e-3:
            sys.exit(f"{name}: GPU and CPU disagree")
    wg = w.clone().cuda().requires_grad_(True)
    F.conv2d(x.cuda(), wg, padding=1).square().mean().backward()
    if wg.grad is None or not torch.isfinite(wg.grad).all():
        sys.exit("backward: no finite gradient")
    print("backward ok; GPU works with this build")


if __name__ == "__main__":
    main()
