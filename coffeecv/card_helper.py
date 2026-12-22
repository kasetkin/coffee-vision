"""The helper that runs one frozen network on bighome's GTX 770 (ticket ML-46 D2, D12; plan P3).

    gpu_env/run.sh python -m coffeecv.card_helper --network dinov3_vitb16        # started by coffeecv.card, not by hand

It runs in the card's own environment (gpu_env/: Python 3.10, torch 1.13), so it imports only what works there: the
repo's own builders of the two networks (sam_loader.build_sam's image encoder, backbones.build_backbone) and nothing
that reads a photo. The training command, in the training environment, prepares every input, sends it here and gets
the embedding back; no file is written. One message each way at a time, on stdin and stdout: a line of JSON and the
array's bytes (float32, C order) after it. Anything the libraries print goes to stderr. It ends when stdin closes, so
it never outlives the command that started it.

The first message, unasked, says what it runs on; each request is {"shape": [...]} with its array, answered by
{"shape": [...], "seconds": s} and the embedding, or {"status": true}, answered by the card's temperature and peak
memory. An error is answered as {"error": "..."} and ends the helper.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # before torch: deterministic cuBLAS needs it

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Free card memory a run needs before the network is loaded, MiB: about twice what each allocates at most at the
# sizes training sends (XL0 one photo, DINOv3 32 patches). A running desktop does not fit beside it by accident.
NEEDS_MIB = {"sam": 1500, "backbone": 1000}


def write_message(f, header: dict, array: np.ndarray | None = None) -> None:
    f.write(json.dumps(header).encode() + b"\n")
    if array is not None:
        f.write(memoryview(np.ascontiguousarray(array)).cast("B"))
    f.flush()


def build(network: str):
    """(the network, its input -> output function, its weights' sha256). `network`: a SAM weights path under
    models_pretrained/, or a backbone's name in backbones.SPECS, whose output is every readout side by side."""
    if network.startswith("efficientvit_sam/"):
        from coffeecv.sam_loader import build_sam
        predictor, digest = build_sam(network)
        encoder = predictor.model.image_encoder
        return encoder, encoder, digest
    from coffeecv.backbones import build_backbone
    bb = build_backbone(network)
    return bb, lambda x: torch.cat([bb.features(x)[r] for r in bb.readouts], dim=1), bb.weights_sha256


def smi(field: str) -> str | None:
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def open_device(name: str, kind: str) -> dict:
    """What the network will run on, for the run's record; an error if the card cannot take it."""
    about = {"device": name, "torch": str(torch.__version__), "python": sys.version.split()[0]}
    if name == "cpu":                      # the tests' helper: no card, the same process and messages
        return about
    if not torch.cuda.is_available():
        raise RuntimeError("no working card: torch.cuda.is_available() is False (dkms status, nvidia-smi, "
                           "docs/agents/remote-sweeps.md)")
    torch.zeros(1).cuda()
    free = torch.cuda.mem_get_info()[0] / 2 ** 20
    if free < NEEDS_MIB[kind]:
        raise RuntimeError(f"{free:.0f} MiB of the card's memory is free, {NEEDS_MIB[kind]} needed: a desktop or "
                           "another program uses it (nvidia-smi)")
    return {**about, "name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "driver": smi("driver_version")}


@torch.no_grad()
def serve(stdin, stdout, network: str, device: str) -> None:
    about = open_device(device, "sam" if network.startswith("efficientvit_sam/") else "backbone")
    # R2: benchmark mode may pick another algorithm from run to run.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model, run, digest = build(network)
    model.to(device)
    write_message(stdout, {**about, "weights_sha256": digest})
    while line := stdin.readline():
        header = json.loads(line)
        if header.get("status"):
            peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device != "cpu" else 0.0
            write_message(stdout, {"temperature": smi("temperature.gpu") if device != "cpu" else None,
                                   "peak_mib": round(peak)})
            continue
        shape = header["shape"]
        raw = bytearray(stdin.read(4 * int(np.prod(shape))))
        t = time.perf_counter()
        out = run(torch.from_numpy(np.frombuffer(raw, np.float32).reshape(shape)).to(device)).float().cpu().numpy()
        write_message(stdout, {"shape": list(out.shape), "seconds": time.perf_counter() - t}, out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--network", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--threads", type=int, help="torch's CPU threads (the tests' CPU helper)")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    # The messages keep the real stdout; a library's print must not land among them.
    stdout = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        serve(sys.stdin.buffer, stdout, args.network, args.device)
    except BrokenPipeError:
        return 1
    except Exception as e:                     # noqa: BLE001 -- the command that started it reports it
        traceback.print_exc()
        write_message(stdout, {"error": f"{type(e).__name__}: {e}"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
