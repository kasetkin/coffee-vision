"""ML-46 P4: what the card's repeatable settings cost (R2). About a minute, in the card's environment on bighome:

    PYTHONPATH=. gpu_env/run.sh python analysis/ml46/p4_benchmark_mode.py

Each network as card_helper runs it (deterministic) and with cuDNN's benchmark mode on, in the order A B B A so that a
warming card favours neither; the median of 10 runs after 3 to warm up.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from coffeecv.card_helper import build  # noqa: E402

for network, shape in (("efficientvit_sam/efficientvit_sam_xl0.pt", (1, 3, 1024, 1024)),
                       ("dinov3_vitb16", (32, 3, 224, 224))):
    model, run, _ = build(network)
    model.cuda()
    x = torch.from_numpy(np.random.default_rng(46).standard_normal(shape, dtype=np.float32)).cuda()
    for fast in (False, True, True, False):
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = fast, not fast
        torch.use_deterministic_algorithms(not fast)
        took = []
        with torch.no_grad():
            for _ in range(13):
                t = time.perf_counter()
                run(x).cpu()
                took.append(time.perf_counter() - t)
        print(f"{network} {'benchmark mode' if fast else 'as training runs it'}: {1000 * np.median(took[3:]):.1f} ms")
    del model, run, x
    torch.cuda.empty_cache()
