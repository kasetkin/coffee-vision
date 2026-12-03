"""An owner-adopted segmenter candidate under the name it is served by (ticket ML-40 D12, D15).

A fine-tune's candidates are stage outputs in models/seg/ under their own names, none of them named anywhere a model
is chosen; the one the owner adopts is copied, byte for byte, to the served name, its card with it, naming the
candidate and the decision. The dvc.yaml stage seg_ml40_adopt runs it:

    python -m coffeecv.seg_adopt --candidate xl0_v8_s42 --name xl0_v8 --decision "ML-40 D15, ..."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from coffeecv.config import REPO_ROOT

SEG_DIR = REPO_ROOT / "models" / "seg"


def adopt(seg_dir: Path, candidate: str, name: str, decision: str) -> Path:
    """Copy <candidate>.pt to <name>.pt and its card to <name>.json with `name` and `adopted` set. Refuses a candidate
    whose weights are not the ones its card records. Returns the new weights' path."""
    src, card_path = seg_dir / f"{candidate}.pt", seg_dir / f"{candidate}.json"
    card = json.loads(card_path.read_text())
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if sha != card["sha256"]:
        raise ValueError(f"{src}: sha256 {sha} is not its card's {card['sha256']}")
    dst = seg_dir / f"{name}.pt"
    shutil.copyfile(src, dst)
    card = {**card, "name": name, "adopted": {"candidate": candidate, "decision": decision}}
    (seg_dir / f"{name}.json").write_text(json.dumps(card, indent=2) + "\n")
    return dst


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True, help="the candidate's name in models/seg/")
    ap.add_argument("--name", required=True, help="the name it is served by")
    ap.add_argument("--decision", required=True, help="the ticket's decision and the owner's words")
    args = ap.parse_args(argv)
    print(adopt(SEG_DIR, args.candidate, args.name, args.decision).relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
