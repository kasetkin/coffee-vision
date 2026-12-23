#!/usr/bin/env bash
# ML-46 P7, shortened by the owner (2026-12-23): only segmenter seed 42, then the classifier on its crops. The pair
# is not for release; it shows whether models trained with the card score the same on the CPU (here) and on yappy.
#   p7_queue.sh <pid>     <pid>: the running `dvc repro` of xl0_v9_s42, waited for
# Stops at the first step that fails. The commits hold only what the runs wrote; the fit refuses a dirty tree.
set -euo pipefail
export PATH=$HOME/.local/bin:$HOME/coffee-vision-venv/bin:$PATH PYTHONUNBUFFERED=1
seg=xl0_v9_s42 out=outputs/ml46_p7
mark() { echo "##### $(date '+%F %T') $*"; }

mark "waiting for $seg (pid $1)"
while kill -0 "$1" 2>/dev/null; do sleep 20; done
# dvc writes dvc.lock only when the stage succeeded.
python - "$seg" <<'P' || { mark "STOP: $seg did not finish"; exit 1; }
import hashlib, sys, yaml
name = sys.argv[1]
stage = yaml.safe_load(open("dvc.lock"))["stages"][f"seg_ml46_refine@{name}"]
want = {o["path"]: o["md5"] for o in stage["outs"]}[f"models/seg/{name}.pt"]
sys.exit(hashlib.md5(open(f"models/seg/{name}.pt", "rb").read()).hexdigest() != want)
P
mark "commit $seg"
git add dvc.lock "models/seg/$seg.json"
git commit -q -m "ML-46 P6: $seg, the segmenter refined with the encoder on the card (seed 42 only)" \
  -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
mark "the segmenter on the CPU"
python -m analysis.ml46.p7_cpu_check seg $seg --out $out/cpu_seg.json
mark "the pool, cut by $seg"
python -m analysis.ml46.p7_pool --decoder models/seg/$seg.pt --out $out/$seg
mark "the classifier, seed 123, card"
python -m coffeecv.fit_frozen_head --seeds 123 --start-exp 309 --device cuda --pool $out/$seg/pool \
  --label xl0v9s42 --out outputs/ml46_p7_card
mark "commit exp309"
git add experiments
git commit -q -m "ML-46 P7: exp309, the classifier on $seg's crops, fitted with the card (seed 123)" \
  -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
mark "the classifier on the CPU"
python -m analysis.ml46.p7_cpu_check head outputs/ml46_p7_card/s123 --out $out/cpu_head.json
mark "P7 queue done"
