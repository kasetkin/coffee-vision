#!/usr/bin/env bash
# ML-47 P3: the fine-tunes on bighome's card, one at a time, refined then fresh at each seed (D14), so that an early
# stop leaves whole pairs. Seeds 42 and 123 are done and kept (D20). After each, its card and dvc.lock are committed. Stops at the first failure and leaves the
# resume state: run it again to go on, a finished model's stage is up to date and is passed over.
set -euo pipefail
export PATH=$HOME/.local/bin:$HOME/coffee-vision-venv/bin:$PATH PYTHONUNBUFFERED=1
mark() { echo "##### $(date '+%F %T') $*"; }

[ "$(git branch --show-current)" = ml47-segmenter-v10 ] || { mark "STOP: not on ml47-segmenter-v10"; exit 1; }
[ -z "$(git status --porcelain -- coffeecv params.yaml dvc.yaml labels gpu_env third_party)" ] \
  || { mark "STOP: the code is not as committed"; exit 1; }
for seed in 7 1 2; do
  for run in seg_ml47_refine@xl0_v10r_s$seed seg_ml47_fresh@xl0_v10_s$seed; do
    name=${run#*@}
    mark "start $name"
    dvc repro -s "$run" || { mark "STOP: $name failed"; exit 1; }
    git add dvc.lock "models/seg/$name.json" "models/seg/${name}_photos.json"
    if git diff --cached --quiet; then mark "$name was done"; continue; fi
    git commit -q -m "ML-47 P3: $name, trained with the encoder on the card" \
      -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
    mark "done $name"
  done
done
mark "P3 queue done"
