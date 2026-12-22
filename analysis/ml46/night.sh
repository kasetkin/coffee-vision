#!/usr/bin/env bash
# ML-46: the night of 2026-12-22 on bighome, one job at a time, after P4's segmenter runs (~/ml46_seg_status.log).
# Stops at the first check that does not hold, and starts no run that could not end by DEADLINE (the owner's 09:00).
#   P4: the segmenter's checks; a small classifier fit killed and resumed; seed 123 on the card, then on the CPU.
#   P5: seeds 42 and 7 on the card.
set -euo pipefail
DEADLINE=$(date -d "2026-12-23 08:45" +%s)
P4=outputs/ml46_p4
check="python -m analysis.ml46.p4_check"
fit="python -m coffeecv.fit_frozen_head"
mark() { echo "##### $(date +%T) $*"; }
fits() {  # fits <minutes> <what>
  if [ $(($(date +%s) + $1 * 60)) -lt "$DEADLINE" ]; then return 0; fi
  mark "SKIPPED $2: up to $1 min would pass the deadline"; return 1
}

mark "waiting for the segmenter runs"
while [ ! -f ~/ml46_seg_status.log ]; do sleep 20; done
grep -q "SWEEP_DONE_EXIT=0" ~/ml46_seg_status.log || { mark "STOP: the segmenter runs failed"; exit 1; }
$check seg $P4/ml46_card_toy.json $P4/ml46_resume_toy.json || { mark "STOP: the resumed run differs"; exit 1; }
$check slot $P4/slots/ml46_card_toy.pt $P4/slots/ml46_resume_toy.pt || { mark "STOP: the repeat differs"; exit 1; }
$check seg $P4/ml46_cpu_toy.json $P4/ml46_card_toy.json || mark "card and CPU histories differ in some bits (expected)"
$check speedup $P4/ml46_cpu_toy.json $P4/ml46_card_toy.json || { mark "STOP: under 2x"; exit 1; }

if fits 40 "the small fit, killed and resumed"; then
  mark "small fit, killed after its training split"
  small="$fit --smoke --allow-dirty --seeds 123 --device cuda --out outputs/ml46_smoke_resume"
  $small > ~/ml46_night_part1.log 2>&1 & pid=$!
  while ! grep -q "train 66 patches, built" ~/ml46_night_part1.log; do kill -0 $pid; sleep 2; done
  sleep 20; kill -9 $pid; wait $pid || true; sleep 15
  mark "resumed"; $small
  $check head outputs/ml46_smoke/smoke/s123 outputs/ml46_smoke_resume/smoke/s123 || { mark "STOP: the resumed fit differs"; exit 1; }
fi

card_min=120
if fits $card_min "seed 123 on the card"; then
  t=$(date +%s); mark "seed 123, card"
  $fit --seeds 123 --start-exp 305 --device cuda --out outputs/ml46_card
  card_min=$(((($(date +%s) - t) * 115 / 100) / 60 + 1)); mark "a card run takes up to $card_min min"
fi
if fits 190 "seed 123 on the CPU"; then
  mark "seed 123, CPU"; $fit --seeds 123 --start-exp 306 --out outputs/ml46_cpu
  $check head outputs/ml46_cpu/s123 outputs/ml46_card/s123 --report || mark "the comparison itself failed; the runs are kept"
fi
for run in 42:307 7:308; do
  if fits $card_min "seed ${run%:*} on the card"; then
    mark "seed ${run%:*}, card"
    $fit --seeds "${run%:*}" --start-exp "${run#*:}" --device cuda --out outputs/ml46_card
  fi
done
mark "night done"
