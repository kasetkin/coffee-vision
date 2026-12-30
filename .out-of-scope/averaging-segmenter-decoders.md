# Averaging the segmenter's saved mask decoders

Blending ML-47's saved mask decoders into one, from epochs of one run or from runs with different seeds. Closed by the owner on 2026-12-30 ([ML-48](../docs/ml-0048_ticket_average_segmenter_decoders.html), D9): no average shortlisted.

## Why this is out of scope

- **No average is clearly better than the epoch a run keeps.** 99 averages on ML-47's validation photos, F2 at 1%, where one lost bean photo costs about 0.0033. Inside a run, against the kept epoch: the five best epochs -0.0005 (refined) and 0.0000 (fresh), the last ten -0.0015 and -0.0034, the second half -0.0021 and -0.0053.
- **Between runs there is no gain either.** Five refined runs together give 0.9788, and singly 0.9761 to 0.9802. Fresh runs together are unsteady: 0.9759, and 0.9685 to 0.9784 with one run left out. Refined and fresh do not mix: four of five midpoints are worse than both parents.

No average was scored on a test photo.

This entry does not close the last ten epochs' average as a way to end a **future** fine-tune without choosing an epoch. With the epoch chosen on one half of the photos and scored on the other, that average was better in 9 of 10 runs, by 0.0026 on average, less than one bean photo. Averaging is worth raising again with a new training recipe, or if the choice of an epoch becomes the problem.

## Prior requests

- [ML-48](../docs/ml-0048_ticket_average_segmenter_decoders.html) and [its plan](../docs/ml-0048_plan_average_segmenter_decoders.html), 2026-12-29 to 2026-12-30.
- [`analysis/ml48/validation.txt`](../analysis/ml48/validation.txt), every score; `average_decoders.py` and `score_averages.py` beside it make it.
- [`analysis/ml47/research_checkpoint_selection.md`](../analysis/ml47/research_checkpoint_selection.md) §3, which named averaging the runner-up.
