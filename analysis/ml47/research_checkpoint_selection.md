# ML-47: which epoch of a segmenter fine-tune to keep

Research, 2026-12-24, on `main` at `305e6fa`. A recommendation for the owner, not a decision. The question: how do
practitioners choose the epoch to keep when the validation set mixes photos with the object and photos without it,
and the scores jump from epoch to epoch? The rule should be simple and stable. Nothing was trained. Statements with a
link are sourced; those marked **inference** are this note's own. Framework code was read on 2026-12-24 at the
commits the links name; papers were read as PDFs, in the parts cited.

**Outcome, 2026-12-24:** the owner keeps today's rule
([ML-47](../../docs/ml-0047_ticket_segmenter_v10.html) D8), and does not hold a lost object to be worse than a false
mask.

## Summary

- **Recommended rule: score every validation photo as the site would use its mask, and keep the epoch with the
  highest average over all photos.** A photo with the object scores its IoU, or 0 if the mask is under 1.745% of the
  frame. A photo without it scores 1 if the mask is under 1.745%, and 0 otherwise.
- This is a standard metric: two Kaggle segmentation challenges with many empty images were ranked by the per-image
  mean with empty/empty = 1 (§2), using Dice where this uses IoU.
- **Why today's rule fails.** It averages two groups of unequal size, so with 242 positives and 102 negatives one
  masked negative costs as much as 2.4 lost positives. The recommended rule makes them cost about the same.
- **On the stored histories** it keeps epoch 25 of `xl0_v9_s42` (IoU 0.977, 99/102), not epoch 17 (0.949, 102/102),
  and the same epochs as today for `xl0_v8_s42` and `xl0_v8_s7` (§6).
- **It is not noise-proof.** The best epoch leads the second by 0.1 to 1.9 photos, so near-ties stay near-ties.
- **Runner-up:** average the weights of a run's five best epochs by the same score, and use that decoder. It attacks
  the noise itself, but is untested on this decoder.

## 1. What the frameworks do

| Framework | What it keeps | Smoothing |
|---|---|---|
| nnU-Net v2 | Writes `checkpoint_best` when the [EMA of pseudo-Dice](https://github.com/MIC-DKFZ/nnUNet/blob/758f192ac5/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py#L1365-L1374) improves, but [prediction defaults to `checkpoint_final`](https://github.com/MIC-DKFZ/nnUNet/blob/758f192ac5/nnunetv2/inference/predict_from_raw_data.py#L887-L890) | [0.9 old + 0.1 new](https://github.com/MIC-DKFZ/nnUNet/blob/758f192ac5/nnunetv2/training/logging/nnunet_logger.py#L72-L76), for `best` only |
| MMSegmentation | The [80k schedule](https://github.com/open-mmlab/mmsegmentation/blob/b040e147ad/configs/_base_/schedules/schedule_80k.py) saves every 8,000 iterations and sets no `save_best`; [MMEngine's hook](https://github.com/open-mmlab/mmengine/blob/f8a8b1b3b3/mmengine/hooks/checkpoint_hook.py#L50) offers it (default `None`) | None |
| SAM 2 | The [fine-tuning config](https://github.com/facebookresearch/sam2/blob/2b90b9f5ce/sam2/configs/sam2.1_training/sam2.1_hiera_b%2B_MOSE_finetune.yaml#L308-L311) keeps only the last checkpoint of 40 epochs; the [trainer](https://github.com/facebookresearch/sam2/blob/2b90b9f5ce/training/trainer.py#L891-L915) can save on a best meter | None |
| EfficientViT-SAM | Saves every sub-epoch; `best_val` is the running best validation IoU, but no "best" file is written (`third_party/efficientvit/efficientvit/samcore/trainer/sam_trainer.py`, `train`) | None in the SAM trainer; the base trainer has an optional weight EMA |
| Ultralytics | Keeps `best.pt` by [fitness](https://github.com/ultralytics/ultralytics/blob/7ee98043c1/ultralytics/utils/metrics.py#L1062-L1065): mAP50-95, for instance segmentation summed over boxes and masks; mean IoU for semantic segmentation | [Weight EMA](https://github.com/ultralytics/ultralytics/blob/7ee98043c1/ultralytics/utils/torch_utils.py#L826-L870), up to 0.9999: the averaged model is the one scored and saved |
| PyTorch Lightning | [`monitor=None`](https://github.com/Lightning-AI/pytorch-lightning/blob/a90b8516bb/src/lightning/pytorch/callbacks/model_checkpoint.py#L113) keeps the last epoch; with a monitor, the best one | None |
| Keras | [`save_best_only=False`](https://github.com/keras-team/keras/blob/95fa416b7f/keras/src/callbacks/model_checkpoint.py#L184) by default; [`restore_best_weights=False`](https://github.com/keras-team/keras/blob/95fa416b7f/keras/src/callbacks/early_stopping.py#L74) in early stopping | None |
| torchvision | The [segmentation reference](https://github.com/pytorch/vision/blob/4174d08e42/references/segmentation/train.py#L259-L260) saves every epoch and picks none | None; the classification reference has an optional weight EMA |

The original Segment Anything repository's file tree has no training code, so its selection rule could not be checked.

**Inference:** the common choices are the last checkpoint or the best value of one plain metric. None of these
defaults uses a multi-step rule.

## 2. Photos without the object

- **Empty/empty = 1, averaged per image.** Kaggle's
  [SIIM-ACR Pneumothorax](https://www.kaggle.com/competitions/siim-acr-pneumothorax-segmentation/overview/evaluation)
  and [Severstal Steel](https://www.kaggle.com/competitions/severstal-steel-defect-detection/overview/evaluation)
  pages both define Dice as 1 when prediction and truth are empty, and rank by the mean (per image; per image and
  class for Severstal). By the formula, a false mask on an empty image, or an empty mask on an object, scores 0.
- **Airbus is different**: [its page](https://www.kaggle.com/competitions/airbus-ship-detection/overview/evaluation)
  uses an object-level F2 over IoU thresholds, which weighs a missed object more than a false one.
- **Library defaults differ, so the convention must be set explicitly.**
  - MONAI [ignores empty truths by default](https://github.com/Project-MONAI/MONAI/blob/b4dce70e16/monai/metrics/meandice.py#L402-L410);
    `ignore_empty=False` gives 1 for empty/empty and 0 for a false mask.
  - nnU-Net gives [NaN for empty/empty](https://github.com/MIC-DKFZ/nnUNet/blob/758f192ac5/nnunetv2/evaluation/evaluate_predictions.py#L193-L195)
    and leaves it out of the mean, so correct negatives earn nothing and false masks score 0.
  - TorchMetrics' functional [mean IoU](https://github.com/Lightning-AI/torchmetrics/blob/1802f1d279/src/torchmetrics/functional/segmentation/mean_iou.py#L155-L157)
    also leaves out an absent class.
  - segmentation_models.pytorch has [per-image reductions](https://github.com/qubvel-org/segmentation_models.pytorch/blob/60da0167a3/segmentation_models_pytorch/metrics/functional.py#L300-L311)
    and `zero_division=1.0`, which gives 1 for empty/empty.
- **Dataset-level IoU** sums intersections and unions over all images first, as
  [MMSegmentation](https://github.com/open-mmlab/mmsegmentation/blob/b040e147ad/mmseg/evaluation/metrics/iou_metric.py#L124-L130)
  does. **Inference:** a correct negative then adds nothing, and a lost small object barely shows, so it fits this
  problem badly.
- **Metrics Reloaded** lists empty references and empty predictions as properties that must drive the choice of
  metric and aggregation ([paper](https://arxiv.org/abs/2206.01653)); its companion shows they give
  [undefined values](https://arxiv.org/abs/2302.01790). The detailed advice is in supplementary notes that were not
  read, so no specific recommendation is claimed. The
  [USE-Evaluator paper](https://arxiv.org/abs/2209.13008) says metrics must capture behaviour on empty masks when a
  segmenter also decides presence.

**Pitfall (inference):** the per-photo mean depends on the mix. With 70% positives, positives carry 70% of the score.
Scores from validation sets with different mixes are not comparable; epochs and seeds on one set are.

## 3. Averaging weights instead of picking one epoch

- [SWA](https://arxiv.org/abs/1803.05407) averages points along one run, under a cyclical or constant learning rate,
  and reports better generalization than ordinary training on image classification.
- [Morales-Brotons et al.](https://arxiv.org/abs/2411.18704) find that a weight EMA generalizes similarly or better
  than the last iterate. With cosine decay its best epoch always came before three quarters of the budget.
- [Post-Hoc Reversal](https://arxiv.org/abs/2404.07815) reports that single-checkpoint curves "fluctuate wildly" while
  averaged ones are smooth, and advises early stopping on the averaged model's score. It averaged epoch-end
  checkpoints without changing the schedule, which is the setup available here.
- **Fine-tuning:** [model soups](https://arxiv.org/abs/2203.05482) average separately fine-tuned models and beat the
  best single one on ImageNet, but say models tuned at 1e-4 were often rejected from the greedy soup. That is a
  warning for the runs at 1e-4, though those soups mixed separate runs, not epochs of one run.
  [WiSE-FT](https://arxiv.org/abs/2109.01903) (appendix C.3.2) finds that a weight EMA helps CLIP fine-tuning.
- **Checkpoint averaging** is old practice: the [Transformer](https://arxiv.org/abs/1706.03762) base models average the
  last 5 checkpoints.
- **Segmentation:** [ε-Seg++](https://arxiv.org/abs/2611.32290) averages the *predictions* of the top 5 checkpoints.
  This matches the single best on average and is better on the worst validation draw in 72 of 84 settings. It is
  not weight averaging.

**Compatibility.** SWA must recompute BatchNorm statistics after averaging. This decoder has none: built with the XL0
arguments from `segment_anything`, it holds 9 `LayerNorm`, 1 `LayerNorm2d`, no BatchNorm and no buffers (16.2 MB in
float32). Averaging saved decoders therefore needs no extra pass over the data. Early stopping is compatible: average
the epochs that ran.

No source tested weight averaging on a SAM mask decoder.

## 4. Smoothing the score, or taking the last epoch

- **Smoothing:** nnU-Net is the precedent, but over 1,000 epochs, and its default prediction does not use the smoothed
  choice. **Inference:** a 0.9 EMA remembers about ten epochs, too long for runs of 14 to 40, and it lags: a good
  smoothed score can land on a bad epoch. The replay shows this (§6).
- **Last epoch, for:** SAM 2 and nnU-Net use it. A 2026
  [study of language-model fine-tuning](https://arxiv.org/abs/2609.36569) found the gain of its better selection rules
  over the final checkpoint unresolved (+0.01 points [−0.33, +0.35] and +0.15 [−0.08, +0.37]).
- **Last epoch, against:** a [language-model tuning study](https://arxiv.org/abs/2106.09204) found the best validation
  checkpoint better than the last on validation and test, on three tasks. **Inference:** with patience 10, the last
  epoch is by construction 10 epochs past the best one, with the learning rate not yet decayed (about 6.9e-6 of 2e-5
  at epoch 25 of `xl0_v9_s42`). "Last epoch" is only a fair rule if every run completes its 40 epochs.

## 5. Early stopping on a noisy score

- [Prechelt](https://page.mi.fu-berlin.de/prechelt/Biblio/stop_tricks1997.pdf) shows that real validation curves almost
  always have more than one local minimum. Over 1,296 runs, slower criteria generalized about 4% better for about four
  times the training time. The kept weights are always those with the best validation score, whenever the run stops.
- Defaults vary: Lightning [`patience=3`, `min_delta=0`](https://github.com/Lightning-AI/pytorch-lightning/blob/a90b8516bb/src/lightning/pytorch/callbacks/early_stopping.py#L117-L118);
  Keras [0 and 0](https://github.com/keras-team/keras/blob/95fa416b7f/keras/src/callbacks/early_stopping.py#L69-L70);
  MMEngine [5 and 0.1](https://github.com/open-mmlab/mmengine/blob/f8a8b1b3b3/mmengine/hooks/early_stopping_hook.py#L47-L50);
  Ultralytics [100](https://github.com/ultralytics/ultralytics/blob/7ee98043c1/ultralytics/cfg/default.yaml#L14).
- The 2018 [nnU-Net paper](https://arxiv.org/abs/1809.10486) stopped on a moving average of the validation loss, with a
  minimum gain of 5e-3 over 60 epochs.

**Inference:** patience 10 with no `min_delta` is reasonable. Patience decides only when to stop, not which epoch to
keep, so `min_delta` would add a setting without improving the choice. No source gives a patience for a 40-epoch
decoder fine-tune.

## 6. Replay on the stored histories

[`checkpoint_rules_offline.py`](checkpoint_rules_offline.py) applies each rule to `models/seg/*.json`. Each cell is the
epoch kept, its mean IoU on positives, and its negatives counted right.

| Rule | `xl0_v7_s42` | `xl0_v8_s42` | `xl0_v8_s123` | `xl0_v8_s7` | `xl0_v9_s42` |
|---|---|---|---|---|---|
| Today's | 20: 0.970, 84/85 | 22: 0.993, 88/88 | 10: 0.982, 88/88 | 6: 0.989, 87/88 | 17: 0.949, 102/102 |
| **Mean over photos** | 28: 0.990, 82/85 | 22: 0.993, 88/88 | 7: 0.993, 87/88 | 6: 0.989, 87/88 | 25: 0.977, 99/102 |
| Same, EMA 0.9 of the score | 28: 0.990, 82/85 | 30: 0.990, 88/88 | 11: 0.988, 86/88 | 0: 0.974, 88/88 | 25: 0.977, 99/102 |
| Same, mean with both neighbours | 25: 0.968, 84/85 | 29: 0.992, 87/88 | 7: 0.993, 87/88 | 13: 0.990, 86/88 | 24: 0.970, 99/102 |
| IoU on positives only | 27: 0.991, 81/85 | 6: 0.993, 85/88 | 14: 0.994, 84/88 | 3: 0.993, 81/88 | 20: 0.982, 93/102 |
| Last epoch run | 28: 0.990, 82/85 | 30: 0.990, 88/88 | 18: 0.983, 86/88 | 14: 0.985, 87/88 | 25: 0.977, 99/102 |

- **These histories lack per-photo results.** They hold the mean IoU and the share of negatives under 8.3%, not 1.745%.
  So "mean over photos" here is (P × IoU + N × share) / (P + N) at the old threshold, an approximation of the
  recommended rule. Lost positives, the lexicographic rule and averaged weights cannot be tested on them.
- The photo mean's lead over its second-best epoch is 0.1, 0.6, 0.8, 0.3 and 1.9 photos, in the table's order.
- Its median jump between epochs is smaller than today's score's in four of the five runs (`xl0_v9_s42`: 0.0054 against
  0.0110) and larger in `xl0_v7_s42` (0.0101 against 0.0086). Part of that is only the different weights.
- The 0.9 EMA keeps epoch 0, the decoder the run started from, in `xl0_v8_s7`. IoU alone gives up 9 of 102 negatives in `xl0_v9_s42`.
- The runs stopped on today's score with patience 8, so another score or patience 10 could have run on. The best photo
  mean in `xl0_v7_s42` and `xl0_v9_s42` is their last stored epoch, so their true best may lie later.
- Five runs, picked because one failed, show how the rules behave. They do not show which rule deploys better.

## 7. Comparison and recommendation

| Rule | Simplicity | Stability | Fit to the missed-object cost | Change needed |
|---|---|---|---|---|
| **A. Mean over photos, deployment threshold** | One number | Medium: a single epoch, chosen on 344 photos | Good: a lost object costs about one photo, as a false mask does | A few lines in `evaluate`; the 1.745% threshold on both groups |
| **B. Average the weights of the 5 best epochs by A** | One number and one averaging step | Expected best (inference from §3) | As A | Keep the epochs' decoders; average; score once more |
| C. A smoothed over epochs | One number and a window | Smoother score, but may keep a poor epoch | As A | A few lines and a window to choose |
| D. Last epoch | Simplest | No selection noise, but takes whatever the last epoch is | None | No early stopping, all 40 epochs |
| E. Fewest lost, then fewest masked, then IoU, with a cap | Three keys and a cap | Low (inference): one photo decides before IoU counts | Strongest | Per-photo counts, a tie-break order and a cap |

**Recommended, A:** *score each validation photo as the site would use its mask (IoU, 1 for a correct "no object", 0
for a lost object or a false mask), and keep the epoch with the highest average over all photos.*

**Runner-up, B:** *average the weights of the run's five best epochs by that score.* The epochs can be saved during the
planned runs, so B can be compared with A afterwards without retraining. Keep it only if it beats A across seeds.

**What A does not do.** It treats a lost object and a false mask as equal, although a lost object is worse here. An
extra weight would express that, but it is a number to defend, so it is left out. Printing the lost positives and
masked negatives beside the score lets the owner see the trade when choosing among the finished runs. A run's own best
score is also slightly optimistic, being the highest of many noisy ones, so finalists need a check on photos that did
not choose the epoch.

## Not verified

- The Metrics Reloaded supplementary notes, and SAM's own checkpoint selection.
- Whether any rule here reduces lost objects in deployment: that needs per-photo results.
- That the kept epoch of `xl0_v9_s42` lost real objects in deployment: taken from the task, not re-measured.
