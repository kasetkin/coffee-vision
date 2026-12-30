# ML-47: a better score for choosing the epoch, and whether F-beta is it

Research, 2026-12-25, on `ml47-segmenter-v10` at `e1ffbb5`. A recommendation for the owner, not a decision: it would
reopen D8 of [ML-47](../../docs/ml-0047_ticket_segmenter_v10.html). Follows
[`research_checkpoint_selection.md`](research_checkpoint_selection.md), which covers what frameworks do, weight averaging
and early stopping. **Inference** marks this note's own reasoning. Nothing was trained and no code was changed.

**Outcome, 2026-12-25:** the owner chose F-beta with beta 2 at a 1% threshold for now, every photo's result saved, and no
early stopping for the six runs still to train; the first four are kept and scored again (ML-47 D16-D20). D8 was not reopened.

## Summary

- **Negatives are not counted twice, but they do weigh too much.** The IoU term is averaged over the 242 bean photos
  only. The 102 negatives get the other half of the score, so one masked negative costs as much as 2.37 lost bean photos.
- **F-beta with more weight on precision would make this worse.** A masked negative is a false positive, so it is what
  lowers precision. F0.5 makes it cost about 4 lost photos. Reducing its influence needs beta *above* today's 0.65.
- **Recommended: the mean over all validation photos.** A bean photo scores its IoU, a negative scores 1 if left
  unmasked and 0 if masked. Every error then costs about the same. F1 kept the same epochs in all 9 runs replayed, and is
  harder to explain.
- **Use the live site's 1.745% threshold** for the negatives, not 8.3%.
- **No metric removes the noise.** Epoch 25 of `xl0_v10r_s42` against epoch 17 is not settled by the photo mean:
  +0.005, 95% interval -0.013 to +0.023.

## 1. What the code does today

`evaluate` in [`seg_finetune.py`](../../coffeecv/seg_finetune.py) computes

    score = (mean IoU over the 242 bean photos + share of the 102 negatives masked under 8.3%) / 2

- `hard_iou` returns 1 when prediction and label are both empty, but in validation it is only called on bean photos. IoU
  has no term for true-negative pixels either. So a correct negative is counted once.
- The weight comes from the plain average of two groups of unequal size: a lost bean photo costs 0.00207, a masked
  negative 0.00490.
- **Inference:** this is balanced accuracy with mean IoU in place of sensitivity. Balanced accuracy equals expected cost
  with costs inversely proportional to prevalence ([Metrics Reloaded v8](https://arxiv.org/pdf/2206.01653v8), pp. 73, 109),
  so the smaller group's errors cost more by design. D8's reason was that neither error is worse, which today's score does not express.

## 2. F-beta

`F = (1+b²)·TP / ((1+b²)·TP + b²·FN + FP)`; beta below 1 favours precision, above 1 recall
([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html)). With beans as the
positive class, a masked negative is the FP and a lost bean photo the FN. Near a good model one FP costs about 1/b² FN
(**inference**):

| Score | One masked negative costs, in lost bean photos |
|---|---|
| F0.5 | about 4 |
| Today (like F0.65) | 2.37 |
| **Mean over all photos** | **1** |
| F1 | about 1 |
| F2 | about 0.25 |

If "no beans" were the positive class the direction would reverse.

## 3. What similar problems use

- **Referring segmentation with "no target" images (GRES), the closest match.** Its gIoU is the mean IoU over all images:
  a correct empty mask scores 1, a false mask 0. The accuracy on each group is reported beside it
  ([paper](https://arxiv.org/pdf/2601.05244), p. 6;
  [code](https://github.com/henghuiding/ReLA/blob/3ca955198da8ace68f8980b6fcbada0791cc51c2/gres_model/evaluation/refer_evaluation.py#L126-L190)).
  The Kaggle pneumothorax and steel challenges in the earlier note do the same with Dice.
- **SAM 3** multiplies F1 on the positives by an image-level Matthews correlation
  ([paper](https://arxiv.org/pdf/2511.16719), §E.3). **Inference:** it charges a lost photo twice, once in each factor.
- **Panoptic Quality** is mask quality × F1, counting a match above IoU 0.5
  ([paper](https://arxiv.org/pdf/1801.00868), eqs. 1-2). **Inference:** with one mask per photo the 0.5 cut-off adds nothing.
- **Camouflaged objects** (OPC16K): no single score, the parts are reported apart
  ([paper](https://arxiv.org/pdf/2608.11135), p. 7).
- **Metrics Reloaded:** expected cost with the target prevalence if classes should not count equally (pp. 106-107). A
  combined score hides which part failed (p. 117).

## 4. Replay on the finished ML-47 runs

**Approximate:** from the stored per-epoch means, negatives at 8.3%. Epoch kept: mean IoU, negatives right of 102.

| Rule | `xl0_v10r_s42` | `xl0_v10r_s123` | `xl0_v10_s42` |
|---|---|---|---|
| Today | 17: 0.949, 102 | 6: 0.958, 101 | 20: 0.957, 100 |
| F0.5 | 17 | 6 | 20 |
| **Mean over photos** | 25: 0.977, 99 | 13: 0.975, 98 | 26: 0.970, 98 |
| F1 | 25 | 13 | 26 |
| F2 | 25 | 13 | 17: 0.979, 92 |
| Best IoU, at most 3 masked | 25 | 4: 0.967, 99 | 28: 0.966, 99 |

- Over the 9 independent runs with a history (six are older), F0.5 kept today's epoch in 7 and one with more negatives
  right in 2. The photo mean and F1 agreed in all 9.
- Today's choice is fragile: a weight on IoU of 0.512 instead of 0.5 already changes it in `xl0_v10r_s42`.
- `xl0_v9_s42` is the first 26 epochs of `xl0_v10r_s42`, number for number, so it is not separate evidence.

**Exact:** per photo on validation (242 + 102), at 1.745%. "Lost" is D6's: no usable mask, or IoU under 0.5.

| | `xl0_v8` | `xl0_v10r_s42` epoch 17 | epoch 25 | `xl0_v10r_s123` epoch 13 |
|---|---|---|---|---|
| Lost / masked | 5 / 7 | 10 / 1 | 3 / 6 | 4 / 5 |
| IoU of the photos not lost | 0.993 | 0.990 | 0.990 | 0.990 |
| **Mean over photos** | 0.961 | 0.961 | 0.967 | 0.968 |
| F0.5 | 0.973 | 0.988 | 0.978 | 0.980 |
| F1 | 0.975 | 0.977 | 0.982 | 0.981 |
| F2 | 0.978 | 0.966 | 0.985 | 0.983 |
| Today's formula | 0.952 | 0.970 | 0.959 | 0.963 |

- **Mean IoU here is mostly a count of lost photos:** they make up 55-81% of what it is short of 1.
- **The threshold matters.** Three of epoch 25's six masked negatives lie between 1.745% and 8.3%: the site would crop to
  them, while the score counts them right. 8.3% must not be applied to bean photos: 7 of the 242 labels are smaller than
  that. None is under 1.745%.

## 5. Noise

- 3 masked of 102 has a 95% interval of 0.6-8.4%. By a sign test, two epochs differ at the 5% level only from 6 photos to 0.
- Epoch 25 minus 17, paired bootstrap over photos: today's formula at 8.3% -0.0007 (SE 0.0095), photo mean at 1.745% +0.005
  [-0.013, +0.023]. What is clear is the trade: recall +0.029 [+0.008, +0.050], precision -0.020 [-0.039, -0.004].
- A noisy selection score is itself over-fitted
  ([Cawley & Talbot](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf)). Epochs within a few photos of each other are best treated as tied.

## 6. Recommendation

    score = (sum of IoU over bean photos, 0 if the mask is under 1.745% + negatives masked under 1.745%) / (P + N)

Log beside it: lost bean photos, masked negatives, and the IoU of the photos not lost.

- If the owner prices the errors differently, put a weight w on each negative: `(sum of IoU + w · negatives right) / (P + w·N)`.
  w = 1 is the rule above and w = 2.37 is today's. Set w from what each error costs, not from which epoch it picks.
- **ML-47 needs no retraining.** Every epoch's decoder is saved. The stored histories give the photo mean at 8.3% at
  once; 1.745% needs the saved epochs scored again on validation.
- **One limit:** the runs stop on today's score. By the photo mean, `xl0_v10r_s123` peaked at epoch 13 and stopped at 16,
  so patience 10 would have let it go on.
- **Leave the training code alone until the ten runs finish,** so that all ten follow one stopping rule.

## Limits

- Three finished ML-47 runs. Epochs 25 and 13 were singled out on these same validation photos, so their numbers are optimistic.
- Only one of the three changed choices could be checked per photo. Several lost photos show one scene, so the true intervals are probably wider.
- The photo mean depends on the validation mix (242:102). The share of bean photos among real uploads is not known.
- No source found tests these scores for choosing epochs of a SAM decoder. Polyp and skin-lesion benchmarks were not researched.
- The test split was not used to choose or tune anything here.
- The replay scripts and the new per-photo rows are scratch files outside the repo. The three runs' cards were read from
  bighome, where they are committed but not yet brought home.
