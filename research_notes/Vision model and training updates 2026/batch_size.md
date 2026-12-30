# Should the batch size change?

Research date 2026-12-30. Labels: **[measured]** comes from this project's code, cards or tickets; **[read]** means the relevant sections of the paper or code were read; **[abstract]** means only the abstract was; **[inference]** is this note's own reasoning. Papers were read as arXiv HTML.

## Answer

**No. Keep `batch_size: 8` for the segmenter.**

- **For quality: not worth changing now.** No study tests it for a SAM-type decoder on about 1,000 photos. The better general studies find that batch size itself matters little once the learning rate and the training length suit it. The segmenter's remaining errors are the same few photos in run after run, which a batch size does not address.
- **For speed: almost nothing to gain.** The card encodes one photo at a time whatever the batch size. A batch of 16 would save an estimated 2% of an epoch. The card cannot encode four photos at once.
- **For the classifier: it affects speed and memory only,** and the 32 in use is already on the flat part of the curve.
- **If it is ever tested, try 4, not 16,** with the learning rate lowered to match. That is about 48 h on `bighome` for three seeds, and it would probably show nothing on 344 validation photos. Hard negatives ([update](update_2026-12-30.md) §8, experiment 3) are a better use of the same time.

## 1. What the batch size does here

All **[measured]**, from `coffeecv/seg_finetune.py`, `params.yaml` and the cards in `models/seg/`.

| Setting | Value |
|---|---|
| Batch | 8: 4 bean photos and 4 negatives (`neg_share` 0.5) |
| Training photos | 966 with beans, 435 negatives |
| An epoch | Each bean photo once, negatives drawn with replacement: 242 steps, 1,934 samples |
| A full run | 40 epochs, 9,680 steps |
| Learning rate | Refined 2e-5, fresh 1e-4; cosine to 1e-6, stepped at every batch, no warm-up |
| Optimiser | AdamW, weight decay 1e-4, PyTorch's default betas (0.9, 0.999), not configurable |
| Loss | 20 × focal + soft Dice (smooth 1) + IoU-head error, computed per photo, then averaged over the batch |
| Point prompts | Drawn for a whole batch at a time, half of the batches |

**The code already accumulates gradients.** `_train` runs each photo forward and backward alone, divides its loss by the batch's length, and calls the optimiser once per batch. So `batch_size` means only "photos per optimiser step". It changes neither the memory used nor the work done per photo.

**For the gradient, this equals a true batch of 8,** apart from rounding. The decoder has LayerNorm and neither BatchNorm nor dropout, and no loss term mixes photos.

**What another value would change:**

| Batch | Beans + negatives | Steps an epoch | Steps in 40 epochs |
|---|---|---|---|
| 4 | 2 + 2 | 483 | 19,320 |
| **8** | **4 + 4** | **242** | **9,680** |
| 16 | 8 + 8 | 121 | 4,840 |
| 32 | 16 + 16 | 61 | 2,440 |

- The number of photos seen stays the same; the number of updates does not.
- The choice of points or no points is made for more or fewer photos at once.
- The random stream changes, so the same seed no longer gives the same negatives or points.
- An epoch's last batch is short today: 2 bean photos with 4 negatives. At 4 it would be full.

**Earlier decisions.** No ADR and no `.out-of-scope/` entry covers batch size. The value 8 dates from ML-2's plan, and ML-46 kept it on purpose, along with the rest of the recipe. All the segmenter cards from `xl0_v3` on that are still in `models/seg/` use 8, so there is no comparison to read.

**The nearest past test is of the learning rate (ML-9 D8).** A third of the rate (3e-5 against 1e-4) learned more slowly and was no steadier: 0.916–0.920 against 0.958–0.961 on validation, by the older score. **[measured]** Smaller steps did not buy stability then. A larger batch at an unchanged rate also makes training gentler, and halves the updates as well. **[inference]**

## 2. Speed and memory

| Measurement on the GTX 770 | Result |
|---|---|
| Encoder, 1 photo at a time | 0.400 s a photo, peak 1.36 GB |
| Encoder, 2 at a time | 0.419 s a photo, peak 1.46 GB: **slower** |
| Encoder, 4 at a time | Out of memory |
| Encoder with the repeatable settings in use | 0.666 s a photo |
| Optimiser step | 0.009 s |
| Peak in the ML-47 runs | 732 MiB |
| A training epoch in ML-47 | 1,330 to 1,400 s (medians of the ten runs) |

All **[measured]**: `gpu_tests/gtx770_test/results/cuda.json`, the ML-46 plan and the ML-47 cards. The first three rows and the optimiser's were timed with cuDNN's benchmark mode on, which training does not use. Encoding 2 at a time was not timed with the repeatable settings.

- **The encoder sets the pace.** 1,934 photos at 0.666 s are 1,288 s, over 90% of an epoch.
- **What a larger batch could save.** The card works ahead of the decoder within a batch and never across one, so it waits at every batch boundary, for roughly a quarter of a second. From the recorded step times:

| Batch | Estimated change an epoch | Over 40 epochs |
|---|---|---|
| 4 | about 60 s longer (4–5%) | about 40 min longer |
| 16 | about 30 s shorter (2%) | about 20 min shorter |
| 32 | about 45 s shorter (3%) | about 30 min shorter |

  These are **[inference]**; none was timed.
- **Fewer updates are not a speed gain in themselves.** They would help only if a larger batch reached the same quality in fewer *epochs*, and the epoch-budget results below point the other way.

## 3. Published evidence

### Scaling the learning rate

- **With Adam, the learning rate goes with the square root of the batch.** For a batch κ times larger, at the same number of epochs: rate × √κ, 1 − β1 and 1 − β2 × κ, and ε ÷ √κ. The theory assumes that gradient noise dominates, and covers Adam only after a warm start. On CIFAR-10 a linear rule reached similar validation accuracy but followed the small-batch run less closely — [Malladi et al., 2022](https://arxiv.org/html/2205.10287v3) **[read]**
- **Small batches need β2 changed too, on language models.** Keeping β2's memory constant in *samples* rather than steps made even a batch of 1 stable — [Marek et al., 2025](https://arxiv.org/html/2507.07101v4) **[read]**

### Does batch size change quality?

- **Mostly through the budget.** Across 168,160 models and 35 workloads, there was no evidence that larger batches harm quality; disagreements in the literature came largely from tuning and budgets. With a fixed number of **epochs**, smaller batches did better; with a fixed number of **steps**, larger ones did. On two small image sets trained almost to saturation, the difference was very small or nil. Learning rate and momentum were tuned for each batch size — [Shallue et al., 2019](https://arxiv.org/html/1811.03600) **[read]**
- **The older claim that large batches generalise worse** — [Keskar et al., 2017](https://arxiv.org/html/1609.04836) **[abstract]** — was traced to too few updates rather than to batch size — [Hoffer et al., 2017](https://arxiv.org/html/1705.08741) **[abstract]**. Full-batch training later matched SGD on CIFAR-10 once regularisation was added — [Geiping et al., 2022](https://arxiv.org/html/2109.14119) **[abstract]**. Ordinary Adam and momentum also hold up at very large batches when tuned — [Nado et al., 2021](https://arxiv.org/html/2102.06356) **[abstract]**.
- **The case for small batches.** Batches of 2 to 32 gave the best results on CIFAR and ImageNet with SGD, at a fixed number of epochs — [Masters and Luschi, 2018](https://arxiv.org/html/1804.07612) **[read, in part]**. In language models, small batches matched or beat large ones and tolerated a poorly chosen learning rate much better; the authors advise against gradient accumulation on one device — [Marek et al.](https://arxiv.org/html/2507.07101v4) **[read]**.
- **When larger helps.** The useful batch size follows the gradient's noise relative to its size, and is expected to grow late in training — [McCandlish et al., 2018](https://arxiv.org/html/1812.06162) **[read, in part]**. This noise was not measured here; doing so needs per-batch gradients, which the runs do not save.

### Fine-tuning and segmentation

- **Fine-tuning an image model, 12 datasets:** 81.8% at batch 64, falling to 77.0% at 512. But the learning rate and the epochs were fixed, so the larger batches were simply trained less — [Enomoto and Yamaguchi, 2026](https://arxiv.org/html/2601.21426) **[read]**
- **3D organ segmentation:** Dice 0.893 at batch 2, 0.904 at 16, 0.903 at 64. The learning rate was not adjusted, which the authors list as a limitation — [2022](https://arxiv.org/html/2210.13364) **[read]**
- **Brain tumours, nnU-Net:** going from 2 to 5 did not help: mean Dice 86.55 to 86.09 in cross-validation, 84.18 to 83.76 on the validation set — [Isensee et al., 2020](https://arxiv.org/html/2011.00848) **[read]**
- **SAM on medical images, few-shot:** the authors moved from batch 4 to 2 and trained for longer, citing preliminary results they do not show — [Gu et al., 2024](https://arxiv.org/html/2404.09957v3) **[read, in part]**

### What SAM-type training uses

| Work | What trains | Batch | Learning rate |
|---|---|---|---|
| [SAM](https://arxiv.org/html/2304.02643) | Whole model | 256 images (128 for ViT-B and L) | 8e-4 |
| [EfficientViT-SAM](https://arxiv.org/html/2402.05008) | Whole model | 256 ([code](https://github.com/mit-han-lab/efficientvit/blob/master/applications/efficientvit_sam/configs/default.yaml): 4 a GPU) | 1e-6 for XL |
| [SAM 2 fine-tuning example](https://github.com/facebookresearch/sam2/blob/main/sam2/configs/sam2.1_training/sam2.1_hiera_b%2B_MOSE_finetune.yaml) | Whole model, video | 1 a GPU | 5e-6 |
| [HQ-SAM](https://arxiv.org/html/2306.01567) | A small added head | 32 ([code](https://github.com/SysCV/sam-hq/blob/main/train/train.py): 4 a GPU) | 1e-3 (the code's default) |
| [MedSAM](https://arxiv.org/html/2304.12306) | Encoder and decoder | 160 ([one-GPU script](https://github.com/bowang-lab/MedSAM/blob/main/train_one_gpu.py): 2) | 1e-4 |
| [SAMRI](https://arxiv.org/html/2510.26635v2) | Decoder only, about 1.1 million masks | 1,024 | 1e-5 |
| [Gu et al.](https://arxiv.org/html/2404.09957v3) | Several choices, medical sets | 4; 2 for few-shot | 1e-4 |
| **This project** | Decoder only, 1,401 photos | 8 | 1e-4 fresh, 2e-5 refined |

The large batches go with very large datasets and many GPUs. The setups nearest in data size use 2 to 4, so 8 is not unusually small. None of these papers compares batch sizes. **[read]** for the settings only.

### Batch-wise Dice is a different change

- **Raising `batch_size` would not give it.** Dice is computed per photo here, so its weakness on bean-free photos is the same at any batch size **[measured]**. SAM 2's official loss likewise averages Dice per object — [code](https://github.com/facebookresearch/sam2/blob/main/training/loss_fns.py) **[read]**.
- **It would need new code** that pools the batch's pixels before computing Dice. Today's one-photo-at-a-time loop does not allow that as written.
- **The evidence is mixed.** In theory it handles empty labels correctly — [Tilborghs et al., 2022](https://arxiv.org/html/2207.09521) **[read]**, in the [update](update_2026-12-30.md). In the nnU-Net study above, it lowered mean Dice in five of six comparisons between otherwise equal models, by 0.04 to 0.61 points, and raised it by 0.05 in the sixth.
- It belongs with experiment 7 in the update's ranking, not here.

## 4. If the batch changed anyway

Changing `batch_size` alone changes two things at once: the noise in each step and the number of steps. A fair comparison keeps the 40 epochs and moves the learning rate by the square-root rule:

| Batch | Fresh | Refined | Betas by the same rule |
|---|---|---|---|
| 4 | 7.1e-5 | 1.4e-5 | 0.95, 0.9995 |
| 8 | 1e-4 | 2e-5 | 0.9, 0.999 |
| 16 | 1.4e-4 | 2.8e-5 | 0.8, 0.998 |

- `--lr` already exists. The batch size and the betas have no such option.
- `batch_size` sits in the shared `seg_ft` block that the training stages read, so editing `params.yaml` would mark the existing runs' stages as out of date. A test needs a per-run option, as `--lr` was added in ML-9.
- Use even numbers, so that half of the batch can be negatives.

## 5. The smallest fair test

Not recommended now. If the owner wants one:

- **Arm:** batch 4, on whichever side ML-47 adopts, with the learning rate from section 4 and everything else unchanged. Smaller is the better-supported direction when the number of epochs is fixed.
- **Baseline:** that side's existing runs at seeds 7, 1 and 2, which trained all 40 epochs with the current code. No baseline run is needed.
- **Cost:** three runs of about 16 h, so about **48 h** on `bighome`, plus a small code change and its tests **[inference]**. It is a new training recipe, so it needs its own ticket.
- **What would settle it:** the owner reads the three pairs (ADR 0002). A convincing result would favour batch 4 at all three seeds, by more than one bean photo's worth of F2 (about 0.0033), and get right some of the photos that fail in every run.

**Why it may show nothing**

- **The noise is as large as the likely effect.** Refined minus fresh at the same seed varies with a standard deviation of 0.0030 over five pairs **[measured]**. If a batch-size pair varies as much, the mean of three pairs is uncertain by about ±0.0017, so a real difference under roughly 0.004 would be hard to see **[inference]**.
- **Same seed, different draws.** The random stream changes with the batch, so pairing removes less noise than usual.
- **Late training is already steady.** Epoch-to-epoch swings are 0.0010 (refined) and 0.0030 (fresh) over epochs 30–40.
- **The errors are not random.** Ten bean photos and ten negatives account for every error of the ten kept epochs ([update](update_2026-12-30.md) §2).

## 6. The classifier

- **Embedding photos: speed and memory only.** `fit_frozen_head.py` embeds in batches of 32 (`EMBED_BATCH`) through a frozen network without gradients, so the batch cannot change what is learned beyond rounding. The value is in the resume fingerprint, so a run changed midway starts again. **[measured]**

| Embedding batch on the card | 1 | 8 | 32 (in use) | 64 |
|---|---|---|---|---|
| ms a patch | 45.2 | 32.6 | 31.8 | 31.6 |
| Peak memory, MiB | 336 | 394 | 597 | 867 |

- **Going to 64 would gain under 1%.** On `bighome`'s CPU, 8 is slightly faster than 32: 121.0 against 124.0 ms a patch in the main environment.
- **The head has no mini-batch.** It is scikit-learn's `LogisticRegression` with its default solver, lbfgs, fitted on all rows at once. **[measured]**

## 7. Not found, or not verified

- No batch-size comparison for SAM-type decoder training at about 1,000 photos, or for any frozen-encoder decoder at that size.
- The gradient noise of this training was not measured, so which side of the useful batch size 8 falls on is unknown.
- The time estimates for batches of 4, 16 and 32 were not checked by running them.
- Keskar, Hoffer, Geiping and Nado were read as abstracts only. The settings of the SAM-family works were taken from their papers and code without reading the rest.
- Validation figures only; no test score was used.
