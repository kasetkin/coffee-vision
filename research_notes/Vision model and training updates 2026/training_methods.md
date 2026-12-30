# Training methods for small-data vision on frozen backbones (2025-2026)

Research date 2026-12-29. Unless marked otherwise, papers were read as arXiv HTML full text (the relevant sections and tables, not every page); dates are those of the arXiv version read. "Authors" = the method's own authors report it; "independent" = someone who did not propose the method. **Inference** marks this note's own reasoning, including all time and memory estimates. Verdicts: **screen**, **watch**, **no**.

**Main caveat for every classifier row:** no source measured coffee, and none starts from this project's baseline (CLS + mean patch, 1536-d, 40-patch averaging, about 0.97). Most papers report gains over a *CLS-only* probe, so part of each quoted gain is already banked.

### Summary table

| Method | Best measured effect | Cost here (inference) | Verdict |
|---|---|---|---|
| Hold out a coffee (farm folder) or a date-session | Drops from 5 to 46 points in other domains | Refits on stored embeddings, minutes once embedded | **Screen first**; it is the test that makes the others readable |
| Average a run's epochs (last k, or best k) | +0.4 to +1.9 points on small image sets (SWA); mixed or null on segmentation | No training; load, average, score | **Closed** 2026-12-30 by ML-48, [update](update_2026-12-30.md) §3; was: screen (needed its own ticket: out of scope in ML-47) |
| Average predictions of the best 5 epochs | Same mean, better worst case in 72 of 84 settings | Scoring only; 5 decoder passes at serving | **Done** in ML-48 (2026-12-30, [update](update_2026-12-30.md) §3): no better than averaged weights; was: screen as the reference for weight averaging |
| Multi-layer CLS + mean features | DTD (texture) about +4 points over CLS-only | Same forward pass; larger logistic fit | **Screen** |
| Fewer views (1, 2, 4 against 8) | No published curve found | Free: views are nested | **Screen** (a speed test) |
| Efficient/attentive probing | DINOv3 ViT-B/16: +0.4 (84.0 to 84.4, ImageNet) | Patch tokens must be kept; SGD head | **Watch** |
| Attention MIL over patches | Mean pooling equal or better on 4 of 6 mid-size tasks | Small | **No** as an accuracy lever |
| TabPFN head | Accuracy ties logistic regression; better calibration | PCA to 96-d; new dependency; 11 classes | **No** (watch for calibration) |
| Covariance pooling | No clean comparison with a linear probe | 1536-d covariance is huge without PCA | **Watch** |
| kNN / prototype head | DINOv3 ViT-B/16: 1.0 *below* linear | Free | **No** as head |
| LoRA on the ViT | +0.6 to +3.5 on small natural/texture sets with DINOv2; larger off-domain | Backward pass through every view; breaks exact-convex, one-embedding design | **Watch**, only after a bag hold-out shows a gap |
| Full fine-tuning of DINO on about 1,000 images | DINOv2: down 1.7 to 53 points | High | **No** |
| Feature-space brightness/contrast noise | Up to +4.8 at 1-shot, 0.6 at 10-shot | Near free | **Watch**; the gain fades with data |
| Mixup in feature space | Null or negative | Free | **No** |
| Generative augmentation | Positive for few-shot birds/aircraft with a fine-tuned generator; negative with newer generators alone | Needs a GPU generator | **No** |
| Muon | Better in from-scratch training; no decoder-fine-tune evidence | Extra step cost, new tuning | **Watch** |
| Schedule-free AdamW | Conflicting evidence, none at this scale | Small | **Watch**; averaging gives the same benefit post hoc |
| Token merging for DINOv3 | ViT-7B: -0.1 to -0.4 points for 1.09-1.12x; ViT-B gains little at batch 1 | Custom code | **No** |
| fp16 on the GTX 770 | Kepler has no fp16 arithmetic | n/a | **No** |
| Mahalanobis/kNN instead of the OOD probe | No paper shows it beating real negatives | Free | **No** as replacement; optional second score |

## Heads and pooling on frozen features

### Takeaway
On DINOv2/DINOv3 the published gain of a cleverer head over a linear probe is small (under 1 point on ImageNet); the credible exception is adding *intermediate layers*, which helps textures and off-domain data. The current design (frozen DINOv3 ViT-B/16 + logistic regression) has independent support in 2026.

### Cited Findings

**The current design**
- Independent: frozen DINOv3 ViT-B/16 (CLS only, L2-normalised, 384 px, no augmentation) with logistic regression on AQUA20 (20 underwater classes, 6,559 training images, 20 to 2,200 per class) reaches 91.5% macro F1 (bootstrap 95% CI 89.0-93.7) against 88.9% published for a fully trained ConvNeXt, and 81.8% with 13 images a class. It uses balanced class weights — [arXiv 2604.00313, v3 24 Aug 2026](https://arxiv.org/html/2604.00313)
- Counter-example: on emerald inclusion grading (37 images, 3 classes, leave-one-out) DINOv3 ViT-B/16 was the weakest of four matched ViT-B/16 encoders and not significant under linear probes; supervised ViT had AUC 0.768 and SigLIP2 0.735. With N=37 this is weak evidence, but it is a fine-grained *material* task — [arXiv 2605.15599, May 2026](https://arxiv.org/html/2605.15599)

**Efficient probing (EP)**
- Authors (ICLR 2026 per the search listing): ImageNet-1K, DINOv3 ViT-B/16: k-NN 83.0, linear 84.0, EP 84.4 (**+0.4**). DINOv2 ViT-B/14: 81.8 / 83.2 / 84.0 (+0.8). The large gains are on masked-image models (MAE ViT-B +7.9) — [arXiv 2506.10178, v3 18 Feb 2026](https://arxiv.org/html/2506.10178)
- Its low-shot result (5% of ImageNet: linear 49.6, EP 60.9) is on MAE, not on a DINO model — [same](https://arxiv.org/html/2506.10178)

**Multi-layer features**
- Authors: attention over the CLS and mean-patch tokens of *all* layers (ALF), 20 datasets, 9 models (DINOv2, CLIP, supervised; no DINOv3), gain over a last-layer CLS linear probe. DTD textures (1,880 training images): **+4.05 ± 1.92**, and plain *linear* on all layers gives **+4.04 ± 2.19**. Flowers (1,020 images): +0.46 attentive, -0.25 linear. Pets: +0.29 attentive, -2.01 linear. Cars +6.35, Aircraft +6.43 — [arXiv 2601.09322, v2 15 Jul 2026](https://arxiv.org/html/2601.09322)
- The same table for attention over all last-layer patch tokens: DTD +1.41, Flowers +0.41, Pets -0.23; the authors call it unstable across tasks — [same](https://arxiv.org/html/2601.09322)
- Most results are single runs; the authors say preliminary tests showed small seed variance — [same](https://arxiv.org/html/2601.09322)
- VORTEX (authors): orderless multi-depth token encodings + linear SVM on frozen ViTs beats CLS and mean pooling on most of nine texture datasets; the backbones are mostly supervised ViTs — [arXiv 2503.06368, Mar 2025](https://arxiv.org/html/2503.06368)

**Multiple-instance pooling (photo-level label)**
- Independent benchmark, frozen ViT-B/16, brain scans: mean pooling matches or beats attention MIL and 3D CNNs on 4 of 6 moderate-size tasks and trains 25x faster. OASIS-3 CT: mean 0.701, ABMIL 0.625; RSNA-1,149: 0.898 against 0.894. Attention won on white-matter disease (SmAP 0.692, mean 0.640), and the intervals overlap widely — [arXiv 2604.26807, 29 Apr 2026](https://arxiv.org/html/2604.26807)
- Attention is argued for where the signal sits in a few tiles and mean pooling dilutes it (mammography) — [arXiv 2603.09374, Mar 2026](https://arxiv.org/html/2603.09374)

**TabPFN and other tabular foundation models**
- Independent of TabPFN's makers as far as I could tell (affiliations not checked): 22,820 episodes, 14 datasets, 11 encoders including DINOv2-B. Accuracy rank: logistic regression 3.20, TabPFN 3.27 (a tie, slightly behind). TabPFN is best on calibration (NLL rank 2.12, ECE 2.93). The authors recommend logistic regression or SVM for "extremely low shot counts, high dimensions, or near-ceiling tasks" — [arXiv 2607.11007, v4 5 Nov 2026](https://arxiv.org/html/2607.11007)
- With embeddings cut to 96-d by PCA, TabPFN matches full-dimension logistic regression in mean accuracy at 100-1,000 images a class — [same](https://arxiv.org/html/2607.11007)
- TabICL pipeline on frozen features: 30 of 35 datasets show no gain over a tuned linear probe, including every foundation-model embedding set among them (DINOv2 on CIFAR-100, CUB-200, OfficeHome, iWildCam) — [arXiv 2606.02106, Jun 2026](https://arxiv.org/html/2606.02106)

**Covariance pooling**
- Authors: covariance descriptors of DINOv2-L patch features with an SPD network are comparable or better in AUC than published baselines on 7 of 11 MedMNIST sets. Simple classifiers on the same covariances do badly (Blood: 98.7 with SPDNet, 78.3 with the Riemannian-mean classifier). There is **no linear-probe baseline on the same features** — [arXiv 2511.04190, Nov 2025](https://arxiv.org/html/2511.04190)

### Inferences
- **Screen: multi-layer features.** Concatenate CLS + mean of, say, blocks 6, 9 and 12 and fit the same logistic regression. It costs no extra forward pass. It changes the embedding, so the OOD probe, the LiteRT export and ADR 0006 (`cls_mean` readout) are all touched. The plain linear version hurt on Pets and Flowers, so C must be re-examined for the wider input, and concatenation can lose.
- **Attention MIL: no.** Beans fill every patch, so the origin signal is spread, which is the case where mean pooling holds up. With 1,394 training photos and one class at 7, an attention head has few bags to learn from. Its one real use would be down-weighting bad patches.
- **Cheap variant worth adding to any refit:** average the 40 patch *embeddings* or *logits* instead of the softmax outputs. No measurement was found; it is free to compute.
- TabPFN's calibration gain could matter to the site's displayed confidence, but temperature scaling is a far cheaper first step.

### Gaps
- No paper found compares multi-layer against last-layer *classification* on DINOv3 ViT-B/16. The per-model DINOv2-B numbers of ALF are in figures and were not extracted.
- No clean measurement of covariance pooling against a linear probe on DINOv2/v3 patch tokens.
- The AQUA20 paper has pooling, resolution and classifier ablations in a supplement that was not read.
- TabPFN's class limit: up to 160 for TabPFN-3 (settled 2026-12-30, [update](update_2026-12-30.md) §6); the paper's main grid uses at most 10 classes and this project has about 11.

## Light fine-tuning against linear probing

### Takeaway
LoRA usually beats a linear probe, most clearly when the domain is far from natural photos; full fine-tuning of DINO-family models on about 1,000 images is harmful. Fine-tuning tends to cost out-of-distribution accuracy, which is exactly what this project cannot measure yet.

### Cited Findings
- Independent, VTAB-1K (1,000 training images a task), DINOv2 backbone, linear / full fine-tune / LoRA: Caltech101 89.8 / 83.2 / 92.3; DTD 74.9 / 45.2 / 78.4; Pets 93.4 / 68.7 / 94.1; Sun397 55.1 / 23.9 / 55.7; Resisc45 78.8 / 25.9 / 84.2; EuroSAT 89.2 / 66.9 / 94.2 — [arXiv 2409.16434 Table 7, v5 25 Mar 2025](https://arxiv.org/html/2409.16434)
- The same study finds tuned PEFT methods perform alike and advises a non-zero drop-path rate against over-fitting — [same](https://arxiv.org/html/2409.16434)
- DINOv3 (6.7B) on cow behaviour, 2,160 training images and 211,800 test images: frozen 76.56%, best QLoRA 83.16%. The backbone is about 78 times larger than ViT-B — [arXiv 2603.17782, Mar 2026](https://arxiv.org/html/2603.17782)
- DINOv3 on dental images: LoRA and full fine-tuning both beat frozen features on detection and segmentation; LoRA is the steadier choice on X-rays — [arXiv 2603.28297, Mar 2026](https://arxiv.org/html/2603.28297)
- DINOv3-distilled ConvNeXt-T on industrial RGB inspection: no clear advantage over ImageNet weights when frozen (Severstal 62.40 against 62.04 mIoU), but the best start once fully fine-tuned — [arXiv 2605.23472, May 2026](https://arxiv.org/html/2605.23472)
- Robustness (older, still the reference): over ten shift datasets, full fine-tuning gains 2% in distribution and loses 7% out of distribution against linear probing; linear-probe-then-fine-tune (LP-FT) is 1% better in and 10% better out than full fine-tuning — [arXiv 2202.10054, Feb 2022](https://arxiv.org/html/2202.10054)
- PEFT keeps CLIP's robustness better than full fine-tuning, and interpolating with the original weights (WiSE) improves both further — [arXiv 2409.16434](https://arxiv.org/html/2409.16434)

### Inferences
- **LoRA: watch, not screen.** In distribution there is about 0.03 of headroom and the seed spread is wider than that, so a win could not be seen on the current split. Revisit only if a coffee or session hold-out shows a real gap.
- **2 GB is probably enough for ViT-B/16 LoRA at 224 px**: weights are about 0.35 GB in fp32 (86M x 4 bytes) and activations roughly 0.1 GB an image, so batch 4-8 should fit. Untested.
- **Time is the obstacle.** The current rate is about 0.10 s a view (92 min / 52,800 views). A training step costs about 3 forward passes, so one epoch over 6,600 patches is about 35 min and 20 epochs about 11 h a seed, against 1.5 h now.
- **Cheapest version, last block only:** cache the tokens entering block 12 (201 x 768, about 0.3 MB in fp16 each; about 2 GB for unaugmented patches, about 18 GB with 8 views) and train that block and the head. No source found measures it for DINOv3 at this scale.
- Any backbone change also ends the shared embedding: the OOD probe must be refitted and the backbone re-exported.

### Gaps
- No paper found compares linear, LoRA and LP-FT on DINOv3 ViT-B with a small natural fine-grained set.
- No direct measurement of OOD *detection* before and after LoRA on DINOv2/v3. An IJCAI 2026 text on this trade-off ([PDF](https://www.ijcai.org/proceedings/2026/0948.pdf)) is a two-page doctoral summary with no image results (read 2026-12-30, [update](update_2026-12-30.md) §6).

## Augmentation with a frozen backbone

### Takeaway
The project's choices (hue 0, Planckian jitter, no mixup) agree with the evidence. No published study was found on how many augmented views a cached linear probe needs, and that is the lever that sets the classifier's 92 minutes.

### Cited Findings

**Feature-space augmentation**
- FroFA (authors, CVPR 2024; still the main reference, no 2025-2026 successor found): on cached features, geometric changes always hurt and **mixup and JPEG give no gain or worsen results**. Brightness is best: +4.8 points at 1-shot, +1.1 at 5-shot, up to +0.6 at 10-shot over an attention-pooling head — [arXiv 2403.10519, v2 Jul 2024](https://arxiv.org/html/2403.10519)
- FroFA with an attention head against an L2 linear probe at the highest shot count: DTD 82.2 against 77.3, Resisc45 91.5 against 91.0. The comparison mixes the head change with the augmentation — [same, Table 5](https://arxiv.org/html/2403.10519)

**Mixup in image space**
- Independent benchmark, few-shot birds, ResNet-50, 5-shot: baseline 52.24, mixup 48.51, CutMix 35.47. Aircraft 5-shot: 32.26, 31.45, 24.00 — [arXiv 2603.08364, Mar 2026](https://arxiv.org/html/2603.08364)

**Colour where colour is the signal**
- Planckian Jitter (authors): self-supervised training on CIFAR-100, linear evaluation on Flowers-102 at 32 px: default colour jitter 30.00%, *no* colour augmentation 36.47%, brightness/contrast only 41.96%, Planckian jitter 42.75%. The authors conclude that colour invariance harms tasks where colour matters — [arXiv 2202.07993, v3 Feb 2023](https://arxiv.org/html/2202.07993)
- The effect is **not universal**: at 224 px, default jitter beat Planckian on Flowers-102 (93.16 against 90.29) and VegFru, a fruit and vegetable set (67.63 against 65.84), and lost on CUB-200 (54.52 against 56.28) — [same, Table 3](https://arxiv.org/html/2202.07993)
- These are *pretraining* augmentations, not head-fit views, so they transfer only as an argument.

**White balance**
- Authors (ICCV 2019): wrong white balance costs ImageNet CNNs about 10-11 points of top-1. Training with white-balance augmentation, AlexNet on CIFAR-10: -0.7 points on original images, +9.2 on images with shifted white balance (tested with the same simulator that made the training images) — [arXiv 1912.06960, Dec 2019](https://arxiv.org/html/1912.06960)

**Generative augmentation**
- Independent benchmark: with a generator fine-tuned on the target classes, few-shot birds rise from 52.24 to 63.41 (5-shot) and 69.94 to 73.56 (10-shot); off-the-shelf generators give about zero (52.78, 52.32) — [arXiv 2603.08364, Mar 2026](https://arxiv.org/html/2603.08364)
- Training on synthetic images only, accuracy on real images *declines* with newer text-to-image models (13 models, 2022-2025) — [arXiv 2602.19946, v5 Jul 2026](https://arxiv.org/html/2602.19946)

### Inferences
- **Screen: a views curve.** The 8 views are drawn independently per patch, so fits with 0, 1, 2 and 4 views can be taken from the embeddings of one 8-view run at no backbone cost. If 4 views match 8 over three seeds, embedding falls from about 92 to about 46 min. The unaugmented fit is already printed beside each run.
- That curve on the current split measures little (the ceiling again); read it on a held-out coffee or session too, since augmentation should pay off there.
- **Generative augmentation: no.** A generator that does not know what Kenyan and Rwandan beans look like would invent the very cue the label depends on, and the positive results needed generator fine-tuning, which this hardware cannot do.
- **Colour strength is a legitimate question.** Planckian jitter also moves colour. A two-arm check (colour group on or off) is cheap and tests whether white-balance variation erases origin signal here.

### Gaps
- No study found on the number of cached views, on augmentation for a logistic regression over DINOv3, or on ISP augmentation evaluated on *unseen phones* in 2025-2026.

## Batch size, sampling, optimisers and schedules for a small decoder

### Takeaway
*(2026-12-30: batch size now has its own note, [batch_size.md](batch_size.md), with the same verdict: keep 8.)* No real evidence was found that a different optimiser, schedule or batch size helps when fine-tuning a small pretrained decoder on about 1,000 images. Leave the recipe alone.

### Cited Findings
- Muon, independent paired benchmark, five matched seeds, small language models and small vision transformers trained with a fixed budget: Muon lowers test loss in all 20 primary pairs; AdamW wins on time for language tasks, and Muon has higher regret when few hyper-parameter trials are possible (read as abstract only) — [arXiv 2610.21555, 15 Oct 2026](https://arxiv.org/abs/2610.21555)
- Muon on segmentation (authors of a Muon study): SegFormer **trained from scratch** on LoveDA, three seeds, mIoU 0.260-0.280 against AdamW's 0.222-0.235. Both are low, so this is not a fine-tuning result — [arXiv 2605.24770, May 2026](https://arxiv.org/html/2605.24770)
- The AMUSE paper reports that plain Muon struggles when fine-tuning an AdamW-pretrained ViT-B/16. Its own optimiser is best on a from-scratch ISIC 2018 U-Net (batch 8, 50 epochs, 5 seeds), but the baseline there is SGD, not AdamW, and the results are in a figure — [arXiv 2605.22432, v4 23 Dec 2026](https://arxiv.org/html/2605.22432)
- Schedule-free AdamW (authors) matches or beats tuned cosine schedules and won AlgoPerf's 2024 self-tuning track — [arXiv 2405.15682, Oct 2024](https://arxiv.org/html/2405.15682). A 2026 paper is reported to find it consistently behind tuned AdamW in language pretraining; that comes from a search summary and was **not verified**.
- Sampling: nnU-Net requires more than a third of each batch to contain foreground, for stability. It is a fixed heuristic, not an ablation — [arXiv 1809.10486, 2018](https://arxiv.org/pdf/1809.10486) (seen in a search excerpt)

### Inferences
- Schedule-free methods work by returning an average of the iterates, so averaging the saved epochs tests most of the same idea without a new run.
- SOAP and similar optimisers: nothing found at this scale. **No.**
- The half-negative batch is a design choice with no direct evidence either way. The negative share is testable only by retraining (about 15 h a run), so it ranks below everything free.

### Gaps
- No ablation found on the share of empty images per batch for SAM-type decoders, nor on batch size at about 1,000 images. *(2026-12-30: searched again, still none: [batch_size.md](batch_size.md) §7.)*

## Stability: checkpoint averaging, EMA, SWA, soups and ensembles

### Takeaway
*(2026-12-30: ML-48 tried this and the owner closed it; [update](update_2026-12-30.md) §3.)* Averaging the saved decoders is the best-value segmenter experiment: no training, and support in classification. The segmentation evidence is mixed and none concerns a SAM decoder, so expect less seed and epoch noise rather than a higher score.

### Cited Findings
- EMA and SWA over three seeds (independent): CIFAR-100 ResNet-18 77.63 baseline, 78.55 EMA, 78.69 SWA; Tiny-ImageNet 66.03, 67.97, 68.11. Disagreement between two seeds' predictions falls from 18.84% to 11.69% on CIFAR-100 (lowest-loss EMA). These are networks trained from scratch with SGD — [arXiv 2411.18704, Nov 2024](https://arxiv.org/html/2411.18704)
- AlgoPerf study: averaging reaches the target score in 82% of NadamW's steps on average, and works best *combined with* learning-rate annealing — [arXiv 2502.06761, Feb 2025](https://arxiv.org/html/2502.06761)
- Post-Hoc Reversal: averages **epoch-end checkpoints without changing the schedule or skipping early epochs**, as is possible here. The best epoch for the average often differs from the best single epoch, so select on the averaged model's score. SWA recovers only about half of the ensemble gain in one of their studies — [arXiv 2404.07815, v2 Oct 2024](https://arxiv.org/html/2404.07815)
- **Negative result on segmentation** (independent): retinal lesions, 31 training-set combinations. Averaging decoders or full models *across runs* "simply did not work", soups never beat the baseline, SWA did so occasionally, and a four-model prediction ensemble improved most cases — [arXiv 2405.08329, May 2024](https://arxiv.org/html/2405.08329)
- **Closest to the small-validation problem:** ε-Seg++ averages the *predictions* of the five best checkpoints. The mean equals single-best selection, but on the worst of 50 validation draws it wins in 72 of 84 settings, by up to 0.19 Dice — [arXiv 2611.32290, 24 Nov 2026](https://arxiv.org/html/2611.32290)
- Model soups: best single model 90.78, greedy soup 90.94 (ViT-G, ImageNet); runs with high learning rates may sit in different basins and spoil a uniform soup — [arXiv 2203.05482, Jul 2022](https://arxiv.org/html/2203.05482)

### Inferences
- **Proposed screen**, all on saved files, for each of the ten runs:
  1. the epoch kept today (F-beta, beta 2, at 1%);
  2. the uniform weight average of the last 10 epochs (no selection at all);
  3. the weight average of the 5 best epochs;
  4. the averaged predictions of the same 5 epochs, as the upper reference.
  Fix the list before looking. The validation photos' encoder outputs can be computed once and reused, so each arm costs decoder passes only.
- Every arm is paired with today's choice within the same run, which gives up to ten pairs. Some runs of seeds 42 and 123 stopped early and have fewer epochs, so report those apart.
- The decoder has LayerNorm and no BatchNorm (`analysis/ml47/research_checkpoint_selection.md` §3), so no statistics need recomputing. Average before the LiteRT conversion; the export then sees an ordinary decoder.
- **Averaging across seeds is riskier** than within a run. The five refined runs share a start (`xl0_v8`) and a low rate (2e-5), so they are the plausible case; the fresh runs at 1e-4 are not. Check the midpoint of two decoders first: if its validation score collapses, stop.
- **Measure the selection luck for free:** with every photo's result stored per epoch, choose the epoch on a random half of the validation photos, score it on the other half, and repeat 200 times. The gap is the optimism of picking the best of 40 epochs on 344 photos, and it shows whether averaging reduces it.
- ML-47 lists epoch averaging as out of scope, with D9's saved epochs allowing it later. That ticket was ML-48, closed to averaging on 2026-12-30 ([update](update_2026-12-30.md) §3). This was a proposal for a new ticket, before the saved epochs are deleted when ML-47 closes.
- **Classifier seed ensemble: no for now.** Averaging the logits of linear heads gives one linear head, so it would cost nothing at serving. But the seeds draw their data differently, so before scoring an averaged head, check that no member trained on the test photos.

### Gaps
- No test of weight averaging on a SAM or EfficientViT-SAM mask decoder was found. (2026-12-30: ML-48 is now one, [update](update_2026-12-30.md) §1.)

## Speed when a frozen encoder dominates

### Takeaway
Two savings are real: fewer views for the classifier, and reusing each encoder output for the segmenter. Token merging and half precision do not pay on this hardware.

### Cited Findings
- **Half precision:** NVIDIA's guide says Pascal *adds* native fp16 instructions — [Pascal Tuning Guide](https://docs.nvidia.com/cuda/pascal-tuning-guide); a forum answer says Kepler stores fp16 but computes in single precision — [NVIDIA forum](https://forums.developer.nvidia.com/t/does-kepler-tesla-k40m-support-fp16/40761). An AnandTech table lists GK104 fp16 as promoted to fp32 — [AnandTech](https://www.anandtech.com/show/10325/the-nvidia-geforce-gtx-1080-and-1070-founders-edition-review/5) (the first two read in full on 2026-12-30, [update](update_2026-12-30.md) §6; AnandTech as a search excerpt)
- **Token merging on DINOv3 ViT-7B** (authors, V100, off the shelf): CubistMerge 87.9% top-1 at 1.09x and 87.7% at 1.12x; ToMe 84.3% at the same 1.12x. ToMe breaks the rotary position layout — [arXiv 2509.21764, v2 Mar 2026](https://arxiv.org/html/2509.21764)
- **DINOv2 ViT-B/14:** native 84.5%, ToMe 83.6%, PiToMe 83.7% at about 20-22% fewer operations; measured throughput did **not** improve (1,842 images/s native, 1,340 ToMe, 1,854 PiToMe) — [arXiv 2609.34325, Sep 2026](https://arxiv.org/html/2609.34325)
- **At batch size 1 token reduction barely helps base models:** the fastest setting gains 2.2% on DeiT-B on one GPU and 11.3% on another — [arXiv 2611.41038, 30 Nov 2026](https://arxiv.org/html/2611.41038)
- REDI's "84.7% with 107 of 201 tokens" on DINOv3 ViT-B/16 uses the *true class* to choose tokens; its authors say it is not a deployable method. Without the label, the same reduction loses 0.88 points and still needs a full dense pass to rank the tokens — [arXiv 2606.31676, Jun 2026](https://arxiv.org/html/2606.31676)
- **Lower encoder resolution:** EfficientViT-SAM-L0 at 512 px has COCO box-prompted mAP 45.7 at 35 GMACs, XL0 at 1024 px 47.5 at 185 GMACs — [arXiv 2402.05008, May 2024](https://arxiv.org/html/2402.05008). These are different networks; no same-model comparison was found.
- **Cached features:** an autonomous-driving paper caches the frozen SAM encoder's output for each image and its horizontal flip, cutting epoch time by about 40% and halving memory. It does not measure the accuracy cost (search excerpt; full text not extracted) — [arXiv 2510.27047](https://arxiv.org/pdf/2510.27047)

### Inferences
- **The segmenter's ceiling is lower than "the encoder dominates" suggests.** 966 positives plus 966 drawn negatives at 0.40 s is about 13 min of the 23-min epoch. Removing the encoder entirely would give about 1.8x at best, so measure where the other 10 min go first.
- **Option A, reuse each encoding twice in a row** (two decoder steps, with different prompts, for each augmented photo). It halves encoder time per decoder step and stores nothing, so it stays within ADR 0018. To save wall time, an epoch must then show half as many augmented photos. The two steps are correlated; the accuracy effect is unknown.
- **Option B, a fixed set of K cached views.** This was the project's design before ADR 0018, which chose fresh augmentation for variety. Proposing it again contradicts that ADR. At about 2 MB a view (256 x 64 x 64, fp16), 1,401 photos x 8 views is about 22 GB.
- **Do not lower the resolution without a retrain and a mask review:** L0 is about 5x cheaper, but the owner chose XL0 at 1024 px (ADR 0015) and small lost masks are the failure that matters.
- For the classifier, the views curve above is the main lever (up to 2x at 4 views, 4x at 2).

### Gaps
- No measured comparison was found of fixed cached views against fresh augmentation for a SAM decoder.
- No token-reduction timing on Kepler or on a desktop CPU.

## Out-of-distribution detection on frozen embeddings

### Takeaway
Nothing found clearly beats a linear probe trained on real negatives. Newer distance methods are strong when *no* negatives exist, which is not this case.

### Cited Findings
- **This project's own measurement** (ResNet18 embeddings, small sets): mean source-matched AUROC 0.975 for the linear probe, 0.911 Mahalanobis, 0.866 kNN; the probe also held on a negative source it had not seen — `/workspace/docs/ood_guard_eval.md`, not a web source
- Few-shot outlier exposure: a linear classifier on ViT embeddings with **one image per outlier class** raises CIFAR-100 against CIFAR-10 from 96% to 98.7% AUROC, and ten images give 99.46%. The outlier classes were known in advance — [arXiv 2106.03004, Jul 2021](https://arxiv.org/html/2106.03004)
- Label-free Mahalanobis on frozen **DINOv3 ViT-B**: average AUROC 0.985 on small benchmarks but only 0.797 on harder near-OOD (ImageNet-200 against SSB-hard and NINCO); ViT-L reaches 0.887. The more complex local method gains little at scale. No supervised probe was compared — [arXiv 2605.05638, 7 May 2026](https://arxiv.org/html/2605.05638)
- Mahalanobis detectors vary widely between representations; the relative variant improves on the standard one in most settings — [arXiv 2510.15202, v3 Mar 2026](https://arxiv.org/html/2510.15202)

### Inferences
- **Keep the probe (ADR 0016).** Its known weakness is a kind of negative it has never seen.
- **Optional diagnostic, not a gate:** compute a relative Mahalanobis or kNN score on the stored embeddings and list photos where it disagrees with the probe. Those photos are candidates for the negative set, which the few-shot result suggests is the cheapest improvement.
- The local comparison was on ResNet18 features. Rerunning those rows on the current DINOv3 embeddings costs minutes and would settle the question for this model.

### Gaps
- No 2025-2026 paper was found that puts a linear probe with real negatives beside Mahalanobis, kNN and ViM on DINOv2/v3 embeddings.

## Evaluation: leakage and shortcuts from shared capture sessions

### Takeaway
Papers that compare random with grouped splits find drops from about 5 to over 40 points, and frozen encoders demonstrably carry camera and site traces. The current 0.97 should be read as an upper bound. A cheaper and more useful test than any training change is to hold out whole coffees or dates.

### Cited Findings

**Measured drops**
- Tree species from 25 LiDAR sources, holding out a source-species cell (5,566 trees): tree-weighted accuracy 95% to 60%, species mean 82% to 36%. In one retrained fold, removing the *same number* of random trees left 94% while removing them as a source group left 45%, so the cause is the source, not the smaller training set — [arXiv 2610.22606, 15 Oct 2026](https://arxiv.org/html/2610.22606)
- OCT images, split by image against by volume or subject: accuracy inflated by 5% to 30%, MCC by 0.07 to 0.43; on Srinivasan's set 0.899 falls to 0.603 — [arXiv 2202.12267, Sep 2022](https://arxiv.org/html/2202.12267)
- Tree photos collected by 12 teams: near-perfect validation, then gaps of up to 16.20% (DenseNet121) and 11.37% (Swin) on other teams' photos. Training on several teams' data cuts the gap to 2.82% and 1.78% — [arXiv 2603.07356, Mar 2026](https://arxiv.org/html/2603.07356)
- **A null result on plain duplicates:** in AQUA20, 5.8% of test images had near-duplicates in training, and removing them moved macro F1 by at most 0.06 points with a DINOv3 linear probe — [arXiv 2604.00313, Aug 2026](https://arxiv.org/html/2604.00313)

**Shortcuts in the features**
- PlantVillage: 8 background pixels alone give 49.0% accuracy over 38 classes (chance 2.6%) — [arXiv 2206.04374, Jun 2022](https://arxiv.org/html/2206.04374)
- ICCV 2025, 47 frozen encoders: acquisition settings can be predicted above chance with 95% of the image masked. Self-supervised models carry the least *processing* trace (JPEG, sharpening), but the gap is narrower for camera traces — [arXiv 2508.10637, v2 Apr 2026](https://arxiv.org/html/2508.10637)
- ECCV 2026 follow-up: stronger metadata-label correlation gives larger drops when the metadata shifts; mitigation can help OOD generalisation (abstract only) — [arXiv 2608.05424, 5 Aug 2026](https://arxiv.org/abs/2608.05424)
- Histopathology foundation models: site is linearly readable, and tumour accuracy falls from over 90% on uncorrelated data to below chance when site and label are fully correlated in training — [arXiv 2411.05489, Nov 2024](https://arxiv.org/html/2411.05489)

### Inferences
Tests, cheapest first. All are diagnostics beside the current split, not a new adoption gate, and none compares cameras.

1. **Hold out a coffee.** The label is the country, but the dataset has several farm folders for some countries: Brazil (Cerrado, Monte Cristo, Sul de Minas, Decaff), Ethiopia (Sidamo, Kochere, Yirgacheffe), Colombia (Pink Bourbon, Excelso), Peru, Costa Rica and Indonesia. Train without one folder and test whether its photos are still called by the right country. This asks directly whether the model learned *origin* or *these beans*. It mixes bag with farm and variety, so a drop is a lower bound on trust, not a pure bag effect.
2. **Hold out a date.** Peru Minca was shot with the same three phones on 2026-09-11 and 2026-09-24, so train on one date and test on the other. Avoid folders that are one phone on one date: holding those out is a camera hold-out, which is closed.
3. **Count-matched control.** Beside each hold-out, remove the same number of random photos of that country. Only the difference between the two is the session or bag effect (the design of the LiDAR paper).
4. **Shortcut probe.** Fit the same logistic regression to predict the *capture date* within one coffee, and predict country from background-only patches outside the bean mask. High scores show the shortcut is available, not that it is used.
5. **A new bag.** Buy one new bag for each of two or three countries and keep the photos out of every training list. The ML-4 ticket describes exactly this as its D3 and closed it **undecided**, not rejected, so it needs the owner's decision.

- Hold-outs change only which rows enter the fit. Embeddings of the affected photos can be reused, provided the 600-patches-a-class draw is handled the same way in both arms.
- `.out-of-scope/cross-camera-evaluation.md` defers (does not reject) a photo-level test metric and a seed or bootstrap noise measurement, "propose them only when asked".

### Gaps
- No paper found measures bag, lot or session hold-out for coffee origin from photos. Published coffee classifiers seen in search do not discuss it in their abstracts; their split methods were not checked.
- Whether the later mixed folders contain new bags of coffees already in the set is not recorded in what I read.
