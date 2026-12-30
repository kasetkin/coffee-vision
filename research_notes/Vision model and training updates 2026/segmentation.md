# Segmentation models and segmentation fine-tuning methods, mid 2025 to December 2026

Researched 2026-12-29. "Authors claim" = self-reported numbers. "Independent" = measured by someone other than the model's authors. Nothing was run or downloaded. No source tests any of these models on coffee beans, so every fit judgement is an inference.

## Which candidates are worth a screen, a watch, or a no?

### Takeaway
The best-supported changes are to the method, not the backbone: a separate "are there beans?" output with the mask loss switched off on negatives, and averaging of saved epochs. The strongest new model candidates are a light decoder on the frozen DINOv3 ViT-B/16 (serving) and SAM 3 / 3.1 (offline labelling only). No newer EfficientViT-SAM exists from the original group. *(2026-12-30: averaging is closed by ML-48, and the evidence for switching off the mask loss is weaker than stated here; [update](update_2026-12-30.md), §3–4.)*

### Cited Findings

Evidence for each row is in the sections below; the link here is the primary source.

| Candidate | Date | Licence | Verdict | Reason |
|---|---|---|---|---|
| Presence head + no mask loss on negatives, on the current XL0 decoder | SAM 3 paper, Nov 2025 | method | **Screen, later** (2026-12-30, [update](update_2026-12-30.md) §8) | SAM 3's ablation is about object scores, not the mask loss; SAM 2 does the latter without a comparison; frozen encoder unchanged — [SAM 3 paper, Tables 8 and 9](https://arxiv.org/html/2511.16719v2) |
| Averaging the last epochs' decoders / same-start seeds | 2025-2026 | method | **Closed** 2026-12-30 (ML-48 D9, [update](update_2026-12-30.md) §3) | Tried on 99 averages, none clearly better; before that: small consistent gain in a ViT classification study; no segmentation evidence — [ViT model zoo](https://arxiv.org/html/2504.10231) |
| Light decoder on frozen DINOv3 ViT-B/16 (PMT, SegDINO, DINO-MVR style) | Aug 2025 to May 2026 | code MIT (PMT, SegDINO); backbone DINOv3 License | **Screen** | Frozen-encoder segmentation nearly matches heavy decoders at ViT-B — [PMT](https://arxiv.org/html/2603.25398) |
| SAM 3 / SAM 3.1 as labelling tool or second opinion | 2025-11-19 / 2026-03-27 | SAM License | **Screen offline**, no for serving | Better clicks than EfficientViT-SAM in a third-party table; runs on CPU through OpenVINO — [comparison](https://github.com/HAvlani/sam3-efficientvit-distillation), [OpenVINO card](https://huggingface.co/kengboon/SAM3ov) |
| BiRefNet-V2 lite (DINOv3-S+) | paper 2026-11-08, weights 2026-12-04 | MIT + DINOv3 License | **Watch** (screen only on a rented GPU) | New and strong, but fine-tuning needs over 2 GB VRAM and about 2x XL0's compute — [repo](https://github.com/ZhengPeng7/BiRefNet-V2) |
| BiRefNet_lite (v1) in LiteRT | LiteRT export 2026 | MIT | **Watch** | Ready 1024 px fp32 TFLite file, 184 MB; a salient-object model with no notion of "beans" — [LiteRT card](https://huggingface.co/litert-community/BiRefNet-Lite) |
| SAM 2.1 Hiera-Tiny | weights 2024-09; LiteRT port 2026 | Apache-2.0 | **Watch** / cheap labelling option | Already ported to LiteRT with WebGPU demo; has an object-presence output XL0 lacks — [encoder card](https://huggingface.co/litert-community/SAM2.1-Hiera-Tiny-Image-Encoder) |
| EdgeTAM | paper Jan 2025; MediaPipe port 2026 | Apache-2.0 | **Watch** | RepViT-M1 (convolutional) encoder, 1024 px LiteRT bundle of 45.5 MB listed for WebGPU — [MediaPipe card](https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM) |
| EfficientViT-SAM3 (third party, 136M) | 2026-12-07 | none stated | **Watch**, blocked by licence | Closest successor in spirit: EfficientViT-L1 student of SAM 3 with clicks and text — [repo](https://github.com/HAvlani/sam3-efficientvit-distillation) |
| EfficientSAM3 | Nov 2025; fine-tuned weights 2026-06-11 | Apache-2.0 stated in README | **No** for now | Very weak concept accuracy in a third-party table; paper has no results — [repo](https://github.com/SimonZeng7108/efficientsam3) |
| SAM3-LiteText | Feb 2026 | Apache-2.0 stated in README | **No** | Shrinks only the text encoder; image encoder stays 463M — [repo](https://github.com/SimonZeng7108/efficientsam3) |
| Depth-Aware EfficientViT-SAM | 2026-02-12 | not checked | **No** | Doubles compute and needs a depth model; gains shown on COCO/LVIS only — [paper](https://arxiv.org/html/2602.11804v1) |
| PicoSAM3 | Mar 2026 | not checked | **No** | 96 px crops around a known box — [paper](https://arxiv.org/html/2603.11917v1) |
| EfficientTAM | Nov 2024, last push Jan 2025 | Apache-2.0 | **No** | Older, no advantage found over EdgeTAM / SAM 2.1 tiny — [repo](https://github.com/yformer/EfficientTAM) |
| EoMT with DINOv3 weights | CVPR 2025; DINOv3 support later | MIT, weights are deltas on DINOv3 | **No** as is; use PMT | Needs the encoder fine-tuned; collapses when frozen — [PMT, Table 1](https://arxiv.org/html/2603.25398) |
| JetViT-DINOv3 (hybrid linear attention) | May 2026 | weights not found | **Watch** | Would speed a DINOv3 backbone at high resolution — [paper](https://arxiv.org/html/2605.26636) |
| LoRA / late fine-tuning inside the encoder | 2025-2026 | method | **Watch** | Real gains under large domain shift, but encoder gradients do not fit this hardware — [PEFT study](https://arxiv.org/html/2502.00418v2) |

### Inferences
- *(Superseded 2026-12-30 by [update](update_2026-12-30.md) §8.)* Suggested order by cost: (1) average already saved decoders and re-score; (2) presence head and masked negative loss on the current decoder; (3) frozen DINOv3-B decoder; (4) SAM 3 on the hard photos and the wrongly masked negatives, as an offline check.
- Judge each on hard-photo misses, masked negatives and spread over epochs and seeds. Mean IoU is near its ceiling and will not separate them.

### Gaps
- No candidate has published results on bean piles, so none of these verdicts predicts a gain size.

## SAM 3 and later: what exists, and could it be a labelling or teacher tool?

### Takeaway
SAM 3 (Nov 2025) and SAM 3.1 (Mar 2026) are the only Meta releases found; 3.1 is a video-tracking speed update, not a better image model. They are too large to serve on the N100, but community exports run on a CPU at about 5 s an image, which is practical for offline labelling.

### Cited Findings
**Releases, size, licence**
- SAM 3's licence is dated 2025-11-19 — [LICENSE](https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE). SAM 3.1 was released 2026-03-27 and adds "Object Multiplex", joint tracking of many objects, about 7x faster at 128 objects on an H100 — [release notes](https://raw.githubusercontent.com/facebookresearch/sam3/main/RELEASE_SAM3p1.md)
- The release notes report only video benchmarks for 3.1 (mixed on SA-Co/VEval, better on 6 of 7 object-tracking sets); they give no single-image gain — [release notes](https://raw.githubusercontent.com/facebookresearch/sam3/main/RELEASE_SAM3p1.md)
- Meta's Hugging Face account lists `sam3` and `sam3.1` and no later promptable image segmenter (queried 2026-12-29) — [Hugging Face API](https://huggingface.co/api/models?author=facebook&search=sam&sort=createdAt&direction=-1&limit=40)
- About 850M parameters: 450M vision, 300M text, 100M detector and tracker; input 1008 x 1008 — [paper](https://arxiv.org/html/2511.16719v2)
- The SAM License grants royalty-free use, modification and distribution, requires passing the licence on with the materials or derivatives, and bars military, weapons, nuclear and espionage uses. Weights need an access request — [LICENSE](https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE), [README](https://raw.githubusercontent.com/facebookresearch/sam3/main/README.md)
- Official requirements: Python 3.12, PyTorch 2.7+, a CUDA 12.6+ GPU — [README](https://raw.githubusercontent.com/facebookresearch/sam3/main/README.md). CPU support is a pull request/issue, not a documented feature — [#627](https://github.com/facebookresearch/sam3/issues/627), [#637](https://github.com/facebookresearch/sam3/issues/637)

**Presence token (authors' ablations)**
- A learned token predicts whether the concept is in the image at all; the final score is presence score x object score — [paper](https://arxiv.org/html/2511.16719v2)
- Adding it gave +1.5 cgF1 and +0.05 on the image-level presence metric (IL_MCC). Adding hard negatives to the training data gave far more: IL_MCC 0.44 to 0.68 — [paper, §6 ablations](https://arxiv.org/html/2511.16719v2)
- With a presence token, supervising the box/mask **object scores** only on images that contain the concept beat supervising them negatively on absent ones: cgF1 54.0 vs 52.2, IL_MCC 0.82 vs 0.81 — [paper, Table 9](https://arxiv.org/html/2511.16719v2)
- For click and box prompts the presence score is fixed to 1, so it acts only with text or exemplar prompts — [paper, §C.2](https://arxiv.org/html/2511.16719v2)

**Clicks compared with SAM 2.1 and EfficientViT-SAM**
- Authors, 37 datasets, mIoU at 1 / 3 / 5 clicks: SAM 2.1 L 66.4 / 80.3 / 84.3; SAM 3 66.1 / 81.3 / 85.1. Speed 93.0 vs 43.5 FPS — [paper, Table 6](https://arxiv.org/html/2511.16719v2)
- Third party (the authors of a competing student model), COCO 1-click / 3-click / box: SAM 3 67.1 / 80.8 / 79.9; EfficientViT-SAM (a 48M variant, not XL0) 56.8 / 74.1 / 78.9. On HQSeg-44K: 56.5 / 84.7 / 79.6 vs 58.0 / 79.6 / 79.0 — [EfficientViT-SAM3 README](https://github.com/HAvlani/sam3-efficientvit-distillation)
- Independent, medical data: SAM 3 is clearly better than SAM 2.1 B+ on a single click; the gap narrows with more clicks or a box, and sometimes reverses — [arXiv 2511.21926](https://arxiv.org/html/2511.21926v1)

**Running it offline**
- An OpenVINO export of SAM 3.1 reports about 8.5 s an image in fp32 and 5.2 s with INT8 weights on an unnamed Intel CPU; files are 3.25 GB and 0.84 GB. Community measurement — [model card](https://huggingface.co/kengboon/SAM3ov)
- The same card tests small piles of similar items (10-21 images each), F1 at IoU 0.5 with a text prompt: potatoes 1.000, candies 0.992, **nuts 0.698**; nuts rise to 0.874 in "canvas" (visual prompt) mode — [model card](https://huggingface.co/kengboon/SAM3ov)
- An ONNX export splits the model into an image encoder run once (0.4 s on an RTX 3070) and a roughly 10 ms click decoder, supports CPU, and notes that the fp32 image graph fills an 8 GB card — [model card](https://huggingface.co/wW-Ww/sam3-ONNX)

**Zero-shot text is unreliable on niche subjects; adaptation helps**
- Eleven farm classes, text prompt only: mean IoU 25.27, rice 0.00, bean leaf 4.81. Adding point prompts derived from about 29 labelled examples a class raised the mean to 59.24, rice to 39.93, with no training (authors claim) — [SegRAG, May 2026](https://arxiv.org/html/2605.17630)
- Wording matters: in pathology, specialist terms gave 3.00 mIoU and a general term 68.15 on the same dataset — [arXiv 2604.18225](https://arxiv.org/html/2604.18225)

**Efficient variants, existence checked**

| Model | Exists? | Facts |
|---|---|---|
| EfficientSAM3 | Yes, weights public | 89-95M parameters, students use EfficientViT, RepViT or TinyViT; ONNX export exists — [README](https://raw.githubusercontent.com/SimonZeng7108/efficientsam3/main/README.md). The paper (v1) defers all results to a later version — [paper](https://arxiv.org/html/2511.15833). Third-party COCO concept mask AP 10.7 vs SAM 3's 51.2 — [comparison](https://github.com/HAvlani/sam3-efficientvit-distillation) |
| SAM3-LiteText | Yes, weights public | 550-631M parameters, vision encoder unchanged at 463M — [README](https://raw.githubusercontent.com/SimonZeng7108/efficientsam3/main/README.md) |
| EdgeTAM | Yes | SAM 2 variant, 16 FPS on an iPhone 15 Pro Max; does SAM-style still-image prompts — [README](https://github.com/facebookresearch/EdgeTAM) |
| EfficientTAM | Yes | Plain light ViT encoder; no update since Jan 2025 — [repo](https://github.com/yformer/EfficientTAM) |
| SAM 2.1 tiny | Yes | LiteRT encoder 80 MB fp16, 1024 px input, 178-208 ms on a Galaxy S26 GPU — [card](https://huggingface.co/litert-community/SAM2.1-Hiera-Tiny-Image-Encoder); decoder about 10 ms, browser WebGPU 7.9 ms on an M4 Max — [card](https://huggingface.co/litert-community/SAM2.1-Hiera-Tiny-Mask-Decoder) |
| PicoSAM3 | Yes (paper) | 1.3M parameters, 96 px input, the prompt is a crop around a box — [paper](https://arxiv.org/html/2603.11917v1) |

- **Conversion warning:** the first LiteRT build of the SAM 2.1 decoder ran fully on the GPU, matched on desktop, and gave silently wrong masks on a Pixel 8a GPU (correlation 0.265). The cause was the shape of the attention tensors, not fp16; keeping the batch dimension fixed it — [decoder card](https://huggingface.co/litert-community/SAM2.1-Hiera-Tiny-Mask-Decoder)

### Inferences
- Best use of SAM 3 here: precompute image embeddings offline, then click interactively against the small decoder. That needs no GPU for a few hundred photos.
- Second use: run text plus one exemplar on training candidates and flag disagreements with the current segmenter. The nuts result (0.698) warns against trusting text alone on a pile.
- SAM 3's click gain over EfficientViT-SAM is about 10 points at one click on COCO and about 5-7 at three. The project's fine-tuned decoder may differ either way, so replay the owner's logged clicks before switching.
- Because presence is fixed to 1 for clicks, switching to SAM 3 clicks does not by itself give empty masks.
- Of the small variants, SAM 2.1 tiny and EdgeTAM are the plausible N100 candidates, since LiteRT GPU ports exist. Neither has an N100 timing.

### Gaps
- No source gives RAM use for SAM 3 on a 16 GB CPU host, and the OpenVINO card does not name its CPU.
- The OpenVINO and ONNX exports are community work and were not checked beyond their cards.
- The effect of the SAM License on masks used as training labels is not addressed explicitly in the text read; not legal advice.

## What is new on EfficientViT-SAM and EfficientViT, and what defects are reported?

### Takeaway
The official repository has been quiet since September 2025, with no new SAM weights. One open 2026 report matters: XL0 has extremely large internal activations, which makes fp16 risky. The project's fp32 serving is the safe choice.

### Cited Findings
- Last commits: README edits on 2025-09-05 and 2025-04-24 — [commit history](https://github.com/mit-han-lab/efficientvit/commits/master). Licence Apache-2.0 — [repo](https://github.com/mit-han-lab/efficientvit)
- XL0 reference figures: 117.0M parameters, 185 GMACs at 1024 px, COCO mAP 47.5 — [official README](https://raw.githubusercontent.com/mit-han-lab/efficientvit/master/applications/efficientvit_sam/README.md)
- **Defect report, 2026-05-07:** the L2 checkpoint gives NaNs under fp16 autocast; L0 and L1 do not. The reporter found XL0 and XL1 "even worse", with extremely large activations throughout the model, not only in the linear attention. One user's report; the API returned no maintainer reply — [issue #184](https://github.com/mit-han-lab/efficientvit/issues/184)
- Consistent with it: a December 2026 third-party fp16 conversion of XL0 had to keep most of the model in fp32 (only 11 of 279 tensors are fp16) — [model card](https://huggingface.co/fastforks/efficientvit-sam-xl0-fp16)
- That project folds 44 BatchNorm layers into neighbouring layers and reports XL0 at 28.2 ms originally, 16.8 ms in its portable version, on an RTX 5060 Ti; its own benchmark — [model card](https://huggingface.co/fastforks/efficientvit-sam)
- **Depth-Aware EfficientViT-SAM** (2026-02-12) adds a depth encoder to L2 and trains on 11.2k images. Parameters go from 61.3M to 118.7M and throughput from 62.8 to 31.9 images/s — [paper](https://arxiv.org/html/2602.11804v1)
- An arXiv search for the exact name returned only two 2026 papers: that one and an apple-harvesting robot (2026-06-12) — [arXiv API query](https://export.arxiv.org/api/query?search_query=all:%22EfficientViT-SAM%22&sortBy=submittedDate&sortOrder=descending&max_results=25)
- **EfficientViT-SAM3** (weights 2026-12-07, MIT student authors, separate from the original repo): EfficientViT-L1 encoder of 51.3M, 136M in total, clicks, boxes, text and exemplars. COCO 1-click / 3-click / box 60.4 / 74.7 / 73.9, so better than EfficientViT-SAM on clicks and worse on boxes — [README](https://github.com/HAvlani/sam3-efficientvit-distillation). GitHub detects no licence — [API](https://api.github.com/repos/HAvlani/sam3-efficientvit-distillation)
- **JetViT** (May 2026) replaces most full attention in DINOv3 with linear and window attention. Base with 2 full-attention blocks: 12.86 to 8.27 ms on an H100, ADE20K 50.32 to 49.85 mIoU. Plain ReLU linear attention, EfficientViT's kind, was its weakest variant (Cityscapes 65.17 vs 73.12 for its best) — [paper](https://arxiv.org/html/2605.26636)

### Inferences
- Keep the XL0 encoder in fp32 on every runtime, including training on the GTX 770, unless each layer is checked. A WebGPU fp16 mode is a poor speed lever for this model.
- Check that BatchNorm folding is already done in the LiteRT export. Converters often do it, so the gain may be zero.

### Gaps
- No official successor to EfficientViT-SAM was found. JetViT weights were not located.
- Issue #184 was not reproduced here.

## Could a non-promptable model, or one shared DINOv3 backbone, replace it?

### Takeaway
Evidence supports segmentation from a frozen DINOv3 ViT-B/16 with a light trained decoder, so sharing the **weights** is credible. Sharing the **computation** is not possible as the classifier works today, because it reads 224 px patches cropped after segmentation.

### Cited Findings
**For a shared frozen backbone**
- PMT (2026-03-26, CVPR 2026 workshop, MIT code) is built for this: a small transformer decoder over frozen DINOv3 so one encoder serves several tasks — [paper](https://arxiv.org/html/2603.25398), [repo](https://github.com/tue-mps/pmt)
- At ViT-B, 640 px, COCO PQ: 52.8 for PMT vs 53.6 for the much heavier adapter plus Mask2Former, at 262 vs 64 FPS. The gap is 4.3 PQ at ViT-S and 0.3 at ViT-L — [PMT, Table 4](https://arxiv.org/html/2603.25398)
- Most of the gain comes from the plain decoder (6.8 to 53.7 PQ) and from feeding it features of several encoder depths (to 55.9) — [PMT, Table 2](https://arxiv.org/html/2603.25398)
- DINO-MVR (May 2026) trains only small MLP probes on frozen DINOv3 ViT-B/16: Dice 0.895 on Kvasir-SEG (1,000 images in all) and 0.897 on ISIC with 800 training images, at 512 and 1024 px. A linear probe was clearly worse than an MLP — [paper](https://arxiv.org/html/2605.07221)
- SegDINO (Aug 2025, MIT code): frozen DINOv3-S, 2.21M trainable parameters, Kvasir Dice 0.8765 at 256 px — [paper](https://arxiv.org/html/2509.00833v1)
- Blueberries (Mar 2026): frozen DINOv3 with a light head segments fruit and bruises, improving with backbone size on the test set (ViT-B 68.0 mIoU on 799 bruise training images). The 16 px patch grid limits fine localisation — [paper](https://arxiv.org/html/2603.02419v1)
- On empty masks, the training-free DINOv3 method INSID3 returned a correct empty mask on 85% of 4,000 pairs without the object; the SAM-based one-shot methods it compared cannot return one — [INSID3, Table 10](https://arxiv.org/html/2603.28480)

**Against, or limits**
- EoMT's encoder-only design collapses with a frozen encoder: 6.8 PQ vs 56.4 for the adapter baseline — [PMT, Table 1](https://arxiv.org/html/2603.25398)
- BiRefNet-V2 measured the cost of freezing DINOv3-L fully against tuning its last 6 blocks: 0.9198 vs 0.9328 maxF. Tuning everything was worse still (0.9113). Its metric rewards hair-thin detail — [paper, §IV-E](https://arxiv.org/html/2611.11272)
- DINOv3's licence permits commercial use, requires passing the licence on, and bars military and similar uses — [LICENSE](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md)

**BiRefNet-V2 and other foreground segmenters**
- Paper 2026-11-08, weights 2026-12-04, ONNX 2026-12-07. DIS5K maxF 0.936 against 0.896 for v1, 50 epochs instead of 600 (authors claim) — [repo](https://github.com/ZhengPeng7/BiRefNet-V2)
- Lite model: DINOv3-S+, 35.4M parameters, 16.2M trainable, 0.39 TMACs at 1024 px, maxF 0.911. With ViT-B: 94M, 0.79 TMACs, 0.917 — [repo](https://github.com/ZhengPeng7/BiRefNet-V2)
- The default (L) model needs 6.5 GB of GPU memory to train at batch 1. Only benchmark weights are out; the authors say to use v1's general weights in applications for now — [repo](https://github.com/ZhengPeng7/BiRefNet-V2)
- Its failure cases are about deciding **what counts as the object**, not edges — [paper, §VI](https://arxiv.org/html/2611.11272)
- BiRefNet_lite v1 has a 184 MB fp32 LiteRT file at 1024 px; the card shows CPU use only — [card](https://huggingface.co/litert-community/BiRefNet-Lite)

### Inferences
- **Compute, own arithmetic:** DINOv3 ViT-B/16 costs about 185 GMACs at 640 px and 107 at 512 px, against XL0's published 185. The same formula plus BiRefNet's decoder reproduces its published 0.79 TMACs at 1024 px. So a 512-640 px DINOv3-B encoder should cost about the same as XL0's or less; the decoder comes on top, and equal GMACs do not guarantee equal time on the N100.
- **What sharing saves:** one set of weights to load and one model to convert and check. It does not remove a forward pass: the segmenter needs the whole photo, the classifier needs 224 px patches of the crop.
- **Mask detail:** a 16 px grid at 640 px is coarse for thin objects, but the target is one large region used for a crop, so it should matter little.
- **Why it might help the real weakness:** DINOv3 features carry object meaning, while EfficientViT-SAM was trained to copy SAM's class-agnostic features. That should favour rejecting other seeds and finding unusual bean photos. Plausible, not shown by any source.
- **Training fits the hardware:** frozen features can be cached, and flips, rotations and colour changes can be cached as a few views. The project's rule against caching augmented views (ADR 0018) would have to be waived for a screen.
- Point prompts would be lost, so this would replace the serving model and not the labelling model.
- Salient-object models answer "what stands out", so without fine-tuning they would mask other seeds and cups. BiRefNet's own failure analysis points the same way.

### Gaps
- No paper was found running one frozen DINOv3 for segmentation and classification of the same photos.
- No published N100, WebGPU or LiteRT timing for DINOv3-B at 512-640 px.
- Whether PMT's code runs on torch 1.13.1 was not checked; a small MLP or convolutional decoder is the safer first screen.

## Which few-data fine-tuning methods help, especially for empty masks and stability?

### Takeaway
The clearest finding for this project concerns negatives: separate "is it there?" from "where is it?", and do not train the mask on negatives. Encoder LoRA helps under a large domain shift, but does not fit this hardware.

### Cited Findings
**Empty masks and negatives**
- SAM 3: presence token plus object scores (not the mask loss; corrected 2026-12-30, [update](update_2026-12-30.md) §4) supervised only on positives beat negative supervision (54.0 vs 52.2 cgF1), and hard negatives were the larger lever (IL_MCC 0.44 to 0.68) — [paper](https://arxiv.org/html/2511.16719v2)
- SAM 2 does the same: on frames without the object it does not supervise the masks, only the head that predicts whether a mask should exist — [SAM 2 paper](https://arxiv.org/pdf/2408.00714)
- Gating by an image-level detection head, prostate CT slices (Feb 2026, preprint, authors claim): Dice loss 0.013 with the gate vs 0.732 without. A very large gap on one small dataset — [arXiv 2602.02471](https://arxiv.org/abs/2602.02471)
- Dice computed per image gives almost no useful gradient on an empty label unless the smoothing term is chosen for it; reducing over several batch elements also fixes it — [Tilborghs et al., MICCAI 2022](https://arxiv.org/abs/2207.09521). A 2026 paper repeats the analysis: for an empty region the Dice gradient vanishes as smoothing goes to 0 and otherwise depends on the arbitrary constant — [UnionCE](https://arxiv.org/html/2609.30223)

**Encoder adaptation**
- 12 biomedical datasets, mostly 49 to 3,049 images: LoRA is the best parameter-efficient method overall but only matches full fine-tuning. Memory is set by activations, so LoRA saves little; freezing the encoder is the one large saving. The authors recommend freezing it on CPU-class hardware and "late" LoRA on consumer GPUs — [PEFT study](https://arxiv.org/html/2502.00418v2)
- TopoLoRA-SAM (Jan 2026): encoder LoRA added +4.2 Dice over decoder-only tuning (the text does not say on which datasets; three of its five are retinal-vessel sets of 20-40 images). On Kvasir (1,000 images) plain networks were as good (U-Net 0.922, theirs 0.930). The paper is inconsistent: its text gives 0.900 for that 0.930 — [paper](https://arxiv.org/html/2601.02273)
- SAM 3 on tomatoes (Jul 2026, 68k synthetic images): fruit IoU 52.7 zero-shot, 61.0 with LoRA, 65.6 with full fine-tuning — [SYNTOM](https://arxiv.org/html/2607.18576)
- A community SAM 3 LoRA trainer needs 16 GB of VRAM and adds prompts that must return nothing as hard negatives — [repo](https://github.com/Sompote/sam3_lora)

**Prompt-free or learned prompts**
- A prompt-free SAM 2 (May 2026) feeds fixed tokens in place of a user prompt and trains only adapters: Kvasir 85.84 mIoU vs 82.99 for its SAM 2 baseline; a U-Net scored 86.58 — [arXiv 2605.05979](https://arxiv.org/html/2605.05979)

**Stability across epochs and seeds**
- Averaging the last five epochs' weights gave small but consistent gains in most cases, even over the best of the five. Averaging across seeds helped only sometimes. ViT-S on CIFAR-100, not segmentation — [model zoo paper](https://arxiv.org/html/2504.10231)
- Blending fine-tuned with original weights had mixed results on SAM 3: LoRA 0.610 to 0.612, full fine-tuning 0.656 down to 0.598 — [SYNTOM, Table 3](https://arxiv.org/html/2607.18576)
- MonoSoup (Feb 2026) reweights a single checkpoint's update for robustness; tested on CLIP and language models only — [arXiv 2602.09689](https://arxiv.org/abs/2602.09689)

### Inferences
- **The project's loss has the documented Dice weakness.** In `coffeecv/seg_finetune.py`, Dice is per photo with smoothing 1. On a negative it equals 1 - 1/(S+1), where S is the summed mask probability, so its gradient is 1/(S+1)²: near zero for a badly wrong mask, strong only once the mask is almost gone. Half of every batch is negatives. This could contribute to the epoch-to-epoch swings; it is a hypothesis to test.
- **The IoU head is not a presence signal.** Its target is 1 on a negative correctly left empty, so a high score means "my mask is right", not "beans are here".
- **Proposed screen:** add one output token or a small MLP on the pooled encoder embedding, trained with binary cross-entropy on all photos; apply focal and Dice only on positives; at serving, empty the mask when presence is below a threshold chosen on validation. It is small, trains at the current cost, and turns the "loses beans vs masks negatives" trade into one adjustable number.
- A cheaper variant is to keep focal on negatives and drop only Dice there.
- *(Done and closed 2026-12-30 by ML-48, [update](update_2026-12-30.md) §3.)* **Free first test:** ML-47 saves every epoch's decoder. Average the last five of a run, and the five seeds that share a starting decoder, then re-score validation and the hard photos. An exponential moving average during training is the follow-up if it helps.
- A learned prompt in place of the fixed box has weak evidence and low expected gain, since the box never changes and the decoder is already trained around it.
- More hard negatives, chosen from what the model wrongly masks, has the strongest numeric support of any lever found.

### Gaps
- No study was found of EfficientViT-SAM decoder-only fine-tuning with empty images.
- No segmentation study was found of weight averaging or seed variance at about 1,000 images. (2026-12-30: ML-48 has since measured averaging here, [update](update_2026-12-30.md) §1.)
- The presence results come from very large training sets. Transfer to 435 negatives is untested.

## Which results come from agriculture, grain, seeds, food or granular piles?

### Takeaway
Nothing found segments a pile of beans, seeds or grain as one region with a 2025-2026 foundation model. The nearest evidence is mixed: piles of household items work well with SAM 3, while farm classes fail on text alone.

### Cited Findings
- SAM 3.1 on small sets of potatoes, candies and nuts: F1 1.000, 0.992 and 0.698 with text; nuts 0.874 with visual prompts. 10-21 images each, community measurement — [OpenVINO card](https://huggingface.co/kengboon/SAM3ov)
- SAM 3 on 11 farm classes: 25.27 mIoU with text, 59.24 with example-derived points — [SegRAG](https://arxiv.org/html/2605.17630)
- SAM 3 on tomato fruit: 52.7 to 65.6 IoU after fine-tuning. Networks trained from scratch on the same synthetic images scored far lower on real photos (SegFormer 22.6, EoMT 1.5) — [SYNTOM](https://arxiv.org/html/2607.18576)
- Frozen DINOv3 on blueberry fruit and bruises, 68-69 mIoU — [arXiv 2603.02419](https://arxiv.org/html/2603.02419v1)
- SAM 3 held its food and drink domain out of training as a test: machine-made labels checked by AI verifiers nearly matched human ones at scale — [SAM 3 paper, §6 and §A.3](https://arxiv.org/html/2511.16719v2)
- ImageGrains 2.0 (2026) fine-tunes Cellpose-SAM to outline each sediment grain — [Earth Surface Dynamics](https://esurf.copernicus.org/articles/14/527/2026/)
- Public coffee-bean sets found on Roboflow Universe are bean-level detection or defect sets, for example one with three classes under CC BY 4.0 — [example](https://universe.roboflow.com/green-coffee-bean-classification/green-coffee-bean-segmentation)

### Inferences
- Grain-level models (ImageGrains, Cellpose-SAM) solve a different task: they outline each particle, where the project needs one region.
- The farm results support example-based or fine-tuned prompting over text alone. They also support pretrained features over training a small network from scratch.

### Gaps
- The Roboflow sets' image quality, licences and provenance were not checked beyond search results.
- Food segmentation papers from 2026 (for example BenchSeg, arXiv 2601.07581) appeared in search but were not read.
