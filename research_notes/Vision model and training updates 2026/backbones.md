# Backbones that could replace a frozen DINOv3 ViT-B/16 (August 2025 to December 2026)

Searched 2026-12-29. "Authors" marks a claim by the model's own makers; "independent" marks a third party. Anything read only as a search summary, not on the page itself, is marked **snippet only**. No weights were downloaded and nothing was run.

## Which new backbones appeared, and which are worth a screen?

### Takeaway
Three ViT-B-cost candidates are worth a screen: **C-RADIOv5-B** (released 2026-12-28, one day before this search), **LingBot-Vision B and S** (July 2026) and **TIPSv2-B/14** (April 2026). No candidate has published evidence of beating DINOv3 ViT-B/16 on fine-grained or texture classification with frozen features. No MobileNetV4 distilled from DINOv3 was found.

### Verdicts

| Candidate | Released | Size, input | Licence | Main published evidence against DINOv3-B | Verdict |
|---|---|---|---|---|---|
| C-RADIOv5-B | 2026-12-28 | 86M, /16, 1 CLS + 8 registers, RoPE | NVIDIA Open Model License, commercial use allowed | none like for like; kNN 85.12 at 512 px | **Screen**, first for quality |
| LingBot-Vision B/16 | 2026-07 | 86M, /16 | Apache-2.0 on the card; Lightly says DINOv3 terms also apply | linear 85.05 v 84.79, kNN 82.32 v 83.21 (authors) | **Screen** |
| LingBot-Vision S/16 | 2026-07 | 21M, /16 | as above | S size: linear 82.22 v 80.37 for DINOv3-S (authors) | **Screen**, first for speed |
| TIPSv2 B/14 | 2026-04 | 86M, /14, 2 global tokens | Apache-2.0 | kNN 79.8 (authors), below DINOv3-B's 83.0 to 83.2 in other papers | **Screen**, low expectation; ready LiteRT file |
| SigLino-30M, -70M | 2026-03 weights | 30M, 70M, /16 | Apache-2.0 | none at ViT-B; DTD kNN 75.74 and 77.34 at 512 px (authors) | **Watch**, or a second-round speed screen |
| EUPE ViT-B, S, T; ConvNeXt T, S, B | 2026-03 | 86M, 21M, 6M; 29M to 89M | FAIR Noncommercial Research License | B: kNN 84.1 v 83.0; S: 78.2 v 78.6 (authors) | **Watch**: licence is the blocker |
| DINOv3 ConvNeXt-T, S, B (official) | 2025-08 | 29M, 50M, 89M | DINOv3 License | T: IN-ReaL 86.6 at 256 px v ViT-S 87.0 (different settings) | **Watch**: only if convolutions run much faster on the target |
| Lightly ViT-T/16, T+/16 (DINOv3 students) | in the docs by v0.15 to 0.17 | tiny | DINOv3 terms | no accuracy found | **No**: S/16 already loses clearly in-house |
| VECA-B | 2026-05 | ViT-B-like, core attention | no licence on the repository | DTD 77.01 v 80.32, Aircraft 74.47 v 81.97 | **No** |
| C-RADIOv3-B | 2025-06 | ViT-B/16 | NVIDIA Open Model License | independent: DTD 81.54 v 80.32, but CUB 81.14 v 89.82, Aircraft 52.18 v 81.97 | **No**: superseded by v5-B |
| C-RADIOv4 | 2026-01 | SO400M and H only | NVIDIA Open Model License | kNN near DINOv3 H+ (authors) | **No**: too large |
| SigLIP 2 B/16 | 2025-02 | 86M | Apache-2.0 | independent: DTD 75.32, CUB 78.41, Aircraft 62.80 | **No** |
| MoE-ViE B/16 | 2026-08 | 0.5B total, 0.1B active | CC BY-NC 4.0 | zero-shot only | **No**: CUDA/Triton kernels |
| V-JEPA 2.1 B | 2026-03 | ViT-B/16 | mostly MIT | ADE20K 41.38 v 51.74 (LingBot authors) | **No** |
| Franca B/14 | 2025-07 | 86M | not read | kNN 63.45 v 83.21 (LingBot authors) | **No** |
| Web-SSL | 2025-04 | 300M and up | CC BY-NC 4.0 | 7B: Fine-S 90.2 v 93.0 for DINOv3-7B | **No** |
| AIMv2 | 2024-11 | Large and up | Apple licences | 3B: Fine-S 92.9 | **No**: no ViT-B found |

### Cited Findings

**C-RADIOv5-B**
- NVIDIA's release list dates C-RADIOv5 (H and B) to 2026-12-28 — [RADIO README](https://github.com/NVlabs/RADIO)
- ViT-B/16, width 768, 85,651,968 backbone parameters; 1 CLS token and 8 registers; 2D rotary embedding on 75% of each head's channels; no learned position embedding. Trained from C-RADIOv5-H, with adaptor heads for SigLIP2 so400m, DINOv3-7B, SAM ViT-H and Depth Anything 3 — [model card](https://huggingface.co/nvidia/C-RADIOv5-B)
- Authors' table, C-RADIOv3-B then v5-B: ImageNet kNN 81.64, 85.12; zero-shot 71.01, 81.10; ADE20K 50.79, 53.18. Measured with the shorter side at 512 px and k = 20. The card has no DINOv3 column and no fine-grained set — [model card](https://huggingface.co/nvidia/C-RADIOv5-B)
- The card says the model is ready for commercial use. The licence grants use, public display and distribution; redistributing the model requires a copy of the agreement and a notice — [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
- The model code uses RoPE, GELU, LayerScale and PyTorch `scaled_dot_product_attention` when flash-attn is absent — [vision_transformer_navit.py](https://huggingface.co/nvidia/C-RADIOv5-B/blob/main/vision_transformer_navit.py)

**LingBot-Vision**
- Self-supervised ViT-g on about 161M images, distilled to L, B and S (arXiv 2607.05247, July 2026) — [paper](https://arxiv.org/abs/2607.05247)
- Table 5 (authors), ImageNet linear / kNN. B: DINOv2 84.27 / 82.17, DINOv3 84.79 / 83.21, SigLIP 2 82.47 / 79.47, Franca 78.45 / 63.45, LingBot 85.05 / 82.32. S: DINOv2 80.76 / 79.11, DINOv3 80.37 / 79.33, LingBot 82.22 / 78.98. L: DINOv3 87.31 / 85.27, LingBot 86.38 / 83.62 — [paper HTML](https://arxiv.org/html/2607.05247)
- Card licence: Apache 2.0 — [ViT-B card](https://huggingface.co/robbyant/lingbot-vision-vit-base). Lightly states that the DINOv3 licence terms also apply, because the models are "built on DINOv3" — [LightlyTrain docs](https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html)
- LightlyTrain loads the weights as `dinov3/vitb16-lingbot` and `dinov3/vits16-lingbot` — [LightlyTrain docs](https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html); timm added LingBot-Vision on 2026-08-11 — [timm README](https://github.com/huggingface/pytorch-image-models)

**TIPSv2**
- arXiv April 2026, CVPR 2026; B/14 has 85.7M vision parameters and ImageNet kNN 79.8 (L/14: 82.5) — [TIPS README](https://github.com/google-deepmind/tips)
- Authors' comparison with DINOv3 is at ViT-L only: TIPSv2 leads 4 of 6 metrics, loses ADE20K (51.4 v 54.9) and zero-shot ImageNet (79.7 v 82.3). The authors say their models "do not perform as well in ImageNet classification" — [paper HTML](https://arxiv.org/html/2604.12012)
- Fine-grained retrieval (UnED, which includes Food2k and iNat), giant size: TIPSv2 67.0, TIPS 68.2, DINOv2 62.7; no DINOv3 row — [paper HTML](https://arxiv.org/html/2604.12012)
- A ready LiteRT encoder exists at 224 and 448 px, Apache-2.0. The FP32 file at 224 px matches PyTorch on zero-shot top-1 (65.78%) and runs fully on LiteRT's WebGPU backend at 11 ms on an Apple M4 Pro. Input is RGB divided by 255, with no mean/std normalisation. Outputs: two global tokens and 256 patch tokens — [LiteRT card](https://huggingface.co/litert-community/TIPSv2-B14-LiteRT)

**EUPE (Meta)**
- March 2026; Table 1, ViT-B, ImageNet kNN at 224 px, k = 10: EUPE 84.1, SigLIP2 83.2, DINOv3 83.0, RADIOv2.5 81.9, PEcore 79.7. Table 5: ViT-S 78.2 v DINOv3-S 78.6; ViT-T 66.3 — [paper HTML](https://arxiv.org/html/2603.22387v2)
- The authors say DINOv3 "lacks discrimination ability for fine-grained details (e.g. food and plates having similar representations)". This rests on PCA pictures, not a classification test — [paper HTML](https://arxiv.org/html/2603.22387v2)
- Licence: no commercial use, nor "any uses other than Noncommercial Research Uses" — [EUPE licence](https://github.com/facebookresearch/EUPE/blob/main/LICENSE.md)

**SigLino**
- SigLIP2 and DINOv3 (both ViT-L) distilled into one student; CVPR 2026 — [paper](https://arxiv.org/html/2512.20157v2). Apache-2.0 weights at 30M, 70M and 0.6B — [30M](https://huggingface.co/tiiuae/siglino-30M), [70M](https://huggingface.co/tiiuae/siglino-70M)
- Table 8 (authors), kNN at 512 px. 30M: ImageNet 78.97, Food 87.49, DTD 75.74, Aircraft 77.28. 70M: 81.73, 90.18, 77.34, 83.30. These are "ensemble" rows, but most values repeat the SigLIP2-head row, so read the ensemble averages with care — [paper](https://arxiv.org/html/2512.20157v2)
- Config: 12 layers, width 384 (30M) or 512 (70M), SiLU, QK normalisation, 4 storage tokens — [70M config](https://huggingface.co/tiiuae/siglino-70M/blob/main/config.json)

**DINOv3 itself**
- Official news since release: ConvNeXt distillation code (2025-11-20), the CHMv2 canopy-height model (2026-03-10), metadata-guided training code on the FINO branch (2026-06-12). No new general-purpose backbone is listed — [DINOv3 README](https://github.com/facebookresearch/dinov3)
- Table 14 (authors), IN-ReaL / ObjectNet: ViT-S 87.0 / 50.9, S+ 88.0 / 54.6, B 89.3 / 64.1, L 90.2 / 74.8. Table 15: ConvNeXt-T 86.6 / 52.6 and ConvNeXt-B 88.5 / 56.2 at 256 px — [DINOv3 paper](https://arxiv.org/html/2508.10104v1)
- Compute at 256 px: ViT-S 12 GFLOPs, S+ 16, B 47, L 163; ConvNeXt-T 5, S 11, B 20 — [DINOv3 paper](https://arxiv.org/html/2508.10104v1)
- On an iPhone 15 Pro CPU at 256 px, ConvNeXt-T takes 22.4 ms, ViT-S 17.1 ms and ViT-B 55.2 ms, so ConvNeXt's lower FLOPs did not make it faster than ViT-S there — [EUPE paper, Table 11](https://arxiv.org/html/2603.22387v2)

**Published DINOv3 students**
- Lightly publishes ViT-T/16 and T+/16 distilled from DINOv3 ViT-L/16 on ImageNet-1K; it recommends the `distillationv1` weights for classification — [LightlyTrain docs](https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html)
- A Hugging Face model search for "mobilenetv4 dino" returned nothing, and one for "distilled dinov3" returned one YOLO model — [search](https://huggingface.co/models?search=mobilenetv4+dino). GitHub searches found YOLO, Swin and task-specific students — [search](https://github.com/search?q=dinov3+distill&type=repositories). timm's 2026 release notes name no DINOv3-distilled MobileNet, EdgeNeXt or RepViT — [timm README](https://github.com/huggingface/pytorch-image-models)

**Ruled out**
- MoE-ViE requires a CUDA GPU and is CC BY-NC 4.0 — [card](https://huggingface.co/facebook/MoEViE-B16-224)
- `facebook/meta-encoder-v1` (November 2026) is a multimodal embedding model whose card asks for an 80 GB GPU — [card](https://huggingface.co/facebook/meta-encoder-v1)
- C-RADIOv4 ships only as SO400M and H — [RADIO README](https://github.com/NVlabs/RADIO)
- V-JEPA 2.1 (2026-03-16) includes a ViT-B/16 — [repository](https://github.com/facebookresearch/vjepa2)
- OpenVision 3 runs a ViT on VAE latents — [encoder list](https://github.com/merterbak/awesome-vision-encoders), [paper](https://arxiv.org/abs/2601.15369)
- Fine-S (mean of 12 sets), giant models: PEcore 94.5, SigLIP 2 93.7, DINOv3-7B 93.0, AIMv2-3B 92.9, DINOv2-g 92.6, Web-DINO 90.2, Franca 87.7 — [DINOv3 paper, Table 8](https://arxiv.org/html/2508.10104v1)

### Inferences
- C-RADIOv5-B's 85.12 cannot be set beside DINOv3-B's 83.0: the first is at 512 px with k = 20, the second at 224 px with k = 10. The project runs 224 px, where v5-B has no published number.
- C-RADIOv3-B's weak independent CUB and Aircraft scores are the main reason to doubt v5-B on fine-grained work; its DTD lead is the main reason to test it on beans.
- C-RADIOv5-B's DINOv3-7B adaptor gives a cheap extra readout: an MLP on the same forward pass.
- ViT-S-size candidates should cost roughly a quarter of ViT-B by the FLOP figures. For LingBot-S to be useful it must close the in-house gap between S/16 (0.849) and B/16 (0.887).
- TIPSv2-B/14 processes 256 patches at 224 px against 196 for a /16 model, so expect it to be slower than DINOv3-B, not faster.
- An EUPE licence reading that allows a public website is doubtful. That decision is the owner's.

### Gaps
- No fine-grained numbers were found for C-RADIOv5-B, LingBot-Vision or EUPE, from anyone. TIPSv2 has only the giant-size retrieval score.
- Perception Encoder: no 2026 image-encoder successor was found, but only one search covered it. CAPI and LeJEPA were not examined beyond their listings.
- OpenVision 2 and AIMv2's licence terms were not read.

## What independent evidence compares DINOv3 with other frozen features?

### Takeaway
At ViT-B, one third-party table has DINOv3 ahead of DINOv2 by under 1 point on DTD, CUB and Flowers, and by 2.5 to 8 points on Food, Cars and Aircraft. A plant-disease study at ViT-L finds the opposite, by 3 to 10 points.

### Cited Findings
- **Best like-for-like table** (VECA paper, May 2026; its own model is distilled from DINOv3, the baselines are third-party). Linear probe, 224 px for DINOv2 and CLIP models, 256 px for the others — [Table S.13](https://arxiv.org/html/2605.12491v1)

| Model (ViT-B) | DTD | Food | CUB | Aircraft | Cars | Flowers | ImageNet |
|---|---|---|---|---|---|---|---|
| DINOv3 | 80.32 | 94.47 | 89.82 | 81.97 | 93.32 | 99.69 | 83.56 |
| DINOv2 | 79.47 | 92.02 | 89.06 | 74.02 | 86.62 | 99.59 | 82.45 |
| DINOv2 + registers | 79.20 | 92.87 | 89.52 | 70.78 | 90.62 | 99.67 | 83.44 |
| SigLIP2 | 75.32 | 94.70 | 78.41 | 62.80 | 92.55 | 97.98 | 81.95 |
| DFN CLIP | 80.74 | 93.32 | 85.90 | 66.49 | 94.33 | 98.70 | 81.06 |
| C-RADIOv3 | 81.54 | 91.64 | 81.14 | 52.18 | 89.14 | 98.52 | 80.53 |

- **Size effect inside DINOv3** (Carve VFM, October 2026, independent), linear probe S / B / L: DTD 77.3 / 80.0 / 82.7; CUB 83.6 / 89.2 / 90.6; Aircraft 70.3 / 81.8 / 80.4; 12-task mean 87.2 / 90.6 / 91.7. MetaCLIP-2 ViT-B: DTD 81.0, CUB 81.1, mean 87.9 — [paper](https://arxiv.org/html/2610.16813)
- **Against DINOv3:** frozen CLS features on field plant-disease photos, all at 518 px, top-1 / macro-F1 with a linear head. PlantWild: DINOv2-L 73.05 / 68.80, DINOv3-L 69.65 / 63.84, DINOv3-H+ 69.43 / 63.34. PlantDoc: 62.77 / 58.18, 54.98 / 48.38, 56.28 / 49.99 — [PMC13503617](https://pmc.ncbi.nlm.nih.gov/articles/PMC13503617/)
- In the same study a prototype head beat the linear probe on every backbone, and DINOv2-L with CLIP-L beat any single backbone — [PMC13503617](https://pmc.ncbi.nlm.nih.gov/articles/PMC13503617/)
- A ten-backbone plant-disease study also ranks DINOv2-L/14 as the best single model — [MDPI](https://www.mdpi.com/2076-3417/16/20/10427) (read 2026-12-30: DINOv2-L ran at 518 px, against a DINOv3 *Base* at 256 px, so not like for like; [update](update_2026-12-30.md) §6)
- **For DINOv3**, small-data F1 at ViT-B, DINOv2 then DINOv3, linear: Food-101 73.54, 77.58; Aircraft 43.47, 61.00; Galaxy10 49.30, 57.43; mean of nine medical sets 71.52, 74.77 — [DIET-CP](https://arxiv.org/html/2509.06990)
- **OOD**, label-free Mahalanobis AUROC, ViT-B: mean of nine tasks DINOv2 0.975, DINOv3 0.990; but on the near-OOD CIFAR-10 v CIFAR-100 pair DINOv2 0.952, DINOv3 0.923. ImageNet-200 near-OOD for DINOv3 S / B / L: 0.707 / 0.797 / 0.887 — [paper](https://arxiv.org/html/2605.05638)
- **Colour:** on synthetic faces, a linear probe on DINOv3-B/16 recovers skin saturation and value at ρ ≥ 0.97, skin hue at 0.93 and eye colour at 0.82 to 0.91; hue fails outside the training range — [paper](https://arxiv.org/html/2610.22655)

### Inferences
- 518 is not a multiple of 16, so DINOv3 may have been handicapped by cropping or resizing in the plant study. The paper does not discuss this in the parts read.
- The in-house ranking (B above S; DINOv2-S about equal to DINOv3-S) agrees with these tables. DINOv2 ViT-B/14 is the missing in-house control and is Apache-2.0.
- Hue surviving linearly in range but not out of range suggests camera white balance can still hurt a linear head.
- A smaller backbone would probably weaken the OOD guard: on ImageNet-200, AUROC drops with each step down in DINOv3 size. The guard here is a supervised probe, so the transfer is a guess.

### Gaps
- No frozen-DINO study of coffee beans, seeds or grain was found.
- No independent fine-grained classification test of any 2026 backbone was found.

## Do any papers read frozen features out better at no extra backbone cost?

### Takeaway
Fusing intermediate layers helps in general, but no classification numbers on DINOv3 were found. It is cheap to test in-house, since every layer is already computed.

### Cited Findings
- Attentive fusion of CLS and mean-patch tokens from all layers gains 5.54 points on average over a CLS linear probe, on 20 datasets. Plain concatenation with a linear head has a positive median but high variance, with large losses on some sets. Models tested: supervised ViT, CLIP and DINOv2, not DINOv3 (January 2026, ICML 2026) — [paper](https://arxiv.org/html/2601.09322v1)
- Gains are largest for tasks far from the pretraining domain — [paper](https://arxiv.org/html/2601.09322v1)
- Positional bias in DINOv3 is real and removable: INSID3 debiasing adds 3.4 mIoU and 5.7 PCK@0.10. The benchmarks are segmentation and keypoint matching; image classification is not tested (December 2026) — [paper](https://arxiv.org/html/2612.31437)
- C-RADIOv4's report finds DINOv3's kNN accuracy peaks around 192 to 256 px and degrades at higher resolution — [C-RADIOv4 report](https://arxiv.org/html/2601.17237v1)
- ICLR 2026 work on separate CLS and patch processing changes training, so it does not apply to a frozen model — [paper](https://arxiv.org/abs/2602.08626)

### Inferences
- With about 2,000 photos, the safe form is one or two extra layers of CLS + mean with stronger regularisation, not an attentive probe over all layers.
- Mean pooling already averages over positions, so debiasing is unlikely to matter here.
- The resolution finding supports staying at 224 px.

### Gaps
- No register-token readout result for DINOv3 classification was found.

## Would the candidates convert to the same serving runtime?

### Takeaway
LingBot-Vision looks closest to a weight swap, TIPSv2-B/14 already has a published LiteRT file, and C-RADIOv5-B needs its own export but no unusual operators that I saw.

### Cited Findings
- Lightly loads LingBot and EUPE ViT weights through its DINOv3 model names — [LightlyTrain docs](https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html); timm describes EUPE ViTs as "DINOv3-style" and TIPSv2 as "DINOv2-style" — [timm README](https://github.com/huggingface/pytorch-image-models)
- fp16 risk: a DINOv3 ViT-S/16 export gives all-NaN output in fp16 on Jetson TensorRT, because attention logits reach about 2.1e6 against a limit of 65,504 — [kornia card](https://huggingface.co/kornia/dinov3)

### Inferences
- LingBot-Vision: same export path as the current model, new weights; confirm register count and QKV bias first.
- C-RADIOv5-B: the variable-size sequence code should be bypassed with a fixed 224 px export. `scaled_dot_product_attention` arrived in PyTorch 2.0, so the published code will not run unmodified on the GTX 770's torch 1.13.1; use the CPU or patch the attention call.
- TIPSv2: learned position embeddings and no RoPE, so fewer operators than DINOv3. Its preprocessing differs from DINOv3's.
- SigLino: SiLU feed-forward and QK normalisation make it a new graph to validate.
- Any new backbone needs its own fp16 check on the N100.

### Gaps
- No N100 or Intel integrated-GPU timing was found for any candidate.
- The TIPSv2 LiteRT card does not report WebGPU accuracy, only speed.
