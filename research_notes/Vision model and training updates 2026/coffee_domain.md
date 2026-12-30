# Coffee beans and related granular food: recognising origin from RGB photos (2024 to December 2026)

How each source was read is marked:
- **[text]**: the relevant passages of the paper, dataset record or README were read directly.
- **[page]**: the page was read through a summarising fetch tool, so recheck a number before quoting it in a decision.
- **[abstract]**: only the abstract was available.
- **[snippet]**: only a search result was seen; treat as unverified.

"Lot" means one physical bag, batch or harvest sample.

## 1. Which 2024-2026 papers classify coffee from RGB images, how did they split, and does anyone test on unseen lots?

### Takeaway
Published accuracies of 87-99.9% are almost all measured on images or beans from the same lots as training. No paper found measures the fall in RGB origin accuracy on a new bag of a known country. The largest multi-country study (10 countries, 23,283 beans, 0.963 accuracy) has one lot per country and says itself that origin recognition is not established.

### Cited Findings

**Origin or region as the label**

| Study (date) | Data | Lots per class | Split | Result | Read |
|---|---|---|---|---|---|
| [10-country benchmark, Food Res. Int.](https://doi.org/10.1016/j.foodres.2026.120855) (2026-09-18) | 23,283 green beans, 10 countries, controlled imaging, hand-made shape/colour/texture features, 12 algorithms | **One commercial lot per country** | By bean (cross-validation) | TabPFN-3: accuracy 0.9627, F1 0.9610 | [abstract] |
| [Hyperspectral-guided RGB, Spectrochim. Acta A](https://doi.org/10.1016/j.saa.2026.128777) (2026-09-11) | Arabica from Yunnan, Vietnam, Kenya, Ethiopia; GoogLeNet, AlexNet, ViT | Not in abstract | Not in abstract | 100% validation; **95% average in "external real-scene tests with scattered beans"**; 87.5-100% per origin; macro-F1 0.944 | [abstract] |
| [116 Indonesian single origins, IJ-AI 14(6)](https://ijai.iaescore.com/index.php/IJAI/article/download/27379/14888) (Dec 2025) | 14,525 images, 116 classes that mix region, species and process (e.g. "Ciwidey Natural", "Ciwidey Honey", "Ciwidey Wine") | Not stated | Random by image, 80/10/10 | InceptionV3 half unfrozen 0.87; fully unfrozen 0.75; from scratch 0.69 | [text] |
| [Six Ethiopian regions, SINET 45(3)](https://ejol.aau.edu.et/index.php/SINET/article/view/6959/7286) (Dec 2022, foundational) | 4,323 green beans, 8,646 photos (front and back), Galaxy A20 phone, white background, 9 region x washed/unwashed classes | Not stated; all collected at one auction centre in July 2019 | By image, 80/10/10. Front and back of a bean are "considered as a different image"; no bean grouping is described | 99.89% | [text] |
| [Site-specific colour, arXiv 2409.04068](https://arxiv.org/abs/2409.04068) (2024-09-06) | Green beans from three Taiwanese mountains (plus Indian Robusta), Sony camera in a light box | One sample group per site described | By bean | SVM on colour-distribution statistics: 87.29% over the three Taiwanese sites | [text] |
| [Amazon canephora, Food Res. Int.](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_miscellaneous_3153822963) (Nov 2024) | Roasted **ground** coffee, phone in a 3D-printed box, RGB histograms, one-class DD-SIMCA | 100 target samples, plus 200 used for external testing per the [2026 review](https://www.mdpi.com/2304-8158/15/5/821) | By sample | 95% of test samples correct | [abstract]; samples [page] |

**Variety, species or product as the label**
- [15-supplier roasted beans, Research Square preprint](https://doi.org/10.21203/rs.3.rs-10832816/v1) (2026-10-08): 8,417 photos cut to about 190,000 images, 10-fold **stratified group** cross-validation, EfficientNet-B0 at 299 px, 99.86% ± 0.09. The task is four coffee types plus eight Arabica types. The abstract does not say whether a group is a photo, a bag or a supplier. Only the abstract could be read. [abstract]
- [Three retail products, PeerJ CS](https://peerj.com/articles/cs-2759) (2025-04-07): 1,554 images labelled Espresso (Ethiopia), Kenya, and Pike Place (Mexico, Costa Rica, Colombia); InceptionV3 93%. The classes are products, so country is inseparable from brand and roast. Read through [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12190548/fullTextXML). [text]
- [Four roasted Indonesian species, JAIC 9(6)](https://pdfs.semanticscholar.org/1b1a/2a90b46e3f2ae8e6d8f19dbebb61b03fc3f9.pdf) (Dec 2025): ResNet50, 94.5%. Rotated, flipped and brightness-changed copies were saved to disk to reach 500 images per class; the 60/20/20 split is described only after that step. [text]
- Five Saudi varieties, green and four roasts, 12,310 single-bean phone images, SqueezeNet plus ViT: 78% test accuracy. Known only through the [2026 review](https://www.mdpi.com/2304-8158/15/5/821), which says the numbers of unique beans, batches and harvests are unclear. [page]

**Roast level**
- The much-used Kaggle/Zenodo roast set gives each roast its own coffee: green and light are Laos Typica Bolaven, medium is Doi Chaang, dark is Brazil Cerrado ([dataset record](https://zenodo.org/records/15755025), [original paper](https://arxiv.org/html/2206.01841)). Roast and origin are fully entangled for medium and dark. [text]
- [Roast paper](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12418525/fullTextXML) (2025-09-09) reports 100% on that set for all four models with a random 75/10/15 split. [text]
- [Yunnan roast study, Food Chemistry](https://doi.org/10.1016/j.foodchem.2026.148367) (2026-02-08): "external verification" gave 100% dark, 91.5% light, 93.8% medium. [abstract]

**Defects: the best evidence on leakage**
- [YOLO-LSR, Foods 15(23)](https://doi.org/10.3390/foods15234421) (2026-12-07): two merged public Roboflow sets held 4,020 files, of which 1,091 were byte-identical. After grouping export variants, a screen still returned 5,954 cross-split candidate pairs. Of 51 priority pairs reviewed by eye, 25 were near-identical scenes. mAP50-95 on 435 same-source test images was 65.5% (YOLO11n) to 68.6%. [text]
- [Dual-side defects, Agriculture 16(16)](https://www.mdpi.com/2077-0472/16/16/1796) (2026-08-21): 4,000 images augmented to 9,600, then split 70/20/10; one Veracruz lot. YOLOv8n precision 97.4%, recall 99.6%. [page]
- [Robusta segmentation set, Zenodo](https://zenodo.org/records/24346584) (2026-11-18): supplies **bean-disjoint** folds and states they avoid "the optimistic accuracy produced by image-level random splits". [text]
- [Thai Arabica defects, Smart Agric. Technol.](https://www.sciencedirect.com/science/article/pii/S2772375524002855) (Dec 2024): a search snippet gives 98.78-99.84% in 5-fold cross-validation against 88.63% on unseen data. The publisher page refused access and what "unseen" means is unknown. [snippet]

**The review's verdict**
- [Systematic review, Foods 15(5):821](https://www.mdpi.com/2304-8158/15/5/821) (2026-03-01, 17 studies): several studies lacked external validation, biological replication is often unreported, and roast is often unstandardised. It says augmentation adds no new biological variability. [page]

### Inferences
- The 10-country study is the closest published analogue to this project and shares its weakness. Its 0.96 is about the project's 0.97 macro-F1. Such a score fits "can tell these bags apart" as well as "can tell countries apart".
- The honest expectation for a new bag is unknown. The 95% "external" result covers four origins, and the abstract does not say whether the external beans came from new lots.
- The Ethiopian 99.89% should not be used as a benchmark: the paper describes no control that keeps the two sides of a bean in one subset.

### Gaps
- No RGB coffee study was found that holds out whole bags or farms per country and reports the drop.
- Full text was unavailable for the 10-country, hyperspectral-guided and 15-supplier papers. Their lot counts, cameras and grouping units decide how much they mean.

## 2. Is origin detectable at all, and how much of it is visible to an RGB camera?

### Takeaway
Chemistry and near-infrared (NIR) spectra carry a real origin signal, strongest at continent level. It is mixed with processing, altitude and variety, and the strongest evidence lies outside the range an RGB camera records. No study found separates an origin signal in RGB from lot, process and roast.

### Cited Findings
- [Metabolite study, Food Res. Int.](https://doi.org/10.1016/j.foodres.2025.116187) (2025-03-13), 176 green Arabicas worldwide: random-forest F1 was 91.5% for **continent**, 81.4% for processing, 74.2% for altitude, 64.7% for variety. Country is not among the four factors. [abstract]
- [NIR hyperspectral origin study, Food Control 156](https://ourarchive.otago.ac.nz/esploro/outputs/journalArticle/Machine-learning-driven-hyperspectral-imaging-for-non-destructive/9926495089701891) (Feb 2024): green beans, 3 continents, 8 countries, 22 regions; linear SVM "near-perfect" at all three levels. [page] The 2026 review's table lists 72 images and says the 550-700 nm (visible) part was removed ([review](https://www.mdpi.com/2304-8158/15/5/821)). [page]
- [NIR on Brazilian canephora](https://doi.org/10.1016/j.foodres.2025.117093) (2025-08-05) separates two regions with high efficiency on whole and ground beans. [abstract] [Robusta Amazônico, Food Chemistry](https://doi.org/10.1016/j.foodchem.2025.145612) (2025-07-27): 114 target and 108 other samples, 95.6-100%, and 100% with a handheld NIR device. [abstract]
- **Processing is itself recognisable.** Five processing methods of Yunnan coffee were separated at [98.40% by hyperspectral imaging](https://europepmc.org/article/AGR/IND609047374) (July 2025) and [98.33% by portable NIR](https://europepmc.org/article/AGR/IND609405846) (Jan 2026, 3,000 samples). [abstract]
- [Scientific Reports](https://doi.org/10.1038/s41598-025-16126-x) (2025-08-17): with Typica held constant across Peru, Costa Rica, Guatemala and Ethiopia, altitude had a significant effect on the chemistry. [abstract]
- The review says the two RGB-histogram origin studies do not show that their differences come from geography; roasting style and extraction are alternatives ([review](https://www.mdpi.com/2304-8158/15/5/821)). [page]

### Inferences
- Country labels probably reach an RGB camera mostly through proxies: processing (silverskin, colour), variety and screen size (shape), drying, age and roast. A proxy helps only while it stays typical of the country.
- Confusions within a continent (Kenya/Rwanda/Ethiopia; Costa Rica/Guatemala/Nicaragua) are where a true origin signal should be weakest. Near-perfect separation there on few bags would point to bag recognition.

### Gaps
- No source quantifies the share of origin signal in RGB against NIR on the same beans and held-out lots.

## 3. Foundation models and self-supervised pre-training in coffee or seed papers

### Takeaway
No coffee-bean paper using DINOv2, DINOv3, SAM 2, SAM 3 or CLIP as its classifier or segmenter was found, so the frozen DINOv3 pipeline is ahead of the coffee literature. Evidence from neighbouring fields mostly favours DINO features, but none compares DINO with an ImageNet CNN on seed or bean variety.

### Cited Findings
- [34 frozen encoders on replicated wheat trials, arXiv 2612.21888](https://www.alphaxiv.org/abs/2612.21888) (2026-12-14): DINOv2 and DINOv3 lead most other families in agreement across environments. DINOv3-7B ties the wheat-specific FoMo4Wheat-G on genomic prediction. Some simple colour and texture statistics beat many web-pretrained models at wax-related loci. These are field plots, not kernels. [page]
- [WheatTrust-DG, Sensors](https://doi.org/10.3390/s26237491) (2026-11-26): transferring knowledge from DINOv2 and FoMo4Wheat into YOLO11s cut counting error (MAE) in unseen environments from 8.74 to 5.42. [abstract]
- [Inarix grain app, Meta blog](https://ai.meta.com/blog/inarix-agricultural-supply-chain-meta-dino-v2/) (2024-12-06): a commercial phone app for grain uses DINOv2, with composition within 2-3% and better transfer between phones. It is a vendor statement with no baseline number. [page]
- Counter-evidence: [emerald grading, arXiv 2605.15599](https://arxiv.org/pdf/2605.15599) (May 2026) found frozen DINOv3-B/16 weakest of four ViT-B/16 encoders (logistic AUC 0.625; supervised 0.768; SigLIP2 0.735). It has only **37 images**. [text]
- [GrainSpace, CVPR 2022](https://arxiv.org/pdf/2203.05306) (foundational): MoCo pre-training on grain with a linear probe gave mixed results, e.g. 56.7% on wheat P600 with all labels against 68.5% supervised. [text]
- [SAM3 + DINOv3 on fungi, arXiv 2605.22492](https://arxiv.org/html/2605.22492v1) (2026-05-21): PCA-whitening DINOv3 CLS features raised nearest-prototype accuracy from about 0.32 to 0.55 at 50 shots. [page]
- SAM as a label generator is in use: [goji berries, Foods](https://doi.org/10.3390/foods15162869) (2026-08-17) trained a segmenter on SAM pseudo-labels for densely touching fruit. [abstract]

### Inferences
- Nothing here argues for replacing the backbone. The whitening gain is for prototype matching; a regularised logistic regression already rescales features, so expect much less.

### Gaps
- No self-supervised model pre-trained on bean or kernel photos with released weights was found.

## 4. Public datasets

### Takeaway
No open photo set with several of the project's countries, several bags each and a usable licence was found. The most useful open finds are per-bean masks with bean-disjoint folds (Robusta, CC BY 4.0) and phone photos of 50-bean groups (Kerala, CC BY 4.0). The two most relevant multi-origin records are restricted and would need an access request.

### Cited Findings

**Coffee beans**

| Dataset | Licence (where seen) | Size and labels | Photo type | Country recorded? |
|---|---|---|---|---|
| [Phenotypic data, 10 origins](https://zenodo.org/records/22122512) (2026-08-27) | CC BY 4.0, **files restricted** | 23,283 rows, 59 shape/colour/texture features, country and region. The page advises **grouped validation by capture session** | Feature table; images not mentioned | **Yes**, countries not named on the page |
| [Multi-variety green beans](https://zenodo.org/records/21441551) (2026-07-19) | CC BY 4.0, **restricted** | 17,958 single-bean PNGs, 14 classes; 30 adulteration images; mentions a Kaggle mirror | Single bean | Not stated |
| [Robusta instance segmentation v2](https://zenodo.org/records/24346584) (2026-11-18) | CC BY 4.0, open | 2,148 originals at 3000 x 4000, polygons, 21 defect classes, bean-disjoint folds | 1-5 beans; 420 images of three touching objects | Beans supplied by an Indonesian institute |
| [Same, v1](https://data.mendeley.com/datasets/ffhdwp4428/1) (2026-10-05) | CC BY 4.0 | 4,038 images, including augmented training copies | As above | Prefer v2 |
| [CBD](https://data.mendeley.com/datasets/52877z55vr/1) (2024-07-25; [paper](https://doi.org/10.1016/j.dib.2025.111434) 2025) | CC BY 4.0 | About 450 images, 9 size/quality grades | Galaxy S20 FE, light box, **50 beans per photo**, white background | India (Wayanad, Kerala) |
| [Lojano Arabica](https://zenodo.org/records/17824906) (2025-12-03) | **CC BY-ND 4.0** | Raw multi-bean photos and 256 px crops, good/defective | Fixed camera, uniform background | Ecuador (Loja) |
| [BaLiCoM Liberica](https://zenodo.org/records/18917349) (2026-03-09) | CC BY 4.0, **restricted** | About 4,000 single beans, shape measurements | Controlled | Philippines |
| [Roast levels, 4,800 images](https://zenodo.org/records/15755025) (2025-06-27) | CC BY 4.0 on Zenodo; the record holds only a PDF and says the data is from Kaggle | 4 roasts | iPhone 12 Mini, light box and daylight, beans in a container | Laos, Thailand (Doi Chaang), **Brazil (dark only)** |
| [Agtron roast set](https://zenodo.org/records/14910149) (2025-02-22) | CC BY 4.0 on Zenodo; PDF only, data from Kaggle | Agtron levels, several phones, **white-sheet reference photo per set** | Phone | Not stated |
| USK-Coffee (2022) ([mirror](https://universe.roboflow.com/norak/usk-coffe-qiph1)) | BY-NC-SA 4.0 per a search snippet; page refused access. **Unverified** | 8,000 images at 256 px: peaberry, longberry, premium, defect | Single green bean | Not confirmed |
| [rasyidf/coffee-beans](https://huggingface.co/datasets/rasyidf/coffee-beans) | MIT | 2,000 images, 3 grades | 500 px, unclear | Not stated |
| [DefectosCafeVerde](https://universe.roboflow.com/redtraining/defectoscafeverde) (June 2025) | **Not verified** (access refused) | 12 classes, from the [dual-side paper](https://www.mdpi.com/2077-0472/16/16/1796) | Small groups, LED light | Mexico (Veracruz), one lot |

- The 1,554-image three-product set is on [Kaggle](https://www.kaggle.com/datasets/tariktalan/coffee-image-dataset) according to the PeerJ paper; the page returned 404 to the fetch tool, so its licence is unverified.
- Hugging Face sets such as [pjramg/colombian_coffee](https://huggingface.co/datasets/pjramg/colombian_coffee) and [croppie_coffee_ug](https://huggingface.co/datasets/rgautroncgiar/croppie_coffee_ug) show coffee **fruit on trees**, not beans. [text]

**Other seeds and grain (negatives, pre-training)**

| Dataset | Licence | Content |
|---|---|---|
| [Edible Oil Seed v2](https://data.mendeley.com/datasets/x7h34tkwcp/2) (2025-04-29) | CC BY 4.0 | 10,111 **phone** images: groundnut 3,000, soybean 1,531, sunflower, mustard, black and white sesame |
| [Seven pulses of Bangladesh](https://data.mendeley.com/datasets/skd9w9g5jm/1) (2025-11-19) | CC BY 4.0 | About 17,500 images, 11 classes. Includes disease states, so many may be plants, not seeds; inspect first |
| [Seed mixes](https://zenodo.org/records/8169473) (2023-02-02) | CC BY 4.0 | 4,749 images of mixed cereal and legume seeds, 11 varieties |
| [LZUPSD](https://doi.org/10.1038/s41597-024-03176-5) (2024-04-06) | Data licence not checked | 4,496 phone-plus-macro images, 88 seed types |
| [GrainSpace](https://grainnet.github.io/GrainSpace.html) (2022) and [GrainSet](https://doi.org/10.1038/s41597-023-02660-8) (2023) | GrainSpace **CC BY-NC-SA 4.0**; GrainSet the same per a snippet | 5.25 M and 350 K+ single kernels; collection region recorded |

### Inferences
- The Robusta v2 and Kerala sets can test or widen the segmenter, but their backgrounds are plain and beans few, unlike a dense pile.
- India, Ecuador, the Philippines, Mexico, Laos and Thailand are not in the 11 classes. Such photos are useful as "whole beans of an unknown country", a check on overconfident answers.
- Adding the Brazil Cerrado dark-roast photos to the Brazil class would tie Brazil to one roast, camera and lot.
- Non-commercial and no-derivatives terms (GrainSpace, USK-Coffee if confirmed, Lojano) need a decision before use in a published model.

### Gaps
- Roboflow and Kaggle pages could not be read, so their licences and any origin labels there remain unchecked.

## 5. Domain-specific tricks with measured gains

### Takeaway
Measured gains are few and mostly come from leaky or single-lot tests. The best supported is showing both sides of the beans. No coffee paper was found that measures colour calibration, bean-scale normalisation or pile voting with and without the step.

### Cited Findings
- **Two sides of the bean:** mean per-class accuracy rose from 0.727 to 0.908 on 30 beans per class; the authors call the sample limited ([Agriculture](https://www.mdpi.com/2077-0472/16/16/1796)). [page]
- **Hand-made plus deep features:** joining 7 shape features to 32 CNN features raised a small CNN from 83.59% to 86.00%, yet the 7 shape features alone reached **93.95%** with a random forest ([preprint](https://doi.org/10.21203/rs.3.rs-11228749/v1), 2026-10-05, 463 validation samples). [abstract] In the 10-country study, a tabular model on hand-made features gave 0.963 ([abstract](https://doi.org/10.1016/j.foodres.2026.120855)).
- **Colour statistics:** colour-only scanner histograms on instant coffee: HSV 100% specificity, RGB 93.3%, greyscale 81.7% (30 training and 60 external samples; [review](https://www.mdpi.com/2304-8158/15/5/821)). [page]
- **Fine-tuning depth:** on 116 Indonesian classes, unfreezing half beat unfreezing all, 0.87 to 0.75 ([IJ-AI](https://ijai.iaescore.com/index.php/IJAI/article/download/27379/14888)). [text] On rice, a frozen EfficientNet-B0 with an SVM had the best official-test F1 on both the 20-class (0.955) and 38-class (0.757) sets ([ECTI-CIT](https://ph01.tci-thaijo.org/index.php/ecticit/article/download/265460/176483/1092705), 2026-09-19). [text]
- **Reference white:** the [Agtron set](https://zenodo.org/records/14910149) ships a white-sheet photo per image set, but no measured gain was found. [text]
- **Lighting:** [arXiv 2602.08491](https://arxiv.org/html/2602.08491v1) (Feb 2026) claims illumination augmentation helps food recognition, but its HTML version has no accuracy figures. Do not cite it as evidence. [page]

### Inferences
- Asking for a second photo after stirring the beans, then averaging, is a cheap analogue of two-sided imaging. The published gain is for defects, not origin.
- A shape-and-colour baseline built on the existing masks is a useful diagnostic: if colour alone nearly matches DINOv3, the model may be leaning on roast or lighting.

### Gaps
- No measured result for colour cards or colour constancy on coffee photos, for fixed bean scale, or for voting over a pile.
- No study trained separate green and roasted models against one joint model for origin.

## 6. Similar problems tested on a new harvest, lot, region or device

### Takeaway
When the test really changes year, region or device, drops of 35-60 points are reported for models without adaptation. About 100 labelled samples per class from the new domain recovered most of it in one study. These are the best available warnings for a new bag of coffee, though none is coffee and none uses DINO features.

### Cited Findings

| Problem | Same-domain | New domain | After adaptation | Read |
|---|---|---|---|---|
| [Alfalfa seed maturity, new year](https://doi.org/10.1016/j.plaphe.2026.100184) (2026-02-12), multispectral | 95.2% (2023) | **50.0% (2022), 41.0% (2024)** | Over 90% with 100 labelled samples per class | [text] |
| [Wheat kernel damage, new regions, GrainSpace](https://arxiv.org/pdf/2203.05306) (2022), macro-F1, three devices | 80.0 / 76.5 / 79.7% on regions 15-18 | **42.9 / 18.9 / 22.7%** when trained on regions 1-14 | Adaptation methods mostly made it worse | [text] |
| Same paper, new device (wheat, maize, rice) | 59-99% | **4.4-56.5%** | Mixed, from +31 to -46 points | [text] |
| [Pumpkin seed variety, next year](https://doi.org/10.1186/s13007-023-01057-3) (2023), hyperspectral, 75 varieties | 95.20% | Not in abstract | 94.8% with fine-tuning | [abstract] |
| [Coffee blend ratio, electrochemical](https://doi.org/10.1016/j.fochx.2026.104523) (2026-09-26) | R² 0.980 (random split) | R² 0.912 (leave one blend pair out) | n/a | [abstract] |

- GrainSpace models were trained from scratch, without ImageNet weights, which probably makes the drops larger than for a pretrained backbone. [text]
- Cocoa: [seven Indonesian origins](https://agris.fao.org/search/fr/records/6798b5c6d6a63682f044e5ce) (2024), 9,100 images, 99.91-99.99%; the abstract mentions no new-lot test. [abstract]
- Rice: the [ECTI-CIT paper](https://ph01.tci-thaijo.org/index.php/ecticit/article/download/265460/176483/1092705) groups folds by k-means clusters of image statistics as "proxy domains" because real domain labels are missing. A **frozen** EfficientNet-B0 with an SVM fell from 0.955 (official test) to 0.688 ± 0.084 (held-out proxy domains) on 20-class rice, and from 0.757 to 0.576 ± 0.180 on 38-class rice. On easy 5-class rice it barely moved (0.998 to 0.992, logistic regression). [text]

### Inferences
- The frozen-backbone rice result is the closest design to this project's: grouping by image statistics alone cost 18-27 points. The paper's partly fine-tuned models score higher across proxy domains (0.991, 0.983) than on the official test (0.932, 0.893), the wrong way round for a harder test, so treat its advice on fine-tuning with caution. Clusters do not replace real bag labels.
- The alfalfa result suggests that a few new bags per country, even with few photos each, could be worth more than any change of architecture.

### Gaps
- No RGB nut- or cocoa-origin study with a new-harvest test was found.

## 7. What is worth adopting

### Takeaway
The literature supports changing how the classifier is tested and what is photographed before changing the model.

### Cited Findings
- The 10-country authors say origin authentication "remains to be established using multi-lot datasets" ([abstract](https://doi.org/10.1016/j.foodres.2026.120855)).
- Their data record advises validation grouped by capture session ([Zenodo](https://zenodo.org/records/22122512)).

### Inferences
In order of expected value (my judgement):
1. **Leave-one-bag-out test** for every country with two or more bags; report countries with a single bag as "not testable". It needs a bag identifier per photo. This is not the retired camera hold-out (`.out-of-scope/cross-camera-evaluation.md`, ADR 0024), but it does add a held-out metric, so it needs the owner's decision.
2. **Bag-recognition probe:** within one country, train a linear head on the same embeddings to predict the bag. High accuracy means bag identity is available to the country head, though not proof that it is used.
3. **More bags rather than more photos per bag**, first for countries with one bag or only one of green/roasted.
4. **Near-duplicate screen across splits** (perceptual hash plus review), as in YOLO-LSR.
5. **Shape-and-colour baseline** from existing masks as a diagnostic, and as a late-fusion candidate only if it helps on held-out bags.
6. **Two photos with a stir between them**, averaged.
7. **Outside data:** Robusta v2 for segmentation checks; Edible Oil Seed for negatives; Kerala photos as unknown-country beans. Consider requesting access to the two restricted multi-origin records.

Not supported by this evidence: replacing the DINOv3 backbone, full fine-tuning, or classic domain-adaptation losses. Partial fine-tuning has mixed support and would contradict ADR 0006 (frozen backbone).

### Gaps
- Whether the project's photos carry a reliable bag identifier was not checked.
