# Segmenter positives

Positives the owner chose for the segmenter because their setup differs from the pools: framing,
container, distance (GLOSSARY.md, "Segmenter positive"). Ticket ML-5 (D1) repurposed and renamed this folder
on 2026-10-08; it was `dataset/ood_positives/`, the OOD guard's "never seen" positives, until then.
**There is no "never seen" claim any more**: 52 of the 367 photos are byte copies of photos in other
`dataset/` folders, 49 of them pool photos. Two more were until 2026-11-03, `PXL_20261007_043818022.jpg` and
`PIC_20260830_200224.JPG`: as example photos (OPS-16, ADR 0032) they left this folder and every set, their
originals now in `dataset/example_photos/` (ML-16 D3).

Used by the segmenter dataset (ticket ML-5 P5, `labels/ml5/`): every photo here is in it, split
train/validation/test within this source (D13), a copy in one group with its original. Nothing here trains
the classifier; a copy of a pool photo reaches it only as the original. The OOD guard no longer calibrates on
these photos (D2; the guard's code follows in ML-5 P3).

## Manifest

`segmenter_positives.manifest.csv`, one row per photo, sorted by file name:

| column | what |
|---|---|
| `filename` | the file in this folder |
| `date` | capture date (EXIF, local time) |
| `batch` | the date the photo arrived here; the older batch names are in the history below |
| `duplicate_of` | for a copy, the repo path of the photo it is a byte copy of (equal SHA-256); empty otherwise |
| `notes` | what the photo shows, where it is unusual |

The `camera` column was dropped by ticket ML-8 (D2, 2026-10-19): its one reader was the segmenter dataset's
shot time for a photo without an EXIF time, which now reads every file-name time on one local clock; its values
are in git history (`554a2a4`). The guard-era `split` (dev/holdout) and `scenario_tag` columns were dropped by ML-5 P2: the segmenter dataset
assigns its own split (D13), and the tags only meant something for the guard's calibration. The old values
stay in git history (`dataset/ood_positives.manifest.csv` before ML-5 P2), and ML-2's frozen
`labels/ml2/photo_lists.yaml` still lists the dev photos under their old paths.

## 2026-12-30: one photo of green beans from China

- **New photo** (batch `2026-12-30`, ticket ML-50): `20261228_174324_iPhone_13_unknown_China_green.HEIC`, iPhone 13,
  2026-12-28: green beans in an open foil bag, from above. The coffee is not known. The owner kept the name (ML-50 D2).
- **No copies**: it duplicates no photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  threshold 0.97, look at 0.85).
- **Metadata** (ticket ML-3, D13): GPS and Apple's maker notes stripped with `coffeecv.strip_metadata`, no check failing;
  its row is in `labels/ml3/strip_manifest.csv`. It keeps its HEIF thumbnail item, which exiftool cannot remove.

## 2026-12-20: 21 photos, hoppers, piles and bags, three of them from Thailand

- **New photos** (batch `2026-12-20`, ticket ML-45), shot 2025-12-22 to 2026-12-15:
  - 12 Pixel 9 Pro JPEGs, 2026-12-05 to 2026-12-13: a heap filling the frame; seven of one, two or three piles of
    roasted beans on a white counter, retail coffee bags behind some; beans in an open retail bag held by a hand; three
    in clear grinder hoppers. Named `<time>_Pixel_9_Pro_segmenter_positive.jpg`, no origin.
  - 4 iPhone 17 HEICs, 2026-12-13: a heap in a hopper from above and three macro shots of roasted beans. The first
    iPhone 17 (not Pro) photos in the dataset; Display P3.
  - 2 Sony G8441 JPEGs, 2026-12-15 14:57:43 and :45: beans in a clear grinder hopper on a shop counter from above,
    a person's hands holding a phone beside it (the screen too blurred to read, no face; ML-45 R4).
  - 3 photos named `_Thailand`, 2025-12-22 and -25: a shop's display box of dark, light and green beans; green beans
    spread thick, a few husks among them; green beans in a clear bag held up by a hand. Two OnePlus 7 Pro, and one
    OnePlus 8T (`KB2005`), new to the dataset, whose Orientation tag reads 0 (taken as upright).
  - The owner kept every name (ML-45 D4); each row's `notes` says what the photo shows.
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  threshold 0.97, look at 0.85). The two G8441 shots score 0.99 with each other, 2 s apart: one group under ADR 0029.
- **Metadata** (ticket ML-3, D13): all 21 carried private tags (EXIF GPS on all but the G8441 pair, the EXIF thumbnail,
  Google's HDR+ XMP and C2PA manifest, Apple's and Sony's maker notes) and were stripped with
  `coffeecv.strip_metadata`, 0 checks failing; rows in `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds
  all 21 clean. The four HEICs keep their HEIF thumbnail item, which exiftool cannot remove.

## 2026-12-07: 32 photos of a coffee shop's beans, the shop's name kept

- **New photos** (batch `2026-12-07`, ticket ML-41): 32 Pixel 9 Pro JPEGs shot 2026-11-29 from 09:12:47 to 09:26:07,
  named `20261129_<time>_Pixel_9_Pro_segmenter_positive_ArabicaLLC.jpg`: one coffee shop's beans, not one origin. 3
  show roasted beans in clear jars through the glass; 29 show green beans in the shop's display bins through their
  clear lids, 14 of them a whole bin with its origin lettered on the lid (Colombia Huila and Quindio farms, Peru
  Cajamarca, Indonesia Gayo, Myanmar, the house blend and its decaf) and 15 close up, most through the lid's glare
  and lettering. 12 MP, each with an Ultra HDR gain map. The owner kept the shop's name in place of an origin
  (ML-41 D6); each row's `notes` names the shop and what the photo shows.
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  threshold 0.97, look at 0.85: no pair at 0.85 or above).
- **Metadata** (ticket ML-3, D13): all 32 carried private tags (EXIF GPS, Google's HDR+ XMP, the EXIF thumbnail) and
  were stripped with `coffeecv.strip_metadata`, 0 checks failing; rows in `labels/ml3/strip_manifest.csv`. A second
  `--dry-run` finds all 32 clean. The gain maps kept.

## 2026-11-28: a Pixel JPEG and its DNG, origin not given

- **New photos** (batch `2026-11-28`, ticket ML-38): `20261127_152821_Pixel_9_Pro_XXXX.jpg` and its RAW twin
  `20261127_152823_Pixel_9_Pro_XXXX.dng`, shot 2 s apart on a Pixel 9 Pro on 2026-11-27: beans in a clear grinder
  hopper from above, a hand and the counter at the edge. The JPEG is 12 MP with an Ultra HDR gain map; the DNG is DNG
  1.6. Both kept, as every RAW and JPEG twin since ML-28 (ML-38 D1). They were shot amid `random_date_raccoon`'s
  class 001 photos of 15:27:53 to 15:28:34 that day, but the owner kept the origin token `XXXX`: the origin is not
  given (ML-38 D2).
- **No copies**: neither duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  nearest 0.58 outside the pair). The pair is one group (ADR 0029's 3 s).
- **Metadata** (ticket ML-3, D13): both carried private tags (EXIF GPS, Google's HDR+ XMP, the EXIF thumbnail, the
  DNG's IFD0 preview) and were stripped with `coffeecv.strip_metadata`, 0 checks failing; rows in
  `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds both clean.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): both, one group, in train, with 2 pool photos topping
  the draw up to 313.

## 2026-11-03: 25 Colombia grinder-hopper photos

- **New photos** (batch `2026-11-03`): 25 photos of Colombia beans in a clear grinder hopper in a café, shot on
  2026-11-03, named `20261103_HHMMSS_<phone>_Colombia`, in three arrivals the same day:
  - 8 on a Pixel 9 Pro, 10:38:42 to 10:47:20 local: four from above with the counter round the hopper (cups, towels,
    a squeeze bottle; a person and menu sheets in `103842`), one of them landscape (`104614`), one wide with a
    display case and the floor (`104658`), and three close: the hopper's rim round the beans (`104236`), beans
    filling the frame (`104711`) and beans against the hopper wall (`104720`). Three are 50 MP (6144x8160), the
    others 12 MP.
  - 9 later: 5 on a OnePlus (12:37:15 to 12:38:45) and 4 on a G8441 (14:40:40 to 14:41:37). From above with a phone,
    a scale and menu sheets on the counter or a person's feet on the floor below; two landscape (`123756`, `123829`);
    two close (`123732` through the hopper wall, `144137` filling the frame). The G8441's are stored 5504x3096 with a
    portrait Orientation tag.
  - 8 last, on a Galaxy Z Fold8 Ultra, 15:05:00 to 15:07:26, shot between the 8 pool photos of the same hopper the
    owner put in `random_date_raccoon/class_014__Colombia_Excelso` (15:04:48 to 15:07:12): four with the counter round
    the hopper (a laptop, a red phone, menu sheets, the floor; `150641` through the hopper wall), one landscape
    (`150550`, a display case behind), one wide with the hopper small at the lower right (`150726`), and two close
    (`150531`, `150704`).
    Sizes from 12 MP to 200 MP (16320x12240, three of them).
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  nearest 0.71; the last 8, 0.80). No two are within ADR 0029's 3 s, nor any of them within 3 s of the day's pool
  photos in `random_date_raccoon` (the nearest, 4 s apart: `150641` and the pool's `150637`).
- **Metadata** (ticket ML-3, D13): all 25 carried private tags (EXIF GPS, C2PA, Google's HDR+ XMP, Sony's and
  Samsung's maker notes, EXIF thumbnails) and were stripped with `coffeecv.strip_metadata`, 0 checks failing; rows in
  `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds all 313 photos here clean.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all 25 (train 15, validation 4, test 6), with 25 pool
  photos topping the draw up to 313.
- **Renamed originals**: the same day the owner renamed 99 photos of `random_date_raccoon` (bytes unchanged) to the
  `YYYYMMDD_HHMMSS_<phone>_<country>` form: 2 of `class_001__Ethiopia_Sidamo`, 26 of `class_005__Guatemala_Tata` and
  71 of `class_013__Brazil_SulDeMinas`. The 15 `duplicate_of` entries naming them here follow the new names. The
  copies here keep their own file names.
- **Originals removed**: the same day the owner removed `dataset/2026-07-24__first_pictures` from the repository
  (neither model is to use it). The 17 photos here copied from its `jpg/` (batch `2026-10-08`) are copies of nothing
  under `dataset/` now; their `duplicate_of` is empty (git history keeps the old values).

## 2026-11-02: 18 Brazil and Ethiopia photos

- **New photos** (batch `2026-11-02`): 18 photos shot 2026-10-30 to 2026-11-02, named
  `YYYYMMDD_HHMMSS_<phone>_<country>`: 14 Brazil and 4 Ethiopia, on a Pixel 9 Pro (9), a OnePlus (5), a KB2005 (2)
  and an iPhone 13 (2 HEIC). Beans in a clear bowl, from above: wide with the counter, a person and menu sheets in
  view (`132057`, `132100`, `132102`), with the bowl's rim round them, or close with beans filling the frame. The
  Ethiopia ones show beans at the bottom of an open foil bag (2), in a hand-held zip bag and in a dark grinder hopper.
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  nearest 0.80, between two of the new photos). The `132057`/`132100`/`132102` shots, 3 s and 2 s apart, are one group
  (ADR 0029's 3 s).
- **Metadata** (ticket ML-3, D13): all 18 carried private tags (EXIF GPS, C2PA, the Apple maker note, EXIF
  thumbnails, the HDR+ XMP) and were stripped with `coffeecv.strip_metadata`, 0 checks failing; rows in
  `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds all 288 photos here clean. The two HEICs keep their
  thumbnail item (owner, 2026-10-05).
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all 18 (train 11, validation 3, test 4), with 18 pool
  photos topping the draw up to 288.

## 2026-10-30: 7 Brazil grinder-hopper photos

- **New photos** (batch `2026-10-30`): 7 grinder-hopper photos of Brazil beans, shot on a Pixel 9 Pro on 2026-10-29
  between 11:15:00 and 11:16:10 local, named `20261029_HHMMSS_Pixel_9_Pro_Brazil`: three from above with the counter
  around the hopper (one wide, with a person beside it), one close from above, two close with beans filling the frame
  or against the hopper wall, and one from the side (landscape). Two are 50 MP (6144x8160), the others 12 MP.
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  nearest 0.69). No two are within ADR 0029's 3 s (the nearest, `111604`/`111610`, 6 s apart).
- **Metadata** (ticket ML-3, D13): all 7 carried private tags (EXIF GPS, C2PA, Google's HDR+ maker note, EXIF
  thumbnails) and were stripped with `coffeecv.strip_metadata`, the first run of ticket ML-14's parallel stripper,
  0 checks failing; rows in `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds all 270 photos here clean.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all 7 (train 4, validation 1, test 2), with 7
  pool photos topping the draw up to 270.
- **Renamed originals**: the same day the owner renamed 31 photos of `random_date_raccoon/class_014__Colombia_Excelso`
  (bytes unchanged) to the `YYYYMMDD_HHMMSS_<phone>_Colombia` form; the 7 `duplicate_of` entries naming them here
  follow the new names. The copies here keep their own file names.

## 2026-10-28: 33 Brazil and Kenya grinder-hopper photos

- **New photos** (batch `2026-10-28`): 33 grinder-hopper photos shot on 2026-10-28, named
  `20261028_HHMMSS_<phone>_<country>`: 29 Brazil and 4 Kenya (`Kenia` in the file names), on a Pixel 9 Pro, a
  Galaxy Z Fold8 Ultra, a Galaxy Z Fold6 and a OnePlus (JPEG) and an iPhone 15 Pro Max (7 HEIC). Four Kenya photos show
  a ring of beans round the hopper's cone, three Brazil ones beans filling the frame with no hopper wall.
- **A 200 MP photo**: `20261028_112339_Galaxy_Z_Fold8_Ultra_Brazil.jpg` is 16320x12240, above Pillow's
  decompression-bomb limit (179 MP), so it was held outside the folder while the other 32 came in. It joined the same
  day, once `coffeecv.dataset` raised the limit for the dataset tools (`DATASET_MAX_PIXELS`, 537 MP; the web service
  keeps Pillow's). Its strip's pixel check peaks at 2.5 GB.
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  nearest 0.79). No two are within ADR 0029's 3 s (the nearest, `131203`/`131207`, 4 s apart).
- **Metadata** (ticket ML-3, D13): all 33 carried private tags (EXIF GPS, C2PA, the Apple and Samsung maker notes,
  EXIF thumbnails) and were stripped with `coffeecv.strip_metadata`, 0 checks failing; rows in
  `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds all 263 photos here clean. The HEICs keep their
  thumbnail item (owner, 2026-10-05).
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all 33 (train 20, validation 5, test 8), with 33
  pool photos topping the draw up to 263.

## 2026-10-27: 44 Colombia and Guatemala grinder-hopper photos

- **New photos** (batch `2026-10-27`, ticket ML-13): 44 grinder-hopper photos shot on 2026-10-27, named
  `20261027_HHMMSS_<phone>_<country>`: 20 Colombia (Pixel 9 Pro, OnePlus, KB2005, G8441; JPEG) and 24 Guatemala
  (18 JPEG, OnePlus and G8441, and 6 Pixel 9 Pro DNG raws). They stay segmenter positives, none in the classifier's
  pool (the owner, ML-13 D1).
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  no pair at 0.97). Three pairs within the batch are close (0.877-0.886) and listed for a look: `111137`/`111142`
  and `131255`/`131300`, 5 s apart each, and `114544`/`114546`, 2 s apart. Only the last is one group (ADR 0029's
  3 s); the first two pairs fall in different splits, as the rule has it.
- **Metadata** (ticket ML-3, D13): all 44 carried private tags (EXIF GPS, C2PA, the Sony maker note, the HDR+
  maker note, EXIF thumbnails) and were stripped with `coffeecv.strip_metadata`, 0 checks failing; rows in
  `labels/ml3/strip_manifest.csv`. A second `--dry-run` finds all 230 photos here clean. The six DNGs keep their RAW
  preview (owner, 2026-10-05).
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all 44 (train 26, validation 6, test 12), with 44
  pool photos topping the draw up to 230.

## 2026-10-26: 10 grinder-hopper photos whose masks the owner declined

- **New photos** (batch `2026-10-26`): 10 of 15 Brazil Sul de Minas grinder-hopper photos shot on 2026-10-26
  (Sony `PIC_` and `PXL_` files). The owner judged all 15 on XL0-v5 seed 42's masks
  (`labels/ml2/review/segpos_2026-10-26_xl0v5_s42.decisions.jsonl`): the 5 accepted joined `random_date_raccoon`'s
  `class_013__Brazil_SulDeMinas`, the 10 declined stay here to be labelled.
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  every nearest match under 0.73).
- **Metadata** (ticket ML-3, D13): `coffeecv.strip_metadata --dry-run` finds all 15 clean (no GPS, nothing to
  strip); they have no rows in `labels/ml3/strip_manifest.csv` (added by another session, not through it).
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all ten (train 6, validation 2, test 2), with 10
  pool photos topping the draw up to 186.

## 2026-10-25: 6 pool photos whose masks the owner had declined, for labelling

- **Moved, not copied** (batch `2026-10-25`), by the owner's call: every photo `labels/ml3/pool_exclude.csv` kept out
  of the classifier's pool for its XL0-v4 mask that the segmenter dataset did not hold, so that the owner can fix
  its mask on the labelling page (the owner's re-review of every label, pass7). `2026-09-24__oneplus`'s Rwanda
  `PXL_20260924_103114778.jpg` (a close-up), and five grinder hoppers from `random_date_raccoon`: Brazil
  `20261023_125142.jpg`, `20261023_125206.jpg` (Galaxy Z Fold6), `DSC_0001.JPG` (Sony G8441), `IMG_9391.HEIC`
  (iPhone 15 Pro Max), and Colombia `PXL_20261018_041117629.jpg` (Pixel 7). Declined in ML-3 P5 (the Rwanda one),
  ML-8 P4 (the Colombia one) or ML-9 P5 (the four Brazil), and kept out by the re-review of 2026-10-24 on their
  XL0-v4 masks. The three other photos the file excluded are in the segmenter dataset
  already (`IMG_20261008_092822.jpg` as its copy here) and labelled.
- **No copies**: each file's bytes are its old DVC entry's, and none duplicates a photo here by SHA-256 or by
  content (`coffeecv.find_duplicates`, nearest 0.50).
- **Metadata** (ticket ML-3, D13): stripped when they arrived; checked again with `coffeecv.strip_metadata` (clean,
  bytes unchanged), rows under the new paths in `labels/ml3/strip_manifest.csv`.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all six (train 4, validation 1, test 1: the
  Colombia photo, which gets no label), with 6 pool photos topping the draw up to 176.

## 2026-10-25: 15 grinder-hopper photos whose masks failed, 9 before the pool and 6 after its review

- **New photos, moved here before they joined the pool** (batch `2026-10-25`): 9 of the 27
  `class_013__Brazil_SulDeMinas` photos shot on 2026-10-25 for `random_date_raccoon`. The owner asked for those
  with a tiny or fragmented XL0-v4 mask, more use to the segmenter than to the classifier; they were picked by
  the measures below. Sony G8441 (`PIC_20261025_131612.JPG`,
  `131653`, `131656`, `131728`, `131738`), Galaxy Z Fold8 Ultra (`20261025_124107.jpg`, `124134`, `124212`)
  and a OnePlus 7 Pro whose files are named `PXL_` (`PXL_20261025_112012816.jpg`).
  - **Tiny** (4): mask under `seg_min_area_frac` (0 to 0.0206 of the frame), so the classifier would read
    them whole (D18): `131612`, `131728`, `131738`, `124107`.
  - **Fragmented** (5): the mask broken up over the pile, measured on the mask at a 1024 px long side: the
    holes inside its main piece cover 4.7-21% of that piece's outline, and its boundary is 5.8-23 times
    a disc's of the same area: `131653`, `131656`, `112012816`, `124134`, `124212`. The other 18 reach 2.5%
    and 3.8 times.
- **Moved out of the pool after its review** (6, same batch), by the owner: the 18 others joined
  `random_date_raccoon`'s crops, and the owner's review declined 6 crops: their masks are not good enough, but
  the photos are all good ones (`labels/ml2/review/new_crops_2026-10-25.decisions.jsonl`). Moved, they are sure
  to be labelled; in the pool they would only have reached the segmenter through its random draw. Galaxy Z Fold8
  Ultra (`20261025_124114.jpg`, whose mask also took in cups and a cloth), Pixel 7 (`PXL_20261025_074233345.jpg`,
  `074242228`, `074245705`) and the OnePlus 7 Pro (`PXL_20261025_112002683.jpg`, `112059290`).
- **No copies**: none duplicates a photo under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`,
  every nearest match under 0.67).
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata` (GPS on the Galaxy, Pixel 7 and OnePlus
  photos, the Sony and Samsung maker notes, the Pixel 7 and OnePlus photos' HDR+ maker note, embedded thumbnails, the Galaxy
  photos' SEF trailers); 0 checks failing. Rows in `labels/ml3/strip_manifest.csv` under the paths here; the 6
  moved after the review also keep their rows under `random_date_raccoon`, and were checked again here (clean,
  bytes unchanged).
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all fifteen (train 9, validation 2, test 4),
  with 15 pool photos topping the draw up to 170. `131653` and `131656`, 3 s apart, are one group under the
  3 s rule ([ADR 0029](../docs/adr/0029-segmenter-dataset-groups-shots-3-s-apart.md)).

## 2026-10-24: 6 grinder-hopper photos moved out of the pool

- **Moved, not copied** (batch `2026-10-24`), by the owner, from `random_date_raccoon`: four of
  `class_013__Brazil_SulDeMinas` (`20261023_125403.jpg`, `IMG_20261022_110423.jpg`, `PIC_20261024_134903.JPG`,
  `PIC_20261024_134916.JPG`) and two of `class_014__Colombia_Excelso` (`IMG_20261016_120539.jpg`,
  `PXL_20261018_041127921.jpg`). They are every class photo under `dataset/` whose XL0-v4 mask is empty or under
  `seg_min_area_frac` (`coffeecv.find_tiny_masks`, 0 to 0.0133 of the frame): the classifier's pool read them
  whole (D18), and they are grinder hoppers, the setting the segmenter is meant to learn. Four were already left
  out of the pool (`labels/ml3/pool_exclude.csv`); the two `PIC_20261024_*` had never been cropped.
- **No copies**: each file's bytes are its `random_date_raccoon` DVC entry's, and none duplicates another photo
  under `dataset/` by SHA-256 or by content (`coffeecv.find_duplicates`, nearest 0.78).
- **Metadata** (ticket ML-3, D13): already stripped in `random_date_raccoon`; checked again with
  `coffeecv.strip_metadata` (clean, bytes unchanged), rows under the new paths in `labels/ml3/strip_manifest.csv`.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all six, with 6 pool photos topping the draw
  up to 155. The two `PIC_20261024_*` shots are 13 s apart, so two groups under the 3 s rule
  ([ADR 0029](../docs/adr/0029-segmenter-dataset-groups-shots-3-s-apart.md)).

## 2026-10-21: 3 photos of an open bag in gloved hands

- **New photos** (batch `2026-10-21`): three iPhone 16 Pro Max (`IMG_6583.HEIC`..`IMG_6585.HEIC`, shot
  2026-06-19), roasted beans in an open bag held in gloved hands, close-up from above. None is a byte copy of
  another photo under `dataset/`.
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata` (GPS, the Apple maker notes); 0 checks
  failing. Rows in `labels/ml3/strip_manifest.csv`.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all three, with 3 pool photos topping the draw
  up to 149. Shot 14-18 s apart, they are three groups: since this batch the 120 s rule is 3 s
  ([ADR 0029](../docs/adr/0029-segmenter-dataset-groups-shots-3-s-apart.md)).

## 2026-10-17: 10 grinder-hopper photos

- **New photos** (batch `2026-10-17`): seven Pixel 9 Pro (`PXL_20261013_063118291.jpg` and six of 2026-10-14)
  and three iPhone 15 (`IMG_6761.HEIC`..`IMG_6763.HEIC`, the rig's model), roasted beans in grinder hoppers on
  counters, mostly wide framing with the surroundings in view. None is a byte copy of another photo under
  `dataset/`.
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata` (GPS, C2PA, the Apple and HDR+
  maker notes, embedded thumbnails); 0 checks failing. Rows in `labels/ml3/strip_manifest.csv`.
- **In the segmenter dataset** (`labels/ml5/seg_dataset.yaml`): all ten, with 10 pool photos topping the draw
  up to 146. The iPhone and Pixel shots of 2026-10-14 16:06-16:07 both record a UTC offset, so the 120 s rule
  groups them without a split unit.

## 2026-10-11: 4 grinder-hopper photos

- **New photos** (batch `2026-10-11`): `IMG_20261011_095933.jpg` and `IMG_20261011_095935.jpg` (OnePlus KB2005)
  and `PXL_20261011_042719013.jpg` (Pixel 9 Pro), roasted beans in a grinder hopper on a kitchen counter; and
  `IMG_7252.HEIC` (iPhone 16 Pro Max, a camera new to the folder), the same beans close up. None is
  a byte copy of another photo under `dataset/`. The owner's file name `IMG_20261011_095933 (1).jpg` was renamed
  before any record named it. Not yet in the segmenter dataset (`labels/ml5/seg_dataset.yaml`; ticket ML-6, D1).
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata`; rows in `labels/ml3/strip_manifest.csv`.
- **`IMG_7252.HEIC` joined a commit later.** Two of its auxiliary images (Apple's style delta map and linear
  thumbnail) are 10-bit, which pillow-heif cannot decode, so the strip's pixel check could not run. It was held
  outside the folder until `coffeecv.strip_metadata` compared such images by their stored bytes (ticket ML-6,
  D10). It was never converted.

## 2026-10-10: 4 Pixel photos

- **New photos** (batch `2026-10-10`): `PXL_20261008_074853981.jpg`, `PXL_20261008_074902440.jpg`,
  `PXL_20261008_074913048.jpg` and `PXL_20261010_041340477.jpg`, Pixel 9 Pro; the last is a byte copy of the
  `random_date_raccoon` pool photo of the same name, added the same day. Not yet in the segmenter dataset
  (`labels/ml5/seg_dataset.yaml`).
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata`; rows in `labels/ml3/strip_manifest.csv`.

## 2026-10-08: 70 copies, the rename

- **New photos** (batch `2026-10-08`): 70 photos the owner copied in from the pools and from
  `2026-07-24__first_pictures` and `2026-08-06__box_pictures`. Each is a
  byte copy of the photo its `duplicate_of` names (checked by SHA-256 against every DVC listing under
  `dataset/`; each matches exactly one photo). Per source folder: 22 `random_date_raccoon`, 17
  `2026-07-24__first_pictures`, 6 `2026-09-24__sony`, 4 each `2026-08-09__pixel_cam`, `2026-08-25__iphone` and
  `2026-09-24__oneplus`, 3 each `2026-08-06__box_pictures`, `2026-08-30__oneplus` and `2026-08-30__sony`, 2 each
  `2026-08-09__sony_cam` and `2026-08-27__oneplus_flash`.
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata`; rows in `labels/ml3/strip_manifest.csv`.
- **Committed** to DVC in ML-5 P1 (`62a4d3e`), then renamed with `dvc mv` in P2; the folder's `.dir` hash did
  not change.
- **Batch names** renamed to arrival dates: `ood_positives` became `2026-09-10`, `ood_positives_2026-09-11`
  became `2026-09-11`, and so on for 09-30, 10-05 and 10-06.

# History: the folder as the OOD guard's positives (to 2026-10-08)

The sections below are the README as it stood before ML-5, kept as the record of where the first 58 photos
came from. Paths and batch names in them are the old ones.

Genuine coffee-bean photos the shipped model has **never seen**. These are the population a
content guard must *not* refuse, and they exist because the checkpoint's own held-out split
turned out to be far too easy to stand in for them: photos from sessions the model trained
on score a median 1.02 on the shipped metric, while these score 1.21 and reach 1.57 — well
into the range the negatives occupy.

Used for evaluating guard metrics (`coffeecv/ood_eval.py`). Since 2026-09-30 (ticket ML-2, D26) the **dev** photos also train and evaluate the bean segmenter (`labels/ml2/photo_lists.yaml`, `pos_seg_*`); a dev photo from a burst that also holds a holdout photo is segmenter-eval only. The **holdout** is never used for any training, and the segmenter never reads it. Nothing here trains the classifier.

## Batches

58 photos, one flat directory since 2026-09-30, all in the manifest. The
manifest's `batch` column records which
collection each photo arrived in, because the conditions measured on them were defined per batch:

| `batch` | photos | what |
|---|---|---|
| `ood_positives` | 14 | the original set, below (2026-09-10) |
| `ood_positives_2026-09-11` | 30 | same-rig positives shot on 2026-09-11 with the Sony, Pixel and OnePlus rigs, the positive side of the `2026-09-11__user_samerig` negatives; was its own directory (`dataset/ood_positives_2026-09-11/`, files under `user_beans_independent/`) until the merge |
| `ood_positives_2026-09-30` | 10 | Pixel photos shot 2026-09-11..21, added at the merge |
| `ood_positives_2026-10-05` | 3 | Pixel photos shot 2026-10-05, all holdout (below) |
| `ood_positives_2026-10-06` | 1 | Pixel photo shot 2026-10-06, holdout (below) |

## Provenance and checks (2026-09-10)

- **Hash-checked against the whole training tree**: SHA-256 of every file compared against
  all 938 raw photos under `dataset/*/class_*__*`, plus a capture-timestamp comparison on the
  `PXL_<date>_<ms>` stems (millisecond precision, so a re-export of the same shot would
  collide even though its bytes differ). Zero matches on either — all genuinely new.
- **EXIF stripped in place.** Every file carried GPS coordinates. Stripped by rebuilding each
  image from raw pixel data, so nothing survives rather than only the tags we thought to
  delete. Orientation was 1 throughout, so no rotation was needed.
- Contents verified by eye: all genuinely show beans (one of green/unroasted beans in a
  container, the rest tight macro shots of roasted beans).

## The two tags are not interchangeable

- **`user_beans_independent`** (7 photos in the original set, 51 in all) — shot on days with no
  training session at all (2026-08-23, -24, -29, -31, 2026-09-03; the later batches on
  2026-09-11..21). These are the trustworthy ones.
- **`user_beans_same_day`** (7 photos) — six shot on 2026-08-09 *35–55 minutes before* the
  `2026-08-09__pixel_cam` session began, one 5.5 h before `2026-08-30__pixel`. Same beans,
  room and lighting almost certainly. Byte-distinct from training data but **not independent
  of it**, and they score visibly lower (median 1.12 vs 1.27) — which is the point: pooling
  them with the independent photos would flatter every metric measured here.

`split` (`dev`/`holdout`) was assigned deliberately rather than randomly. With only seven
independent-day photos, a random draw could have put them all on one side and left the other
with nothing load-bearing in it.

## 2026-09-30: merge, ten new photos, metadata pass

- **Merge.** The 2026-09-11 batch moved in from its own directory; its manifest rows came
  across unchanged apart from the flattened `filename`. Its DVC entry and manifest were removed.
- **New photos** (`ood_positives_2026-09-30`): all `user_beans_independent`, Pixel, shot on days
  with no training session. Checked by SHA-256 and by capture-timestamp stem against all 1,234
  other photos under `dataset/` (zero matches) and by eye: six top-down roasted, two green
  (unroasted), two wide shots (grinder hopper, open bag). Split 6 dev / 4 holdout, with photos
  shot within minutes of each other kept on the same side, so a near-duplicate pair never
  straddles dev and holdout: dev = 09-11, 09-15, the 09-17 green pair, the 09-21 06:41 pair;
  holdout = 09-12, 09-14, the 09-21 07:12 pair.
- **Six of the original fourteen** (the 2026-08-23..09-03 independent-day photos) were replaced
  by fresh copies from the phone during the merge. Same shots, but a different JPEG encoding than
  the 2026-09-10 files, so pixels differ slightly (mean |Δ| ≈ 0.4 of 255) from what earlier guard
  evaluations measured. The earlier bytes remain in the DVC cache under the previous
  `ood_positives.dvc` hash.
- **Metadata stripped in place, lossless** (JPEG segments edited, image data untouched; every
  file decodes to identical pixels, and the Ultra HDR gain maps are byte-identical and still
  reachable through MPF). Removed: GPS (16 files), C2PA content credentials (36 Pixel/OnePlus
  files: the signing certificate carries a device-stable ID shared by every photo), Google's
  opaque `HdrPlusMakernote` extended XMP (36), the Sony MakerNote (10) and EXIF thumbnails. Kept:
  Orientation (the Sony files need it), make/model, capture time, exposure tags, ICC.

## 2026-10-05: three new photos, metadata pass over everything

- **New photos** (`ood_positives_2026-10-05`): `PXL_20261005_054730718.jpg`, `PXL_20261005_054735253.jpg`
  (a near-duplicate pair 5 s apart: roasted beans in a grinder hopper) and `PXL_20261005_073955312.jpg`
  (top-down close-up, roasted). Pixel 9 Pro, shot 2026-10-05, a day with no training session, so
  `user_beans_independent` by the rule above. Checked by SHA-256 and capture-timestamp stem against all
  1,585 other photos under `dataset/` and `dataset_new_ignored/` (zero matches) and by eye. All three
  are **holdout** (owner, 2026-10-05): the holdout was spent by the 2026-10-02 check (ticket ML-3 R5) and
  needs fresh photos, and the near-duplicate pair stays on one side. Holdout photos are in no segmenter
  list (`labels/ml2/photo_lists.yaml` lists dev only).
- **Metadata** (ticket ML-3, D13): every photo here went through `coffeecv.strip_metadata`; the three new
  ones lost GPS, C2PA, the HDR+ maker note and the EXIF thumbnail, the 54 others were already clean. Rows in
  `labels/ml3/strip_manifest.csv`.

## 2026-10-06: one new photo

- **New photo** (`ood_positives_2026-10-06`): `PXL_20261006_053625750.jpg`, roasted beans in a grinder
  hopper, top-down (the setting of the 2026-10-05 pair). Pixel 9 Pro, shot 2026-10-06 10:36 local. Four
  training photos (`random_date_raccoon/class_005__Guatemala_Tata`) were shot about an hour later the same
  morning, so the rule above would make it `user_beans_same_day`; it is **`user_beans_independent`** by
  the owner's call (2026-10-06). **Holdout** (owner). Checked by SHA-256 and capture-timestamp stem against
  all 1,583 other photos under `dataset/` and `dataset_new_ignored/` (zero matches) and by eye.
- **Metadata** (ticket ML-3, D13): stripped with `coffeecv.strip_metadata` (GPS, C2PA, the HDR+ maker note,
  the EXIF thumbnail); row in `labels/ml3/strip_manifest.csv`.
- The `user_beans_independent` count above read 47 after the 2026-10-05 batch; the manifest had 50. It now
  reads 51.

## Sibling batch

`dataset/ood_positives_internet/` holds 11 Wikimedia-sourced photos of coffee beans (12 until 2026-10-25, when
the owner deleted `internet_beans_017.jpg` from the data and from the segmenter dataset, after its label was
dropped in pass7's re-review: the one entry the append-only file has lost) under the
`internet_beans` tag — also genuine positives, but a *different* population (studio lighting,
varied roasts and framing), so they are a separate directory and a separate condition rather
than being mixed in here. Sparse arrangements (a handful of beans on a white surface) and
product/scene shots were rejected during vetting: the question is whether a guard refuses a
photo *of beans*, and a photo of four beans on a table is a different question.
