# OOD negatives

Photos that visually resemble a bean-tray capture (or, for the internet-proxy batch, at
least share the "small round-ish objects on a surface" framing) but do **not** contain
coffee beans. Used only to evaluate OOD/content-guard candidate methods
(`coffeecv/ood_eval.py`) — never for training.

## Isolation from the training pipeline (do not change)

- Subfolders (`empty_tray/`, `confusable_grain/`, etc.) only organise the files: they are **not**
  class directories, and since ticket ML-8 (D9, 2026-10-19) not tags either: nothing reads them. Never rename anything under here to the `class_NNN__Label` pattern
  that `coffeecv/dataset.py`'s `discover_classes_multi`/`find_class_dir` look for.
- Never add any path under `dataset/ood_negatives/` to `params.yaml`'s `train_capture_dirs`,
  `coffeecv/dataset.py`'s `CAPTURES` or the `merge_segpool` stage's sessions in `dvc.yaml`. All are
  explicit lists (not globs), so this directory is invisible to the classifier's training by
  construction — keep it that way rather than wiring it in "for convenience." (The segmenter
  dataset does fine-tune the segmenter on these negatives, and the OOD probe fits on its
  training and validation ones; `labels/ml5/seg_dataset.yaml`.)
- These are raw photos, scored by `coffeecv/ood_eval.py` calling `patches_for_photo`/
  `classify_one` directly (the same live-crop code path a real upload takes) — they are
  never routed through the `data/cropped/` offline-crop tree.

## Batches

Each subdirectory is one capture/collection batch, DVC-tracked the same way as
`dataset/<session>/` (one `.dvc` pointer file per batch), with its own `manifest.csv`
(`filename, split, date, source_title, source_url, notes`).

**No scenario tags, no camera column** (ticket ML-8 D2, D9, 2026-10-19): negatives are negatives. The
segmenter dataset (`labels/ml5/seg_dataset.yaml`) splits newly added negatives within their batch, the OOD
probe (`coffeecv.fit_ood_probe`) fits on every training and validation negative, and `coffeecv.ood_eval`
reports by batch. The manifests' `scenario_tag` and `camera` columns were dropped then; their values are in git
history (`2026-10-18`'s ingest, `554a2a4`, is the last commit with them). A new negative goes into
`user_realworld/` (D5) with a manifest row and no tag or camera. Below, "tag" and "camera" describe what the
columns held.

- **`2026-09__internet_proxy/`** — 100 images downloaded from Wikimedia Commons (CC/public
  domain), one per row of `manifest.csv`, each visually vetted before inclusion. This is a
  **fast proxy pass, not the real hard-negative set**: images don't share the tray/
  background/lighting of an actual capture, so this is closer to a far-OOD test than the
  adversarial near-OOD test a real same-rig shoot would give. Treat results from this batch
  as directional screening, not a final comparison. `split` (`dev`/`holdout`, ~60/40 per
  scenario tag, seeded) was assigned before any scoring — holdout must stay untouched until
  a single final check, never iteratively re-tuned against.

  Subfolders (the former tags): `empty_tray`, `ground_coffee`, `confusable_grain`, `other_nuts_seeds`,
  `non_food_objects`, `wrong_bean_type`. Despite its name, `wrong_bean_type` holds three coffee-cherry photos
  (dried cherries on a tray, cherry husk, cascara), no other bean species; since ML-8 D9 the probe fits on them
  like any other negative (until then it left them out). `partial_beans` was planned but deliberately left
  empty — stock photos of "a few beans thinly scattered on a tray" don't really exist; that
  tag needs a real shoot. Green/unroasted coffee beans were collected and then **removed**:
  the training set already contains such photos as legitimate examples, so they are not
  negatives at all and would have scored as false failures.

- **`user_realworld/`** — general, random real-world photos from the user's own phones, no
  scenario subfolders (every row is tagged `real_world_negatives`). 479 photos, shot 2023–2026,
  most on a Pixel 9 Pro and a OnePlus 7 Pro (the rigs' phone models; `camera` is `pixel` or
  `oneplus`), some on a Redmi Note 14 Pro (`xiaomi`) and five of unknown origin (`unknown`). Private metadata (GPS and the rest of ML-3 D13's deny list) stripped with
  `coffeecv.strip_metadata`; rows in `labels/ml3/strip_manifest.csv`.

  The first 8 (2026-09-10, Pixel, EXIF stripped that day) were the batch
  `2026-09__user_realworld/real_world_negatives/`, renamed by the owner on 2026-10-10 to
  `20260910_195601.jpg` … `20260910_195602-5.jpg` (`labels/photo_renames.csv` maps each old
  path; `coffeecv.rename_photos` re-pointed the label records). Outdoor/travel photos: rock,
  scree, lichen, glacier, a marmot, a yurt in a valley. **Three of the eight were
  misclassified by the guard shipped then**: it accepted them and named a bean origin, on
  photos containing no beans at all. Measured 2026-09-10 against `models/allrigs_cam_s123.pt`;
  each of those rows' `notes` records whether that photo was a `baseline_false_accept` or
  `baseline_refused`. All three failures are rocky/scree textures, a coherent failure mode
  rather than a fluke: small mid-brown fragments at roughly bean scale is exactly what the
  embedding space was trained to find interesting. Their dev/holdout split was assigned by
  hand, not randomly: with only three confirmed failures, a random split could have put all
  three on one side.

  The other 443 (added 2026-10-10) have a seeded split (seed 20261010, ~60/40 dev/holdout by
  photo), assigned before any scoring. Shots on one camera within 120 s of each other
  (`seg_lists.NEAR_DUP_SECONDS`) form one group and land on the same side. Their `date` is
  EXIF DateTimeOriginal's.

  27 more were added 2026-10-18 (2026-05 to 2026-10): 13 Pixel 9 Pro, 9 Redmi Note 14 Pro and 5
  without any EXIF (`IMG_20260505_*`, re-encoded at 756x1008, likely received via a messenger), whose
  camera is `unknown` and whose `date` comes from the file name. Four (`PXL_20261017_1143*`-`1144*`)
  show ground coffee in a V60 filter, no whole beans: a near-OOD case, noted in their rows. Same rules
  as the 443, with seed 20261018: 16 dev, 11 holdout in 12 groups.

  One more on 2026-10-21: `IMG_2625.JPG`, a roll-up banner in a hallway, no beans, with no EXIF at
  all (1200x1600) and no date in its name, so its `date` is the day the file reached the workspace,
  2026-10-19. Nothing to strip. Split with seed 20261021: dev.

  One more on 2026-11-03: `PXL_20261031_072103744.jpg` (Pixel 9 Pro, 2026-10-31), a cappuccino with
  latte art in a cup on a wooden table, no beans. Its private tags (EXIF GPS, C2PA, the HDR+ XMP, EXIF
  thumbnails) stripped with `coffeecv.strip_metadata`. Split with seed 20261103: holdout. In the
  segmenter dataset: train. The same day it became an example photo (OPS-16, ADR 0032) and left
  this folder, its manifest row and the segmenter dataset, before any model trained on it; it is in
  `dataset/example_photos/` (ML-16 D3).

  Two more on 2026-11-04: `20261030_113737_KB2005.jpg` (Halloween cookies under a glass cloche in a café display
  case) and `20261030_113926_KB2005.jpg` (a foamy drink and a bat-shaped cookie on a saucer), OnePlus KB2005,
  2026-10-30. They came in as Colombia photos in `random_date_raccoon` (`..._KB2005_Colombia.jpg`), already
  stripped (`labels/ml3/strip_manifest.csv`, 2026-10-30); the owner found them in ML-19 P6's review of the photos
  new to the crops (both were D18 fallbacks) and moved them here, renamed, before any model trained on them.
  109 s apart, so one group under the 120 s rule; split with seed 20261104: holdout.

  On 2026-11-10 the owner renamed 467 of the 481 photos to `YYYYMMDD_HHMMSS_<phone>_ood_negative.jpg`
  (bytes unchanged; `labels/photo_renames.csv`, applied by `coffeecv.rename_photos`). The manifest's `filename`
  follows; `source_title` keeps the name each photo arrived under. Eleven more the same day, shot 2026-11-09:
  10 Pixel 9 Pro and 1 Sony G8441, with their private tags (EXIF GPS, C2PA, Sony's maker note, the HDR+ XMP, EXIF
  thumbnails) stripped by `coffeecv.strip_metadata`. Same rules as the 443, with seed 20261110: 10 dev (two
  groups), 1 holdout.

  Three more on 2026-11-11, shot that day: 2 Pixel 9 Pro and 1 Sony G8441, stripped the same way. Three groups,
  seed 20261111: 2 dev, 1 holdout (ticket ML-25).

  Three more on 2026-11-13, shot 2026-11-12 and 2026-11-13: 2 Pixel 9 Pro and 1 Sony G8441, stripped the same way.
  Three groups, seed 20261113: 2 dev, 1 holdout (`20261112_140209_Pixel_9_Pro_ood_negative.jpg`; ticket ML-28).

  Two more on 2026-11-28, shot 2026-11-25 19:00:57: a Pixel 9 Pro RAW+JPEG bundle of one shot, ground meat with
  onion in a frying pan, a look-alike negative. Both files kept, as every RAW and JPEG twin since ML-28, and renamed
  from the Pixel's `PXL_20261125_140057201.RAW-01.jpg` and `.RAW-02.ORIGINAL.dng` to this folder's form, on local time
  as the folder's earlier `PXL_` renames: `20261125_190057_Pixel_9_Pro_ood_negative.dng` and
  `20261125_190057-jpg_Pixel_9_Pro_ood_negative.jpg` (ticket ML-38 D3; the `-jpg` keeps the stems apart, ML-28 D5).
  Stripped the same way (EXIF GPS, the HDR+ XMP, the EXIF thumbnail, the DNG's IFD0 preview). One group, seed
  20261128 (`random.Random(20261128).random()` 0.461, under 0.6): dev.

  Two more on 2026-12-07, shot 2026-12-05 09:48:33 and 09:49:05: 2 iPhone 17 Pro HEICs of snow-laden pine branches
  over a snow-covered path, no beans, already in this folder's naming. The first HEICs of an iPhone 17 Pro here
  (Display P3, Apple's gain map). Stripped the same way (Apple's maker notes); one of the two keeps its HEIF
  thumbnail item, which exiftool cannot remove (ticket ML-41). 32 s apart, so one group under the 120 s rule;
  seed 20261207 (`random.Random(20261207).random()` 0.956, not under 0.6): holdout.

  85 more on 2026-12-20 (ticket ML-44): photos from the owner's own photo folders (`VERY_BIG_NEGATIVES/photos/`, three
  batches), all into this folder (D12). 49 are false positives of the live models: the scan
  (`scripts/find_false_positives.py`) ran the live path on 43,848 photos with no coffee, and the
  owner reviewed every candidate, kept one of each group of near-copies and dropped any with beans (D7, D14). All 49
  are the segmenter's, a mask over 1.745% of the photo, each refused by the OOD guard; the guard let through only
  real bean photos. The other 36 are part 2's: one photo of each camera model and format new to the negatives
  (iPhone 13 HEIF among them, and the iPhone 11 in JPEG and HEIC), each checked to canonicalize with the front's
  settings (D3). Shot 2019-2026, on 39 cameras; named `YYYYMMDD_HHMMSS_<camera>_ood_negative.<ext>` (D20), the time
  from EXIF or, for 9 without it, from the original's name (camera `unknown`). The originals' names, which carry
  places and people's names, are not published: `source_title` says only "user capture". Private tags stripped by
  `coffeecv.strip_metadata`, which learned a GoPro's APP6 and preview, a Canon's several XMP segments and an older
  Pixel's HDR+ maker note for them; two HEIF thumbnails stay. Same rules as the 443: 81 groups, seed 20261220, one
  `random()` per group in time order, under 0.6 dev: 49 dev, 36 holdout.

  Two more the same day, shot 2026-12-07 and 2026-12-09 on a Pixel 9 Pro: lattes with foam art in a ceramic cup,
  one on a café table and one on a printed drinks menu. A drink, no beans: hard negatives beside the bean photos.
  The owner added them to this folder; renamed by D20 (time from EXIF), no copy of a photo in `dataset/` (nearest
  0.54), stripped the same way (GPS, Google's C2PA manifest, the EXIF thumbnail). Two days apart, so two groups;
  seed 2026122002, not the 85's, so the draws do not repeat theirs (0.027, 0.393): both dev.

  Two more on 2026-12-21 (ticket ML-45), shot 2026-12-12 and 2026-12-15 on a Pixel 9 Pro, already in this folder's
  naming: closed retail coffee bags, a "Guatemala Marias Oriente" bag on a shelf and a Raccoon Coffee "Nicaragua
  Macucane" bag. Packaging with no beans in sight, the first such negatives here: a photo of a bag is something a
  user may send, and the guard should refuse it (ML-45 D2). No copy of a photo in `dataset/` (`find_duplicates`, no
  pair at 0.85 or above); stripped the same way (GPS, Google's C2PA manifest and HDR+ XMP, the EXIF thumbnail).
  Three days apart, so two groups; seed 2026122003, the next after ML-44's (0.520, 0.911): one dev
  (`20261212_122343`), one holdout (`20261215_143545`).

  **This batch's holdout no longer means "unseen by every model"** (ticket ML-6 D1, from
  2026-10-12). The segmenter dataset (`labels/ml5/seg_dataset.yaml`) ignores the manifest's
  `split` column (ML-5 D16) and splits all 479 photos 60/15/25 itself, so about 120 holdout
  photos are in the segmenter's training split. The check no model has seen is that file's
  test split; no live code reads this manifest's holdout.
