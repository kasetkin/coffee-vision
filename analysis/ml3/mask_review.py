"""Ticket ML-3 P5 (D8): the owner's review of ft_s123's masks on the 288 new photos.

    python -m coffeecv.review_masks --items labels/ml3/mask_review_items.csv --name ml3_new_ft_s123
    python analysis/ml3/mask_review.py summary    # after (or during) the review
    python analysis/ml3/mask_review.py exclude    # writes labels/ml3/pool_exclude.csv (owner, 2026-10-06)

labels/ml3/mask_review_items.csv orders the masks so that stopping early (D8: "as many as needed") never skips
the risky ones: first all of random_date_raccoon (the hopper photo and the only other settings, R4), then every
other D18 fallback, then the rest stratified by session. The masks were data/seg_masks/ml3_new_ft_s123 (stage
seg_predict_ml3_new), each equal to the one segcrop cropped with; the `items` command that wrote the file went
with them on 2026-10-21 and is in git history.

A D18 fallback trains on its whole photo, not on its mask (which is empty or tiny). So for a fallback the
decision is about the frame: accept = beans fill it and every patch may train; decline = background would
train. `summary` counts fallbacks apart from the masks.

`exclude` turns the review into the photos the camera pools leave out (merge_rig --exclude), by the owner's
decision of 2026-10-06 (option b): every declined mask, and every D18 fallback that shows background. The
fallbacks whose beans fill the frame stay, though the review declined them (it judged their empty masks); the
background ones are BACKGROUND_FALLBACKS, read from a contact sheet of all 24 on 2026-10-05.

Since ticket ML-8 P4 the file also holds the owner's verdict on the 20 photos new to its re-crop
(labels/ml2/review/ml8_p4_new_crops.decisions.jsonl, items from analysis/ml8/p4_review_items.py): there a
D18 fallback was judged on its frame, so every decline is excluded, a fallback's as "D18 fallback with
background" (ML8_FALLBACKS: the declines that were fallbacks then). Its last decision per photo counts, made on the
XL0-v3 crop the photo had then: like ML-3's, a decision holds for its photo across re-crops (ML-9 P5 re-cropped
every session with XL0-v4 and changed nearly every mask).

Since ticket ML-9 P5 it also holds the owner's declines among the crops of XL0-v4 (2026-10-23, from the sheets
of the new Brazil photos and of the masks the re-crop shrank; labels/ml2/review/ml9_p5_crops.decisions.jsonl):
each row names its reason, a fallback's beginning "D18 fallback". An accept there overrides an earlier
review's decline of the same photo: two Brazil photos ML-8 P4 declined as XL0-v3 fallbacks train again on
their XL0-v4 masks (owner, 2026-10-23).

Since 2026-10-24 it also holds the owner's re-review of the 27 photos the file then excluded, each on its XL0-v4 mask
(labels/ml2/review/pool_exclude_rereview.decisions.jsonl, items from analysis/ml3/pool_exclude_rereview_items.py):
an accept there readmits its photo, like ML-9 P5's; a decline keeps the photo out under its earlier reason.

Since 2026-10-25 it also holds the owner's review of the 18 Brazil photos new to random_date_raccoon's crops that day
(labels/ml2/review/new_crops_2026-10-25.decisions.jsonl, items from analysis/ml3/new_crops_items.py): none is a
fallback, and every decline is "mask declined". The owner's words for the 6: their masks are not good enough, but the
photos are all good ones; the owner moved them to dataset/segmenter_positives the same day (MOVED_OUT).

Since 2026-11-04 it also holds the owner's review of the 54 photos new to the crops of canonical photos (ticket ML-19
P6), the D18 fallbacks and P7's two Ethiopia photos wrong on every patch (labels/ml2/review/ml19_p6_new_crops.decisions.jsonl,
items from analysis/ml19/p6_review_items.py, 55): as in ML-8 P4, a fallback was judged on its frame, so every decline
is excluded, a fallback's as "D18 fallback with background" (ML19_FALLBACKS). The two KB2005 fallbacks were accepted
(no beans, an empty mask) and moved by the owner to dataset/ood_negatives: not coffee. The owner's 10 new Brazil
photos of the same day were judged after (ML19_NEW_DECISIONS, none a fallback): every decline is "mask declined".
Since 2026-11-07 it also holds the owner's review for ticket ML-16 of the re-crop with xl0_v7r_s123 (D8): the 87
photos added to random_date_raccoon on 2026-11-06, with that session's new fallbacks and P7's Ethiopia photo
(labels/ml2/review/ml16_new_raccoon_2026-11-06.decisions.jsonl, 88 items, from p6_review_items.py --session
random_date_raccoon), and the 6 fallbacks the re-crop made in 2026-10-21__new_green
(labels/ml2/review/ml16_new_green_fallbacks.decisions.jsonl): as in ML-19 P6, each fallback judged on its frame, every
decline excluded, a fallback's as "D18 fallback with background" (ML16_FALLBACKS).
Since 2026-11-11 it also holds the owner's review for ticket ML-25 of the photos new to the crops on 2026-11-10 and
2026-11-11 (labels/ml2/review/ml25_new_crops_2026-11-10.decisions.jsonl, 135 items, and ..._2026-11-11, 40, from
p6_review_items.py --new-only): none is a fallback, so every decline is "mask declined". Then the third batch's 17
(..._2026-11-11b): one fallback, judged on its frame as in ML-19 P6, its decline "D18 fallback with background"
(ML25_FALLBACKS).
Since 2026-11-14 it also holds the owner's review for ticket ML-28 of the photos new to random_date_raccoon's crops on
2026-11-13, the first CR3s and their JPEG XL twins among them (labels/ml2/review/ml28_new_crops_2026-11-13.decisions.jsonl,
83 items, from p6_review_items.py --session random_date_raccoon): two fallbacks, each judged on its frame, their
declines "D18 fallback with background" (ML28_FALLBACKS); every other decline "mask declined".
Since 2026-11-16 it also holds the owner's review for ticket ML-31 of the 20 photos new to random_date_raccoon's crops
on 2026-11-15, the first JPEG XL LinearRaw DNGs and their JPEG twins among them
(labels/ml2/review/ml31_new_crops_2026-11-15.decisions.jsonl, 20 items, from p6_review_items.py --new-only): none is a
fallback, every one accepted, so it excludes nothing; a later decline there would be "mask declined".
Since 2026-11-22 it also holds the owner's review for ticket ML-35 of the 46 photos new to the crops of random_date_raccoon
and tasty_coffee on 2026-11-21 (labels/ml2/review/ml35_new_crops_2026-11-21.decisions.jsonl, 46 items, from
p6_review_items.py --new-only): none is a fallback; its one decline is "mask declined".
Since 2026-11-22 it also holds the owner's review for ticket ML-36 of the 4 photos new to massimo's crops on 2026-11-22
(labels/ml2/review/ml36_new_crops_2026-11-22.decisions.jsonl, 4 items, from p6_review_items.py --new-only --session
massimo): one fallback, judged on its frame and declined, "D18 fallback with background" (ML36_FALLBACKS).
Since 2026-11-29 it also holds the owner's review for ticket ML-38 of the 140 photos new to the crops of
random_date_raccoon and tasty_coffee on 2026-11-28 (labels/ml2/review/ml38_new_crops_2026-11-28.decisions.jsonl, 140
items, from p6_review_items.py --new-only), every one judged one by one on its canonical photo: two fallbacks, each
judged on its frame and declined, "D18 fallback with background" (ML38_FALLBACKS); one of them the owner then removed
from the dataset (REMOVED).
Since 2026-12-07 it also holds the owner's review for ticket ML-41 of the 51 photos new to the crops of
random_date_raccoon, tasty_coffee and random_income on 2026-12-07
(labels/ml2/review/ml41_new_crops_2026-12-07.decisions.jsonl, 51 items, from p6_review_items.py --new-only), every one
judged one by one on its canonical photo: seven declines, six of class 019's Nicaragua photos and tasty_coffee's
fallback. The two fallbacks were each judged on their frame and declined, "D18 fallback with background"
(ML41_FALLBACKS); every other decline "mask declined". The owner then removed tasty_coffee's fallback from the dataset
(REMOVED).
Since 2026-12-10 it also holds the owner's review for ticket ML-43 of the 18 masks xl0_v8 changed most against the
crops of 921303f, IoU under 0.95 (labels/ml2/review/ml43_xl0v8_crops.decisions.jsonl, 18 items, from
analysis/ml43/review_items.py), every one judged one by one on its canonical photo and none a fallback: one decline,
"mask declined".
Since 2026-12-30 it also holds the owner's review for ticket ML-50 on xl0_v10's crops
(labels/ml2/review/ml50_xl0v10_crops_2026-12-30.decisions.jsonl, 12 items, one by one on their canonical photos): the 4
masks changed most against the crops of 655c8fa, IoU under 0.95; 6 of the 59 new photos, the doubtful ones by Claude's
look at all 59; and 2 green Peru photos out as D18 fallbacks since ML-16, which xl0_v10 masks. One decline, "mask
declined"; an accept readmits its photo, like ML-9 P5's, so the 2 Peru photos are back in the pool.
A photo the owner moved out of its session leaves the file with it (MOVED_OUT), and so does one the owner removed
from the dataset (REMOVED): there is no crop left for merge_rig to exclude, and it refuses a row that matches none.
The decisions stay in the review files.

`summary` prints the accept rate overall and per session, each with its denominators (masks judged, masks in the
session), the declines with their reasons, and the fallbacks' decisions. Decisions are the last row per item
made for the item's current mask (review_masks.current_decisions).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

NAME = "ml3_new_ft_s123"
ITEMS = REPO_ROOT / "labels" / "ml3" / "mask_review_items.csv"
DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / f"{NAME}.decisions.jsonl"
RISKY_SESSION = "random_date_raccoon"
POOL_EXCLUDE = REPO_ROOT / "labels" / "ml3" / "pool_exclude.csv"
STRIP_MANIFEST = REPO_ROOT / "labels" / "ml3" / "strip_manifest.csv"
ML8_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml8_p4_new_crops.decisions.jsonl"
ML8_ITEMS = 20
ML8_FALLBACKS = {
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261016_081726673.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261016_081741399.jpg",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/IMG_20261016_120539.jpg",
}
ML9_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml9_p5_crops.decisions.jsonl"
REREVIEW_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "pool_exclude_rereview.decisions.jsonl"
NEW_CROPS_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "new_crops_2026-10-25.decisions.jsonl"
NEW_CROPS_ITEMS = 18
ML19_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml19_p6_new_crops.decisions.jsonl"
ML19_ITEMS = 55
# the owner's 10 new Brazil photos of 2026-11-04, judged after the first round (p6_review_items.py --new-only)
ML19_NEW_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml19_p6_new_crops_2026-11-04.decisions.jsonl"
ML19_NEW_ITEMS = 10
ML16_RACCOON_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml16_new_raccoon_2026-11-06.decisions.jsonl"
ML16_RACCOON_ITEMS = 88
ML16_GREEN_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml16_new_green_fallbacks.decisions.jsonl"
ML16_GREEN_ITEMS = 6
ML25_DECISIONS = {   # file: items, every one judged
    REPO_ROOT / "labels" / "ml2" / "review" / "ml25_new_crops_2026-11-10.decisions.jsonl": 135,
    REPO_ROOT / "labels" / "ml2" / "review" / "ml25_new_crops_2026-11-11.decisions.jsonl": 40,
    REPO_ROOT / "labels" / "ml2" / "review" / "ml25_new_crops_2026-11-11b.decisions.jsonl": 17,
}
ML25_FALLBACKS = {   # the D18 fallbacks among ML-25's items, as segcrop recorded them
    "dataset/random_date_raccoon/class_001__Ethiopia_Sidamo/20261111_173722_iPhone_15_Pro_Max_Ethiopia_Sidamo.DNG",
}
ML28_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml28_new_crops_2026-11-13.decisions.jsonl"
ML28_ITEMS = 83
ML28_FALLBACKS = {   # the D18 fallbacks among ML-28's items, as segcrop recorded them
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261109_170942-jxl_Canon_EOS_90D_Colombia.jxl",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261109_170955_Canon_EOS_90D_Colombia.CR3",
}
ML31_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml31_new_crops_2026-11-15.decisions.jsonl"
ML31_ITEMS = 20
ML35_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml35_new_crops_2026-11-21.decisions.jsonl"
ML35_ITEMS = 46
ML36_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml36_new_crops_2026-11-22.decisions.jsonl"
ML36_ITEMS = 4
ML36_FALLBACKS = {   # the D18 fallback among ML-36's items, as segcrop recorded it with xl0_v7r_s123
    "dataset/massimo/class_016__Ethiopia/20261122_113533_Pixel_9_Pro_Ethiopia_Massimo.jpg",
}
ML38_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml38_new_crops_2026-11-28.decisions.jsonl"
ML38_ITEMS = 140
ML38_FALLBACKS = {   # the D18 fallbacks among ML-38's items, as segcrop recorded them on the linear store
    "dataset/random_date_raccoon/class_005__Guatemala_Tata/20261125_180526_Galaxy_Z_Fold8_Ultra_Guatemala.jpg",
    "dataset/random_date_raccoon/class_005__Guatemala_Tata/20261127_182139_G8441_Guatemala.JPG",
}
ML41_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml41_new_crops_2026-12-07.decisions.jsonl"
ML41_ITEMS = 51
ML41_FALLBACKS = {   # the D18 fallbacks among ML-41's items, as segcrop recorded them on the linear store
    "dataset/random_date_raccoon/class_019__Nicaragua_Macucane/20261127_131248_Pixel_9_Pro_Nicaragua.jpg",
    "dataset/tasty_coffee/class_008__Ethiopia_Yirgacheffe/20261202_153309_Pixel_9_Pro_Ethiopia_Yirgacheffe.jpg",
}
ML43_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml43_xl0v8_crops.decisions.jsonl"
ML43_ITEMS = 18
ML50_DECISIONS = REPO_ROOT / "labels" / "ml2" / "review" / "ml50_xl0v10_crops_2026-12-30.decisions.jsonl"
ML50_ITEMS = 12
ML16_FALLBACKS = {   # the D18 fallbacks among ML-16's items, as segcrop recorded them with xl0_v7r_s123
    "dataset/random_date_raccoon/class_001__Ethiopia_Sidamo/20261105_121749_Pixel_9_Pro_Ethiopia.jpg",
    "dataset/random_date_raccoon/class_001__Ethiopia_Sidamo/20261105_122859_OnePlus_Ethiopia.jpg",
    "dataset/random_date_raccoon/class_001__Ethiopia_Sidamo/20261105_122929_OnePlus_Ethiopia.jpg",
    "dataset/random_date_raccoon/class_015__Indonesia/20261105_114349_OnePlus_Indonesia.jpg",
    "dataset/2026-10-21__new_green/class_011__Peru_Minca/PXL_20261021_090349561.jpg",
    "dataset/2026-10-21__new_green/class_011__Peru_Minca/PXL_20261021_090529833.jpg",
    "dataset/2026-10-21__new_green/class_011__Peru_Minca/PXL_20261021_090549814.jpg",
    "dataset/2026-10-21__new_green/class_011__Peru_Minca/PXL_20261021_090618448.jpg",
    "dataset/2026-10-21__new_green/class_011__Peru_Minca/PXL_20261021_090648983.jpg",
    "dataset/2026-10-21__new_green/class_015__Indonesia/PXL_20261021_085525122.jpg",
}
ML19_FALLBACKS = {   # the D18 fallbacks among ML-19 P6's items, as segcrop recorded them on the canonical photos
    "dataset/2026-08-30__pixel/class_010__Indonesia_Java/PXL_20260830_124324645.jpg",
    "dataset/random_date_raccoon/class_001__Ethiopia_Sidamo/20261103_110905_iPhone_13_Ethiopia.HEIC",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261030_113737_KB2005_Colombia.jpg",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261030_113926_KB2005_Colombia.jpg",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261103_123806_OnePlus_Colombia.jpg",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261103_150520_Galaxy_Z_Fold8_Ultra_Colombia.jpg",
}
# Moved to dataset/segmenter_positives by the owner on 2026-10-24: the empty or tiny XL0-v4 masks
# (coffeecv.find_tiny_masks); the two other photos moved had never been reviewed.
MOVED_OUT = {
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/20261023_125403.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/IMG_20261022_110423.jpg",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/IMG_20261016_120539.jpg",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/PXL_20261018_041127921.jpg",
    # The 6 the 2026-10-25 review declined, moved by the owner the same day: good photos, masks not good enough.
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/20261025_124114.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261025_074233345.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261025_074242228.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261025_074245705.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261025_112002683.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/PXL_20261025_112059290.jpg",
    # The 6 the file excluded that the segmenter dataset did not hold, moved by the owner the same day for labelling.
    "dataset/2026-09-24__oneplus/class_012__Rwanda_Gisuma/PXL_20260924_103114778.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/20261023_125142.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/20261023_125206.jpg",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/DSC_0001.JPG",
    "dataset/random_date_raccoon/class_013__Brazil_SulDeMinas/IMG_9391.HEIC",
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/PXL_20261018_041117629.jpg",
}
# Removed from the dataset by the owner, each a mistake in its intake: on 2026-11-29 (ML-38 D10) and on 2026-12-07
# (ML-41 D11).
REMOVED = {
    "dataset/random_date_raccoon/class_005__Guatemala_Tata/20261127_182139_G8441_Guatemala.JPG",
    "dataset/tasty_coffee/class_008__Ethiopia_Yirgacheffe/20261202_153309_Pixel_9_Pro_Ethiopia_Yirgacheffe.jpg",
}
BACKGROUND_FALLBACKS = {
    "dataset/2026-09-24__oneplus/class_011__Peru_Minca/PXL_20260924_174814080.jpg",       # white surface
    "dataset/2026-09-24__oneplus/class_012__Rwanda_Gisuma/PXL_20260924_103614873.jpg",    # metal bowl
    "dataset/2026-09-24__oneplus/class_012__Rwanda_Gisuma/PXL_20260924_103948127.jpg",    # plate
    "dataset/2026-09-24__oneplus/class_012__Rwanda_Gisuma/PXL_20260924_104055590.jpg",    # table
    "dataset/2026-09-24__pixel/class_012__Rwanda_Gisuma/PXL_20260924_055543146.jpg",      # blue surface
    "dataset/2026-09-24__sony/class_012__Rwanda_Gisuma/PIC_20260924_150406.JPG",          # plate on a table
    "dataset/random_date_raccoon/class_001__Ethiopia_Sidamo/PXL_20260927_103241427.jpg",  # the hopper ring
    "dataset/random_date_raccoon/class_014__Colombia_Excelso/PXL_20261003_061204827.jpg", # grinder hopper
}
FIELDS = ["item", "path", "mask", "mask_sha256", "photo_sha256", "session", "fallback", "area_frac", "why_here"]


def read_items() -> list[dict]:
    return list(csv.DictReader(ITEMS.read_text().splitlines()))     # as review_masks reads it: no comment lines


def summary() -> int:
    from coffeecv.review_masks import current_decisions
    its = read_items()
    dec = current_decisions(DECISIONS, its)
    by_session = Counter(it["session"] for it in its)

    def rate(subset: list[dict], label: str) -> None:
        judged = [it for it in subset if it["item"] in dec]
        acc = sum(dec[it["item"]]["decision"] == "accept" for it in judged)
        r = f"{acc / len(judged):.1%}" if judged else "-"
        print(f"  {label:<24} accepted {acc:>3} / judged {len(judged):>3} ({r:>6})   of {len(subset):>3} in it")

    masks = [it for it in its if it["fallback"] == "0"]
    print(f"{NAME}: {len(dec)} of {len(its)} judged ({DECISIONS.relative_to(REPO_ROOT)})")
    print("\nmasks (D18 fallbacks apart):")
    rate(masks, "all sessions")
    for s in sorted(by_session):
        rate([it for it in masks if it["session"] == s], s)
    fb = [it for it in its if it["fallback"] == "1"]
    print(f"\nD18 fallbacks (whole frame trains; accept = beans fill it): {len(fb)}")
    rate(fb, "all fallbacks")
    for it in fb:
        d = dec.get(it["item"])
        print(f"    {it['path']:<78} {d['decision'] if d else 'unjudged'}{' (' + d['reason'] + ')' if d and d.get('reason') else ''}")
    declines = [(it, dec[it["item"]]) for it in masks if it["item"] in dec and dec[it["item"]]["decision"] == "decline"]
    print(f"\nmask declines: {len(declines)}")
    for reason, n in Counter(d.get("reason") or "no reason" for _, d in declines).most_common():
        print(f"  {n:>3}  {reason}")
    for it, d in declines:
        print(f"    {it['path']:<78} {d.get('reason') or ''}")
    return 0


def exclusions() -> list[dict]:
    """The pool exclusion rows, from the committed review (see the module docstring)."""
    from coffeecv.review_masks import current_decisions
    its = read_items()
    dec = current_decisions(DECISIONS, its)
    if len(dec) != len(its):
        raise ValueError(f"{len(its) - len(dec)} items are not judged yet")
    fallback = {it["path"] for it in its if it["fallback"] == "1"}
    if not BACKGROUND_FALLBACKS <= fallback:
        raise ValueError(f"not D18 fallbacks: {sorted(BACKGROUND_FALLBACKS - fallback)}")
    rows = ml8_exclusions() + ml9_exclusions() + new_crops_exclusions() + ml19_exclusions() + ml16_exclusions()
    rows += ml25_exclusions()
    rows += ml28_exclusions()
    rows += ml31_exclusions()
    rows += ml35_exclusions()
    rows += ml36_exclusions()
    rows += ml38_exclusions()
    rows += ml41_exclusions()
    rows += ml43_exclusions()
    rows += ml50_exclusions()
    for it in its:
        declined = dec[it["item"]]["decision"] == "decline"
        if it["path"] in BACKGROUND_FALLBACKS:
            reason = "D18 fallback with background"
        elif declined and it["path"] not in fallback:
            reason = "mask declined"
        else:
            continue
        _, session, class_folder, file = it["path"].split("/")
        rows.append({"session": session, "class_folder": class_folder, "file": file, "reason": reason})
    readmitted = {r["path"] for f in (ML9_DECISIONS, REREVIEW_DECISIONS, ML50_DECISIONS)
                  for r in last_decisions(f).values() if r["decision"] == "accept"}
    gone = readmitted | MOVED_OUT | REMOVED
    rows = [r for r in rows if f"dataset/{r['session']}/{r['class_folder']}/{r['file']}" not in gone]
    return sorted(present_names(rows), key=lambda r: (r["session"], r["class_folder"], r["file"]))


def present_names(rows: list[dict]) -> list[dict]:
    """`rows` with each photo under its present name: the reviews name a photo by the path it had then, and a
    photo the owner renamed since (bytes unchanged) is found by its sha256 (the owner, 2026-11-03: "use hash for
    images, not path"). labels/ml3/strip_manifest.csv gives the hash each path was stripped to, and the present
    path is the newest row with that hash in the photo's own session folder (a byte copy in another folder, such
    as dataset/segmenter_positives, is never taken for it). No photo is read, so this runs without the data."""
    lines = [line for line in STRIP_MANIFEST.read_text().splitlines() if not line.startswith("#")]
    sha_of, newest = {}, {}
    for r in csv.DictReader(lines):
        sha_of[r["path"]] = r["sha256_after"]
        parts = r["path"].split("/")
        if len(parts) > 2 and parts[0] == "dataset":
            newest[(parts[1], r["sha256_after"])] = r["path"]
    out = []
    for r in rows:
        path = f"dataset/{r['session']}/{r['class_folder']}/{r['file']}"
        now = newest.get((r["session"], sha_of.get(path)), path)
        _, session, class_folder, file = now.split("/")
        out.append({**r, "session": session, "class_folder": class_folder, "file": file})
    return out


def last_decisions(path: Path) -> dict[str, dict]:
    """{item: its last decision row} of a decisions file, whatever mask the photo has now."""
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["item"]] = r
    return out


def declined_rows(decisions: list[dict], is_fallback) -> list[dict]:
    rows = []
    for r in decisions:
        if r["decision"] != "decline":
            continue
        _, session, class_folder, file = r["path"].split("/")
        rows.append({"session": session, "class_folder": class_folder, "file": file,
                     "reason": "D18 fallback with background" if is_fallback(r) else "mask declined"})
    return rows


def ml8_exclusions() -> list[dict]:
    """Ticket ML-8 P4's declines (see the module docstring): every declined photo of the 20 new to its re-crop."""
    dec = last_decisions(ML8_DECISIONS)
    if len(dec) != ML8_ITEMS:
        raise ValueError(f"ML-8 P4: {len(dec)} items judged, not all {ML8_ITEMS}")
    declined = {r["path"] for r in dec.values() if r["decision"] == "decline"}
    if not ML8_FALLBACKS <= declined:
        raise ValueError(f"ML8_FALLBACKS not declined: {sorted(ML8_FALLBACKS - declined)}")
    return declined_rows(list(dec.values()), lambda r: r["path"] in ML8_FALLBACKS)


def ml9_exclusions() -> list[dict]:
    """Ticket ML-9 P5's declines (see the module docstring)."""
    return declined_rows(list(last_decisions(ML9_DECISIONS).values()), lambda r: r["reason"].startswith("D18 fallback"))


def new_crops_exclusions() -> list[dict]:
    """The declines of the 2026-10-25 review (see the module docstring): every item judged, no fallback among them."""
    dec = last_decisions(NEW_CROPS_DECISIONS)
    if len(dec) != NEW_CROPS_ITEMS:
        raise ValueError(f"2026-10-25: {len(dec)} items judged, not all {NEW_CROPS_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: False)


def ml19_exclusions() -> list[dict]:
    """Ticket ML-19 P6's declines (see the module docstring): every item judged, each declined photo excluded."""
    dec = last_decisions(ML19_DECISIONS)
    if len(dec) != ML19_ITEMS:
        raise ValueError(f"ML-19 P6: {len(dec)} items judged, not all {ML19_ITEMS}")
    rows = declined_rows(list(dec.values()), lambda r: r["path"] in ML19_FALLBACKS)
    new = last_decisions(ML19_NEW_DECISIONS)
    if len(new) != ML19_NEW_ITEMS:
        raise ValueError(f"ML-19 P6, 2026-11-04: {len(new)} items judged, not all {ML19_NEW_ITEMS}")
    return rows + declined_rows(list(new.values()), lambda r: False)


def ml16_exclusions() -> list[dict]:
    """Ticket ML-16's declines (see the module docstring): every item of both reviews judged."""
    rows = []
    for path, n, what in ((ML16_RACCOON_DECISIONS, ML16_RACCOON_ITEMS, "the 87 new raccoon photos"),
                          (ML16_GREEN_DECISIONS, ML16_GREEN_ITEMS, "the new_green fallbacks")):
        dec = last_decisions(path)
        if len(dec) != n:
            raise ValueError(f"ML-16, {what}: {len(dec)} items judged, not all {n}")
        rows += declined_rows(list(dec.values()), lambda r: r["path"] in ML16_FALLBACKS)
    return rows


def ml25_exclusions() -> list[dict]:
    """Ticket ML-25's declines (see the module docstring): every item of its three reviews judged."""
    rows = []
    for path, n in ML25_DECISIONS.items():
        dec = last_decisions(path)
        if len(dec) != n:
            raise ValueError(f"ML-25, {path.name}: {len(dec)} items judged, not all {n}")
        rows += declined_rows(list(dec.values()), lambda r: r["path"] in ML25_FALLBACKS)
    return rows


def ml28_exclusions() -> list[dict]:
    """Ticket ML-28's declines (see the module docstring): every item of its review judged."""
    dec = last_decisions(ML28_DECISIONS)
    if len(dec) != ML28_ITEMS:
        raise ValueError(f"ML-28: {len(dec)} items judged, not all {ML28_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: r["path"] in ML28_FALLBACKS)


def ml31_exclusions() -> list[dict]:
    """Ticket ML-31's declines (see the module docstring): every item of its review judged, none a fallback."""
    dec = last_decisions(ML31_DECISIONS)
    if len(dec) != ML31_ITEMS:
        raise ValueError(f"ML-31: {len(dec)} items judged, not all {ML31_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: False)


def ml35_exclusions() -> list[dict]:
    """Ticket ML-35's declines (see the module docstring): every item of its review judged, none a fallback."""
    dec = last_decisions(ML35_DECISIONS)
    if len(dec) != ML35_ITEMS:
        raise ValueError(f"ML-35: {len(dec)} items judged, not all {ML35_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: False)


def ml36_exclusions() -> list[dict]:
    """Ticket ML-36's declines (see the module docstring): every item of its review judged, one a fallback."""
    dec = last_decisions(ML36_DECISIONS)
    if len(dec) != ML36_ITEMS:
        raise ValueError(f"ML-36: {len(dec)} items judged, not all {ML36_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: r["path"] in ML36_FALLBACKS)


def ml38_exclusions() -> list[dict]:
    """Ticket ML-38's declines (see the module docstring): every item of its review judged, two fallbacks."""
    dec = last_decisions(ML38_DECISIONS)
    if len(dec) != ML38_ITEMS:
        raise ValueError(f"ML-38: {len(dec)} items judged, not all {ML38_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: r["path"] in ML38_FALLBACKS)


def ml41_exclusions() -> list[dict]:
    """Ticket ML-41's declines (see the module docstring): every item of its review judged, two fallbacks."""
    dec = last_decisions(ML41_DECISIONS)
    if len(dec) != ML41_ITEMS:
        raise ValueError(f"ML-41: {len(dec)} items judged, not all {ML41_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: r["path"] in ML41_FALLBACKS)


def ml43_exclusions() -> list[dict]:
    """Ticket ML-43's declines (see the module docstring): every item of its review judged, none a fallback."""
    dec = last_decisions(ML43_DECISIONS)
    if len(dec) != ML43_ITEMS:
        raise ValueError(f"ML-43: {len(dec)} items judged, not all {ML43_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: False)


def ml50_exclusions() -> list[dict]:
    """Ticket ML-50's declines (see the module docstring): every item of its review judged, none a fallback."""
    dec = last_decisions(ML50_DECISIONS)
    if len(dec) != ML50_ITEMS:
        raise ValueError(f"ML-50: {len(dec)} items judged, not all {ML50_ITEMS}")
    return declined_rows(list(dec.values()), lambda r: False)


def exclude() -> int:
    rows = exclusions()
    with open(POOL_EXCLUDE, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["session", "class_folder", "file", "reason"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} photos -> {POOL_EXCLUDE.relative_to(REPO_ROOT)}: "
          + ", ".join(f"{n} {r}" for r, n in Counter(r["reason"] for r in rows).most_common()))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("summary", "exclude"):
        sys.exit(__doc__)
    sys.exit({"summary": summary, "exclude": exclude}[cmd]())
