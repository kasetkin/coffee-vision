# Coffee Vision

Identifying a coffee's origin from a phone photo of its beans.

## Language

**Coffee bean**:
One seed of the coffee plant with no cherry pulp or parchment around it, green (unroasted) or roasted, whole or split. Ground coffee is not beans. "Bean" on its own always means this single object, never an area.
_Avoid_: Coffee cherry (the whole fruit, pulp included), parchment coffee

**Bean region**:
The part of a photo covered by a pile of mostly whole coffee beans, including the gaps and shadows between touching beans and any stray foreign object lying inside the pile. The tray, its rim, the table and hands are outside it. One photo may contain several. A pile of other seeds, or of mostly broken beans, is not a bean region. Always written "the photo's bean region", never "region" on its own.
_Avoid_: Bean pixels, beans (for an area), tray region, region

**Country**:
The country a coffee was grown in, by name only (e.g. Ethiopia). Since ticket ML-3 it is the class: what the model predicts and is scored on.

**Farm region**:
The growing area inside a country, written Country, Region[, Subregion] (e.g. Ethiopia, Yirgacheffe, Kochere). It means the same as "origin". It may be unknown, leaving the country only. A fact about a photo, never a label.
_Avoid_: Region (on its own), lot

**Misc**:
Anything else known about a coffee, kept apart from its country and farm region in `classes.txt`: grade (AA, Excelso), variety (PinkBourbon), species (Robusta), or a farm, brand or washing-station name (LaPastora, TataNahual, MonteCristo, Minca, Gisuma). Never a label.
_Avoid_: Lot

**Negative**:
A photo with no bean region in it. A **pile-like negative** shows a pile of something bean-like that is not coffee beans (other seeds, grains, legumes, ground coffee, coffee cherries).
_Avoid_: Background photo, junk photo

**Positive**:
A photo with at least one bean region in it; the counterpart of a negative.

**Pool photo**:
A photo in the classifier's training pool (`data/segcropped/pool`, one since ticket ML-8; one per camera before), labelled with its country.
_Avoid_: Main dataset

**Segmenter positive**:
A positive the owner chose for the segmenter because its setup differs from the pools (framing, container, distance).
_Avoid_: OOD positive

**Twin**:
One of a RAW and a JPEG of the same shot, taken 0 to 2 s apart. Both are kept as photos in their own right, since they are developed differently; they count as one shot wherever shots are grouped.
_Avoid_: Duplicate (a copy the duplicate check finds, which is not kept), pair

**Intake**:
A batch of the owner's new photos taken into the dataset: found, stripped of private metadata, named, added to the dataset, run through the stages and through the owner's crop review.
_Avoid_: Import, upload

**Example photo**:
A photo the page offers a visitor to try the service with, in place of their own. It may be a positive or a negative. It is never in any training or evaluation set, so no model the visitor's answer comes from has seen it.
_Avoid_: Sample, demo photo, fixture (a fixture is a photo the deploy checks a release with)

**Canonicalization**:
Turning a photo into its **canonical photo**: the one form both models read, in training and in serving alike, whatever format, colour space or orientation the photo arrived in. The canonical photo holds linear light in Rec.2020, with white at 1.0 and nothing above it; no one reads it as it is: every reader takes the **model picture** read back from it. Not the scaling of model inputs by a mean and standard deviation, which keeps the name "normalization". Made with one of two sets of settings, the same format and the same colour conversion either way: the **store's** (effort 7, quality 95, over 60 MP to 50 MP), which the canonical store and training use, and the **front's** (effort 3, quality 90, over 18 MP to 15 MP), with which the front canonicalizes every visitor's photo (ADR 0036).
_Avoid_: Normalization (of a photo), preprocessing, re-encoding (for the whole step)

**Model picture**:
The one 8-bit sRGB picture read back from a canonical photo, at the photo's full size. Both models start from it, in training and in serving alike, and the preview is made from it.
_Avoid_: Model input (the resized picture a model takes), read-back (the step that makes it), thumbnail

**Model input**:
The picture a model actually takes, made from the model picture: for the segmenter, the model picture resized to the encoder's frame (its long side at 1,024 px) and padded to a square, before the scaling by mean and standard deviation; in training, that picture after its augmentation.
_Avoid_: Model picture (the full-size picture it is made from), encoder's frame (on its own), preprocessed image

**Preview**:
The picture of their own photo that the visitor sees on the page while the answer arrives, before the country. It is the model picture shrunk to at most 1,024 px on its long side (never enlarged) and sent as an sRGB JPEG. The page draws the photo's bean region and crop box over it once the segmenter has found them. An API caller gets the same JPEG as the answer's first part. It shows what the models read, but no model ever reads it, and nothing in it is trusted back from the client.
_Avoid_: Thumbnail (the preview's JPEG file, not the concept), model input, model picture (the full-size picture the preview is made from)

**Main image**:
The one picture in a photo file that the canonical photo is made from, with the photo's gain map where one applies.
_Avoid_: Primary image, base image

**Second image**:
Any other picture stored in the same file as the main image: a gain map, a depth map, a matte, a thumbnail or an appended video.
_Avoid_: Sub-image, auxiliary image (one container's word for it)

**Gain map**:
A second image that says, region by region, how much brighter the HDR version of the photo is than the main image. The one second image a canonical photo is made with (ADR 0041).
_Avoid_: HDR map, HDR image (a photo whose main image is itself HDR is not a gain map)

**HDR**:
Ambiguous on its own; say which of four things is meant. A **gain map** beside a standard-range main image. An **HDR main image**: one whose colour declaration uses the PQ or HLG curve. **Values above white**: samples over 1.0 in a floating-point file. **Multi-exposure HDR**: several exposures merged by the camera into an ordinary standard-range photo, which leaves nothing in the file to read.
_Avoid_: HDR photo, HDR support (without saying which)

**Colour declaration**:
How a photo file states what its colour numbers mean: an ICC profile, a coded tag, a header enumeration, or nothing.
_Avoid_: Colour encoding, colour space, profile (when any of the four ways is meant)

**Accepted format**:
A photo format the service promises to read, named on the page and to agents. A photo in any other format is refused unread, even when a decoder for it exists.
_Avoid_: Supported format, decodable format

**Fixture**:
A photo the deploy runs through every release to check it, fixed until the deploy's own checks change. An example photo is never a fixture, even though the deploy checks its answer too: the examples are the page's, and they may change on their own.
_Avoid_: Test photo, example photo

**Answer**:
What the service streams back for one admitted photo, from its admission to its classification or its error: a sequence of parts. A refusal before admission (too large, not an image, a full queue) is an HTTP status, not an answer.
_Avoid_: Response, result, stream

**Part**:
One item of an answer, one per line: progress, preview, segmentation, classification or error. "The preview line" and "the error line" name the same thing when the line itself is meant.
_Avoid_: Chunk, event, message

**Error outcome**:
The word an error part gives for why its answer ends without a classification: offline, busy, failed or refused. The OOD guard's refusal is not one: it comes in the classification.
_Avoid_: Refusal reason, outcome (on its own)

**Outcome**:
How a photo's way ended, as its timeline records it: answered, refused, cut, abandoned, cancelled and the rest. An error outcome becomes the photo's outcome.
_Avoid_: Result, status

**Timeline**:
The record of one photo's way from the visitor's pick to the answer on screen: each step's time and outcome, as the page and both hosts saw it, joined by one request ID. A photo has one timeline even when it waited for the classifier or was refused before it left the page.
_Avoid_: Report (a results report is an experiment's), analytics event, trace

**Queue**:
The visitors' photos waiting at the front for the classifier, answered one at a time in the order they arrived. A photo has a place in it from the moment it is accepted until it starts crossing to the classifier, or its visitor leaves. A visitor in the queue is told how many **photos ahead** of theirs will be answered first, counting the one being answered now; a photo with none ahead is no longer in the queue.
_Avoid_: Position, rank, place in line (each off by one from photos ahead), backlog

**Ticket board**:
The one page that lists every ticket with its ID, title, status and plan (`docs/tickets.html`). A ticket is on it from the commit that writes the ticket; the ticket itself stays the record of what is done.
_Avoid_: Dashboard, ticket index, ticket list, backlog

## Evaluation

**Side**:
One recipe's runs in a paired comparison, one run per seed. A comparison puts two sides against each other seed by seed (ADR 0002), e.g. a baseline side and a candidate side, and differs between them in one thing only.
_Avoid_: Arm (one of an augmented run's two heads, ADR 0025), run set

## Mask quality

**Judge**:
Whoever gives a verdict, pass or fail, on a proposed bean-region mask: the owner, or a Claude model.
_Avoid_: Reviewer, grader

**Base mask**:
A mask the owner looked at at full resolution and accepted as correct. Planted defects are made from it.
_Avoid_: Ground truth, gold mask

**Planted defect**:
A deliberate, known error introduced into a base mask to measure how often the judge catches it.
_Avoid_: Synthetic error, corruption

**Catch rate**:
The share of planted defects the judge fails.

**False-fail rate**:
The share of unmodified base masks the judge fails.

## Publishing

**Leak**:
Personal data in a file the repo publishes: a public IP address, an email address, a credential, identifying photo metadata, or a match of one of the owner's private patterns. Infrastructure names (SSH aliases, the DVC remote URL, the VM's user and hostname, the live site's domain) are not leaks.
_Avoid_: Secret (that means a credential only), private data (for a published leak)
