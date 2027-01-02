# Coffee Bean CV Classifier

**Try it: [coffee.kasetkin.com](https://coffee.kasetkin.com)**

Take a phone photo of a handful of whole coffee beans and get back the country the coffee was grown in. Our goal is to
recognise **both green (unroasted) and roasted beans** from every country the model knows. We are not there yet: for
Rwanda we have only roasted beans, and for Kenya few roasted ones (see [What it knows](#what-it-knows)).

What the model sees: one patch per country and roast state, cut from the dataset's photos. Nicaragua is in the dataset,
but the site does not answer it yet:

![Sample patches: green and roasted beans per country](docs/patch_samples.png)

## How it works

1. **Find the beans.** A segmentation model, [EfficientViT-SAM](https://github.com/mit-han-lab/efficientvit/tree/master/applications/efficientvit_sam)
   ([paper](https://arxiv.org/abs/2402.05008)) with a decoder trained on our own labels, marks the part of the photo
   covered by beans and ignores the tray, table and hands.
2. **Classify.** Patches from that area go through a frozen [DINOv3](https://github.com/facebookresearch/dinov3)
   ([paper](https://arxiv.org/abs/2508.10104)) vision model with a small linear head on top. The patch scores are pooled
   into one score per country.
3. **Refuse when unsure.** If the photo does not look like the training data (no beans, other seeds, ground coffee),
   an out-of-distribution guard declines to answer instead of guessing.

The same code runs from the command line and behind a small public web app: upload a photo, see the bean mask, then
the scores.

## What it knows

- **10 countries:** Brazil, Colombia, Costa Rica, Ethiopia, Guatemala, Indonesia, Kenya, Peru, Rwanda and Vietnam. The
  coffees are listed in [dataset/classes.txt](dataset/classes.txt).
- **The dataset:** 2,129 photos of 19 coffees, as of 2027-01-02. Filling the roast gaps is what the goal above needs.

  | Country | Photos | Green | Roasted |
  |---|---:|:---:|:---:|
  | Brazil | 431 | yes | yes |
  | Ethiopia | 368 | yes | yes |
  | Guatemala | 263 | yes | yes |
  | Colombia | 233 | yes | yes |
  | Peru | 169 | yes | yes |
  | Indonesia | 156 | yes | yes |
  | Vietnam | 140 | yes | yes |
  | Costa Rica | 131 | yes | yes |
  | Rwanda | 118 | no | yes |
  | Kenya | 101 | yes | yes (11 photos) |
  | Nicaragua (not answered yet) | 19 | no | yes |

- **The segmentation model has its own dataset:** 1,608 photos with beans and 725 without.
- **The country is the only label.** The farm region, grade, variety and farm name are recorded for each coffee but
  never predicted.
- **Photos from several phones and cameras** (Pixel, iPhone, OnePlus, Sony), all treated alike.

## How good it is

On held-out photos the live model scores 0.949 macro-F1 per patch (0.912-0.957 over six seeds), Nicaragua
included. Those photos come from the same bags of beans and the same cameras as the training photos, so this is **not** an estimate of accuracy
on a new phone or a new bag of coffee. That test does not exist yet. Details and history: [docs/status.md](docs/status.md).

## Where to go next

| If you want to… | Read |
|---|---|
| Set up the dev environment, run the checks, add photos | [docs/development.md](docs/development.md) |
| See the live model, its numbers and how it got there | [docs/status.md](docs/status.md) |
| Run, deploy or roll back the web app | [webapp/README.md](webapp/README.md) |
| Browse experiment records | [experiments/README.md](experiments/README.md), [EXPERIMENTS_LOG.md](EXPERIMENTS_LOG.md) |
| Learn the project's vocabulary | [GLOSSARY.md](GLOSSARY.md) |
| Understand why things are the way they are | [docs/adr/](docs/adr/) |
| Review or write a change | [CODING_STANDARDS.md](CODING_STANDARDS.md) |
