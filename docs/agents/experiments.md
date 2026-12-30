# Experiments: provenance, comparison and reporting

Read before launching a recorded run or a screen, comparing runs, or reporting results. What gets adopted, and who decides, is [ADR 0002](../adr/0002-paired-multi-seed-evidence.md).

## Launching

- DINOv3 heads: `python -m coffeecv.fit_frozen_head --seeds 42 123 7 --start-exp <N>`. It is the only training driver: the ResNet18 trainer and its `run_all_rigs` driver were removed on 2026-10-20.
- **Commit the code before the run.** A run's commit must hold everything it depended on: code, `params.yaml`, the data version in `dvc.lock`, and its archived outputs. The drivers refuse a dirty tree, stale stages and a detached HEAD; `--allow-dirty` overrides that and should be rare. A sweep once ran 30 hours on uncommitted code.
- **Run the changed path at toy scale first** (`CODING_STANDARDS.md`, "Proving a change").
- **Before a paired run, diff its config against the baseline's**, key by key; only the variable under test may differ:

  ```python
  import yaml, json, glob
  live = yaml.safe_load(open('params.yaml'))
  base = json.load(open(glob.glob('experiments/exp<N>__*')[0] + '/config.json'))
  for k in sorted(set(base) & set(live)):
      if live[k] != base[k]: print(f'DIFFERS  {k}: running={live[k]}  baseline={base[k]}')
  ```

## Changing the segmenter

A new segmenter decoder or tiny-mask threshold in `params.yaml` (`seg_decoder`, `seg_min_area_frac`) changes every crop the classifier sees. The follow-through, in order:

1. Re-crop: `dvc repro -s` each `segcrop` stage, then `merge_segpool`, never a plain `dvc repro`. Every session on one machine, since a mask's bits differ between machines: the crops since ML-50 (2026-12-30) are `bighome`'s, so a new photo is cropped there too ([remote-sweeps.md](remote-sweeps.md)). Open a few crops at full size, every D18 fallback included; a photo new to the crops is judged by the owner before it trains (`analysis/ml8/p4_review_items.py`, `coffeecv.review_masks`, declines to `labels/ml3/pool_exclude.csv`; ML-8 P4).
2. Retrain the classifier as a recorded run (seeds 42/123/7) and compare against the previous segmenter's runs; refit the OOD probe on the shipped candidate.
3. Convert the shipped candidate for serving (below).

The DINOv3 fixture (`tests/fixtures/dinov3_vits16_reference.npz`) is no step here since ML-13 (D9): its patches come from the original photos listed in `coffeecv_dino/reference_photos.txt`, which no re-crop touches. Until then every re-crop turned `test_dino_backbone.test_matches_meta_reference` red and the fixture was regenerated (ML-3 P2b, ML-5 P11, ML-6 P8, ML-8 P5, XL0-v5). Regenerate it (`python scripts/make_dinov3_fixture.py`, which clones and runs Meta's dinov3 at a pinned commit; the owner runs it, or says Claude may) only for another photo, another draw or a backbone change. A renamed reference photo needs no rerun: its line keeps the old path as its draw key (ML-14 D16), and `test_dino_backbone` holds the list to the fixture's keys and photo hashes.

## Converting a candidate for serving

The site serves LiteRT conversions, not the `.pt` ([ADR 0019](../adr/0019-serving-runs-litert-accelerator-per-host.md)). Between shipping a candidate (`models/<name>.pt`) and deploying it, add it to the `litert_export` stage's `foreach` in `dvc.yaml` and run `dvc repro -s litert_export@<name>`: it converts the encoder, the decoder and DINOv3 in `convert/.venv` (create or sync it with the command in `convert/pyproject.toml`'s header, never a plain `uv sync --project convert`, which rewrites the training environment), then checks them against PyTorch at D7's fp32 bars on the deploy fixtures ([ADR 0020](../adr/0020-converted-models-pass-d7-before-they-serve.md)). A model that fails loses its manifest and cannot deploy. Push `models/<name>.litert` to the DVC remote and verify it, as for the checkpoint. A different architecture, or a new `litert-torch` or `ai-edge-litert`, reruns the forms' checks first ([ADR 0022](../adr/0022-export-forms-are-exact.md)), and on the serving host P7's answer check (`analysis/ml7_gpu/p7_answers.py`).

## Reading the record

- `experiments/expNNN__<slug>/` (config, metrics, predictions, charts) and `experiments/index.csv` are the record; compare runs with `python -m coffeecv.compare_experiments <id> --vs <id>`.
- A run's `config.json` `git_commit` is the commit it trained on, the previous run's archive commit. For exp116-129 and exp168-175 it no longer resolves, by decision ([ADR 0004](../adr/0004-deleted-provenance-commits-stay-deleted.md)).
- `config.json` does not record the class list: check `metrics.json`'s `class_ids` before comparing runs (exp174 trained 9 classes under the same config as exp175's 10, and is marked VOID).
- Fold-era cross-camera numbers in `index.csv` are not comparable with anything since ML-1, and nothing since ML-3 (country classes) is comparable with what came before it.

## Reproducibility limits

- Results are bit-identical only on the same machine at the same thread count. A different thread count changes float reduction order, which over 70 epochs moved early stopping by 4 epochs; across CPUs, outputs differ in float rounding (cosine >= 0.9999998) and a few mask pixels. That is why masks are computed once and stored.

## Reporting

- Report a result as a range over seeds, never a single number, and give per-class F1 next to the overall figure: the findings here have usually been per class.
- Name a "best epoch" only from the archived record (`history.json`, `metrics.json`), never from a live-log tail, which once missed an earlier peak.
