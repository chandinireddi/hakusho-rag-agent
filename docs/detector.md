# Learned figure detector (v3): synthetic pretraining → fine-tuning → held-out test → ONNX

The RAG agent reads charts by first **finding** them on the page. Until v2 that was a rule-based
detector on the PDF's vector graphics (`app/layout.py`). v3 adds a trained detector and keeps the
rules as a teacher, a baseline and an edge refiner. This page is the model card and the experiment
log; the result tables are generated (README "Learned figure detector" block, `docs/ablation.md`).

## Why train a model at all

Measured weaknesses of the geometry rules (held-out pages, see README):

| Weakness | Cause |
|---|---|
| Blind on scanned pages and screenshots | No vector graphics → nothing to group (measured: 0 detections) |
| Coloured text panels and framed text detected as figures | Rules see rectangles + glyphs, not "is this a chart?" |
| A panel of small charts split into several boxes | Union-find groups touching primitives only |
| Charts and neighbouring tables merged | Same, in the other direction |

A detector that looks at pixels can learn "chart-ness" from examples, works on any rendered page,
and the vector geometry can still provide exact edges where it exists (the ensemble).

## Data: simulation first, then real pages with a noisy teacher

There are only 113 real pages and no budget for hand-labelling them all, which is the same
situation as robot perception with few labelled real episodes. The recipe follows sim-to-real:

| Stage | Data | Labels | Role |
|---|---|---|---|
| 1. Pretrain | 2,000 synthetic pages (`detector/synth.py`) | exact by construction | learn what figures look like |
| 2. Fine-tune | 72 real pages + 150 replayed synthetic pages per epoch | geometry teacher (pseudo-labels, noisy) | adapt to the real rendering, fonts, layouts |
| Validation | 16 real pages (pseudo-labels) + 150 synthetic pages | as above | checkpoint and threshold selection |
| **Test** | **25 hand-labelled real pages** | human (see "Label status") | reported numbers only |

* **Synthetic pages** imitate the white papers: slide and A4 aspect ratios, header bars, Japanese
  bullet text taken from the training pages (never test pages), coloured text panels and framed
  text as hard negatives, and charts (bar, stacked, line, area, scatter, pie/donut), tables and
  diagrams as positives, sometimes inside a framed panel with a title strip. The labelling
  convention of the test set (a framed panel of several small charts = one figure) is built into
  the generator. Seeded: `--seed` reproduces the dataset.
* **Pseudo-labels**: the geometry detector labels the 88 non-test pages. It is wrong on some
  pages (its own test F1 is in the README), so stage 2 learns from noisy labels; the replayed
  synthetic pages keep the clean signal in every epoch.
* **Split by page, fixed seed** (`detector/data.py`). Test pages are the 25 pages that were sampled
  at random for labelling *before* any of this work.

Augmentation (training only): random crop (zoom), horizontal flip, colour jitter, grayscale and a
scan degradation (resolution loss, blur, sensor noise, JPEG). Deterministic per (seed, epoch,
sample).

## Model

FCOS (anchor-free one-stage detector, torchvision) on MobileNetV3-Large with a 128-channel FPN at
strides 8–64, one class. ~4.8 M parameters, input = page rendered to 640 px on the long side.
Chosen for: large objects with extreme aspect ratios (no anchor shapes to tune), CPU / edge
inference cost, and a standard architecture that is easy to reason about. Trained from scratch
(the training machine could not download ImageNet weights); `--imagenet` switches the backbone to
ImageNet initialisation.

## Training

`detector/train.py`: AdamW, warm-up + cosine decay, gradient clipping, checkpoint selection on
validation AP@0.5, JSON-lines logs. Same script for one CPU, one GPU (`--amp` mixed precision) or
several GPUs / processes with `torchrun` (DistributedDataParallel; SyncBatchNorm on GPU; tested
here with 2 CPU processes over gloo). `--resume` continues an interrupted run from the optimizer
state and the LR-schedule position.

What actually ran (CPU, 2 cores, see `runs/*/log.jsonl` and `docs/training_log.md`):

1. synthetic pretraining: epoch 1 at batch size 8, then the process was killed for lack of
   memory (variable page sizes fragment the CPU allocator). It was resumed with `--resume` at
   batch size 4 and in-process data loading for the remaining epochs;
2. fine-tuning from the best synthetic checkpoint on real pages + synthetic replay;
3. for the ablation, the same fine-tuning recipe from random initialisation (no synthetic data).

## Evaluation protocol

`python -m eval.detector_eval` runs **the exported ONNX file with its stored threshold**: what the
app ships, not the training checkpoint.

* Matching: greedy one-to-one by IoU, detections inside "ignore" regions (photos, logos, framed
  text) are neither hits nor false alarms (same code as the v2 figure evaluation).
* Metrics: precision, recall, F1 at IoU 0.5 and 0.3, mean IoU of matches, AP@0.5 for the learned
  model, 95 % page-level bootstrap intervals for F1 and for the F1 difference to the baseline.
* Two conditions on the same pages: **born-digital** (the published PDFs) and **scanned** (each
  page rendered, degraded with a fixed per-page seed, wrapped in an image-only PDF).
* The ensemble rule (learned boxes, snapped to a geometry box at IoU ≥ 0.5) and the default
  `FIGURE_DETECTOR=ensemble` were fixed **before** the test pages were scored.

## Deployment

`python -m detector.export` writes `models/figure_detector.onnx` (normalisation, backbone, head and
NMS in one graph, dynamic page size) and `models/figure_detector.json` (threshold, config, training
data, PyTorch ↔ ONNX parity, CPU latency). The app (`app/figure_detector.py`) runs it with ONNX
Runtime: no PyTorch in the serving image. The ingest cache key includes the detector method and the
model hash, so a new model re-indexes the corpus automatically.

## Label status (read before quoting numbers)

The 25 test pages were labelled from grid renders (`eval/figure_labels.json` records how and the
review status). **Every page should be reviewed with `python -m eval.detector_eval --overlay out/`
before numbers are quoted**; a label error moves F1 by about 0.04 on a test set of this size.

## Limitations

* **Small test set**: 25 pages, 26 figures. Confidence intervals are wide; differences inside them
  are not measured differences.
* **Same documents in train and test** (split by page). A new ministry's layout may score lower;
  a leave-one-document-out evaluation is the next step.
* **Teacher noise**: stage 2 can learn the geometry rules' mistakes (e.g. photos labelled as
  figures). The synthetic replay and the human test labels limit and expose this, they do not
  remove it.
* **Simulated scans**: the scanned condition is a degradation of the same renders, not real
  scanner output.
* **CPU-only training budget**: a few epochs. Longer schedules, ImageNet initialisation and a
  larger backbone are untested here.

## Reproduce

```bash
pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu   # or CUDA wheels
python -m detector.data real                       # renders, pseudo-labels, splits, text pool
python -m detector.synth --n 2000 --val 150        # synthetic pages (needs a Japanese font)
python -m detector.train --train data/synth_train.jsonl --val data/synth_val.jsonl data/real_val.jsonl \
    --select synth-val --epochs 3 --batch-size 4 --out runs/synth
python -m detector.train --init runs/synth/best.pt --train data/real_train.jsonl --replay data/synth_train.jsonl \
    --val data/real_val.jsonl data/synth_val.jsonl --select real-val --epochs 10 --batch-size 4 --lr 5e-4 --warmup 50 --out runs/finetune
python -m detector.train --train data/real_train.jsonl --val data/real_val.jsonl \
    --select real-val --epochs 25 --batch-size 4 --warmup 50 --out runs/pseudo   # ablation: no synthetic data
python -m detector.export --ckpt runs/finetune/best.pt
python -m detector.ablation "synthetic only=runs/synth/best.pt" "pseudo-labels only=runs/pseudo/best.pt" \
    "synthetic → fine-tuned=runs/finetune/best.pt"
python -m detector.report runs/synth runs/finetune runs/pseudo      # docs/training_log.md + training_curves.png
python -m eval.detector_eval --update-readme --overlay out/
```

On one GPU (`--amp --batch-size 16 --workers 4`) the whole recipe takes minutes instead of the
hour it took on a 2-core CPU.

## What the test showed (qualitatively; numbers in the README block)

* Born-digital pages: the model alone ties the rules on F1 with fewer false alarms, and the two
  find different figures.
* Scanned pages: the rules find nothing; the model keeps most of its born-digital performance.
* Error analysis (`eval/detector_results.json`, `error_analysis`): every figure the model missed has
  a model box with IoU ≥ 0.5 scored under the threshold. The threshold was chosen on pages labelled
  by the rules, which count the model's extra (correct) detections as false alarms, so it ended up
  too strict. Scores on real pages are also lower than on synthetic pages (a calibration gap from
  the domain shift). The threshold sweep in the same file is a diagnostic only and was not used to
  change the shipped threshold.
* The ensemble rule fixed before testing gives the best point estimate on born-digital pages (one
  near-miss snapped into a hit, one false alarm removed), inside the confidence interval.
* Ablation (`docs/ablation.md`): which training data the result depends on.

## Next experiments

1. Review the 25 test labels, then label a separate validation set (20–30 pages) to choose the
   operating threshold on human labels instead of teacher labels; label more test pages to tighten
   the intervals.
2. A union-style ensemble (the detectors find different figures), evaluated on new labels.
3. Leave-one-document-out evaluation.
4. ImageNet initialisation and a longer schedule on a GPU; score calibration (temperature scaling
   on the human validation set).
5. Downstream effect: chart-only RAG questions answered with geometry vs ensemble figure regions
   (`FIGURE_DETECTOR=geometry|ensemble`, `python -m eval.run_eval --e2e`, needs an API key).
