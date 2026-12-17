"""Detection metrics with the same matching protocol as `eval/figure_eval.py`.

* greedy one-to-one matching by IoU;
* an unmatched detection that lies mostly inside an "ignore" region (photo, logo, framed text) is
  neither a hit nor a false alarm;
* AP@0.5: area under the precision–recall curve over all images (all-point interpolation with the
  usual monotone precision envelope, as in PASCAL VOC 2010+ / COCO per threshold).

Pure Python, no PyTorch: used by training (validation), evaluation and tests.
"""

from __future__ import annotations

from eval.figure_eval import inside_fraction, iou, match, prf

Box = list[float]


def _match_scored(dets: list[tuple[Box, float]], gts: list[Box], ignore: list[Box], thr: float):
    """Per detection (score, outcome) with outcome 1 = TP, 0 = FP, None = ignored."""
    used: set[int] = set()
    out = []
    for box, score in sorted(dets, key=lambda d: -d[1]):
        best, best_j = thr, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(box, g)
            if v >= best:
                best, best_j = v, j
        if best_j >= 0:
            used.add(best_j)
            out.append((score, 1))
        elif any(inside_fraction(box, ig) >= 0.5 for ig in ignore):
            out.append((score, None))
        else:
            out.append((score, 0))
    return out


def average_precision(images: list[dict], thr: float = 0.5) -> float:
    """images: [{"dets": [(box, score)], "gts": [box], "ignore": [box]}] → AP at IoU `thr`."""
    n_gt = sum(len(im["gts"]) for im in images)
    if n_gt == 0:
        return 0.0
    rec = [r for im in images for r in _match_scored(im["dets"], im["gts"], im["ignore"], thr) if r[1] is not None]
    rec.sort(key=lambda r: -r[0])
    tp = fp = 0
    precisions, recalls = [], []
    for _, ok in rec:
        tp += ok
        fp += 1 - ok
        precisions.append(tp / (tp + fp))
        recalls.append(tp / n_gt)
    # monotone envelope, then integrate precision over recall
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap, prev_r = 0.0, 0.0
    for p, r in zip(precisions, recalls, strict=True):
        ap += p * (r - prev_r)
        prev_r = r
    return ap


def scores_at(images: list[dict], score_thr: float, iou_thr: float = 0.5) -> dict:
    """Precision / recall / F1 / mean IoU when keeping detections with score >= score_thr."""
    tp = fp = fn = 0
    ious: list[float] = []
    for im in images:
        preds = [b for b, s in im["dets"] if s >= score_thr]
        m = match(preds, im["gts"], im["ignore"], iou_thr)
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
        ious += m["ious"]
    p, r, f = prf(tp, fp, fn)
    return {
        "precision": p,
        "recall": r,
        "f1": f,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mean_iou": sum(ious) / len(ious) if ious else 0.0,
    }


def best_threshold(images: list[dict], iou_thr: float = 0.5) -> tuple[float, float]:
    """Score threshold with the highest F1 (ties → higher threshold). Use on validation data only."""
    candidates = sorted({round(s, 3) for im in images for _, s in im["dets"]} | {0.5})
    best = (0.5, -1.0)
    for t in candidates:
        f = scores_at(images, t, iou_thr)["f1"]
        if f >= best[1]:
            best = (t, f)
    return best
