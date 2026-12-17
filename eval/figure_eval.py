"""Precision / recall of figure detection against hand-drawn boxes (no API key, deterministic).

    python -m eval.figure_eval                      # scores at IoU 0.5 and 0.3, per document
    python -m eval.figure_eval --overlay out/       # labels (green), detections (red), ignore (grey)
    python -m eval.figure_eval --grid out/          # pages with a 50-pt coordinate grid, for labelling
    python -m eval.figure_eval --min-f1 0.5         # CI gate: exit 1 below this F1 at IoU 0.5

Labels live in eval/figure_labels.json: 25 pages sampled at random from all 113 pages (fixed seed),
so the pages were not chosen by looking at the detector's output. Matching is the usual detection
protocol: greedy one-to-one by IoU; an unmatched detection that lies mostly inside an "ignore"
region (photo, logo, framed text) is not counted as a false alarm.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pdfplumber
from PIL import ImageDraw

from app.config import get_settings
from app.layout import _visible_area, detect_figures

LABELS = Path(__file__).with_name("figure_labels.json")
Box = list[float]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inside_fraction(a: Box, b: Box) -> float:
    """Share of box `a` that lies inside box `b`."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def match(preds: list[Box], gts: list[Box], ignore: list[Box], thr: float) -> dict:
    """Greedy one-to-one matching by IoU. Returns tp / fp / fn and the IoUs of the matches."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    used_p, used_g, ious = set(), set(), []
    for score, i, j in pairs:
        if score < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        ious.append(score)
    fp = sum(
        1 for i, p in enumerate(preds) if i not in used_p and not any(inside_fraction(p, ig) >= 0.5 for ig in ignore)
    )
    return {"tp": len(used_p), "fp": fp, "fn": len(gts) - len(used_g), "ious": ious}


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def load_labels() -> dict:
    return json.loads(LABELS.read_text(encoding="utf-8"))


def detections(pages: list[dict], documents_dir: Path) -> dict[tuple[str, int], list[Box]]:
    out = {}
    by_doc = defaultdict(list)
    for p in pages:
        by_doc[p["doc_id"]].append(p["page"])
    for doc, nums in by_doc.items():
        with pdfplumber.open(documents_dir / f"{doc}.pdf") as pdf:
            for n in nums:
                out[(doc, n)] = [list(f.box) for f in detect_figures(pdf.pages[n - 1])]
    return out


def evaluate(thresholds=(0.5, 0.3)) -> dict:
    labels = load_labels()
    preds = detections(labels["pages"], get_settings().documents_dir)
    result = {"pages": len(labels["pages"]), "figures": sum(len(p["figures"]) for p in labels["pages"])}
    result["detections"] = sum(len(v) for v in preds.values())
    for thr in thresholds:
        total = {"tp": 0, "fp": 0, "fn": 0, "ious": []}
        per_doc: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
        for page in labels["pages"]:
            m = match(preds[(page["doc_id"], page["page"])], page["figures"], page["ignore"], thr)
            for k in ("tp", "fp", "fn"):
                total[k] += m[k]
                per_doc[page["doc_id"]][k] += m[k]
            total["ious"] += m["ious"]
        p, r, f = prf(total["tp"], total["fp"], total["fn"])
        result[thr] = {
            **{k: total[k] for k in ("tp", "fp", "fn")},
            "precision": p,
            "recall": r,
            "f1": f,
            "mean_iou": sum(total["ious"]) / len(total["ious"]) if total["ious"] else 0.0,
            "per_doc": {d: {**v, "f1": prf(v["tp"], v["fp"], v["fn"])[2]} for d, v in per_doc.items()},
        }
    return result


# --------------------------------------------------------------------------- #
# Review images
# --------------------------------------------------------------------------- #
def draw(out_dir: Path, grid: bool) -> None:
    labels = load_labels()
    docs = get_settings().documents_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = {} if grid else detections(labels["pages"], docs)
    for page in labels["pages"]:
        with pdfplumber.open(docs / f"{page['doc_id']}.pdf") as pdf:
            pg = pdf.pages[page["page"] - 1]
            im = pg.to_image(resolution=100)
            if grid:
                # numbers are placed relative to the *visible* area (cropbox): some PDFs start it 36.85 pt
                # inside the mediabox, and labelling from a misplaced number shifts every box
                x0, t0, x1, b0 = _visible_area(pg)
                xs = [x for x in range(int(x0 // 50 * 50), int(x1) + 1, 50) if x >= x0]
                ys = [y for y in range(int(t0 // 50 * 50), int(b0) + 1, 50) if y >= t0]
                for x in xs:
                    im.draw_vline(x, stroke=(0, 150, 255, 90), stroke_width=1)
                for y in ys:
                    im.draw_hline(y, stroke=(0, 150, 255, 90), stroke_width=1)
                img = im.annotated.convert("RGB")
                pen, s = ImageDraw.Draw(img), 100 / 72
                for x in xs[::2]:
                    pen.text(((x - x0) * s + 2, 2), str(x), fill=(255, 0, 255))
                for y in ys[::2]:
                    pen.text((2, (y - t0) * s + 2), str(y), fill=(255, 0, 255))
                img.save(out_dir / f"{page['doc_id']}_p{page['page']:02d}.png")
                continue
            else:
                for b in page["ignore"]:
                    im.draw_rect(b, stroke=(120, 120, 120), fill=(120, 120, 120, 40), stroke_width=2)
                for b in page["figures"]:
                    im.draw_rect(b, stroke=(0, 160, 0), fill=(0, 0, 0, 0), stroke_width=4)
                for b in preds[(page["doc_id"], page["page"])]:
                    im.draw_rect(b, stroke=(232, 56, 13), fill=(0, 0, 0, 0), stroke_width=2)
            im.save(out_dir / f"{page['doc_id']}_p{page['page']:02d}.png")
    print(f"{len(labels['pages'])} pages written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay", type=Path, help="draw labels (green), detections (red), ignore (grey)")
    parser.add_argument("--grid", type=Path, help="draw a 50-pt coordinate grid, for labelling")
    parser.add_argument("--min-f1", type=float, default=None, help="exit 1 if F1 at IoU 0.5 is below this")
    args = parser.parse_args()
    if args.overlay or args.grid:
        draw(args.overlay or args.grid, grid=bool(args.grid))
        return
    r = evaluate()
    print(f"{r['pages']} pages, {r['figures']} labelled figures, {r['detections']} detections")
    for thr in (0.5, 0.3):
        m = r[thr]
        print(
            f"IoU>={thr}: precision {m['precision']:.2f}  recall {m['recall']:.2f}  F1 {m['f1']:.2f}  "
            f"(TP {m['tp']} / FP {m['fp']} / FN {m['fn']}, mean IoU {m['mean_iou']:.2f})"
        )
    for d, v in r[0.5]["per_doc"].items():
        print(f"  {d:40s} TP {v['tp']} FP {v['fp']} FN {v['fn']}")
    if args.min_f1 is not None and r[0.5]["f1"] < args.min_f1:
        sys.exit(f"Figure detection F1 {r[0.5]['f1']:.2f} < {args.min_f1:.2f}")


if __name__ == "__main__":
    main()
