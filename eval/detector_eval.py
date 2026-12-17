"""Geometry vs learned vs ensemble figure detection on the 25 hand-labelled pages (held out).

    python -m eval.detector_eval                    # print the comparison, write eval/detector_results.json
    python -m eval.detector_eval --update-readme    # also rewrite the DETECTOR block in both READMEs
    python -m eval.detector_eval --overlay out/     # labels (green), geometry (blue), learned (red) per page
    python -m eval.detector_eval --min-f1 0.6       # CI gate on the ensemble's F1 at IoU 0.5 (born-digital)

Two conditions, same pages and labels:

* born-digital – the PDF as published: the geometry detector reads its vector graphics, the learned
  detector reads the rendered page;
* scanned      – each page rendered, then degraded like a scan (resolution loss, blur, noise, JPEG;
  fixed seed per page) and wrapped in an image-only PDF. This is what a scanned white paper or a
  screenshot looks like: the geometry detector gets one big image and no vector graphics.

The model is evaluated through the exported ONNX file with the threshold stored next to it (chosen
on pseudo-labelled validation pages), i.e. exactly what the app runs. The test pages are never used
for training, checkpoint selection or threshold tuning. 95 % confidence intervals are page-level
bootstrap (2,000 resamples); with 25 pages they are wide, and overlapping intervals mean "no
measured difference".
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zlib
from datetime import date
from pathlib import Path

import pdfplumber
from PIL import Image, ImageDraw

from app.config import ROOT, get_settings
from app.figure_detector import get_learned_detector, snap
from app.layout import detect_figures
from detector.metrics import average_precision
from detector.pages import clip_box, render_page
from eval.figure_eval import inside_fraction, iou, load_labels, match, prf

RESULTS = Path(__file__).with_name("detector_results.json")
READMES = {"en": ROOT / "README_EN.md", "ja": ROOT / "README.md"}
MARK_START, MARK_END = "<!-- DETECTOR:START -->", "<!-- DETECTOR:END -->"
METHODS = ("geometry", "learned", "ensemble")
CONDITIONS = ("born-digital", "scanned")
BOOTSTRAP = 2000


def scan_page(img: Image.Image, doc_id: str, page: int) -> Image.Image:
    """Deterministic scan simulation per page (the same image for every detector and every run)."""
    from detector.data import scan_degrade

    return scan_degrade(img, random.Random(zlib.crc32(f"scan:{doc_id}:{page}".encode())))


def image_only_pdf_page(img: Image.Image):
    """Wrap an image in a one-page PDF at 72 dpi, so 1 pt = 1 px (what a scanner produces)."""
    buf = io.BytesIO()
    img.save(buf, "PDF", resolution=72.0)
    pdf = pdfplumber.open(io.BytesIO(buf.getvalue()))
    return pdf, pdf.pages[0]


def collect(model_path: Path) -> list[dict]:
    """Per page and condition: labels and the detections of every method, in pixels of the render."""
    det = get_learned_detector(model_path)
    docs = get_settings().documents_dir
    rows = []
    for page in load_labels()["pages"]:
        with pdfplumber.open(docs / f"{page['doc_id']}.pdf") as pdf:
            pg = pdf.pages[page["page"] - 1]
            img, tf = render_page(pg, det.long_side)
            w, h = img.size
            gts = [list(clip_box(tf.to_px(b), w, h)) for b in page["figures"]]
            ignore = [list(clip_box(tf.to_px(b), w, h)) for b in page["ignore"]]
            geo_clean = [list(clip_box(tf.to_px(f.box), w, h)) for f in detect_figures(pg)]
        scanned = scan_page(img, page["doc_id"], page["page"])
        spdf, spage = image_only_pdf_page(scanned)
        with spdf:
            geo_scan = [list(f.box) for f in detect_figures(spage)]
        for cond, im, geo in (("born-digital", img, geo_clean), ("scanned", scanned, geo_scan)):
            learned = [(list(b), s) for b, s in det.detect_image(im, threshold=0.0)]
            kept = [b for b, s in learned if s >= det.threshold]
            rows.append(
                {
                    "doc_id": page["doc_id"],
                    "page": page["page"],
                    "condition": cond,
                    "gts": gts,
                    "ignore": ignore,
                    "geometry": geo,
                    "learned": kept,
                    "learned_scored": learned,
                    "ensemble": [list(b) for b in snap(kept, geo)],
                    "image": im,
                }
            )
    return rows


def summarise(rows: list[dict], method: str, thr: float) -> dict:
    tp = fp = fn = 0
    ious: list[float] = []
    per_page = []
    for r in rows:
        m = match(r[method], r["gts"], r["ignore"], thr)
        tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
        ious += m["ious"]
        per_page.append((m["tp"], m["fp"], m["fn"]))
    p, rc, f = prf(tp, fp, fn)
    return {"precision": p, "recall": rc, "f1": f, "tp": tp, "fp": fp, "fn": fn,
            "mean_iou": sum(ious) / len(ious) if ious else 0.0, "_pages": per_page}  # fmt: skip


def bootstrap_f1(per_page: dict[str, list[tuple[int, int, int]]], seed: int = 0) -> dict:
    """95 % page-level bootstrap intervals for each method's F1 and for F1 differences vs geometry."""
    rng = random.Random(seed)
    n = len(next(iter(per_page.values())))
    samples: dict[str, list[float]] = {m: [] for m in per_page}
    diffs: dict[str, list[float]] = {m: [] for m in per_page if m != "geometry"}
    for _ in range(BOOTSTRAP):
        idx = [rng.randrange(n) for _ in range(n)]
        f1 = {}
        for m, pages in per_page.items():
            tp = sum(pages[i][0] for i in idx)
            fp = sum(pages[i][1] for i in idx)
            fn = sum(pages[i][2] for i in idx)
            f1[m] = prf(tp, fp, fn)[2]
            samples[m].append(f1[m])
        for m in diffs:
            diffs[m].append(f1[m] - f1["geometry"])

    def ci(v: list[float]) -> list[float]:
        v = sorted(v)
        return [round(v[int(0.025 * len(v))], 3), round(v[int(0.975 * len(v)) - 1], 3)]

    return {"f1": {m: ci(v) for m, v in samples.items()}, "diff_vs_geometry": {m: ci(v) for m, v in diffs.items()}}


def evaluate(model_path: Path) -> tuple[dict, list[dict]]:
    det = get_learned_detector(model_path)
    rows = collect(model_path)
    result = {
        "day": f"{date.today():%Y-%m-%d}",
        "pages": len(rows) // 2,
        "figures": sum(len(r["gts"]) for r in rows if r["condition"] == "born-digital"),
        "threshold": det.threshold,
        "model": {k: det.meta.get(k) for k in ("model", "parameters", "onnx_bytes", "onnx_sha256", "epoch")},
        "latency_cpu": det.meta.get("latency_cpu"),
        "conditions": {},
    }
    for cond in CONDITIONS:
        cr = [r for r in rows if r["condition"] == cond]
        block: dict = {}
        for thr in (0.5, 0.3):
            block[str(thr)] = {m: summarise(cr, m, thr) for m in METHODS}
        block["ap50_learned"] = average_precision(
            [{"dets": r["learned_scored"], "gts": r["gts"], "ignore": r["ignore"]} for r in cr], 0.5
        )
        block["bootstrap_0.5"] = bootstrap_f1({m: block["0.5"][m]["_pages"] for m in METHODS})
        for thr in ("0.5", "0.3"):
            for m in METHODS:
                block[thr][m].pop("_pages")
        result["conditions"][cond] = block
    result["error_analysis"] = error_analysis(rows, det.threshold)
    result["diagnostic_threshold_sweep"] = threshold_sweep(rows)
    return result, rows


def error_analysis(rows: list[dict], threshold: float) -> dict:
    """Why was each labelled figure missed by the learned detector (at IoU 0.5)?

    * below threshold – a box with IoU >= 0.5 exists but its score is under the operating threshold;
    * merged          – the figure lies inside a larger kept box (e.g. a panel detected as one);
    * localisation    – a kept box overlaps with IoU 0.3–0.5;
    * missed          – nothing.
    Also counts which figures each detector finds (learned vs geometry), per condition."""
    out = {}
    for cond in CONDITIONS:
        counts = {"hit": 0, "below threshold": 0, "merged": 0, "localisation": 0, "missed": 0}
        scores_missed: list[float] = []
        overlap = {"both": 0, "learned only": 0, "geometry only": 0, "neither": 0}
        for r in (r for r in rows if r["condition"] == cond):
            hit = _matched_gts(r["learned"], r["gts"], 0.5)
            for j, g in enumerate(r["gts"]):
                geo = any(iou(b, g) >= 0.5 for b in r["geometry"])
                lrn = j in hit
                who = "both" if lrn and geo else "learned only" if lrn else "geometry only" if geo else "neither"
                overlap[who] += 1
                if lrn:
                    counts["hit"] += 1
                    continue
                low = [sc for b, sc in r["learned_scored"] if iou(b, g) >= 0.5 and sc < threshold]
                best = max((iou(b, g) for b in r["learned"]), default=0.0)
                if low:
                    counts["below threshold"] += 1
                    scores_missed.append(round(max(low), 3))
                elif any(inside_fraction(g, b) > 0.8 for b in r["learned"]):
                    counts["merged"] += 1
                elif best >= 0.3:
                    counts["localisation"] += 1
                else:
                    counts["missed"] += 1
        out[cond] = {"learned_misses": counts, "scores_of_below_threshold_misses": sorted(scores_missed),
                     "who_finds_each_figure": overlap}  # fmt: skip
    return out


def _matched_gts(preds: list, gts: list, thr: float) -> set[int]:
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    return used_g


def threshold_sweep(rows: list[dict]) -> dict:
    """Diagnostic only (the operating threshold is chosen on validation data, never here)."""
    out = {}
    for cond in CONDITIONS:
        cr = [r for r in rows if r["condition"] == cond]
        out[cond] = {}
        for t in (0.3, 0.4, 0.5, 0.6, 0.7):
            tp = fp = fn = 0
            for r in cr:
                m = match([b for b, sc in r["learned_scored"] if sc >= t], r["gts"], r["ignore"], 0.5)
                tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]
            p, rc, f = prf(tp, fp, fn)
            out[cond][str(t)] = {"precision": round(p, 3), "recall": round(rc, 3), "f1": round(f, 3)}
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
TEXT = {
    "en": {
        "intro": (
            "> held-out test: {pages} hand-labelled pages ({figures} figures), never used for training, "
            "checkpoint selection or the threshold · ONNX model, threshold {threshold:.2f} from validation · {day}"
        ),
        "cond": {
            "born-digital": "**Born-digital PDFs** (as published)",
            "scanned": "**Scanned pages** (the same pages rasterised and degraded like a scan; image-only PDF)",
        },
        "head": (
            "| Detector | Precision | Recall | F1 @ IoU 0.5 | 95% CI (F1) | F1 @ IoU 0.3 | Mean IoU | TP / FP / FN |"
        ),
        "names": {
            "geometry": "Geometry rules (v2)",
            "learned": "Learned (FCOS, ONNX)",
            "ensemble": "**Ensemble** (learned + geometry edges)",
        },
        "ap": "Learned detector AP@0.5: {ap:.2f}. F1 difference vs geometry (95% CI): learned {dl}, ensemble {de}.",
        "lat": (
            "Model: {params:.1f} M parameters, {mb:.1f} MB ONNX · CPU latency per page (1 thread): "
            "ONNX Runtime {ort} ms, PyTorch {pt} ms."
        ),
    },
    "ja": {
        "intro": (
            "> 評価用に取り分けたテスト: 人手ラベル付き {pages} ページ（図表 {figures} 個）。"
            "学習・チェックポイント選択・閾値決定には一切使用していません · "
            "ONNXモデル、閾値 {threshold:.2f}（検証データで決定）· {day}"
        ),
        "cond": {
            "born-digital": "**電子PDF**（公開されているPDFそのまま）",
            "scanned": "**スキャン相当**（同じページを画像化し、スキャンのように劣化させた画像のみのPDF）",
        },
        "head": (
            "| 検出器 | 適合率 | 再現率 | F1（IoU 0.5） | 95%信頼区間（F1） | F1（IoU 0.3） | 平均IoU | TP / FP / FN |"
        ),
        "names": {
            "geometry": "幾何ルール（v2）",
            "learned": "学習モデル（FCOS, ONNX）",
            "ensemble": "**アンサンブル**（学習モデル＋幾何の境界）",
        },
        "ap": "学習モデルのAP@0.5: {ap:.2f}。幾何ルールとのF1差（95%信頼区間）: 学習モデル {dl}、アンサンブル {de}。",
        "lat": (
            "モデル: パラメータ数 {params:.1f} M、ONNX {mb:.1f} MB · "
            "1ページあたりのCPU推論時間（1スレッド）: ONNX Runtime {ort} ms、PyTorch {pt} ms。"
        ),
    },
}


def block_lines(lang: str, r: dict) -> list[str]:
    t = TEXT[lang]
    out = [t["intro"].format(**r), ""]
    for cond in CONDITIONS:
        c = r["conditions"][cond]
        out += [t["cond"][cond], "", t["head"], "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            a, b = c["0.5"][m], c["0.3"][m]
            lo, hi = c["bootstrap_0.5"]["f1"][m]
            out.append(
                f"| {t['names'][m]} | {a['precision']:.2f} | {a['recall']:.2f} | {a['f1']:.2f} | {lo:.2f}–{hi:.2f} "
                f"| {b['f1']:.2f} | {a['mean_iou']:.2f} | {a['tp']} / {a['fp']} / {a['fn']} |"
            )
        d = c["bootstrap_0.5"]["diff_vs_geometry"]
        out += [
            "",
            t["ap"].format(
                ap=c["ap50_learned"],
                dl=f"{d['learned'][0]:+.2f}…{d['learned'][1]:+.2f}",
                de=f"{d['ensemble'][0]:+.2f}…{d['ensemble'][1]:+.2f}",
            ),
            "",
        ]
    lat = r.get("latency_cpu") or {}
    if lat:
        out.append(
            t["lat"].format(
                params=(r["model"]["parameters"] or 0) / 1e6,
                mb=(r["model"]["onnx_bytes"] or 0) / 1e6,
                ort=lat["onnxruntime_1_thread"]["median_ms"],
                pt=lat["pytorch_1_thread"]["median_ms"],
            )
        )
    return out


def update_readme(path: Path, lines: list[str]) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK_START not in text or MARK_END not in text:
        sys.exit(f"{path.name} must contain {MARK_START} and {MARK_END}")
    head, rest = text.split(MARK_START, 1)
    _, tail = rest.split(MARK_END, 1)
    path.write_text(f"{head}{MARK_START}\n" + "\n".join(lines) + f"\n{MARK_END}{tail}", encoding="utf-8")
    print(f"Detector block updated: {path.name}")


def draw(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        im = r["image"].convert("RGB")
        pen = ImageDraw.Draw(im)
        for b in r["ignore"]:
            pen.rectangle(b, outline=(140, 140, 140), width=2)
        for b in r["gts"]:
            pen.rectangle(b, outline=(0, 170, 0), width=4)
        for b in r["geometry"]:
            pen.rectangle(b, outline=(30, 90, 230), width=2)
        for b in r["learned"]:
            pen.rectangle(b, outline=(232, 56, 13), width=2)
        im.save(out_dir / f"{r['condition']}_{r['doc_id']}_p{r['page']:02d}.png")
    print(f"{len(rows)} overlays written to {out_dir} (green = label, blue = geometry, red = learned, grey = ignore)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None, help="ONNX model (default: FIGURE_MODEL_PATH)")
    parser.add_argument("--update-readme", action="store_true")
    parser.add_argument("--overlay", type=Path, help="write review images")
    parser.add_argument(
        "--min-f1", type=float, default=None, help="exit 1 if the ensemble F1 (born-digital, IoU 0.5) is below"
    )
    args = parser.parse_args()
    model = args.model or get_settings().figure_model_path
    if not model.exists():
        sys.exit(f"{model} not found: train and export a model first (docs/detector.md)")
    result, rows = evaluate(model)
    RESULTS.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(block_lines("en", result)))
    if args.overlay:
        draw(rows, args.overlay)
    if args.update_readme:
        for lang, path in READMES.items():
            update_readme(path, block_lines(lang, result))
    f1 = result["conditions"]["born-digital"]["0.5"]["ensemble"]["f1"]
    if args.min_f1 is not None and f1 < args.min_f1:
        sys.exit(f"Ensemble F1 {f1:.2f} < {args.min_f1:.2f}")


if __name__ == "__main__":
    main()
