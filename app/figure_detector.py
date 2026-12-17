"""Figure detection for the RAG pipeline: geometry, learned (ONNX) or both.

Three methods, chosen with `FIGURE_DETECTOR` (see app/config.py):

* ``geometry`` – the rule-based detector on the page's vector graphics (`app/layout.py`). Exact
  edges, no model, but blind on scanned / rasterised pages and fooled by coloured text panels.
* ``learned``  – the trained FCOS detector (`detector/`, exported to `models/figure_detector.onnx`)
  run on the rendered page with ONNX Runtime. Works on pixels, so it also handles scans.
* ``ensemble`` – the default. The learned model decides *what* is a figure; when a geometry box
  overlaps a learned box (IoU ≥ 0.5) the geometry box is used, because vector edges are exact.
  Learned boxes without a geometry partner are kept as they are (e.g. on a scanned page).
  This rule was fixed before the test pages were scored (see docs/detector.md).

Only onnxruntime, numpy, PIL and pdfplumber are needed here: no PyTorch at serving time.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.layout import Figure, _char_boxes, detect_figures, text_coverage
from detector.pages import LONG_SIDE, render_page

logger = logging.getLogger(__name__)

METHODS = ("geometry", "learned", "ensemble")
SNAP_IOU = 0.5


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # pdfplumber page coordinates (points)
    score: float


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def snap(learned: list[tuple], geometry: list[tuple], thr: float = SNAP_IOU) -> list[tuple]:
    """Ensemble rule: each learned box is replaced by its best-overlapping geometry box (IoU ≥ thr,
    each geometry box used once); unmatched learned boxes are kept; unmatched geometry boxes dropped."""
    used: set[int] = set()
    out = []
    for lb in learned:
        best, best_j = thr, -1
        for j, gb in enumerate(geometry):
            v = iou(lb, gb)
            if j not in used and v >= best:
                best, best_j = v, j
        if best_j >= 0:
            used.add(best_j)
            out.append(tuple(geometry[best_j]))
        else:
            out.append(tuple(lb))
    return out


class LearnedDetector:
    """ONNX Runtime session + the operating threshold chosen on validation data."""

    def __init__(self, model_path: Path, threads: int = 0):
        import onnxruntime as ort

        meta_path = Path(model_path).with_suffix(".json")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.threshold = float(self.meta["threshold"])
        self.long_side = int(self.meta.get("config", {}).get("image_size", LONG_SIDE))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.version = self.meta.get("onnx_sha256", "unknown")

    def detect_image(self, image, threshold: float | None = None) -> list[tuple[tuple[float, ...], float]]:
        """Boxes (pixels) and scores for a PIL image whose longer side is `long_side`."""
        x = np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0
        boxes, scores, _ = self.session.run(None, {"image": np.ascontiguousarray(x)})
        thr = self.threshold if threshold is None else threshold
        return [(tuple(map(float, b)), float(s)) for b, s in zip(boxes, scores, strict=True) if s >= thr]

    def detect_page(self, page, threshold: float | None = None) -> list[Detection]:
        img, tf = render_page(page, self.long_side)
        return [Detection(tf.to_pt(b), s) for b, s in self.detect_image(img, threshold)]


_DETECTORS: dict[str, LearnedDetector] = {}
_LOCK = threading.Lock()


def get_learned_detector(model_path: Path) -> LearnedDetector:
    key = str(Path(model_path).resolve())
    with _LOCK:
        if key not in _DETECTORS:
            _DETECTORS[key] = LearnedDetector(Path(model_path))
            logger.info("Loaded figure detector %s (threshold %.2f)", Path(model_path).name, _DETECTORS[key].threshold)
        return _DETECTORS[key]


def _as_figure(page, box, chars) -> Figure:
    has_image = any(iou(box, (im["x0"], im["top"], im["x1"], im["bottom"])) > 0.5 for im in page.images)
    return Figure(tuple(float(v) for v in box), 0, has_image, round(text_coverage(tuple(box), chars), 3))


def find_figures(page, method: str = "ensemble", model_path: Path | None = None) -> list[Figure]:
    """Figure regions on one page with the chosen method, top-to-bottom, left-to-right."""
    if method not in METHODS:
        raise ValueError(f"FIGURE_DETECTOR must be one of {METHODS}, got {method!r}")
    if method == "geometry" or model_path is None or not Path(model_path).exists():
        if method != "geometry":
            logger.warning("Figure model %s not found: falling back to geometry detection", model_path)
        return detect_figures(page)
    learned = [d.box for d in get_learned_detector(model_path).detect_page(page)]
    if method == "learned":
        chars = _char_boxes(page)
        figs = [_as_figure(page, b, chars) for b in learned]
    else:
        geometry = detect_figures(page)
        by_box = {tuple(f.box): f for f in geometry}
        chars = _char_boxes(page)
        figs = [by_box.get(tuple(b)) or _as_figure(page, b, chars) for b in snap(learned, [f.box for f in geometry])]
    return sorted(figs, key=lambda f: (round(f.box[1] / 20), f.box[0]))
