"""Learned figure detector: metrics, coordinate mapping, ensemble rule and the shipped ONNX model.

Runs without PyTorch (onnxruntime only). Training-side tests are in tests/test_detector_training.py.
"""

import pdfplumber
import pytest

from app.config import ROOT
from app.figure_detector import find_figures, snap
from detector.metrics import average_precision, best_threshold, scores_at
from detector.pages import PageTransform, render_page

DOCS = ROOT / "documents"
MODEL = ROOT / "models" / "figure_detector.onnx"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_average_precision_perfect_and_ranked():
    gts = [[0, 0, 100, 100], [200, 200, 300, 300]]
    perfect = [{"dets": [([0, 0, 100, 100], 0.9), ([200, 200, 300, 300], 0.8)], "gts": gts, "ignore": []}]
    assert average_precision(perfect) == pytest.approx(1.0)
    # a false alarm ranked first: raw precision 0, 1/2, 2/3 at recall 0, 0.5, 1. The interpolated
    # (monotone) precision at recall 0.5 is the best precision at any later rank, 2/3 → AP = 2/3
    ranked = [
        {
            "dets": [([500, 500, 600, 600], 0.95), ([0, 0, 100, 100], 0.9), ([200, 200, 300, 300], 0.8)],
            "gts": gts,
            "ignore": [],
        }
    ]
    assert average_precision(ranked) == pytest.approx(2 / 3)


def test_detection_inside_an_ignore_region_is_neither_hit_nor_false_alarm():
    images = [
        {
            "dets": [([0, 0, 100, 100], 0.9), ([510, 510, 590, 590], 0.99)],
            "gts": [[0, 0, 100, 100]],
            "ignore": [[500, 500, 600, 600]],
        }
    ]
    assert average_precision(images) == pytest.approx(1.0)
    assert scores_at(images, 0.5)["fp"] == 0


def test_best_threshold_drops_low_score_false_alarms():
    images = [{"dets": [([0, 0, 100, 100], 0.9), ([400, 400, 500, 500], 0.3)], "gts": [[0, 0, 100, 100]], "ignore": []}]
    thr, f1 = best_threshold(images)
    assert f1 == pytest.approx(1.0) and 0.3 < thr <= 0.9


# --------------------------------------------------------------------------- #
# Coordinates and the ensemble rule
# --------------------------------------------------------------------------- #
def test_page_transform_round_trip():
    tf = PageTransform(36.85, -36.85, 0.76)
    box = (100.0, 200.0, 300.0, 400.0)
    assert tf.to_pt(tf.to_px(box)) == pytest.approx(box)


def test_render_respects_offset_cropbox():
    """The MHLW PDF's visible area starts 36.85 pt inside the page: a box at the visible corner maps to pixel 0."""
    with pdfplumber.open(DOCS / "001124666.pdf") as pdf:
        img, tf = render_page(pdf.pages[2])
    assert max(img.size) == pytest.approx(640, abs=2)
    x0, t, _, _ = tf.to_px((tf.x_origin, tf.y_origin, tf.x_origin + 10, tf.y_origin + 10))
    assert (x0, t) == (0.0, 0.0)


def test_snap_uses_geometry_edges_keeps_unmatched_learned_and_drops_unmatched_geometry():
    learned = [(10, 10, 105, 98), (300, 300, 400, 400)]
    geometry = [(8, 8, 100, 100), (600, 600, 700, 700)]
    assert snap(learned, geometry) == [(8, 8, 100, 100), (300, 300, 400, 400)]


def test_missing_model_falls_back_to_geometry(tmp_path):
    with pdfplumber.open(DOCS / "2023_gaiyo.pdf") as pdf:
        page = pdf.pages[7]
        figs = find_figures(page, "ensemble", tmp_path / "missing.onnx")
        assert figs and max(f.n_primitives for f in figs) >= 20  # geometry figures carry their primitive count


# --------------------------------------------------------------------------- #
# The shipped model (skipped until a model has been exported)
# --------------------------------------------------------------------------- #
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="models/figure_detector.onnx not exported yet")


@needs_model
def test_shipped_model_finds_the_bar_chart_and_nothing_on_a_text_page():
    with pdfplumber.open(DOCS / "2023_gaiyo.pdf") as pdf:
        chart = find_figures(pdf.pages[7], "learned", MODEL)  # p8: WTO disputes bar chart
        text = find_figures(pdf.pages[1], "ensemble", MODEL)  # p2: text only
    assert chart and all(0 < f.area < pdf.pages[7].width * pdf.pages[7].height for f in chart)
    assert text == []


@needs_model
def test_shipped_model_metadata_is_complete():
    import json

    meta = json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))
    assert 0.0 < meta["threshold"] < 1.0
    assert meta["parity_vs_pytorch"]["max_box_diff_px"] < 1.0  # ONNX export matches PyTorch
    assert meta["config"]["image_size"] == 640
