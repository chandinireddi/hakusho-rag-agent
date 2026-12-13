"""Figure detection on the real white-paper PDFs (no model download, deterministic)."""

import numpy as np
import pdfplumber
import pytest

from app.config import ROOT
from app.layout import detect_figures, group_boxes, text_coverage

DOCS = ROOT / "documents"


def test_union_find_groups_touching_boxes_only():
    boxes = np.array([[0, 0, 10, 10], [12, 0, 20, 10], [100, 100, 110, 110]], dtype=float)
    groups = sorted(sorted(g) for g in group_boxes(boxes, gap=3))
    assert groups == [[0, 1], [2]]


def test_text_coverage():
    assert text_coverage((0, 0, 10, 10), np.array([[0, 0, 10, 5]], dtype=float)) == pytest.approx(0.5)
    assert text_coverage((0, 0, 10, 10), np.zeros((0, 4))) == 0.0


@pytest.fixture(scope="module")
def gaiyo():
    with pdfplumber.open(DOCS / "2023_gaiyo.pdf") as pdf:
        yield pdf


def test_bar_chart_page_has_a_figure_and_a_text_only_page_has_none(gaiyo):
    figs = detect_figures(gaiyo.pages[7])  # p8: WTO disputes bar chart
    assert figs and max(f.n_primitives for f in figs) >= 20
    assert detect_figures(gaiyo.pages[1]) == []  # p2: text only


def test_page_background_does_not_swallow_the_page():
    with pdfplumber.open(DOCS / "001124666.pdf") as pdf:  # cropbox offset from the mediabox
        page = pdf.pages[2]
        figs = detect_figures(page)
        page_area = page.width * page.height
    assert len(figs) >= 2  # two bar charts and a line chart, not one box for the whole slide
    assert all(f.area < 0.5 * page_area for f in figs)
