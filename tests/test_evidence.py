import io

from PIL import Image, ImageChops

from app.config import ROOT
from app.evidence import _merge_line_boxes, render_evidence
from app.ingest import Chunk


def test_adjacent_lines_merge_into_one_block():
    merged = _merge_line_boxes([[0, 0, 100, 10], [0, 12, 80, 22], [0, 60, 50, 70]])
    assert merged == [[0, 0, 100, 22], [0, 60, 50, 70]]


def test_highlight_is_drawn_on_the_page():
    pdf = ROOT / "documents" / "001124666.pdf"  # cropbox offset from the mediabox
    box = [103.0, 152.0, 797.0, 168.0]  # the sentence about the 2008 population peak (page 3)
    chunk = Chunk("001124666:p3:c0", "001124666", "厚生労働白書", "厚生労働省", 3, "…", "text", [box])
    plain = Chunk(**{**chunk.__dict__, "boxes": []})
    a = Image.open(io.BytesIO(render_evidence(pdf, chunk, resolution=50))).convert("RGB")
    b = Image.open(io.BytesIO(render_evidence(pdf, plain, resolution=50))).convert("RGB")
    assert a.size == b.size
    diff = ImageChops.difference(a, b).getbbox()
    assert diff is not None
    # this PDF's visible area starts 36.85 pt from the mediabox corner: the highlight must follow it
    scale, offset = 50 / 72, 36.85
    expected_y = ((box[1] + box[3]) / 2 - offset) * scale
    assert diff[1] <= expected_y <= diff[3]
    assert diff[3] - diff[1] < 40  # one line, not the whole page
