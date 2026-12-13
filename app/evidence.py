"""Evidence images: the cited passage (or figure) highlighted on the rendered PDF page.

Boxes are stored in pdfplumber page coordinates (see `app/ingest.py`) and drawn with pdfplumber's
own renderer, so pages whose cropbox is offset from the mediabox line up correctly.
"""

from __future__ import annotations

import io
from pathlib import Path

import pdfplumber

from app.ingest import Chunk

HIGHLIGHT_FILL = (255, 196, 0, 90)
HIGHLIGHT_STROKE = "#e8380d"
FIGURE_FILL = (232, 56, 13, 35)


def _merge_line_boxes(boxes: list[list[float]], gap: float = 9.0) -> list[list[float]]:
    """Lines that touch vertically and overlap horizontally become one block (cleaner highlight)."""
    merged: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: (b[1], b[0])):
        if merged:
            m = merged[-1]
            if b[1] - m[3] <= gap and min(m[2], b[2]) > max(m[0], b[0]):
                merged[-1] = [min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])]
                continue
        merged.append(list(b))
    return merged


def render_evidence(pdf_path: Path, chunk: Chunk, resolution: int = 110) -> bytes:
    """PNG of the chunk's page with its lines (or its figure) highlighted."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[chunk.page - 1]
        im = page.to_image(resolution=resolution)
        if chunk.kind == "figure":
            for box in chunk.boxes:
                im.draw_rect(box, fill=FIGURE_FILL, stroke=HIGHLIGHT_STROKE, stroke_width=4)
        else:
            for box in _merge_line_boxes(chunk.boxes):
                x0, t, x1, b = box
                im.draw_rect(
                    (x0 - 2, t - 1.5, x1 + 2, b + 1.5), fill=HIGHLIGHT_FILL, stroke=HIGHLIGHT_STROKE, stroke_width=2
                )
        buf = io.BytesIO()
        im.annotated.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
