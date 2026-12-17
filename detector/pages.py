"""Page rendering and coordinate conversion shared by training, evaluation and the app.

A box is `(x0, top, x1, bottom)`. On disk and in the labels it is in pdfplumber page coordinates
(points); the model works in pixels of the rendered page. pdfplumber renders the *visible* part of
the page (`PageImage.bbox`), which on some PDFs starts 36.85 pt inside the mediabox, so the
conversion uses that bbox, exactly like pdfplumber's own `_reproject`. Getting this wrong shifts
every box on those documents (it happened once with the labelling grid, see the README).

Only PIL and pdfplumber are needed here, so the app can import it without PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

LONG_SIDE = 640  # model input: the longer page side in pixels (≈ 55 dpi for these slide-sized pages)

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class PageTransform:
    """Maps page points ↔ image pixels for one rendered page."""

    x_origin: float
    y_origin: float
    scale: float  # pixels per point

    def to_px(self, box) -> Box:
        x0, t, x1, b = box
        s = self.scale
        return ((x0 - self.x_origin) * s, (t - self.y_origin) * s, (x1 - self.x_origin) * s, (b - self.y_origin) * s)

    def to_pt(self, box) -> Box:
        x0, t, x1, b = box
        s = self.scale
        return (x0 / s + self.x_origin, t / s + self.y_origin, x1 / s + self.x_origin, b / s + self.y_origin)


def render_page(page, long_side: int = LONG_SIDE) -> tuple[Image.Image, PageTransform]:
    """Render a pdfplumber page so that its longer visible side is about `long_side` pixels."""
    # pdfplumber renders the cropbox ∩ page bbox, not the mediabox: size the render from that area
    # (sizing it from page.bbox made the MHLW pages 589 px instead of 640; caught by a unit test)
    bx0, bt, bx1, bb = page.bbox
    cx0, ct, cx1, cb = page.cropbox
    w = min(bx1, cx1) - max(bx0, cx0)
    h = min(bb, cb) - max(bt, ct)
    resolution = 72.0 * long_side / max(w, h)
    im = page.to_image(resolution=resolution)
    return im.original.convert("RGB"), PageTransform(float(im.bbox[0]), float(im.bbox[1]), float(im.scale))


def clip_box(box, width: int, height: int) -> Box:
    x0, t, x1, b = box
    return (min(max(x0, 0.0), width), min(max(t, 0.0), height), min(max(x1, 0.0), width), min(max(b, 0.0), height))
