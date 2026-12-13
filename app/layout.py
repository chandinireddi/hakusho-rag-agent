"""Figure detection from a PDF page's vector graphics (computer vision without a model download).

These white papers are born-digital: every bar, axis, grid line and legend swatch is a drawing
operator in the page's content stream. Instead of running a detector on pixels, this module
groups those primitives geometrically:

1. Collect drawing primitives (curves, lines, rectangles) and embedded images.
2. Drop page furniture: page-sized frames, printer crop marks outside the cropbox, header bars,
   containers that enclose other shapes, and coloured panels behind blocks of sentences.
3. Merge primitives that touch or nearly touch (union-find on expanded bounding boxes).
4. Keep groups that look like a figure: big enough, enough primitives, and not a *text panel*
   (a coloured box whose area is mostly covered by text).

`detect_figures(page)` returns `Figure` boxes in pdfplumber page coordinates. Any learned layout
detector (DocLayout-YOLO, RT-DETR …) can replace it as long as it returns the same boxes.

Debug overlays for every page:

    python -m app.layout --debug out/
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Box = tuple[float, float, float, float]  # x0, top, x1, bottom (pdfplumber page coordinates)

# Tuned on the five white papers in documents/ (see the overlay images in search_results/).
GAP = 6.0  # pt: primitives closer than this belong to the same group
MIN_W, MIN_H = 70.0, 50.0  # pt: smaller groups are icons, bullets or decoration
MIN_PRIMITIVES = 8  # a chart has axes + ticks + bars/lines; a lone frame does not
MAX_PAGE_FRACTION = 0.85  # a group that covers almost the page is a frame, not a figure
MAX_TEXT_COVERAGE = 0.30  # text panels: most of the area is glyphs
MIN_IMAGE_W, MIN_IMAGE_H = 60.0, 45.0
CONTAINER_FRACTION = 0.08  # shapes bigger than this share of the page may be backgrounds
PANEL_FRACTION = 0.02  # a text panel: a shape of at least this size …
PANEL_TEXT_COVERAGE = 0.15  # … whose area is at least this much glyphs
FRAME_MAX_FRACTION = 0.45  # a dropped frame up to this size can still be a chart's own outline


@dataclass(frozen=True)
class Figure:
    box: Box
    n_primitives: int
    has_image: bool
    text_coverage: float

    @property
    def area(self) -> float:
        x0, t, x1, b = self.box
        return (x1 - x0) * (b - t)


# --------------------------------------------------------------------------- #
# Union-find
# --------------------------------------------------------------------------- #
class _DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_boxes(boxes: np.ndarray, gap: float = GAP) -> list[list[int]]:
    """Connected components of boxes whose `gap`-expanded rectangles intersect."""
    n = len(boxes)
    if n == 0:
        return []
    dsu = _DSU(n)
    x0, t, x1, b = (boxes[:, i] for i in range(4))
    for i in range(n):
        hit = (x0 - gap <= x1[i]) & (x1 + gap >= x0[i]) & (t - gap <= b[i]) & (b + gap >= t[i])
        hit[: i + 1] = False
        for j in np.nonzero(hit)[0]:
            dsu.union(i, int(j))
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(dsu.find(i), []).append(i)
    return list(groups.values())


# --------------------------------------------------------------------------- #
# Primitive collection and filtering
# --------------------------------------------------------------------------- #
def _inside(box: Box, area: Box, tol: float = 1.0) -> bool:
    return box[0] >= area[0] - tol and box[1] >= area[1] - tol and box[2] <= area[2] + tol and box[3] <= area[3] + tol


def _visible_area(page) -> Box:
    """The cropbox in pdfplumber coordinates (what a reader actually sees)."""
    bx0, btop = page.bbox[0], page.bbox[1]
    cx0, cy0, cx1, cy1 = page.cropbox
    mx0, my0, mx1, my1 = page.mediabox
    # pdfplumber's `top` is measured from the top of the mediabox
    return (cx0 - mx0 + bx0, (my1 - cy1) + btop, cx1 - mx0 + bx0, (my1 - cy0) + btop)


def collect_primitives(page) -> tuple[np.ndarray, np.ndarray]:
    """Return (boxes, is_image) for the page's drawing primitives after removing page furniture."""
    visible = _visible_area(page)
    vw, vh = visible[2] - visible[0], visible[3] - visible[1]
    boxes, images = [], []

    for obj in [*page.curves, *page.lines, *page.rects]:
        box = (float(obj["x0"]), float(obj["top"]), float(obj["x1"]), float(obj["bottom"]))
        w, h = box[2] - box[0], box[3] - box[1]
        if not _inside(box, visible, tol=2.0):
            continue  # printer crop marks and bleed live outside the cropbox
        if w > 0.9 * vw or h > 0.9 * vh:
            continue  # page frames and full-width rules
        if w > 0.6 * vw and h < 40 and obj.get("object_type") == "rect" and obj.get("fill"):
            continue  # filled header / title bars
        if w < 0.5 and h < 0.5:
            continue  # zero-size artefacts
        boxes.append(box)
        images.append(False)

    for im in page.images:
        box = (float(im["x0"]), float(im["top"]), float(im["x1"]), float(im["bottom"]))
        if box[2] - box[0] < MIN_IMAGE_W or box[3] - box[1] < MIN_IMAGE_H or not _inside(box, visible, tol=2.0):
            continue
        boxes.append(box)
        images.append(True)

    return np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(images, dtype=bool)


def text_coverage(box: Box, char_boxes: np.ndarray) -> float:
    """Fraction of `box` covered by glyph boxes (charts have sparse labels, text panels are dense)."""
    if len(char_boxes) == 0:
        return 0.0
    x0, t, x1, b = box
    cx0 = np.clip(char_boxes[:, 0], x0, x1)
    cx1 = np.clip(char_boxes[:, 2], x0, x1)
    ct = np.clip(char_boxes[:, 1], t, b)
    cb = np.clip(char_boxes[:, 3], t, b)
    covered = np.clip(cx1 - cx0, 0, None) * np.clip(cb - ct, 0, None)
    return float(covered.sum() / max((x1 - x0) * (b - t), 1e-6))


def _char_boxes(page) -> np.ndarray:
    return np.asarray([(c["x0"], c["top"], c["x1"], c["bottom"]) for c in page.chars], dtype=float).reshape(-1, 4)


def _merge_overlapping(figs: list[Figure]) -> list[Figure]:
    """A chart and its legend box can form two groups that overlap; keep one box for both."""
    changed = True
    while changed:
        changed = False
        for i in range(len(figs)):
            for j in range(i + 1, len(figs)):
                a, b = figs[i].box, figs[j].box
                ix = min(a[2], b[2]) - max(a[0], b[0])
                iy = min(a[3], b[3]) - max(a[1], b[1])
                if ix > 0 and iy > 0 and ix * iy > 0.5 * min(figs[i].area, figs[j].area):
                    box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    merged = Figure(
                        box,
                        figs[i].n_primitives + figs[j].n_primitives,
                        figs[i].has_image or figs[j].has_image,
                        min(figs[i].text_coverage, figs[j].text_coverage),
                    )
                    figs = [f for k, f in enumerate(figs) if k not in (i, j)] + [merged]
                    changed = True
                    break
            if changed:
                break
    return figs


def drop_backgrounds(boxes: np.ndarray, is_image: np.ndarray, chars: np.ndarray, page_area: float) -> np.ndarray:
    """Mask of primitives to keep. Two kinds of background would glue a whole page into one group:

    * containers: a large shape that encloses several other primitives (slide body, 図表 frame);
    * text panels: a large shape behind a block of sentences (coloured summary boxes)."""
    keep = np.ones(len(boxes), dtype=bool)
    if len(boxes) == 0:
        return keep
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in np.nonzero((areas > CONTAINER_FRACTION * page_area) & ~is_image)[0]:
        x0, t, x1, b = boxes[i]
        inside = (boxes[:, 0] >= x0 - 1) & (boxes[:, 1] >= t - 1) & (boxes[:, 2] <= x1 + 1) & (boxes[:, 3] <= b + 1)
        inside[i] = False
        is_container = inside.sum() >= 3
        is_panel = areas[i] > PANEL_FRACTION * page_area and text_coverage(tuple(boxes[i]), chars) > PANEL_TEXT_COVERAGE
        if is_container or is_panel:
            keep[i] = False
    return keep


def detect_figures(page) -> list[Figure]:
    """Figure regions on one page, top-to-bottom, left-to-right."""
    boxes, is_image = collect_primitives(page)
    chars = _char_boxes(page)
    visible = _visible_area(page)
    page_area = (visible[2] - visible[0]) * (visible[3] - visible[1])
    keep = drop_backgrounds(boxes, is_image, chars, page_area)
    frames = [tuple(map(float, boxes[i])) for i in np.nonzero(~keep)[0]]
    boxes, is_image = boxes[keep], is_image[keep]

    figs: list[Figure] = []
    for idx in group_boxes(boxes):
        g = boxes[idx]
        box = (float(g[:, 0].min()), float(g[:, 1].min()), float(g[:, 2].max()), float(g[:, 3].max()))
        w, h = box[2] - box[0], box[3] - box[1]
        has_image = bool(is_image[idx].any())
        if w < MIN_W or h < MIN_H:
            continue
        if w * h > MAX_PAGE_FRACTION * page_area:
            continue
        if not has_image and len(idx) < MIN_PRIMITIVES:
            continue
        cov = text_coverage(box, chars)
        if not has_image and cov > MAX_TEXT_COVERAGE:
            continue  # a coloured panel full of sentences, not a chart
        figs.append(Figure(box, len(idx), has_image, round(cov, 3)))

    figs = _merge_overlapping([_grow_to_frame(f, frames, chars, page_area) for f in figs])
    return sorted(figs, key=lambda f: (round(f.box[1] / 20), f.box[0]))


def _grow_to_frame(fig: Figure, frames: list[Box], chars: np.ndarray, page_area: float) -> Figure:
    """A chart's plot area (dropped as a background) is the chart's real extent: when a group sits
    inside such a frame, use the smallest enclosing frame that is not a text panel or the page body."""
    best: Box | None = None
    for fr in frames:
        area = (fr[2] - fr[0]) * (fr[3] - fr[1])
        if area > FRAME_MAX_FRACTION * page_area or not _inside(fig.box, fr, tol=2.0):
            continue
        if text_coverage(fr, chars) > MAX_TEXT_COVERAGE:
            continue
        if best is None or area < (best[2] - best[0]) * (best[3] - best[1]):
            best = fr
    if best is None:
        return fig
    box = (min(fig.box[0], best[0]), min(fig.box[1], best[1]), max(fig.box[2], best[2]), max(fig.box[3], best[3]))
    return Figure(box, fig.n_primitives, fig.has_image, fig.text_coverage)


def caption_for(page, box: Box, max_gap: float = 30.0) -> str:
    """Text just above a figure (its title in these documents), plus the labels inside it."""
    page = page.dedupe_chars()
    bx0, bt, bx1, bb = page.bbox
    x0, t, x1, b = max(bx0, box[0]), max(bt, box[1]), min(bx1, box[2]), min(bb, box[3])
    above = page.crop((max(bx0, x0 - 5), max(bt, t - max_gap), min(bx1, x1 + 5), t)) if t > bt + 1 else None
    inside = page.crop((x0, t, x1, b))
    title = ((above.extract_text() if above else "") or "").strip().splitlines()
    labels = inside.extract_text() or ""
    return "\n".join([*(title[-2:] if title else []), labels]).strip()


# --------------------------------------------------------------------------- #
# Debug overlays
# --------------------------------------------------------------------------- #
def draw_debug(pdf_path: Path, out_dir: Path, resolution: int = 72) -> int:
    import pdfplumber

    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    with pdfplumber.open(pdf_path) as pdf:
        for no, page in enumerate(pdf.pages, start=1):
            figs = detect_figures(page)
            total += len(figs)
            im = page.to_image(resolution=resolution)
            for f in figs:
                im.draw_rect(f.box, stroke="#e8380d", fill=(232, 56, 13, 40), stroke_width=3)
            im.save(out_dir / f"{pdf_path.stem}_p{no:02d}.png")
    return total


def main() -> None:
    from app.config import get_settings

    parser = argparse.ArgumentParser(description="Detect figures in every PDF and optionally draw overlays.")
    parser.add_argument("--debug", type=Path, help="write one overlay PNG per page into this folder")
    args = parser.parse_args()

    import pdfplumber

    grand = 0
    for pdf_path in sorted(get_settings().documents_dir.glob("*.pdf")):
        if args.debug:
            n = draw_debug(pdf_path, args.debug)
        else:
            with pdfplumber.open(pdf_path) as pdf:
                n = sum(len(detect_figures(p)) for p in pdf.pages)
        grand += n
        print(f"{pdf_path.name:45s} {n:4d} figures")
    print(f"{'total':45s} {grand:4d} figures")


if __name__ == "__main__":
    main()
