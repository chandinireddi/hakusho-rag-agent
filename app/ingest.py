"""PDF → page-aware text chunks with line boxes, plus figure regions (JSON cache).

Problems found in these specific government PDFs and how they are handled:

1. InDesign printer slugs such as
   "厚厚労労22002233__概概要要版版..iinndddd 11 22002233//0077//1133" appear on 58 pages.
   → `page.dedupe_chars()` removes the doubled glyphs, then the slug line is dropped.
2. Bold headings rendered twice ("第第１１部部") → also fixed by `dedupe_chars()`.
3. Two-column layout (文部科学白書) made pdfplumber interleave both columns line by line
   ("…果た 計画について…").  → text is extracted in content-stream order.
4. Unmapped glyphs appear as "(cid:21)". They are removed from the text. Most of them are chart
   labels and values, which is why figures are detected (`app/figure_detector.py`) and read by a vision
   model (`app/figures.py`) instead.
5. Some PDFs have a cropbox that is offset from the mediabox. Every box is stored in pdfplumber
   page coordinates and drawn with pdfplumber itself, so highlights line up on every document.

Every text chunk keeps the boxes of the lines it came from, so `app/evidence.py` can highlight
exactly the cited passage on the rendered page.
"""

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pdfplumber

from app.catalog import get_meta
from app.config import Settings
from app.figure_detector import find_figures
from app.layout import caption_for

logger = logging.getLogger(__name__)

INGEST_VERSION = "9"  # bump when cleaning/chunking/detection logic changes → cache is rebuilt

_SLUG_LINE = re.compile(r"^.*\.indd\s+\d+.*$")
_CID = re.compile(r"\(cid:\d+\)")
_SPACES = re.compile(r"[ \t　]{2,}")
_SENTENCE_END = "。！？!?\n"

BoxList = list[list[float]]


@dataclass
class Chunk:
    chunk_id: str  # e.g. "2023_gaiyo:p17:c0" (text) or "2023_gaiyo:p17:f0" (figure)
    doc_id: str
    title: str
    ministry: str
    page: int  # 1-based page index inside the PDF (used for "#page=N" links)
    text: str
    kind: str = "text"  # "text" | "figure"
    boxes: BoxList = field(default_factory=list)  # line boxes (text) or the figure box, page coordinates


@dataclass
class FigureRegion:
    """A detected figure before it is read by the vision model."""

    figure_id: str  # "2023_gaiyo:p17:f0"
    doc_id: str
    page: int
    box: list[float]
    caption: str  # title above the figure + labels inside it (may be empty)
    has_image: bool


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
def clean_line(text: str) -> str:
    if _SLUG_LINE.match(text):
        return ""
    return _SPACES.sub(" ", _CID.sub("", text)).strip()


def clean_text(text: str) -> str:
    """Clean a block of text line by line (used for captions and in tests)."""
    lines = (clean_line(line) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def extract_lines(page) -> list[tuple[str, list[float]]]:
    """(text, box) for every non-empty line, in content-stream order.

    `dedupe_chars()` removes doubled glyphs; `use_text_flow=True` follows the PDF content-stream
    order, so two-column pages are read column by column instead of across both columns."""
    lines = []
    for ln in page.dedupe_chars().extract_text_lines(use_text_flow=True, return_chars=False):
        text = clean_line(ln["text"])
        if text:
            lines.append((text, [round(ln["x0"], 1), round(ln["top"], 1), round(ln["x1"], 1), round(ln["bottom"], 1)]))
    return lines


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def split_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Sliding window that prefers to cut at a sentence end (。) or line break. Returns spans."""
    spans, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start + size // 2 : end]
            cut = max(window.rfind(ch) for ch in _SENTENCE_END)
            if cut != -1:
                end = start + size // 2 + cut + 1
        if text[start:end].strip():
            spans.append((start, end))
        if end >= n:
            break
        start = max(end - overlap, start + 1)  # always make progress
    return spans


def split_text(text: str, size: int, overlap: int) -> list[str]:
    return [text[s:e].strip() for s, e in split_spans(text, size, overlap)]


def chunk_page(lines: list[tuple[str, list[float]]], size: int, overlap: int) -> list[tuple[str, BoxList]]:
    """Join a page's lines, cut it into chunks and attach the boxes of the lines each chunk covers."""
    text, offsets = "", []
    for line_text, box in lines:
        offsets.append((len(text), len(text) + len(line_text), box))
        text += line_text + "\n"
    out = []
    for s, e in split_spans(text, size, overlap):
        boxes = [box for ls, le, box in offsets if ls < e and le > s]
        out.append((text[s:e].strip(), boxes))
    return out


# --------------------------------------------------------------------------- #
# Corpus build + cache
# --------------------------------------------------------------------------- #
def _fingerprint(pdfs: list[Path], settings: Settings) -> str:
    h = hashlib.sha256(INGEST_VERSION.encode())
    h.update(f"{settings.chunk_size}:{settings.chunk_overlap}:{settings.min_chunk_chars}".encode())
    h.update(settings.figure_detector.encode())  # another detector or model → other figure regions
    if settings.figure_detector != "geometry" and settings.figure_model_path.exists():
        h.update(hashlib.sha256(settings.figure_model_path.read_bytes()).digest())
    for p in pdfs:  # content hash, not mtime: a fresh git clone or a copy keeps the cache valid
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def _build(pdfs: list[Path], settings: Settings) -> tuple[list[Chunk], list[FigureRegion]]:
    chunks: list[Chunk] = []
    figures: list[FigureRegion] = []
    for pdf_path in pdfs:
        meta = get_meta(pdf_path.stem)
        with pdfplumber.open(pdf_path) as pdf:
            for page_no, page in enumerate(pdf.pages, start=1):
                pieces = chunk_page(extract_lines(page), settings.chunk_size, settings.chunk_overlap)
                pieces = [(t, b) for t, b in pieces if len(t) >= settings.min_chunk_chars]
                for i, (piece, boxes) in enumerate(pieces):
                    chunks.append(
                        Chunk(
                            f"{meta.doc_id}:p{page_no}:c{i}",
                            meta.doc_id,
                            meta.title,
                            meta.ministry,
                            page_no,
                            piece,
                            "text",
                            boxes,
                        )
                    )
                for j, fig in enumerate(find_figures(page, settings.figure_detector, settings.figure_model_path)):
                    figures.append(
                        FigureRegion(
                            f"{meta.doc_id}:p{page_no}:f{j}",
                            meta.doc_id,
                            page_no,
                            [round(v, 1) for v in fig.box],
                            clean_text(caption_for(page, fig.box)),
                            fig.has_image,
                        )
                    )
            logger.info("Ingested %-45s %3d pages", pdf_path.name, len(pdf.pages))
    return chunks, figures


def load_corpus(settings: Settings) -> tuple[list[Chunk], str]:
    """Return (text chunks, fingerprint). See `load_corpus_with_figures` for figure regions."""
    chunks, _, fingerprint = load_corpus_with_figures(settings)
    return chunks, fingerprint


def load_corpus_with_figures(settings: Settings) -> tuple[list[Chunk], list[FigureRegion], str]:
    """Return (text chunks, figure regions, fingerprint). Uses a JSON cache (never pickle)."""
    pdfs = sorted(settings.documents_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in '{settings.documents_dir}'.")

    fingerprint = _fingerprint(pdfs, settings)
    cache_file = settings.cache_dir / f"corpus-{fingerprint}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in data["chunks"]]
        figures = [FigureRegion(**f) for f in data["figures"]]
        logger.info("Loaded %d chunks and %d figures from cache (%s)", len(chunks), len(figures), cache_file.name)
        return chunks, figures, fingerprint

    chunks, figures = _build(pdfs, settings)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {"chunks": [asdict(c) for c in chunks], "figures": [asdict(f) for f in figures]}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    logger.info(
        "Built %d chunks and %d figures from %d PDFs → %s", len(chunks), len(figures), len(pdfs), cache_file.name
    )
    return chunks, figures, fingerprint
