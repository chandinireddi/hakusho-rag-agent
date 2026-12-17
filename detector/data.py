"""Datasets for the learned figure detector.

Real pages (`python -m detector.data real`)
-------------------------------------------
All 113 pages of the five white papers are rendered at LONG_SIDE pixels and split by page:

* **test**  – the 25 hand-labelled pages of `eval/figure_labels.json`. Never used for training,
  model selection or threshold tuning; they are only read by `eval/detector_eval.py`.
* **val**   – 16 of the remaining 88 pages (fixed seed), pseudo-labelled. Used to pick the
  checkpoint and the score threshold.
* **train** – the other 72 pages, pseudo-labelled.

Pseudo-labels come from the geometry detector (`app/layout.py`) acting as a *teacher*: it is the
only automatic labeller available for these pages, and it is wrong on some of them (F1 0.62 at
IoU 0.5 on the test pages). The student therefore learns from noisy labels; synthetic pages with
exact boxes are the clean signal. Splitting is by page, not by document: test pages come from the
same five documents as training pages (see Limitations in docs/detector.md).

Manifests are JSON lines: {"image": path, "boxes": [[x0, top, x1, bottom], ...] (pixels),
"ignore": [...], "source": "real-train" | "real-val" | "real-test" | "synth-train" | "synth-val",
"doc_id", "page", "transform": [x_origin, y_origin, scale]}.

Torch dataset
-------------
`DetectionDataset` loads a manifest and applies training augmentation: random crop (zoom),
horizontal flip, colour jitter, grayscale and a "scan" degradation (blur, noise, JPEG). The scan
augmentation is what lets the model work on rasterised / scanned pages, where the geometry
detector has no vector graphics to read.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from detector.pages import LONG_SIDE, clip_box, render_page

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LABELS = ROOT / "eval" / "figure_labels.json"
SPLIT_SEED = 2026
N_VAL_PAGES = 16


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #
def rel(path: Path) -> str:
    """Paths inside the repository are stored relative to it, so manifests survive a move."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def human_labelled_pages() -> dict[tuple[str, int], dict]:
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    return {(p["doc_id"], p["page"]): p for p in labels["pages"]}


def split_pages(all_pages: list[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """test = hand-labelled pages; the rest is split into val / train with a fixed seed."""
    test = set(human_labelled_pages())
    rest = sorted(p for p in all_pages if p not in test)
    val = set(random.Random(SPLIT_SEED).sample(rest, N_VAL_PAGES))
    return {p: ("test" if p in test else "val" if p in val else "train") for p in all_pages}


# --------------------------------------------------------------------------- #
# Real pages
# --------------------------------------------------------------------------- #
_SENT = re.compile(r"[^。！？]{12,90}[。！？]")


def build_real(documents_dir: Path, out_dir: Path = DATA / "real") -> dict[str, int]:
    """Render every page, attach teacher pseudo-labels (train/val) or human labels (test)."""
    import pdfplumber

    from app.layout import detect_figures

    human = human_labelled_pages()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(documents_dir.glob("*.pdf"))
    pages = []
    for pdf_path in pdfs:
        with pdfplumber.open(pdf_path) as pdf:
            pages += [(pdf_path.stem, n) for n in range(1, len(pdf.pages) + 1)]
    split = split_pages(pages)

    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    sentences: list[str] = []
    for pdf_path in pdfs:
        with pdfplumber.open(pdf_path) as pdf:
            for n, page in enumerate(pdf.pages, start=1):
                key = (pdf_path.stem, n)
                img, tf = render_page(page, LONG_SIDE)
                path = out_dir / f"{pdf_path.stem}_p{n:02d}.png"
                img.save(path)
                w, h = img.size
                part = split[key]
                if part == "test":  # human labels, read by the evaluation only
                    boxes = [clip_box(tf.to_px(b), w, h) for b in human[key]["figures"]]
                    ignore = [clip_box(tf.to_px(b), w, h) for b in human[key]["ignore"]]
                else:  # teacher pseudo-labels
                    boxes = [clip_box(tf.to_px(f.box), w, h) for f in detect_figures(page)]
                    ignore = []
                rows[part].append(
                    {
                        "image": rel(path),
                        "boxes": [[round(v, 1) for v in b] for b in boxes],
                        "ignore": [[round(v, 1) for v in b] for b in ignore],
                        "source": f"real-{part}",
                        "doc_id": pdf_path.stem,
                        "page": n,
                        "transform": [tf.x_origin, tf.y_origin, tf.scale],
                    }
                )
                if part != "test":  # text for synthetic pages never comes from test pages
                    text = (page.dedupe_chars().extract_text() or "").replace("\n", "")
                    sentences += [s for s in _SENT.findall(text) if "(cid:" not in s]
    for part, r in rows.items():
        write_manifest(DATA / f"real_{part}.jsonl", r)
    (DATA / "text_pool.json").write_text(json.dumps(sorted(set(sentences)), ensure_ascii=False), encoding="utf-8")
    return {part: len(r) for part, r in rows.items()} | {"sentences": len(set(sentences))}


# --------------------------------------------------------------------------- #
# Augmentation
# --------------------------------------------------------------------------- #
def scan_degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Make a clean render look like a scan or a screenshot: softer edges, sensor noise, JPEG."""
    w, h = img.size
    f = rng.uniform(0.55, 0.9)  # print → scan resolution loss
    img = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.9)))
    arr = np.asarray(img).astype(np.int16)
    arr = arr + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 9), arr.shape).astype(np.int16)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(35, 85))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def random_crop(img: Image.Image, boxes: list, rng: random.Random, min_keep: float = 0.6):
    """Crop 70–100 % of each side; boxes cut below `min_keep` of their area are dropped."""
    w, h = img.size
    cw, ch = int(w * rng.uniform(0.7, 1.0)), int(h * rng.uniform(0.7, 1.0))
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    kept = []
    for b in boxes:
        c = clip_box((b[0] - x, b[1] - y, b[2] - x, b[3] - y), cw, ch)
        area = (b[2] - b[0]) * (b[3] - b[1])
        if area > 0 and (c[2] - c[0]) * (c[3] - c[1]) >= min_keep * area and c[2] - c[0] > 4 and c[3] - c[1] > 4:
            kept.append(list(c))
    return img.crop((x, y, x + cw, y + ch)), kept


def augment(img: Image.Image, boxes: list, rng: random.Random) -> tuple[Image.Image, list]:
    if rng.random() < 0.5:
        img, boxes = random_crop(img, boxes, rng)
    if rng.random() < 0.5:
        w = img.size[0]
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
    if rng.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.1:
        img = img.convert("L").convert("RGB")
    if rng.random() < 0.3:
        img = scan_degrade(img, rng)
    return img, boxes


# --------------------------------------------------------------------------- #
# Torch dataset (imported lazily so that `real` / `synth` work without PyTorch)
# --------------------------------------------------------------------------- #
def make_dataset(rows: list[dict], train: bool, seed: int = 0):
    import torch
    from torch.utils.data import Dataset

    class DetectionDataset(Dataset):
        def __init__(self) -> None:
            self.rows, self.train, self.seed, self.epoch = rows, train, seed, 0

        def __len__(self) -> int:
            return len(self.rows)

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __getitem__(self, i: int):
            row = self.rows[i]
            img = Image.open(ROOT / row["image"]).convert("RGB")
            boxes = [list(b) for b in row["boxes"]]
            if self.train:  # deterministic per (seed, epoch, index): reruns see the same augmentations
                img, boxes = augment(img, boxes, random.Random(hash((self.seed, self.epoch, i)) & 0xFFFFFFFF))
            x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.ones(len(boxes), dtype=torch.int64),
            }
            return x, target

    return DetectionDataset()


def collate(batch):
    return tuple(zip(*batch, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the real-page dataset (renders, pseudo-labels, splits).")
    parser.add_argument("what", choices=["real"])
    parser.add_argument("--documents", type=Path, default=ROOT / "documents")
    args = parser.parse_args()
    print(build_real(args.documents))


if __name__ == "__main__":
    main()
