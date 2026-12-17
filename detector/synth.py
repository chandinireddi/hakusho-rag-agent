"""Synthetic white-paper pages with exact figure boxes (the "simulator" of this project).

Real pages only come with noisy teacher labels, so the detector is first trained on pages whose
labels are exact by construction. Each page imitates the slide-style layout of the white papers:

* positives – bar (vertical, horizontal, stacked, grouped), line, area, scatter, pie and donut
  charts, data tables and box-and-arrow / Venn diagrams, sometimes inside a framed panel with a
  title bar (a panel of small charts is *one* figure, the labelling convention of the test set);
* hard negatives – header bars, bullet text, coloured text panels and framed text (the geometry
  detector's main false alarms), source notes, rules and page numbers.

Japanese sentences come from the training pages of the corpus (`data/text_pool.json`, never from
test pages); numbers and labels are random. Everything is seeded, so `--seed` reproduces a dataset.

    python -m detector.synth --n 2000 --out data/synth --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from detector.data import DATA, rel, write_manifest  # noqa: E402
from detector.pages import LONG_SIDE  # noqa: E402

# Page shapes of the corpus (width / height): 842x595, 916x669, 780x540 slides and A4 portrait.
ASPECTS = [842 / 595, 916 / 669, 780 / 540, 595 / 842]
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "C:/Windows/Fonts/YuGothR.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
]
PALETTES = [
    ["#1f4e9c", "#4f81bd", "#9dc3e6", "#c0504d", "#f79646", "#9bbb59"],
    ["#2e75b6", "#ed7d31", "#a5a5a5", "#ffc000", "#5b9bd5", "#70ad47"],
    ["#00a0e9", "#e4007f", "#f39800", "#8fc31f", "#7d7d7d", "#004ea2"],
    ["#c00000", "#ff7c80", "#7f7f7f", "#bfbfbf", "#0070c0", "#00b050"],
]
PANEL_FILLS = ["#e8f1fb", "#fdf1e3", "#eef6e6", "#f3f3f3", "#fff7d6", "#fde9ef"]
HEADER_FILLS = ["#1f4e9c", "#0070c0", "#00a0e9", "#2f7d32", "#7030a0", "#c00000", "#404040"]
CATEGORIES = list("ABCDEFGH") + ["日本", "米国", "EU", "中国", "全体", "製造業", "非製造業", "大企業", "中小企業"]
YEARS = [str(y) for y in range(2005, 2024)]

_STATE: dict = {}


def _font_path(explicit: str | None) -> str:
    for p in [explicit, *FONT_CANDIDATES]:
        if p and Path(p).exists():
            return p
    raise SystemExit("No Japanese font found: pass --font /path/to/a/CJK/font (e.g. Noto Sans CJK JP).")


def _init(font: str, pool: list[str]) -> None:
    font_manager.fontManager.addfont(font)
    name = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.family": name, "axes.unicode_minus": False, "pdf.fonttype": 42})
    _STATE["pool"] = pool or ["白書の本文を模した合成テキストです。"]


# --------------------------------------------------------------------------- #
# Page model: everything is placed in pixel rectangles (x0, top, x1, bottom)
# --------------------------------------------------------------------------- #
class Page:
    def __init__(self, rng: random.Random, aspect: float):
        self.rng = rng
        self.w, self.h = (
            (LONG_SIDE, round(LONG_SIDE / aspect)) if aspect >= 1 else (round(LONG_SIDE * aspect), LONG_SIDE)
        )
        self.fig = plt.figure(figsize=(self.w / 100, self.h / 100), dpi=100)
        self.fig.patch.set_facecolor("white")
        self.boxes: list[list[float]] = []
        self.palette = rng.choice(PALETTES)
        self.fs = rng.uniform(4.6, 6.4)  # body font size in pt at 100 dpi ≈ 10.5 pt text on the PDF page

    # coordinates ----------------------------------------------------------
    def frac(self, r):  # pixel rect (top-left origin) → figure fraction [left, bottom, width, height]
        x0, t, x1, b = r
        return [x0 / self.w, 1 - b / self.h, (x1 - x0) / self.w, (b - t) / self.h]

    def fx(self, x):
        return x / self.w

    def fy(self, y):
        return 1 - y / self.h

    def bbox_px(self, artist_bbox) -> list[float]:  # display bbox (bottom-left origin) → pixel rect
        return [artist_bbox.x0, self.h - artist_bbox.y1, artist_bbox.x1, self.h - artist_bbox.y0]

    # primitives -----------------------------------------------------------
    def rect(self, r, fill=None, edge=None, lw=0.8, rounded=False, z=0):
        x0, t, x1, b = r
        if rounded:
            p = FancyBboxPatch(
                (self.fx(x0), self.fy(b)),
                self.fx(x1) - self.fx(x0),
                self.fy(t) - self.fy(b),
                boxstyle="round,pad=0,rounding_size=0.008",
                transform=self.fig.transFigure,
                facecolor=fill or "none",
                edgecolor=edge or "none",
                linewidth=lw,
                zorder=z,
            )
        else:
            p = Rectangle(
                (self.fx(x0), self.fy(b)),
                self.fx(x1) - self.fx(x0),
                self.fy(t) - self.fy(b),
                transform=self.fig.transFigure,
                facecolor=fill or "none",
                edgecolor=edge or "none",
                linewidth=lw,
                zorder=z,
            )
        self.fig.add_artist(p)

    def sentence(self) -> str:
        return self.rng.choice(_STATE["pool"])

    def text_block(self, r, size=None, bullets=True, color="#222222", bold_first=False, z=2) -> float:
        """Wrapped Japanese text inside r; returns the y where the text ended."""
        x0, t, x1, b = r
        size = size or self.fs
        line_h = size * 100 / 72 * 1.45
        per_line = max(4, int((x1 - x0) / (size * 100 / 72 * 0.98)))
        y = t + line_h * 0.2
        while y + line_h <= b:
            s = self.sentence()
            prefix = "● " if bullets and self.rng.random() < 0.7 else ""
            s = prefix + s
            first = True
            while s and y + line_h <= b:
                line, s = s[:per_line], s[per_line:]
                weight = "bold" if (bold_first and first) else "normal"
                self.fig.text(
                    self.fx(x0 + 2), self.fy(y), line, fontsize=size, color=color, va="top", weight=weight, zorder=z
                )
                y += line_h
                first = False
            y += line_h * 0.25
        return y

    def short_label(self) -> str:
        s = self.sentence()
        start = self.rng.randrange(0, max(1, len(s) - 14))
        return s[start : start + self.rng.randint(5, 14)].strip("、。 ")

    # page furniture (negatives) ------------------------------------------
    def header(self) -> float:
        rng = self.rng
        hh = rng.uniform(0.05, 0.09) * self.h
        style = rng.random()
        title = self.short_label() + ("の現状" if rng.random() < 0.3 else "")
        if style < 0.45:
            self.rect((0, 0, self.w, hh), fill=rng.choice(HEADER_FILLS))
            self.fig.text(
                self.fx(10), self.fy(hh / 2), title, color="white", fontsize=self.fs * 1.7, va="center", weight="bold"
            )
        elif style < 0.8:
            self.fig.text(
                self.fx(14), self.fy(hh / 2), title, color="#1a1a1a", fontsize=self.fs * 1.8, va="center", weight="bold"
            )
            self.rect((10, hh - 3, self.w - 10, hh - 1), fill=rng.choice(HEADER_FILLS))
        else:
            self.fig.text(
                self.fx(14),
                self.fy(hh / 2),
                title,
                color=rng.choice(HEADER_FILLS),
                fontsize=self.fs * 1.8,
                va="center",
                weight="bold",
            )
        return hh + rng.uniform(4, 10)

    def footer(self) -> None:
        self.fig.text(
            self.fx(self.w - 18),
            self.fy(self.h - 8),
            str(self.rng.randint(1, 40)),
            fontsize=self.fs * 0.9,
            color="#555555",
        )

    def text_panel(self, r) -> None:
        """Coloured or framed box full of sentences: the geometry detector's typical false alarm."""
        rng = self.rng
        fill = rng.choice(PANEL_FILLS) if rng.random() < 0.7 else None
        edge = rng.choice(HEADER_FILLS) if (fill is None or rng.random() < 0.5) else None
        self.rect(r, fill=fill, edge=edge, lw=rng.uniform(0.6, 1.4), rounded=rng.random() < 0.5)
        x0, t, x1, b = r
        if rng.random() < 0.5:
            bar_h = min(16, (b - t) * 0.25)
            self.rect((x0, t, x1, t + bar_h), fill=rng.choice(HEADER_FILLS))
            self.fig.text(
                self.fx(x0 + 5),
                self.fy(t + bar_h / 2),
                self.short_label(),
                color="white",
                fontsize=self.fs,
                va="center",
            )
            t += bar_h
        self.text_block((x0 + 3, t + 3, x1 - 3, b - 2), bold_first=rng.random() < 0.4)

    # positives -------------------------------------------------------------
    def figure_slot(self, r) -> None:
        """Place one figure (optionally framed, optionally a panel of small charts) in r."""
        rng = self.rng
        x0, t, x1, b = r
        framed = rng.random() < 0.45
        title_h = 0.0
        if framed:
            pad = rng.uniform(3, 7)
            self.rect(r, edge=rng.choice(["#7f7f7f", "#1f4e9c", "#000000", "#00a0e9"]), lw=rng.uniform(0.5, 1.2))
            if rng.random() < 0.6:  # title strip inside the frame
                title_h = rng.uniform(12, 18)
                bar = rng.random() < 0.5
                if bar:
                    self.rect((x0, t, x1, t + title_h), fill=rng.choice(HEADER_FILLS))
                self.fig.text(
                    self.fx((x0 + x1) / 2),
                    self.fy(t + title_h / 2),
                    self.short_label(),
                    ha="center",
                    va="center",
                    fontsize=self.fs * 1.05,
                    color="white" if bar else "#111111",
                    weight="bold",
                )
            inner = (x0 + pad, t + title_h + pad, x1 - pad, b - pad)
        else:
            if rng.random() < 0.5 and b - t > 90:  # caption above an unframed chart (not part of the box)
                self.fig.text(
                    self.fx(x0 + 2),
                    self.fy(t + 6),
                    "図表 " + self.short_label(),
                    fontsize=self.fs,
                    va="center",
                    weight="bold",
                )
                t += 14
            inner = (x0, t, x1, b)
        n_sub = 1
        if framed and rng.random() < 0.35 and (inner[2] - inner[0]) > 220:
            n_sub = rng.choice([2, 2, 3])
        boxes = []
        ix0, it, ix1, ib = inner
        for k in range(n_sub):
            sw = (ix1 - ix0) / n_sub
            cell = (ix0 + k * sw + (4 if k else 0), it, ix0 + (k + 1) * sw - (4 if k < n_sub - 1 else 0), ib)
            boxes.append(self.figure(cell))
        boxes = [bx for bx in boxes if bx]
        if not boxes:
            return
        if framed:
            self.boxes.append(list(r))  # the frame is the figure (one box for a panel of charts)
        else:
            for bx in boxes:
                self.boxes.append(bx)
        if rng.random() < 0.5:  # source note under the figure: not part of the box
            self.fig.text(
                self.fx(x0 + 2),
                self.fy(min(self.h - 3, b + 6)),
                "資料：" + self.short_label(),
                fontsize=self.fs * 0.8,
                color="#333333",
                va="center",
            )

    def figure(self, r) -> list[float] | None:
        kind = self.rng.choices(
            ["vbar", "hbar", "stacked", "line", "area", "scatter", "pie", "table", "diagram", "venn"],
            weights=[16, 10, 12, 16, 5, 7, 8, 12, 9, 5],
        )[0]
        x0, t, x1, b = r
        if x1 - x0 < 50 or b - t < 40:
            return None
        if kind == "table":
            return self.table(r)
        if kind == "diagram":
            return self.diagram(r)
        if kind == "venn":
            return self.venn(r)
        return self.chart(r, kind)

    def chart(self, r, kind) -> list[float]:
        rng = self.rng
        x0, t, x1, b = r
        # leave room for tick labels: the tight bbox of the axes is the figure box
        m_l, m_b = rng.uniform(22, 34), rng.uniform(14, 22)
        inner = [x0 + m_l, t + 6, x1 - 6, b - m_b]
        ax = self.fig.add_axes(self.frac(inner))
        fs = self.fs * rng.uniform(0.75, 0.95)
        pal = self.palette
        n = rng.randint(3, 8)
        cats = rng.sample(CATEGORIES, n) if rng.random() < 0.5 else YEARS[-n:]
        series = rng.randint(1, 3)
        data = [[rng.uniform(5, 100) for _ in range(n)] for _ in range(series)]
        names = [self.short_label()[:6] for _ in range(series)]
        if kind == "pie":
            vals = [rng.uniform(5, 40) for _ in range(rng.randint(3, 6))]
            wedges = {"width": 0.45} if rng.random() < 0.4 else {}
            ax.pie(
                vals,
                colors=pal[: len(vals)],
                autopct="%1.1f%%" if rng.random() < 0.7 else None,
                textprops={"fontsize": fs},
                wedgeprops={**wedges, "edgecolor": "white"},
                startangle=90,
                counterclock=False,
            )
            ax.set_aspect("equal")
            if rng.random() < 0.6:
                ax.legend(
                    [self.short_label()[:5] for _ in vals],
                    fontsize=fs * 0.9,
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                    frameon=False,
                )
        else:
            idx = list(range(n))
            if kind == "vbar":
                wbar = 0.8 / series
                for s in range(series):
                    ax.bar([i + s * wbar for i in idx], data[s], width=wbar, color=pal[s], label=names[s])
                ax.set_xticks([i + 0.4 - wbar / 2 for i in idx], cats)
                if rng.random() < 0.5:
                    for i in idx:
                        ax.text(i, data[0][i] + 2, f"{data[0][i]:.1f}", ha="center", fontsize=fs * 0.8)
            elif kind == "hbar":
                ax.barh(idx, data[0], color=pal[rng.randrange(3)])
                ax.set_yticks(idx, cats)
                ax.invert_yaxis()
            elif kind == "stacked":
                left = [0.0] * n
                horiz = rng.random() < 0.6
                for s in range(series + 1):
                    vals = [rng.uniform(5, 35) for _ in range(n)]
                    if horiz:
                        ax.barh(idx, vals, left=left, color=pal[s % len(pal)], label=self.short_label()[:6])
                    else:
                        ax.bar(idx, vals, bottom=left, color=pal[s % len(pal)], label=self.short_label()[:6])
                    if rng.random() < 0.5:
                        for i in idx:
                            pos = (left[i] + vals[i] / 2, i) if horiz else (i, left[i] + vals[i] / 2)
                            ax.text(*pos, f"{vals[i]:.1f}", ha="center", va="center", fontsize=fs * 0.7, color="white")
                    left = [left[i] + vals[i] for i in idx]
                (ax.set_yticks if horiz else ax.set_xticks)(idx, cats)
            elif kind in ("line", "area"):
                for s in range(series):
                    y = [data[s][0]]
                    for _ in range(n - 1):
                        y.append(max(1, y[-1] + rng.uniform(-15, 15)))
                    ax.plot(
                        idx, y, color=pal[s], marker="o" if rng.random() < 0.5 else None, ms=2, lw=1.2, label=names[s]
                    )
                    if kind == "area":
                        ax.fill_between(idx, y, color=pal[s], alpha=0.35)
                ax.set_xticks(idx, cats)
            elif kind == "scatter":
                m = rng.randint(30, 400)
                xs = [rng.gauss(0, 1) for _ in range(m)]
                ax.scatter(xs, [x * rng.uniform(-1, 1) + rng.gauss(0, 1) for x in xs], s=2, color=pal[rng.randrange(4)])
                if rng.random() < 0.5:
                    ax.axhline(0, color="#555555", lw=0.6, ls="--")
            ax.tick_params(labelsize=fs, length=2, pad=1)
            for side in ("top", "right"):
                ax.spines[side].set_visible(rng.random() < 0.2)
            if rng.random() < 0.5:
                ax.grid(axis="y", color="#dddddd", lw=0.5)
                ax.set_axisbelow(True)
            if rng.random() < 0.3:
                ax.set_ylabel("（%）" if rng.random() < 0.5 else "（億円）", fontsize=fs)
            if (series > 1 and kind in ("vbar", "line", "area")) or kind == "stacked":
                ax.legend(
                    fontsize=fs * 0.9,
                    frameon=False,
                    ncol=rng.choice([1, series + 1]),
                    loc=rng.choice(["upper left", "upper right", "best"]),
                )
        return self.fit(ax, r, inner)

    def fit(self, ax, r, inner) -> list[float]:
        """Shrink the axes until labels and legend stay inside the slot; return the exact box."""
        for _ in range(3):
            self.fig.canvas.draw()
            bb = self.bbox_px(ax.get_tightbbox(self.fig.canvas.get_renderer()))
            over = [max(0.0, r[0] - bb[0]), max(0.0, r[1] - bb[1]), max(0.0, bb[2] - r[2]), max(0.0, bb[3] - r[3])]
            if max(over) < 1:
                break
            inner = [inner[0] + over[0], inner[1] + over[1], inner[2] - over[2], inner[3] - over[3]]
            if inner[2] - inner[0] < 15 or inner[3] - inner[1] < 15:
                break
            ax.set_position(self.frac(inner))
        return bb

    def table(self, r) -> list[float]:
        rng = self.rng
        x0, t, x1, b = r
        cols = rng.randint(3, 7)
        rows = rng.randint(3, 9)
        h = min(b - t, rows * rng.uniform(11, 17))
        b = t + h
        cw, rh = (x1 - x0) / cols, h / rows
        head = rng.choice(HEADER_FILLS)
        zebra = rng.random() < 0.5
        for i in range(rows):
            for j in range(cols):
                cell = (x0 + j * cw, t + i * rh, x0 + (j + 1) * cw, t + (i + 1) * rh)
                fill = head if i == 0 else (rng.choice(PANEL_FILLS) if (zebra and i % 2) else "white")
                self.rect(cell, fill=fill, edge="#808080", lw=0.4)
                txt = self.short_label()[:6] if (i == 0 or j == 0) else f"{rng.uniform(0, 999):.1f}"
                self.fig.text(
                    self.fx(cell[0] + cw / 2),
                    self.fy(cell[1] + rh / 2),
                    txt,
                    ha="center",
                    va="center",
                    fontsize=self.fs * 0.8,
                    color="white" if i == 0 else "#111111",
                )
        return [x0, t, x1, b]

    def diagram(self, r) -> list[float]:
        rng = self.rng
        x0, t, x1, b = r
        n = rng.randint(3, 6)
        horizontal = (x1 - x0) > (b - t)
        boxes = []
        for k in range(n):
            if horizontal:
                bw = (x1 - x0) / n * 0.72
                bx0 = x0 + k * (x1 - x0) / n
                yb = t + rng.uniform(0, 0.3) * (b - t)
                box = (bx0, yb, bx0 + bw, yb + (b - t) * rng.uniform(0.4, 0.65))
            else:
                bh = (b - t) / n * 0.7
                by0 = t + k * (b - t) / n
                xb = x0 + rng.uniform(0, 0.25) * (x1 - x0)
                box = (xb, by0, xb + (x1 - x0) * rng.uniform(0.5, 0.72), by0 + bh)
            fill = rng.choice(PANEL_FILLS + self.palette[:3])
            self.rect(box, fill=fill, edge=rng.choice(HEADER_FILLS), lw=0.8, rounded=rng.random() < 0.6, z=1)
            self.fig.text(
                self.fx((box[0] + box[2]) / 2),
                self.fy((box[1] + box[3]) / 2),
                self.short_label()[:7],
                ha="center",
                va="center",
                fontsize=self.fs * 0.85,
                zorder=3,
            )
            boxes.append(box)
        for a, c in zip(boxes, boxes[1:], strict=False):
            start = (
                (self.fx(a[2]), self.fy((a[1] + a[3]) / 2))
                if horizontal
                else (self.fx((a[0] + a[2]) / 2), self.fy(a[3]))
            )
            end = (
                (self.fx(c[0]), self.fy((c[1] + c[3]) / 2))
                if horizontal
                else (self.fx((c[0] + c[2]) / 2), self.fy(c[1]))
            )
            self.fig.add_artist(
                FancyArrowPatch(
                    start,
                    end,
                    transform=self.fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=7,
                    color="#404040",
                    lw=1.0,
                )
            )
        return [min(q[0] for q in boxes), min(q[1] for q in boxes), max(q[2] for q in boxes), max(q[3] for q in boxes)]

    def venn(self, r) -> list[float]:
        rng = self.rng
        x0, t, x1, b = r
        inner = list(r)
        ax = self.fig.add_axes(self.frac(inner))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")
        k = rng.choice([2, 3])
        centers = [(0.38, 0.55), (0.62, 0.55), (0.5, 0.35)][:k]
        for (cx, cy), col in zip(centers, self.palette, strict=False):
            ax.add_patch(plt.Circle((cx, cy), 0.25, color=col, alpha=0.35, lw=0))
            ax.text(cx, cy + 0.1, self.short_label()[:6], ha="center", fontsize=self.fs * 0.8)
        return self.fit(ax, r, inner)

    def save(self, path: Path) -> None:
        self.fig.savefig(path, dpi=100)
        plt.close(self.fig)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def make_page(index: int, seed: int, out_dir: Path) -> dict:
    rng = random.Random(seed * 1_000_003 + index)
    page = Page(rng, rng.choice(ASPECTS))
    top = page.header() if rng.random() < 0.9 else 8.0
    margin = rng.uniform(8, 18)
    y = top
    if rng.random() < 0.6:  # lead paragraph across the page
        y = (
            page.text_block(
                (margin, y, page.w - margin, y + rng.uniform(0.08, 0.2) * page.h), bold_first=rng.random() < 0.3
            )
            + 4
        )
    ncols = rng.choice([1, 2, 2, 2, 3])
    gutter = rng.uniform(6, 14)
    colw = (page.w - 2 * margin - (ncols - 1) * gutter) / ncols
    for c in range(ncols):
        cx0 = margin + c * (colw + gutter)
        cy = y
        bottom = page.h - rng.uniform(14, 24)
        while bottom - cy > 50:
            hh = min(bottom - cy, rng.uniform(0.22, 0.55) * page.h)
            slot = (cx0, cy, cx0 + colw, cy + hh)
            what = rng.choices(["figure", "text", "panel", "empty"], weights=[52, 22, 18, 8])[0]
            if what == "figure":
                page.figure_slot(slot)
            elif what == "text":
                page.text_block(slot)
            elif what == "panel":
                page.text_panel(slot)
            cy += hh + rng.uniform(6, 14)
    page.footer()
    path = out_dir / f"synth_{seed}_{index:05d}.png"
    page.save(path)
    boxes = [
        [round(max(0.0, x0), 1), round(max(0.0, t), 1), round(min(page.w, x1), 1), round(min(page.h, b), 1)]
        for x0, t, x1, b in page.boxes
    ]
    boxes = [bx for bx in boxes if bx[2] - bx[0] > 8 and bx[3] - bx[1] > 8]
    return {"image": rel(path), "boxes": boxes, "ignore": [], "source": "synth", "doc_id": "synth", "page": index}


def _job(args: tuple[int, int, str]) -> dict:
    index, seed, out = args
    return make_page(index, seed, Path(out))


def generate(n: int, seed: int, out_dir: Path, font: str | None = None, workers: int = 2) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_file = DATA / "text_pool.json"
    sentences = json.loads(pool_file.read_text(encoding="utf-8")) if pool_file.exists() else []
    font_path = _font_path(font)
    jobs = [(i, seed, str(out_dir)) for i in range(n)]
    if workers <= 1:
        _init(font_path, sentences)
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(font_path, sentences)) as ex:
        return list(ex.map(_job, jobs, chunksize=8))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic white-paper pages with exact figure boxes.")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--val", type=int, default=150, help="extra pages (different seed) for validation")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=DATA / "synth")
    parser.add_argument("--font", type=str, default=None, help="a Japanese TTF/TTC font (auto-detected if omitted)")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    train = generate(args.n, args.seed, args.out, args.font, args.workers)
    write_manifest(DATA / "synth_train.jsonl", [r | {"source": "synth-train"} for r in train])
    if args.val:
        val = generate(args.val, args.seed + 1000, args.out, args.font, args.workers)
        write_manifest(DATA / "synth_val.jsonl", [r | {"source": "synth-val"} for r in val])
    n_boxes = sum(len(r["boxes"]) for r in train)
    print(f"{len(train)} train pages ({n_boxes} figures), {args.val} val pages → {args.out}")


if __name__ == "__main__":
    main()
