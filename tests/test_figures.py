from app.config import ROOT
from app.figures import FIGURE_LABEL, FigureReading, build_figure_chunks, figure_text
from app.ingest import FigureRegion

REGION = FigureRegion(
    "2023_gaiyo:p8:f0", "2023_gaiyo", 8, [34.0, 266.0, 760.0, 491.0], "WTO設立以来の紛争処理件数", False
)
CHART = FigureReading(
    is_chart=True,
    title="WTO設立以来の紛争処理件数",
    chart_type="棒グラフ",
    table_markdown="| 年 | 件数 |\n|---|---|\n| 2022 | 8 |",
    key_values=["2022年: 8件"],
)


def _settings(settings):
    return settings.model_copy(update={"documents_dir": ROOT / "documents"})


def test_figure_text_is_labelled_as_ai_read():
    text = figure_text(CHART)
    assert text.startswith(f"【{FIGURE_LABEL}】WTO") and "| 2022 | 8 |" in text and "2022年: 8件" in text


def test_charts_become_figure_chunks_and_readings_are_cached(settings):
    s = _settings(settings)
    calls = []

    def reader(png: bytes, caption: str) -> FigureReading:
        calls.append(caption)
        assert png.startswith(b"\x89PNG")  # the cropped region is sent as an image
        return CHART

    (chunk,) = build_figure_chunks([REGION], s, reader)
    assert (chunk.kind, chunk.chunk_id, chunk.page, chunk.boxes) == ("figure", REGION.figure_id, 8, [REGION.box])
    assert build_figure_chunks([REGION], s, reader=None)  # second run: from the cache, no model call
    assert len(calls) == 1


def test_photos_and_failures_are_skipped(settings):
    s = _settings(settings)
    photo = FigureReading(is_chart=False)
    assert build_figure_chunks([REGION], s, lambda png, cap: photo) == []

    def broken(png, cap):
        raise TimeoutError("vision model down")

    s2 = s.model_copy(update={"cache_dir": s.cache_dir / "other"})
    assert build_figure_chunks([REGION], s2, broken) == []  # start-up continues without the figure
