from app.ingest import chunk_page, clean_line, clean_text, split_text


def test_slug_and_cid_glyphs_are_removed():
    assert clean_line("厚労2023_概要版.indd 12 2023/07/13") == ""
    assert clean_line("値(cid:21)(cid:19)は") == "値は"
    assert clean_text("一行目\n\n(cid:3)\n二行目") == "一行目\n二行目"


def test_chunks_prefer_sentence_boundaries():
    text = "あ" * 300 + "。" + "い" * 300 + "。"
    pieces = split_text(text, size=500, overlap=100)
    assert pieces[0].endswith("。")


def test_each_chunk_keeps_the_boxes_of_its_lines():
    lines = [
        ("一行目の文章です。", [0, 0, 100, 10]),
        ("二行目の文章です。", [0, 12, 100, 22]),
        ("三行目。", [0, 24, 50, 34]),
    ]
    (text, boxes), *_ = chunk_page(lines, size=500, overlap=100)
    assert text.startswith("一行目") and text.endswith("三行目。")
    assert boxes == [[0, 0, 100, 10], [0, 12, 100, 22], [0, 24, 50, 34]]


def test_a_small_window_only_gets_its_own_lines():
    lines = [(f"{i}行目の文章です。" * 5, [0, i * 12, 100, i * 12 + 10]) for i in range(6)]
    chunks = chunk_page(lines, size=100, overlap=0)
    assert len(chunks) > 1
    assert chunks[0][1][0] == [0, 0, 100, 10]
    assert [0, 60, 100, 70] not in chunks[0][1]
