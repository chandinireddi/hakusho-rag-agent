import pytest

from app.grounding import alignment, check_context, check_digits, check_quantities, extract_numbers
from app.ingest import Chunk

SOURCE = "日本の人口は2008年をピークに減少に転じた。単身世帯の割合は2020年に38.0%となった。"


def _ctx(*texts, kind="text"):
    return [Chunk(f"d:p1:c{i}", "d", "白書", "省", 1, t, kind) for i, t in enumerate(texts)]


def test_number_formats_are_normalised():
    assert extract_numbers("１万７,１２９教室、20.0%、2023年") == {"1", "7129", "20", "2023"}


def test_matching_numbers_pass_all_checks():
    ctx = _ctx("学校図書館図書の整備に単年度199億円を措置。")
    answer = "単年度199億円です[1]。"
    assert check_digits(answer, ctx, [1]) == check_quantities(answer, ctx, [1]) == check_context(answer, ctx, [1]) == []


@pytest.mark.parametrize("wrong", ["197億円", "199万円", "1990億円", "199兆円"])
def test_quantity_check_catches_digit_and_scale_errors(wrong):
    ctx = _ctx("学校図書館図書の整備に単年度199億円を措置。")
    assert check_quantities(f"単年度{wrong}です[1]。", ctx, [1])


def test_digit_only_baseline_misses_a_scale_error():
    ctx = _ctx("学校図書館図書の整備に単年度199億円を措置。")
    assert check_digits("単年度199万円です[1]。", ctx, [1]) == []  # the reason the quantity check exists
    assert check_quantities("単年度199万円です[1]。", ctx, [1])


def test_english_answer_with_the_right_scale_passes():
    ctx = _ctx("学校図書館図書の整備に単年度199億円を措置。")
    assert check_quantities("The annual budget is 19.9 billion yen [1].", ctx, [1]) == []
    assert check_quantities("The annual budget is 199 billion yen [1].", ctx, [1])


def test_approximate_answer_may_round():
    ctx = _ctx("総人口は約1億2,495万人（2022年）。")
    assert check_quantities("総人口は約1億2,500万人です[1]。", ctx, [1]) == []
    assert check_quantities("総人口は1億2,500万人です[1]。", ctx, [1])  # without 約 it must be exact


def test_context_check_catches_a_number_from_another_sentence():
    ctx = _ctx(SOURCE)
    answer = "日本の人口は2020年をピークに減少に転じました[1]。"
    assert check_quantities(answer, ctx, [1]) == []  # 2020年 is in the passage
    issues = check_context(answer, ctx, [1])
    assert len(issues) == 1 and "2020年" in issues[0]


def test_context_check_passes_the_right_sentence_and_skips_loose_paraphrases():
    ctx = _ctx(SOURCE)
    assert check_context("日本の人口は2008年をピークに減少しました[1]。", ctx, [1]) == []
    assert check_context("Population peaked in 2020 [1].", ctx, [1]) == []  # English: no alignment, skipped


def test_alignment_prefers_the_matching_sentence():
    a = "日本の人口は2020年をピークに減少"
    assert alignment(a, "日本の人口は2008年をピークに減少に転じた。") > alignment(a, "単身世帯の割合は2020年に38.0%")


def test_number_without_citation_is_flagged():
    issues = check_quantities("人口は2008年にピークを迎えました。", _ctx("2008年"), cited_ids=[])
    assert issues and issues[0].startswith("出典のない数値")


def test_citation_points_to_the_renumbered_passage():
    ctx = _ctx("COP15はモントリオール。", "人口は2008年がピーク。")
    assert check_quantities("2008年がピークです[1]。", ctx, cited_ids=[2]) == []


def test_list_markers_are_not_treated_as_numbers():
    assert check_digits("1. モントリオールで開催[1]。", _ctx("モントリオール"), cited_ids=[1]) == []


def test_figure_tables_keep_units_in_the_header():
    table = "【図表（AI読み取り）】予算\n| 年度 | 予算（億円） |\n|---|---|\n| 2023 | 199 |"
    ctx = _ctx(table, kind="figure")
    assert check_quantities("図表によると2023年度は199億円です[1]。", ctx, [1]) == []
    assert check_context("図表によると2023年度は199億円です[1]。", ctx, [1]) == []


def test_citation_after_the_full_stop_counts_for_that_sentence():
    ctx = _ctx("2022年10月に国民運動を開始。")
    answer = "国民運動は2022年10月に開始されました。[1]"
    assert check_quantities(answer, ctx, [1]) == []
    assert check_digits(answer, ctx, [1]) == []
