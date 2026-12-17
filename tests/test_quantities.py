import pytest

from app.quantities import matches, normalize, parse_quantities


def _one(text):
    (q,) = parse_quantities(text)
    return q.value, q.unit


@pytest.mark.parametrize(
    ("text", "value", "unit"),
    [
        ("単年度199億円", 1.99e10, "円"),
        ("1億2,495万人", 1.2495e8, "人"),
        ("１万７,１２９校", 17129, "校"),
        ("8.5兆円", 8.5e12, "円"),
        ("約6割", 60, "%"),
        ("30.5％", 30.5, "%"),
        ("十九件", 19, "件"),
        ("199 billion yen", 1.99e11, "円"),
        ("60 percent", 60, "%"),
        ("64か国", 64, "か国"),
    ],
)
def test_value_scale_and_unit(text, value, unit):
    assert _one(text) == (pytest.approx(value), unit)


def test_era_year_in_brackets_does_not_hide_the_unit():
    q = parse_quantities("2008（平成20）年をピークに")[0]
    assert (q.value, q.unit) == (2008, "年")


def test_identifiers_are_not_quantities():
    assert parse_quantities("COP15とG7とWeb3") == []


def test_approx_flag():
    assert parse_quantities("約8,700万人")[0].approx
    assert not parse_quantities("8,700万人")[0].approx


def test_units_must_agree_when_both_are_present():
    (a,), (b,) = parse_quantities("30%"), parse_quantities("30ポイント")
    assert not matches(a, b)


def test_bare_table_number_matches_the_mantissa_only_when_allowed():
    (answer,), (cell,) = parse_quantities("199億円"), parse_quantities("199")
    assert not matches(answer, cell)
    assert matches(answer, cell, loose_bare_source=True)


def test_normalize_converts_wari_and_bu():
    assert normalize("3割5分") == "35%"


def test_line_break_inside_a_quantity_is_joined():
    assert [(q.value, q.unit) for q in parse_quantities("単年度38\n億円、総額190億円")] == [
        (3.8e9, "円"),
        (1.9e10, "円"),
    ]


def test_table_cells_on_separate_lines_stay_separate():
    assert [q.value for q in parse_quantities("2008\n2022")] == [2008, 2022]
