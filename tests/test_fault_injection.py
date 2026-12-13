from app.ingest import Chunk
from eval.fault_injection import CATEGORIES, build_samples, run

TEXT = (
    "学校図書館図書の整備に単年度199億円を措置している。"
    "日本の人口は2008年をピークに減少に転じている。"
    "単身世帯の割合は2020年に38.0%となっている。"
)


def test_every_category_is_built_from_real_sentences():
    samples = build_samples([Chunk("d:p1:c0", "d", "白書", "省", 1, TEXT)])
    assert set(samples) == set(CATEGORIES)
    for group in samples.values():
        assert len(group) == 1  # at most one per page and category
        assert group[0].correct != group[0].corrupted
        assert group[0].correct.endswith("[1]。")


def test_deployed_rules_beat_the_digit_baseline_without_false_alarms():
    samples = build_samples([Chunk("d:p1:c0", "d", "白書", "省", 1, TEXT)])
    result = run(samples)
    for cat in CATEGORIES:
        assert result["quantity+context"][cat]["caught"] == 1
        assert result["quantity+context"][cat]["false_alarms"] == 0
    assert result["digits"]["scale_unit"]["caught"] == 0 or "%" in samples["scale_unit"][0].correct


def test_runs_are_reproducible():
    chunk = Chunk("d:p1:c0", "d", "白書", "省", 1, TEXT)
    a, b = build_samples([chunk]), build_samples([chunk])
    assert [s.corrupted for g in a.values() for s in g] == [s.corrupted for g in b.values() for s in g]
