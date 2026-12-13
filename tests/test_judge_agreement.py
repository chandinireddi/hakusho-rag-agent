import pytest

from eval.judge_agreement import agreement


def test_perfect_and_chance_agreement():
    assert agreement([(True, True), (False, False)])["kappa"] == 1.0
    m = agreement([(True, True), (True, False), (False, True), (False, False)])
    assert m["agreement"] == 0.5 and m["kappa"] == pytest.approx(0.0)
    assert (m["fp"], m["fn"]) == (1, 1)
