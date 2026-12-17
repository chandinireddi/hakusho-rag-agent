from eval.figure_eval import evaluate, iou, match, prf


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == 50 / 150
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_matching_is_one_to_one_and_ignore_regions_are_not_false_alarms():
    gts = [[0, 0, 100, 100]]
    preds = [[0, 0, 100, 100], [2, 2, 98, 98], [300, 300, 400, 400], [500, 500, 520, 520]]
    m = match(preds, gts, ignore=[[490, 490, 530, 530]], thr=0.5)
    assert (m["tp"], m["fn"]) == (1, 0)
    assert m["fp"] == 2  # the duplicate and the box at 300; the one inside the ignore region does not count


def test_prf():
    assert prf(3, 1, 1) == (0.75, 0.75, 0.75)
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_evaluation_runs_on_the_labelled_pages():
    r = evaluate(thresholds=(0.5,))
    assert r["pages"] == 25 and r["figures"] > 0
    assert 0.0 <= r[0.5]["precision"] <= 1.0 and 0.0 <= r[0.5]["recall"] <= 1.0
