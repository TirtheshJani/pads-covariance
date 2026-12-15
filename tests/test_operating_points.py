# tests/test_operating_points.py
"""Tests for operating points from saved scores, checked on a hand-worked case."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import operating_points as op


def hand_case():
    """Ten people: six PD (y=0) and four DD (y=1); a higher score means more DD."""
    pd_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    dd_scores = [0.35, 0.55, 0.7, 0.9]
    y = np.array([0] * 6 + [1] * 4)
    s = np.array(pd_scores + dd_scores)
    return y, s


def test_needed_count_uses_integer_arithmetic():
    assert op.needed(80, 55) == 44          # integer arithmetic: no floating-point product can add one person
    assert op.needed(80, 6) == 5 and op.needed(90, 6) == 6 and op.needed(80, 4) == 4 and op.needed(90, 10) == 9


def test_hand_worked_dd_found_at_pd_passed():
    y, s = hand_case()
    # 80% of 6 PD -> at least 5 passed -> threshold 0.5; DD above 0.5: 0.55, 0.7, 0.9 -> 3 of 4
    assert op.dd_found_at_pd_passed(y, s, 80) == pytest.approx(0.75)
    # 90% of 6 PD -> all 6 passed -> threshold 0.6; DD above 0.6: 0.7, 0.9 -> 2 of 4
    assert op.dd_found_at_pd_passed(y, s, 90) == pytest.approx(0.50)


def test_hand_worked_pd_passed_at_dd_found():
    y, s = hand_case()
    # 80% and 90% of 4 DD -> all 4 found -> threshold 0.35; PD below 0.35: 0.1, 0.2, 0.3 -> 3 of 6
    assert op.pd_passed_at_dd_found(y, s, 80) == pytest.approx(0.5)
    assert op.pd_passed_at_dd_found(y, s, 90) == pytest.approx(0.5)


def test_targets_are_met_and_order_is_irrelevant():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(55, int), np.ones(23, int)]
    s = rng.normal(size=78) + y
    perm = rng.permutation(78)
    for pct in (80, 90):
        t = op.threshold_pd_passed(y, s, pct)
        assert (s[y == 0] <= t).mean() >= pct / 100
        assert op.dd_found_at_pd_passed(y, s, pct) == op.dd_found_at_pd_passed(y[perm], s[perm], pct)
        t2 = op.threshold_dd_found(y, s, pct)
        assert (s[y == 1] >= t2).mean() >= pct / 100


def test_table_shape_from_saved_predictions():
    rows = []
    rng = np.random.default_rng(1)
    for split in range(2):
        for fold in range(5):
            y = np.r_[np.zeros(8, int), np.ones(4, int)]
            for m in ("A", "B"):
                for i, (yy, ss) in enumerate(zip(y, rng.normal(size=12) + y)):
                    rows.append({"split": split, "fold": fold, "model": m, "row": i, "y": yy, "score": ss})
    tab = op.table(["A", "B"], P=pd.DataFrame(rows), path=None)
    assert len(tab) == 8 and set(tab["folds"]) == {10}
    assert tab["mean"].between(0, 1).all() and (tab["sd"] >= 0).all()
