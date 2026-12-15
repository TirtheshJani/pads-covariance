# tests/test_confusion.py
import numpy as np
import pandas as pd
import pytest
import confusion as C
from config import OUT


def hand():
    # 6 people in one repeat: PD rows 0-3, DD rows 4-5; predictions 0 0 1 0 | 1 0
    return pd.DataFrame({"split": 0, "fold": [0, 0, 0, 1, 1, 1], "model": "M", "row": range(6), "id": "x", "condition": "c",
                         "y": [0, 0, 0, 0, 1, 1], "score": 0.0, "pred": [0, 0, 1, 0, 1, 0]})


def test_hand_made_case():
    cm = C.by_repeat(hand(), "M")
    assert cm[["tn", "fp", "fn", "tp"]].values.tolist() == [[3, 1, 1, 1]]
    s = C.summary(cm).set_index("true_class")
    assert s.loc["PD", "pred_PD_mean"] == 3 and s.loc["DD", "pred_DD_mean"] == 1 and s.loc["DD", "pooled_recall"] == 0.5


def test_a_person_scored_twice_is_refused():
    P = hand(); P.loc[5, "row"] = 4
    with pytest.raises(AssertionError):
        C.by_repeat(P, "M")


@pytest.mark.parametrize("model", C.DEFAULT)
def test_every_repeat_holds_all_390_people_and_matches_the_results_table(model):
    P = C.predictions()
    cm = C.by_repeat(P, model)
    assert len(cm) == 10 and (cm[["tn", "fp", "fn", "tp"]].sum(1) == 390).all()
    assert ((cm["tn"] + cm["fp"]) == 276).all() and ((cm["fn"] + cm["tp"]) == 114).all()
    fm = pd.read_csv(OUT / "fold_metrics_pd_vs_dd.csv")
    fm = fm[fm["model"] == model]
    s = C.summary(cm).set_index("true_class")["pooled_recall"]
    print(model, "pooled PD recall", round(100 * s["PD"], 2), "table", round(100 * fm["sensitivity_PD"].mean(), 2),
          "pooled DD recall", round(100 * s["DD"], 2), "table", round(100 * fm["specificity_DD"].mean(), 2))
    assert abs(s["PD"] - fm["sensitivity_PD"].mean()) < 0.01 and abs(s["DD"] - fm["specificity_DD"].mean()) < 0.01
