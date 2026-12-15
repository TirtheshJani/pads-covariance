# tests/test_analysis_s3.py
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
import analysis_s3 as S


def test_verdict_rule_of_section_6():
    assert S.t4_verdict(0.01, 0.08, 0.001) == "supported"
    assert S.t4_verdict(0.01, 0.08, 0.02) == "inconclusive"            # p above 0.0125: not supported
    assert S.t4_verdict(-0.03, 0.035, 0.5) == "against"
    assert S.t4_verdict(0.001, 0.03, 0.01) == "supported, smaller than the margin"
    assert S.t4_verdict(-0.02, 0.05, 0.4) == "inconclusive"
    assert S.ALPHA_T4 == 0.0125


def test_sentences_follow_section_9():
    row = {"mean": -0.01, "lo": -0.05, "hi": 0.03, "verdict": "against"}
    assert S.sentence(row).startswith("A network trained from scratch on the full raw signals, with its form chosen inside each training set, did not improve on LDA; a gain of 0.04 AUC is excluded")
    assert S.sentence({**row, "verdict": "inconclusive"}).startswith("The network neither improved on LDA nor excluded a gain of 0.04 AUC")
    assert S.sentence({**row, "mean": 0.05, "verdict": "supported"}).startswith("A network trained from scratch on the raw signals improved AUC over LDA by 0.050")


def test_rank_auc_equals_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80); s = np.round(rng.normal(size=80), 1)
    assert abs(S.auc_by_ranks(y, s) - roc_auc_score(y, s)) < 1e-12


def hand_fold(scores, preds, model="Deep_raw"):
    return pd.DataFrame({"split": 0, "fold": 0, "model": model, "row": range(6), "id": "x", "condition": "c",
                         "y": [0, 0, 0, 0, 1, 1], "score": scores, "pred": preds})


def test_fold_metrics_on_a_hand_made_fold():
    P = hand_fold([0.2, 0.3, 0.7, 0.1, 0.9, 0.4], [0, 0, 1, 0, 1, 0])
    r = S.fold_metrics(P, ["Deep_raw"]).iloc[0]
    assert r["sensitivity_PD"] == 0.75 and r["recall_DD"] == 0.5 and r["balanced_accuracy"] == 0.625
    assert r["precision_DD"] == 0.5 and r["f1_DD"] == 0.5 and r["auc"] == pytest.approx(7 / 8)


def test_second_check_catches_a_wrong_class():
    P = hand_fold([0.2, 0.3, 0.7, 0.1, 0.9, 0.4], [0, 0, 1, 0, 1, 0])
    fm = S.fold_metrics(P, ["Deep_raw"])
    S.second_check(P, fm, ["Deep_raw"])
    P2 = P.copy(); P2.loc[1, "pred"] = 1                                   # a class that disagrees with score > 0.5
    with pytest.raises(AssertionError):
        S.second_check(P2, S.fold_metrics(P2, ["Deep_raw"]), ["Deep_raw"])
