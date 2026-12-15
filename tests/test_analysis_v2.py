import warnings
import numpy as np
import pandas as pd
import pytest
import analysis_v2 as A


@pytest.fixture(scope="module")
def P():
    return A.load_predictions()


@pytest.fixture(scope="module")
def fm(P):
    return A.fold_metrics(P[P["model"].isin(["LDA_w", "LDA_w_plus_Q", "LDA", "RDA"])])


def test_paired_test_reproduces_planned_questionnaire_gain(fm):
    t = A.paired_test(fm, "LDA_w_plus_Q", "LDA_w", "auc")
    assert (t["mean"], t["lo"], t["hi"]) == pytest.approx((0.055, 0.004, 0.107), abs=0.001)
    t = A.paired_test(fm, "LDA_w_plus_Q", "LDA_w", "balanced_accuracy", margin=0.03)
    assert (t["mean"], t["lo"], t["hi"]) == pytest.approx((0.044, -0.024, 0.112), abs=0.001)


def test_fold_metrics_match_planned_file(P):
    old = pd.read_csv(A.OUT / "fold_metrics_pd_vs_dd.csv").set_index(["split", "fold", "model"]).sort_index()
    new = A.fold_metrics(P[P["model"].isin(["LDA", "SVM_authors"])]).set_index(["split", "fold", "model"]).sort_index()
    for c in ["auc", "balanced_accuracy", "sensitivity_PD", "specificity_DD"]:
        assert np.allclose(new[c], old.loc[new.index, c], atol=1e-12)


def test_zero_difference_gives_p_one_without_warning():
    fm = pd.DataFrame([{"split": s, "fold": f, "model": m, "auc": 0.7 + 0.01 * f}
                       for s in range(10) for f in range(5) for m in ("a", "b")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = A.paired_test(fm, "a", "b")
    assert t["p"] == 1.0 and t["lo"] == 0 and t["hi"] == 0


def test_rda_minus_lda_planned_gives_finite_values_without_warning(P):
    fm = A.fold_metrics(P[P["model"].isin(["LDA", "RDA"])])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = A.paired_test(fm, "RDA", "LDA", "balanced_accuracy")
    assert np.isfinite(list(t.values())).all()


def test_holm():
    assert A.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    h = A.holm({"T1": 0.01, "T2": 0.04, "T3": np.nan})          # a test that was not completed still counts
    assert h["T1"] == pytest.approx(0.03) and h["T2"] == pytest.approx(0.08) and np.isnan(h["T3"])


def test_verdict():
    assert A.verdict(0.01, 0.03, 0.02) == "supported, smaller than the margin"
    assert A.verdict(0.01, 0.09, 0.02) == "supported"
    assert A.verdict(-0.02, 0.03, 0.4) == "against"
    assert A.verdict(-0.02, 0.06, 0.4) == "inconclusive"
    assert A.verdict(0.01, 0.09, 0.2) == "inconclusive"


def test_p_inside_margin():
    assert A.p_inside(0.0, 0.01) > 0.99
    assert A.p_inside(0.2, 0.01) < 0.01


def test_person_bootstrap_same_model_is_exactly_zero(P):
    for col in ("auc", "balanced_accuracy"):
        b = A.person_bootstrap(P, "LDA", "LDA", col, B=200)
        assert b["mean"] == 0 and b["lo"] == 0 and b["hi"] == 0


def test_person_bootstrap_point_estimate_equals_fold_mean(P, fm):
    for col in ("auc", "balanced_accuracy"):
        b = A.person_bootstrap(P, "LDA_w_plus_Q", "LDA_w", col, B=200)
        assert b["mean"] == pytest.approx(A.paired_test(fm, "LDA_w_plus_Q", "LDA_w", col)["mean"], abs=1e-12)
        assert b["lo"] < b["mean"] < b["hi"]


def test_resample_counts_are_stratified():
    y = np.r_[np.zeros(276, int), np.ones(114, int)]
    W = A._resample_counts(y, 50, 42)
    assert (W[:, y == 0].sum(1) == 276).all() and (W[:, y == 1].sum(1) == 114).all()


def synthetic_fm(models, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([{"split": s, "fold": f, "model": m, "auc": 0.75 + shift + rng.normal(0, 0.01), "balanced_accuracy": 0.7 + shift,
                          "sensitivity_PD": 0.8, "specificity_DD": 0.6} for s in range(10) for f in range(5) for m, shift in models.items()])


def test_tests_table_counts_three_tests_with_t3_outside_the_submission():
    t = A.tests_table(synthetic_fm({"LDA": 0, "LDA_w": 0, "LDA_w_plus_T": 0.05, "LDA_w_plus_QC": 0.0})).set_index(["test", "metric"])
    assert t.loc[("T3", "auc"), "verdict"].startswith("not part of this submission") and ("T3", "balanced_accuracy") not in t.index
    assert np.isnan(t.loc[("T3", "auc"), "p"]) and np.isnan(t.loc[("T3", "auc"), "p_holm"])
    assert t.loc[("T1", "auc"), "p_holm"] == pytest.approx(min(1, 3 * t.loc[("T1", "auc"), "p"]))      # three tests, not two
    assert t.loc[("T1", "auc"), "verdict"] == "supported" and t.loc[("T2", "auc"), "verdict"] == "against"
    assert t.loc[("T1", "balanced_accuracy"), "margin"] == 0.03 and t.loc[("T1", "auc"), "margin"] == 0.04


def test_ladder_keeps_the_plan_order_and_skips_models_that_were_not_run():
    lad = A.ladder_table(synthetic_fm({"LDA_w_plus_T": 0.02, "LDA": 0, "Scratch_net": 0.01, "LDA_w": 0, "Other": 0.3}))
    assert lad["model"].tolist() == ["LDA", "LDA_w", "Scratch_net", "LDA_w_plus_T"]
    assert lad.set_index("model").loc["LDA_w_plus_T", "role"] == "confirmatory (T1)" and (lad["folds"] == 50).all()


def test_no_pretrained_model_in_the_tests_or_the_ladder():
    names = {m for m, _, _ in A.LADDER} | {m for pair in A.TESTS.values() for m in pair}
    assert not names & {"FT_net", "FT_shuffled", "Frozen_ssl_LDA", "Frozen_inrtl_LDA", "RankAvg_LDA_FT"}
    assert A.HOLM_FAMILY == ("T1", "T2", "T3")
