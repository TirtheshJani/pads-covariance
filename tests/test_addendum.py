# tests/test_addendum.py
import numpy as np
import pandas as pd
from analysis_v2 import fold_metrics, person_bootstrap, verdict
from addendum import (LEVEL_HOLM, se_of, t_interval, tail_probabilities, bootstrap_draws, percentile_interval,
                      verdict_chances, summary_table, sensitivity_table, check_against_saved, latex_rows, verdict_figure)


def made_up_predictions(shift_a=1.2, shift_b=0.8, n=100, n_dd=30, seed=0):
    """Two models, A and B, scored on the same 100 made-up people in 10 splits x 5 folds."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_dd, int), np.zeros(n - n_dd, int)]
    noise = rng.normal(size=n)
    rows = []
    for s in range(10):
        fold = np.empty(n, int)
        for c in (0, 1):
            idx = rng.permutation(np.where(y == c)[0]); fold[idx] = np.arange(len(idx)) % 5
        for model, shift in (("A", shift_a), ("B", shift_b)):
            score = shift * y + noise + rng.normal(scale=0.3, size=n)
            rows.append(pd.DataFrame({"split": s, "fold": fold, "model": model, "row": np.arange(n),
                                      "id": [f"{i:03d}" for i in range(n)], "condition": "x", "y": y,
                                      "score": score, "pred": (score > 0.5).astype(float)}))
    return pd.concat(rows, ignore_index=True)


def test_interval_at_95_matches_hand_value():
    lo, hi = t_interval(0.0, 0.01, 0.95)          # t(49, 0.975) = 2.0096
    assert abs(hi - 0.020096) < 1e-5 and abs(lo + hi) < 1e-12


def test_interval_at_holm_level_matches_hand_value():
    lo, hi = t_interval(0.0, 0.01, LEVEL_HOLM)    # t(49, 1 - 0.05/6) = 2.4790
    assert abs(hi - 0.024790) < 1e-5


def test_se_of_inverts_the_95_interval():
    assert abs(se_of(0.06, 0.06 + 2.0095752 * 0.0268) - 0.0268) < 1e-7


def test_tail_probabilities_at_the_two_reference_points():
    assert abs(tail_probabilities(0.0, 0.02, 0.04)[0] - 0.5) < 1e-12      # mean 0: half the mass above 0
    assert abs(tail_probabilities(0.04, 0.02, 0.04)[1] - 0.5) < 1e-12     # mean = margin: half above the margin


def test_bootstrap_draws_reproduce_the_preregistered_bootstrap():
    P = made_up_predictions()
    for col in ("auc", "balanced_accuracy"):
        old = person_bootstrap(P, "A", "B", col, B=300, seed=42)
        observed, draws = bootstrap_draws(P, "A", "B", col, B=300, seed=42)
        lo, hi = percentile_interval(draws, 0.95)
        assert len(draws) == 300
        assert abs(observed - old["mean"]) < 1e-12 and abs(lo - old["lo"]) < 1e-12 and abs(hi - old["hi"]) < 1e-12


def test_wider_level_gives_wider_bootstrap_interval():
    _, draws = bootstrap_draws(made_up_predictions(), "A", "B", "auc", B=300, seed=42)
    lo95, hi95 = percentile_interval(draws, 0.95); lo_h, hi_h = percentile_interval(draws, LEVEL_HOLM)
    assert lo_h <= lo95 and hi_h >= hi95


def test_verdict_chances_match_hand_values():
    se = 0.0267817                                 # the standard error of T2
    at0, at4 = verdict_chances(se, 0.0), verdict_chances(se, 0.04)
    assert abs(at0["supported"] - 0.05 / 6) < 1e-9     # true gain 0: one tail of the first Holm step
    assert abs(at0["against"] - 0.304) < 2e-3
    assert abs(at4["supported"] - 0.165) < 2e-3 and abs(at4["against"] - 0.025) < 2e-3
    assert abs(sum(at4.values()) - 1) < 1e-12


def test_verdict_chances_never_negative_when_the_two_regions_meet():
    c = verdict_chances(0.00858, 0.0)              # the standard error of T1: "against" and "supported" regions touch
    assert c["inconclusive"] >= 0 and abs(sum(c.values()) - 1) < 1e-9


def test_summary_table_keeps_the_preregistered_verdict_and_adds_the_summaries(tmp_path):
    P = made_up_predictions(); fm = fold_metrics(P)
    tab = summary_table(fm, P, tests={"X": ("A", "B")})
    auc = tab[tab["metric"] == "auc"].iloc[0]; ba = tab[tab["metric"] == "balanced_accuracy"].iloc[0]
    assert auc["verdict"] == verdict(auc["lo95"], auc["hi95"], auc["p_holm"])
    assert auc["lo_holm"] < auc["lo95"] < auc["mean"] < auc["hi95"] < auc["hi_holm"]
    assert pd.isna(ba["verdict"])                  # the secondary metric carries no verdict
    assert {"verdict_margin_0.03", "verdict_margin_0.05", "boot_lo_holm", "p_gt_zero", "p_gt_margin"} <= set(tab.columns)
    sens = sensitivity_table(tab)
    assert len(sens) == 6 and np.allclose(sens[["supported", "against", "inconclusive"]].sum(axis=1), 1)


def test_check_against_saved_stops_on_a_changed_number(tmp_path):
    P = made_up_predictions(); tab = summary_table(fold_metrics(P), P, tests={"X": ("A", "B")})
    old = tab.rename(columns={"lo95": "lo", "hi95": "hi"})[["test", "metric", "mean", "lo", "hi", "p"]]
    boot = tab.rename(columns={"boot_lo95": "boot_lo", "boot_hi95": "boot_hi"})[["new", "base", "metric", "boot_lo", "boot_hi"]]
    old.to_csv(tmp_path / "v2_tests.csv", index=False); boot.to_csv(tmp_path / "v2_person_bootstrap.csv", index=False)
    check_against_saved(tab, tables=tmp_path)      # identical numbers pass
    boot.assign(boot_lo=boot["boot_lo"] + 1e-6).to_csv(tmp_path / "v2_person_bootstrap.csv", index=False)
    try:
        check_against_saved(tab, tables=tmp_path)
    except AssertionError as e:
        assert "person bootstrap differs" in str(e)
    else:
        raise AssertionError("a changed bootstrap value was not caught")


def test_latex_rows_give_one_complete_row_per_test():
    P = made_up_predictions(); fm = fold_metrics(P)
    tab = pd.concat([summary_table(fm, P, tests={t: ("A", "B")}) for t in ("T1", "T2", "T3")])
    lines = latex_rows(tab).strip().split("\n")
    assert [line.split(" & ")[0] for line in lines] == ["T1", "T2", "T3"]
    assert all(line.count(" to ") == 4 and line.count(" & ") == 7 and line.endswith("\\tabularnewline") for line in lines)


def test_verdict_figure_is_written(tmp_path):
    P = made_up_predictions(); fm = fold_metrics(P)
    tab = pd.concat([summary_table(fm, P, tests={t: ("A", "B")}) for t in ("T1", "T2", "T3")])
    pd.DataFrame({"quantity": ["main.R", "main.ci95_R"], "value": ["1.14", "[0.84, 1.51]"]}).to_csv(tmp_path / "h1_results.csv", index=False)
    pd.DataFrame({"quantity": ["H3_PDonly_minus_LogReg_AUC.mean", "H3_PDonly_minus_LogReg_AUC.ci95"],
                  "value": ["-0.100", "[-0.180, -0.020]"]}).to_csv(tmp_path / "hypotheses_H2_H3.csv", index=False)
    pd.DataFrame({"new": ["RDA_free"], "base": ["LDA"], "metric": ["balanced_accuracy"], "fold_mean": [-0.007],
                  "fold_lo": [-0.040], "fold_hi": [0.027]}).to_csv(tmp_path / "v2_person_bootstrap.csv", index=False)
    verdict_figure(tab, tables=tmp_path, figures=tmp_path)
    assert (tmp_path / "fig_verdicts.pdf").stat().st_size > 1000 and (tmp_path / "fig_verdicts.png").exists()
