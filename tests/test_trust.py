import numpy as np
import pandas as pd
import pytest
import trust


def synthetic(score_of, n_fold=400, seed=0):
    """10 splits x 5 folds of people with 30% DD; score_of(y, rng) gives the scores."""
    rng = np.random.default_rng(seed); rows = []
    for s in range(10):
        for f in range(5):
            y = (rng.random(n_fold) < 0.3).astype(int); sc = score_of(y, rng)
            rows.append(pd.DataFrame({"split": s, "fold": f, "model": "m", "row": f * n_fold + np.arange(n_fold), "id": "x",
                                      "condition": np.where(y == 1, "Essential Tremor", "Parkinson's"), "y": y,
                                      "score": sc, "pred": (sc > 0).astype(int)}))
    return pd.concat(rows, ignore_index=True)


def test_perfect_separation_has_no_error_at_any_coverage():
    P = synthetic(lambda y, rng: (2 * y - 1) * rng.uniform(0.1, 3, len(y)))
    t = trust.coverage_table(P, "m", {"m": 0.0})
    assert (t["error_mean"] == 0).all() and (t["ba_mean"] == 1).all()


def test_random_scores_do_not_improve_with_coverage():
    P = synthetic(lambda y, rng: rng.normal(size=len(y)))
    t = trust.coverage_table(P, "m", {"m": 0.0}).set_index("coverage")
    assert (t["error_mean"] > t.loc[1.0, "error_mean"] - 0.03).all()


def test_informative_scores_improve_with_coverage():
    P = synthetic(lambda y, rng: (2 * y - 1) * 0.8 + rng.normal(size=len(y)))
    t = trust.coverage_table(P, "m", {"m": 0.0}).set_index("coverage")
    assert t.loc[0.2, "error_mean"] < t.loc[1.0, "error_mean"] - 0.05


def test_full_coverage_equals_pooled_balanced_accuracy():
    P = synthetic(lambda y, rng: (2 * y - 1) * 0.8 + rng.normal(size=len(y)), n_fold=78)
    t = trust.coverage_table(P, "m", {"m": 0.0}).set_index("coverage")
    ba = [(g[g.y == 0].pred.eq(0).mean() + g[g.y == 1].pred.eq(1).mean()) / 2 for _, g in P.groupby("split")]
    assert t.loc[1.0, "ba_mean"] == pytest.approx(np.mean(ba), abs=1e-12)
    assert t.loc[1.0, "people_kept_per_split"] == 390


def test_threshold_is_checked_on_the_file():
    P = synthetic(lambda y, rng: rng.normal(size=len(y)))
    assert trust.threshold(P, "m") == 0.0
    Q = P.assign(score=1 / (1 + np.exp(-P["score"]))); Q["pred"] = (Q["score"] > 0.5).astype(int)
    assert trust.threshold(Q, "m") == 0.5
    with pytest.raises(ValueError):
        trust.threshold(P.assign(pred=1 - P["pred"]), "m")


def test_calibrated_scores_have_small_ece():
    def logit_scores(y, rng):                       # scores are the true log-odds of y
        return np.where(y == 1, rng.normal(1.0, np.sqrt(2.0), len(y)), rng.normal(-1.0, np.sqrt(2.0), len(y))) + np.log(0.3 / 0.7)
    P = synthetic(logit_scores)
    assert trust.calibration(P, "m")["ece_mean"] < 0.03
    assert trust.calibration(P.assign(score=P["score"] + 2), "m")["ece_mean"] > 0.1
