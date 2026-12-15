# tests/test_repeat_sensitivity.py
import numpy as np
import pandas as pd
import repeat_sensitivity as R
from config import OUT


def test_the_rows_are_the_nine_marked_in_repeat_check():
    rows = R.excluded_rows()
    assert len(rows) == 9 and len(set(rows)) == 9 and all(0 <= r < 390 for r in rows)


def test_leaving_rows_out_changes_only_their_folds_and_refits_nothing():
    P = R.predictions()
    a, b = R.fold_values(P, "LDA"), R.fold_values(P, "LDA", R.excluded_rows())
    fo = pd.read_csv(OUT / "folds.csv")
    touched = set(map(tuple, fo[fo["row"].isin(R.excluded_rows())][["split", "fold"]].values))
    same = [k for k in a.index if k not in touched]
    assert np.allclose(a.loc[same].values, b.loc[same].values)


def test_planned_values_reproduce_the_results_table():
    fm = pd.read_csv(OUT / "fold_metrics_pd_vs_dd.csv")
    t = R.table(drop=[])
    for m in ("LDA", "SVM_authors", "PD_only"):
        for c in ("balanced_accuracy", "auc"):
            v = t[(t["quantity"] == m) & (t["metric"] == c)].iloc[0]
            assert abs(v["planned"] - fm[fm["model"] == m][c].mean()) < 1e-9 and abs(v["difference"]) < 1e-12
