# src/repeat_sensitivity.py
"""Post hoc sensitivity check for possible repeated participants. The rows that docs/REPEAT_CHECK.md marks
"likely same person" or "unclear" (fixed and committed before this ran) are left out of the scoring of every test fold;
no model is refitted and no fold changes. For every model of the report's results table, and for H2, H3, T1 and T2,
the planned figure, the figure without those rows and the difference are written to out/tables/repeat_sensitivity.csv.
Usage: python src/repeat_sensitivity.py"""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from config import OUT
from analyze import corrected_t
from confusion import predictions

ROOT = pathlib.Path(__file__).resolve().parents[1]
TABLE3 = ["Majority", "LogReg_age_sex", "SVM_authors", "LogReg_all", "LogReg_M", "SVM_M", "RF_M", "MLP_M",
          "LDA", "QDA", "RDA", "RDA_all_directions", "PD_only"]
COMPARISONS = [("H2 (planned rule): RDA minus LDA", "RDA", "LDA", "balanced_accuracy"),
               ("H2 (every setting free, post hoc): RDA_free minus LDA", "RDA_free", "LDA", "balanced_accuracy"),
               ("H3: PD-only minus logistic regression on M directions", "PD_only", "LogReg_M", "auc"),
               ("T1: LDA_w_plus_T minus LDA_w", "LDA_w_plus_T", "LDA_w", "auc"),
               ("T2: LDA_w_plus_QC minus LDA_w", "LDA_w_plus_QC", "LDA_w", "auc")]
LIMITS = {"balanced_accuracy": 0.02, "auc": 0.02}


def excluded_rows(path=ROOT / "docs" / "REPEAT_CHECK.md"):
    """Rows of the table under 'Rows for the sensitivity check' whose verdict is likely same person or unclear."""
    text = path.read_text(encoding="utf-8").split("## Rows for the sensitivity check")[1]
    rows = [int(m.group(2)) for m in re.finditer(r"^\| (\d{3}) \| (\d+) \| (likely same person|unclear) \|", text, re.M)]
    assert rows, "no rows found in docs/REPEAT_CHECK.md"
    return sorted(rows)


def fold_values(P, model, drop=()):
    """Per fold: AUC and balanced accuracy of the model, with the given rows left out of the test fold."""
    d = P[(P["model"] == model) & ~P["row"].isin(list(drop))]
    out = []
    for (s, f), g in d.groupby(["split", "fold"]):
        y, p = g["y"].values.astype(int), g["pred"].values
        ba = np.nan if pd.isna(p).any() else 0.5 * (np.mean(p[y == 0] == 0) + np.mean(p[y == 1] == 1))
        out.append({"split": s, "fold": f, "auc": roc_auc_score(y, g["score"].values), "balanced_accuracy": ba})
    return pd.DataFrame(out).set_index(["split", "fold"])


def table(P=None, drop=None):
    P = predictions() if P is None else P
    drop = excluded_rows() if drop is None else drop
    rows = []
    for m in TABLE3:
        a, b = fold_values(P, m), fold_values(P, m, drop)
        assert len(a) == len(b) == 50
        for c in ("balanced_accuracy", "auc"):
            rows.append({"quantity": m, "metric": c, "planned": a[c].mean(), "without_rows": b[c].mean(),
                         "difference": b[c].mean() - a[c].mean()})
    for label, new, base, c in COMPARISONS:
        res = {}
        for key, dr in (("planned", ()), ("without_rows", drop)):
            d = (fold_values(P, new, dr)[c] - fold_values(P, base, dr)[c]).values
            res[key] = corrected_t(d) if np.ptp(d) > 0 else (float(d[0]), float(d[0]), float(d[0]))
        rows.append({"quantity": label, "metric": c, "planned": res["planned"][0], "without_rows": res["without_rows"][0],
                     "difference": res["without_rows"][0] - res["planned"][0], "planned_lo": res["planned"][1],
                     "planned_hi": res["planned"][2], "without_lo": res["without_rows"][1], "without_hi": res["without_rows"][2]})
    t = pd.DataFrame(rows)
    t["within_limit"] = t["difference"].abs() <= t["metric"].map(LIMITS)
    return t


if __name__ == "__main__":
    t = table()
    t.to_csv(OUT / "tables" / "repeat_sensitivity.csv", index=False)
    print("rows left out:", excluded_rows())
    print(t.round(4).to_string(index=False))
    big = t[~t["within_limit"]]
    print("every difference within 2 points of balanced accuracy and 0.02 AUC:" , big.empty)
    if not big.empty:
        print("LARGER THAN THE LIMIT (stop and review before writing):")
        print(big.to_string(index=False))
