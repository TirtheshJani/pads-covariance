# src/clinical_only.py
"""Exploratory check added after the follow-up results were known (not in PREREGISTRATION.md).
QC_only: the LDA of test T2 on the clinical block alone, without the movement directions.
LDA_w_plus_QC minus QC_only estimates what the movement data add once the clinical answers are known.
`train` fits and saves; `predict` only loads; `table` only reads predictions.
Usage: python src/clinical_only.py train ; python src/clinical_only.py predict ; python src/clinical_only.py table"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from config import OUT
from data import load
from models import RDA
from blocks import clinical_table, scale
from analysis_v2 import load_predictions, fold_metrics, paired_test
from extra_io import EXTRA, MODELS_X, append_extra
import v2io

NAME = "QC_only"


def path(b):
    return MODELS_X / f"clinical_only_split{b['split']}_fold{b['fold']}.joblib"


def fit_fold(C, y, tr, gamma):
    mu, sd = scale(C, tr)
    return {"clin_mean": mu, "clin_sd": sd, "lda": RDA(1.0, gamma).fit((C[tr] - mu) / sd, y[tr])}


def score_fold(fit, C, rows):
    Cz = (C[rows] - fit["clin_mean"]) / fit["clin_sd"]
    return fit["lda"].decision_function(Cz), fit["lda"].predict(Cz)


def train():
    _, y, meta = load("pd_vs_dd"); C, _ = clinical_table(meta); MODELS_X.mkdir(exist_ok=True)
    for b in v2io.bundles():
        tr = b["train_rows"]
        out = {"split": b["split"], "fold": b["fold"], "train_rows": tr, **fit_fold(C, y, tr, float(b["choices"]["gamma_lda"]))}
        joblib.dump(out, path(b), compress=3)
    print("trained", NAME, "for 50 folds")


def predict():
    _, y, meta = load("pd_vs_dd"); C, _ = clinical_table(meta); frames = []
    for b in v2io.bundles():
        te = v2io.test_rows(b, len(y)); fit = joblib.load(path(b))
        assert np.array_equal(fit["train_rows"], b["train_rows"])
        s, p = score_fold(fit, C, te)
        frames.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": NAME, "row": te, "id": meta["id"].values[te],
                                    "condition": meta["condition"].values[te], "y": y[te], "score": s, "pred": p}))
    append_extra(pd.concat(frames, ignore_index=True))
    print("predicted", NAME, "from", len(frames), "folds")


def table():
    P = pd.concat([load_predictions(), pd.read_csv(EXTRA, dtype={"id": str})], ignore_index=True)
    fm = fold_metrics(P[P["model"].isin(["LDA_w", "LDA_w_plus_QC", NAME])])
    rows = [{"new": a, "base": b, "metric": "auc", **paired_test(fm, a, b, "auc")}
            for a, b in [("LDA_w_plus_QC", NAME), (NAME, "LDA_w")]]
    means = fm.groupby("model")[["auc", "balanced_accuracy"]].mean().reset_index()
    out = pd.concat([pd.DataFrame(rows), means.rename(columns={"model": "new"}).assign(base="", metric="fold mean")], ignore_index=True)
    out.to_csv(OUT / "tables" / "v2_extra_clinical_only.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["train", "predict", "table"])
    {"train": train, "predict": predict, "table": table}[a.parse_args().step]()
