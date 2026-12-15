"""Load the saved fold models and score the held-out people. Never trains anything.
Writes out/predictions_<task>.csv (one row per person, model and split) and
out/fold_metrics_<task>.csv (one row per model and outer fold).
Usage: python predict.py [--task pd_vs_dd|pd_vs_dd_shuffled|pd_vs_hc]"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (balanced_accuracy_score, roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from config import OUT
from data import load


def scores_and_preds(name, model, b, Xte, demo_te):
    """Math: PRML sections 1.5.1 and 1.5.4 (see docs/MATH_NOTES.md)"""
    Z = b["pca"].transform(b["scaler"].transform(Xte))
    ch = b["choices"]
    if name == "Majority":
        return np.zeros(len(Xte)), np.full(len(Xte), model)
    if name == "LogReg_age_sex":
        return model.decision_function(demo_te), model.predict(demo_te)
    if name in ("SVM_authors", "LogReg_all"):
        return model.decision_function(Xte), model.predict(Xte)
    M = {"LDA": ch["M_lda"], "RDA": ch["M_lda"], "QDA": ch["M_qda"], "RDA_all_directions": Z.shape[1],
         "PD_only": ch["M_pd"], "LogReg_M": ch["M_pd"], "SVM_M": ch["M_lda"], "RF_M": ch["M_lda"],
         "MLP_M": ch["M_lda"]}[name]
    Zm = Z[:, :M]
    if name in ("RF_M", "MLP_M"):
        return model.predict_proba(Zm)[:, 1], model.predict(Zm)
    return model.decision_function(Zm), model.predict(Zm)


def metrics(y, s, p):
    out = {"balanced_accuracy": balanced_accuracy_score(y, p),
           "auc": roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5,
           "sensitivity_PD": recall_score(y, p, pos_label=0, zero_division=0),
           "specificity_DD": recall_score(y, p, pos_label=1, zero_division=0),
           "precision_DD": precision_score(y, p, pos_label=1, zero_division=0),
           "f1_DD": f1_score(y, p, pos_label=1, zero_division=0)}
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out.update(tn=tn, fp=fp, fn=fn, tp=tp)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="pd_vs_dd"); a = ap.parse_args()
    base = a.task.replace("_shuffled", "")
    X, y, meta = load(base)
    if a.task.endswith("_shuffled"):
        y = np.load(OUT / "folds" / f"{a.task}_labels.npy")
    demo = np.c_[meta["age"].values, (meta["gender"].values == "male").astype(float)]
    preds, rows = [], []
    for path in sorted((OUT / "models" / a.task).glob("*.joblib")):
        b = joblib.load(path)
        te = np.setdiff1d(np.arange(len(y)), b["train_rows"])
        for name, model in b["models"].items():
            s, p = scores_and_preds(name, model, b, X[te], demo[te])
            rows.append({"split": b["split"], "fold": b["fold"], "model": name, "n_test": len(te), **metrics(y[te], s, p)})
            preds.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": name, "row": te,
                                       "id": meta["id"].values[te], "condition": meta["condition"].values[te],
                                       "y": y[te], "score": s, "pred": p}))
    pd.concat(preds).to_csv(OUT / f"predictions_{a.task}.csv", index=False)
    fm = pd.DataFrame(rows); fm.to_csv(OUT / f"fold_metrics_{a.task}.csv", index=False)
    print(fm.groupby("model")[["balanced_accuracy", "auc"]].mean().sort_values("balanced_accuracy").round(4).to_string())


if __name__ == "__main__":
    main()
