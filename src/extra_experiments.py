"""Checks decided in advance (D2, Section 5):
 (1) leave one DD condition out of training: PCA, M, gamma and the threshold are refitted
     without it, then we ask whether the held-out condition is still recognised as not-PD;
 (2) learning curves: train on 25/50/75% of each training set.
Uses the same outer folds as train.py. Writes out/loco_<...>.csv and out/learning_curve.csv."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from config import OUT, SEED
from data import load, balanced_weights
from models import RDA, PDOnlyGaussian
from train import inner_search, choose, embed

CONDS = ["Essential Tremor", "Atypical Parkinsonism", "Multiple Sclerosis", "Other Movement Disorders"]


def svm_fit(X, y, sex):
    svm = Pipeline([("scaler", StandardScaler()), ("clf", SVC())])
    return GridSearchCV(svm, {"clf__C": [0.1, 1.0, 10.0, 100.0], "clf__gamma": ["scale"]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        scoring="balanced_accuracy").fit(X, y, clf__sample_weight=balanced_weights(y, sex))


def fit_models(X, y, sex, tr):
    ch = choose(*inner_search(X[tr], y[tr]))
    sc, pca, Ztr, _ = embed(X[tr], [], len(tr) - 1)
    lda = RDA(1.0, ch["gamma_lda"]).fit(Ztr[:, :ch["M_lda"]], y[tr])
    rda = RDA(ch["lam_rda"], ch["gamma_lda"]).fit(Ztr[:, :ch["M_lda"]], y[tr])
    pdo = PDOnlyGaussian(ch["gamma_pd"], ch["threshold_pd"]).fit(Ztr[:, :ch["M_pd"]], y[tr])
    svm = svm_fit(X[tr], y[tr], sex[tr])
    def predict(Xte):
        Z = pca.transform(sc.transform(Xte))
        return {"LDA": (lda.decision_function(Z[:, :ch["M_lda"]]), lda.predict(Z[:, :ch["M_lda"]])),
                "RDA": (rda.decision_function(Z[:, :ch["M_lda"]]), rda.predict(Z[:, :ch["M_lda"]])),
                "PD_only": (pdo.decision_function(Z[:, :ch["M_pd"]]), pdo.predict(Z[:, :ch["M_pd"]])),
                "SVM_authors": (svm.decision_function(Xte), svm.predict(Xte))}
    return predict


def loco_job(X, y, sex, cond, tr, te, s, f, k):
    keep = tr[~((y[tr] == 1) & (cond[tr] == k))]          # remove condition k from training
    predict = fit_models(X, y, sex, keep)
    out = []
    held = te[cond[te] == k]; pdte = te[y[te] == 0]
    for name, (sc_, pr) in predict(X[np.r_[pdte, held]]).items():
        yy = np.r_[np.zeros(len(pdte)), np.ones(len(held))]
        out.append({"split": s, "fold": f, "held_out": k, "model": name, "n_held_test": len(held),
                    "held_called_DD": int(pr[len(pdte):].sum()),
                    "auc_PD_vs_held": roc_auc_score(yy, sc_) if len(held) else np.nan,
                    "PD_recall": float((pr[:len(pdte)] == 0).mean())})
    return out


def lc_job(X, y, sex, tr, te, s, f, frac):
    """Math: PRML section 3.2 (see docs/MATH_NOTES.md)"""
    sub, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=SEED + s * 10 + f)
    predict = fit_models(X, y, sex, np.sort(sub))
    return [{"split": s, "fold": f, "fraction": frac, "model": n,
             "balanced_accuracy": balanced_accuracy_score(y[te], p), "auc": roc_auc_score(y[te], sc_)}
            for n, (sc_, p) in predict(X[te]).items()]


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        for name in ("loco", "learning_curve"):
            parts = sorted(OUT.glob(f"{name}_shard*.csv"))
            pd.concat([pd.read_csv(p) for p in parts]).to_csv(OUT / f"{name}.csv", index=False)
            for p in parts:
                p.unlink()
        print("merged"); return
    X, y, meta = load("pd_vs_dd")
    sex = meta["gender"].values; cond = meta["condition"].values
    folds = pd.read_csv(OUT / "folds" / "pd_vs_dd_folds.csv")
    loco, lc, j = [], [], 0
    for (s, f), te in folds.groupby(["split", "fold"])["row"]:
        te = te.values; tr = np.setdiff1d(np.arange(len(y)), te)
        for k in CONDS:
            if j % a.nshards == a.shard:
                loco += loco_job(X, y, sex, cond, tr, te, s, f, k)
            j += 1
        for frac in (0.25, 0.5, 0.75):
            if j % a.nshards == a.shard:
                lc += lc_job(X, y, sex, tr, te, s, f, frac)
            j += 1
    suf = f"_shard{a.shard}" if a.nshards > 1 else ""
    pd.DataFrame(loco).to_csv(OUT / f"loco{suf}.csv", index=False)
    pd.DataFrame(lc).to_csv(OUT / f"learning_curve{suf}.csv", index=False)
    print("done", len(loco), len(lc))


if __name__ == "__main__":
    main()
