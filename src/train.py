"""Train every model inside nested cross-validation and save the fitted models.
Outer loop: 10 splits x 5 folds (split 0 = the dataset authors' folds). Inner loop: 5 folds
inside each training set choose M, gamma, lambda, the PD-only threshold and the baselines'
settings. Nothing here makes test-set predictions; predict.py does that from the saved models.
Usage: python train.py [--shuffle-labels] [--task pd_vs_dd|pd_vs_hc] [--splits N]"""
import sys, pathlib, argparse, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from config import OUT, SEED, N_SPLITS, N_FOLDS, M_GRID, GAMMA_GRID, LAMBDA_GRID
from data import load, balanced_weights
from models import DualPCA, RDA, PDOnlyGaussian

C_GRID = [0.01, 0.1, 1.0, 10.0]


def make_folds(y, n_splits):
    rows = []
    authors = RepeatedStratifiedKFold(n_repeats=1, n_splits=N_FOLDS, random_state=SEED)
    for f, (_, te) in enumerate(authors.split(np.zeros(len(y)), y)):
        rows += [(0, f, i) for i in te]
    for s in range(1, n_splits):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + s)
        for f, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            rows += [(s, f, i) for i in te]
    return pd.DataFrame(rows, columns=["split", "fold", "row"])


def embed(Xtr, Xte_list, n_comp):
    sc = StandardScaler().fit(Xtr)
    pca = DualPCA(n_comp).fit(sc.transform(Xtr))
    return sc, pca, pca.transform(sc.transform(Xtr)), [pca.transform(sc.transform(X)) for X in Xte_list]


def inner_search(X, y):
    """Return the inner-CV scores needed to choose every setting.
    Math: PRML section 1.3 (see docs/MATH_NOTES.md)"""
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    ba = {}          # (M, gamma, lam) -> list of BA over inner folds   (M may be "all")
    auc_pd = {}      # (M, gamma) -> list of AUC of the PD-only model
    pd_scores = {}   # (M, gamma) -> list of (scores, labels) for the threshold
    auc_lr = {}      # (M, C) -> list of AUC of logistic regression on the same directions
    for tr, va in skf.split(X, y):
        _, pca, Ztr, (Zva,) = embed(X[tr], [X[va]], len(tr) - 1)
        Mall = Ztr.shape[1]
        for M in M_GRID + ["all"]:
            m = Mall if M == "all" else M
            for g in GAMMA_GRID:
                for lam in LAMBDA_GRID:
                    p = RDA(lam, g).fit(Ztr[:, :m], y[tr]).predict(Zva[:, :m])
                    ba.setdefault((M, g, lam), []).append(balanced_accuracy_score(y[va], p))
                if M == "all":
                    continue
                pdm = PDOnlyGaussian(g).fit(Ztr[:, :m], y[tr])
                s = pdm.decision_function(Zva[:, :m])
                auc_pd.setdefault((M, g), []).append(roc_auc_score(y[va], s))
                pd_scores.setdefault((M, g), []).append((s, y[va]))
            if M == "all":
                continue
            for C in C_GRID:
                lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Ztr[:, :M], y[tr])
                auc_lr.setdefault((M, C), []).append(roc_auc_score(y[va], lr.decision_function(Zva[:, :M])))
    return ba, auc_pd, pd_scores, auc_lr


def choose(ba, auc_pd, pd_scores, auc_lr):
    mean = {k: np.mean(v) for k, v in ba.items()}
    # LDA arm: lambda = 1, choose M then gamma (jointly, by inner BA)
    M_l, g_l = max(((M, g) for M in M_GRID for g in GAMMA_GRID), key=lambda k: mean[(k[0], k[1], 1.0)])
    # RDA arm: same M and gamma, then lambda; keep LDA unless better by more than one SE
    best_lam = max(LAMBDA_GRID, key=lambda l: mean[(M_l, g_l, l)])
    diff = np.array(ba[(M_l, g_l, best_lam)]) - np.array(ba[(M_l, g_l, 1.0)])
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
    lam_r = best_lam if diff.mean() > se else 1.0
    # QDA (descriptive): lambda = 0, own M and gamma
    M_q, g_q = max(((M, g) for M in M_GRID for g in GAMMA_GRID), key=lambda k: mean[(k[0], k[1], 0.0)])
    # RDA on all directions (no truncation), gamma and lambda free
    g_a, l_a = max(((g, l) for g in GAMMA_GRID for l in LAMBDA_GRID), key=lambda k: mean[("all", k[0], k[1])])
    # PD-only model: M, gamma by inner AUC; threshold maximises inner BA on pooled scores
    M_p, g_p = max(auc_pd, key=lambda k: np.mean(auc_pd[k]))
    s = np.concatenate([a for a, _ in pd_scores[(M_p, g_p)]]); yy = np.concatenate([b for _, b in pd_scores[(M_p, g_p)]])
    cands = np.quantile(s, np.linspace(0.05, 0.95, 91))
    thr = max(cands, key=lambda t: balanced_accuracy_score(yy, (s > t).astype(int)))
    C_lr = max(C_GRID, key=lambda C: np.mean(auc_lr[(M_p, C)]))
    return dict(M_lda=M_l, gamma_lda=g_l, lam_rda=lam_r, lam_best_raw=best_lam, se_rule=float(se),
                M_qda=M_q, gamma_qda=g_q, gamma_all=g_a, lam_all=l_a, M_pd=M_p, gamma_pd=g_p,
                threshold_pd=float(thr), C_lr=C_lr,
                inner_ba_lda=float(mean[(M_l, g_l, 1.0)]), inner_ba_rda=float(mean[(M_l, g_l, lam_r)]))


def fit_fold(X, y, sex, meta, tr, split, fold, task):
    """Math: PRML sections 1.3, 4.3.2 (logistic regression) and 7.1, 7.1.1 (SVM) (see docs/MATH_NOTES.md)"""
    t0 = time.time()
    ch = choose(*inner_search(X[tr], y[tr]))
    sc, pca, Ztr, _ = embed(X[tr], [], len(tr) - 1)
    m = {}
    m["LDA"] = RDA(1.0, ch["gamma_lda"]).fit(Ztr[:, :ch["M_lda"]], y[tr])
    m["RDA"] = RDA(ch["lam_rda"], ch["gamma_lda"]).fit(Ztr[:, :ch["M_lda"]], y[tr])
    m["QDA"] = RDA(0.0, ch["gamma_qda"]).fit(Ztr[:, :ch["M_qda"]], y[tr])
    m["RDA_all_directions"] = RDA(ch["lam_all"], ch["gamma_all"]).fit(Ztr, y[tr])
    m["PD_only"] = PDOnlyGaussian(ch["gamma_pd"], ch["threshold_pd"]).fit(Ztr[:, :ch["M_pd"]], y[tr])
    m["LogReg_M"] = LogisticRegression(C=ch["C_lr"], class_weight="balanced", max_iter=2000).fit(Ztr[:, :ch["M_pd"]], y[tr])
    Ml = ch["M_lda"]
    m["SVM_M"] = GridSearchCV(SVC(class_weight="balanced"), {"C": [0.1, 1, 10, 100]}, scoring="balanced_accuracy",
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(Ztr[:, :Ml], y[tr])
    m["RF_M"] = RandomForestClassifier(500, class_weight="balanced", random_state=SEED, n_jobs=1).fit(Ztr[:, :Ml], y[tr])
    m["MLP_M"] = MLPClassifier((50,), alpha=1e-2, max_iter=2000, random_state=SEED).fit(
        np.r_[Ztr[:, :Ml], Ztr[y[tr] == 1, :Ml].repeat(1, 0)], np.r_[y[tr], y[tr][y[tr] == 1]])  # DD oversampled x2
    # baselines on all 4,092 features
    w = balanced_weights(y[tr], sex[tr])
    svm = Pipeline([("scaler", StandardScaler()), ("clf", SVC())])
    m["SVM_authors"] = GridSearchCV(svm, {"clf__C": [0.1, 1.0, 10.0, 100.0], "clf__gamma": ["scale"]},
                                    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                    scoring="balanced_accuracy").fit(X[tr], y[tr], clf__sample_weight=w)
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])
    m["LogReg_all"] = GridSearchCV(lr, {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1]}, scoring="balanced_accuracy",
                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(X[tr], y[tr])
    demo = np.c_[meta["age"].values, (meta["gender"].values == "male").astype(float)]
    m["LogReg_age_sex"] = Pipeline([("scaler", StandardScaler()),
                                    ("clf", LogisticRegression(class_weight="balanced"))]).fit(demo[tr], y[tr])
    m["Majority"] = int(np.bincount(y[tr]).argmax())
    pca.components_ = pca.components_.astype(np.float32)
    bundle = {"scaler": sc, "pca": pca, "models": m, "choices": ch, "train_rows": tr, "split": split, "fold": fold}
    path = OUT / "models" / task / f"split{split}_fold{fold}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return {"split": split, "fold": fold, **ch, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pd_vs_dd")
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    X, y, meta = load(a.task)
    task = a.task
    if a.shuffle_labels:
        y = np.random.default_rng(SEED).permutation(y); task = a.task + "_shuffled"
    sex = meta["gender"].values
    if a.merge:
        parts = sorted(OUT.glob(f"choices_{task}_shard*.csv"))
        pd.concat([pd.read_csv(p) for p in parts]).sort_values(["split", "fold"]).to_csv(OUT / f"choices_{task}.csv", index=False)
        for p in parts:
            p.unlink()
        print("merged", len(parts), "shards"); return
    folds = make_folds(y, a.splits)
    (OUT / "folds").mkdir(exist_ok=True)
    folds.assign(id=meta["id"].values[folds["row"]]).to_csv(OUT / "folds" / f"{task}_folds.csv", index=False)
    if a.shuffle_labels:
        np.save(OUT / "folds" / f"{task}_labels.npy", y)
    rows = []
    for j, ((s, f), te) in enumerate(folds.groupby(["split", "fold"])["row"]):
        if j % a.nshards != a.shard:
            continue
        tr = np.setdiff1d(np.arange(len(y)), te.values)
        rows.append(fit_fold(X, y, sex, meta, tr, s, f, task))
    name = f"choices_{task}_shard{a.shard}.csv" if a.nshards > 1 else f"choices_{task}.csv"
    pd.DataFrame(rows).to_csv(OUT / name, index=False)
    print("trained", len(rows), "folds for", task)


if __name__ == "__main__":
    main()
