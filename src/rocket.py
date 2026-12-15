"""Rung 1, MiniRocket_LR (PREREGISTRATION.md section 5, exploratory): a multivariate MiniRocket transform of each
person's (132, 976) array, fitted on the outer training people, then the LogReg_all recipe of train.fit_fold.
MiniRocket and logistic regression are CPU methods. This script runs in the second environment (aeon needs a numba
that does not support numpy 2.4; see requirements.txt).
`train` fits and saves to out/models_v2/; `predict` only loads and appends rows to out/predictions_v2.csv.
Usage: python rocket.py train [--shard i --nshards n] ; python rocket.py predict"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from aeon.transformations.collection.convolution_based import MiniRocket
from config import OUT, DATA, SEED
from data import load
import v2io

MODELS = OUT / "models_v2"


def series(meta):
    """(people, 132, 976) float32 in meta order."""
    return np.stack([np.fromfile(DATA / "movement" / f"{int(i):03d}_ml.bin", dtype=np.float32).reshape(-1, 976) for i in meta["id"]])


def fit(S, y):
    tf = MiniRocket(n_kernels=10000, random_state=42).fit(S)
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])
    clf = GridSearchCV(lr, {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1]}, scoring="balanced_accuracy",
                       cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(tf.transform(S), y)
    return {"transform": tf, "clf": clf}


def score(model, S):
    Z = model["transform"].transform(S)
    return model["clf"].decision_function(Z), model["clf"].predict(Z)


def path(b):
    return MODELS / f"rocket_split{b['split']}_fold{b['fold']}.joblib"


def train(a):
    X, y, meta = load("pd_vs_dd"); S = series(meta); MODELS.mkdir(exist_ok=True)
    for b in v2io.bundles(a.shard, a.nshards):
        if path(b).exists():
            continue
        tr = b["train_rows"]
        joblib.dump({"split": b["split"], "fold": b["fold"], "train_rows": tr, **fit(S[tr], y[tr])}, path(b), compress=3)
        print("done", path(b).name, flush=True)


def predict(a):
    X, y, meta = load("pd_vs_dd"); S = series(meta); frames = []
    for b in v2io.bundles():
        te = v2io.test_rows(b, len(y)); s, p = score(joblib.load(path(b)), S[te])
        frames.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": "MiniRocket_LR", "row": te, "id": meta["id"].values[te],
                                    "condition": meta["condition"].values[te], "y": y[te], "score": s, "pred": p}))
    v2io.append_predictions(pd.concat(frames, ignore_index=True))
    print("predicted MiniRocket_LR")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "predict"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    (train if a.stage == "train" else predict)(a)
