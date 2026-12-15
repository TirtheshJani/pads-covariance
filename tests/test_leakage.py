# tests/test_leakage.py
"""Leakage checks: nothing about the held-out people reaches a fitted fold, prediction never
estimates anything, and the float32 storage of the PCA directions does not change a class."""
import sys, pathlib, ast
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import joblib
import pytest
import train
from config import OUT


def _synthetic(seed=0, n=60, p=80):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(40, int), np.ones(20, int)]
    X = rng.normal(size=(n, p)) + 0.4 * y[:, None] * rng.normal(size=p)
    meta = pd.DataFrame({"age": rng.integers(40, 80, n).astype(float), "gender": rng.choice(["male", "female"], n)})
    return X, y, meta


def _fitted(obj):
    """Fitted state of a model (scikit-learn convention: attributes ending in an underscore). Nested estimators are
    compared by their own fitted state; the trees of a forest by their split features, thresholds and leaf values."""
    if hasattr(obj, "best_estimator_"):
        return _fitted(obj.best_estimator_) | {"best_params_": obj.best_params_}
    if hasattr(obj, "steps"):
        out = {}
        for name, step in obj.steps:
            out |= {f"{name}.{k}": v for k, v in _fitted(step).items()}
        return out
    out = {}
    for k, v in vars(obj).items():
        if not k.endswith("_") or k.startswith("_"):
            continue
        if k == "estimators_":
            out["trees"] = [(e.tree_.feature, e.tree_.threshold, e.tree_.value) for e in v]
        elif hasattr(v, "get_params"):
            out[k] = v.get_params()
        else:
            out[k] = v
    return out


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, z) for x, z in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and np.array_equal(a, b)
    return a == b


def test_held_out_rows_do_not_reach_the_fitted_fold(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "OUT", tmp_path)
    monkeypatch.setattr(train, "M_GRID", [2, 3])
    monkeypatch.setattr(train, "GAMMA_GRID", [0.1, 0.3])
    monkeypatch.setattr(train, "LAMBDA_GRID", [0.0, 1.0])
    X, y, meta = _synthetic()
    te = np.arange(0, 60, 5)
    tr = np.setdiff1d(np.arange(60), te)
    rng = np.random.default_rng(99)
    X2, y2, meta2 = X.copy(), y.copy(), meta.copy()
    X2[te] = rng.normal(size=(len(te), X.shape[1])) * 50
    y2[te] = rng.integers(0, 2, len(te))
    meta2.loc[te, "age"] = rng.integers(20, 95, len(te)).astype(float)
    meta2.loc[te, "gender"] = rng.choice(["male", "female"], len(te))
    sex, sex2 = meta["gender"].values, meta2["gender"].values
    train.fit_fold(X, y, sex, meta, tr, 0, 0, "a")
    train.fit_fold(X2, y2, sex2, meta2, tr, 0, 0, "b")
    a = joblib.load(tmp_path / "models" / "a" / "split0_fold0.joblib")
    b = joblib.load(tmp_path / "models" / "b" / "split0_fold0.joblib")
    assert np.array_equal(a["scaler"].mean_, b["scaler"].mean_) and np.array_equal(a["scaler"].scale_, b["scaler"].scale_)
    assert np.array_equal(a["pca"].components_, b["pca"].components_) and np.array_equal(a["pca"].mean_, b["pca"].mean_)
    assert a["choices"] == b["choices"]
    assert a["models"].keys() == b["models"].keys()
    probe = np.random.default_rng(5).normal(size=(10, X.shape[1]))
    for name in a["models"]:
        ma, mb = a["models"][name], b["models"][name]
        if name == "Majority":
            assert ma == mb
            continue
        assert _same(_fitted(ma), _fitted(mb)), f"{name}: fitted state differs"
        if name == "RF_M":
            Z = a["pca"].transform(a["scaler"].transform(probe))[:, :a["choices"]["M_lda"]]
            assert np.array_equal(ma.predict_proba(Z), mb.predict_proba(Z))


def test_predict_py_contains_no_estimation_call():
    tree = ast.parse((ROOT / "src" / "predict.py").read_text(encoding="utf-8"))
    banned = {"fit", "fit_transform", "fit_predict", "partial_fit", "fit_fold", "inner_search", "choose", "embed"}
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            calls.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert all(al.name != "train" for al in node.names) and getattr(node, "module", None) != "train"
    assert not (calls & banned), f"predict.py calls {calls & banned}"


BUNDLE = OUT / "models" / "pd_vs_dd" / "split0_fold0.joblib"


@pytest.mark.skipif(not (BUNDLE.exists() and (OUT / "features.npy").exists()), reason="saved bundle or features not present")
def test_float32_directions_give_the_same_classes_as_float64():
    from data import load
    from predict import scores_and_preds
    X, y, meta = load("pd_vs_dd")
    b = joblib.load(BUNDLE)
    assert b["pca"].components_.dtype == np.float32
    tr = b["train_rows"]
    te = np.setdiff1d(np.arange(len(y)), tr)
    sc64, pca64, _, _ = train.embed(X[tr], [], len(tr) - 1)
    signs = np.sign((pca64.components_ * b["pca"].components_).sum(0))
    pca64.components_ = pca64.components_ * signs
    print(f"max |float64 - float32 direction| = {np.abs(pca64.components_ - b['pca'].components_).max():.2e}")
    b64 = dict(b, scaler=sc64, pca=pca64)
    demo = np.c_[meta["age"].values, (meta["gender"].values == "male").astype(float)][te]
    for name in ("LDA", "RDA", "QDA", "RDA_all_directions", "PD_only", "LogReg_M", "SVM_M", "RF_M", "MLP_M"):
        _, p32 = scores_and_preds(name, b["models"][name], b, X[te], demo)
        _, p64 = scores_and_preds(name, b["models"][name], b64, X[te], demo)
        assert np.array_equal(p32, p64), f"{name}: classes differ between float32 and float64 directions"
