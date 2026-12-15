# tools/s3_shuffled_diagnostics.py
"""Diagnostics after the stage 3 shuffled-label check failed (mean test AUC 0.605, required 0.40 to
0.60; PREREGISTRATION_STAGE3.md, Section 7). They look for a leak; they do not replace the check, whose verdict
stays "failed". No network is trained on the true labels here.

1. leak: for each of the five folds of repeat 0, the shuffled-label network of the check is trained twice more on the
   GPU: once exactly as in the check, and once with every test person's signals replaced by noise and every test
   label randomised. Identical weights (bitwise) mean that nothing about the test people reaches training.
2. null: the same recipe (candidate A, seed k = 0, five folds of repeat 0) with training labels permuted by 19 other
   seeds (1 to 19), to see how far the 5-fold mean test AUC moves under shuffled labels. Logistic regression on the
   4,092 features with the same permuted labels is computed beside it on the CPU.
Writes out/tables/s3_shuffled_diagnostics.csv and out/tables/s3_shuffled_null.csv.
Usage: python tools/s3_shuffled_diagnostics.py"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import deep_raw as D

T = ROOT / "out" / "tables"


def train_shuffled(X, y, b, perm_seed):
    tr = b["train_rows"]
    yy = y.copy()
    yy[tr] = np.random.default_rng(perm_seed).permutation(y[tr])
    seed = D.seed_of(b, 0)
    f, v = D.split_fit_val(yy, tr, seed)
    scale = D.channel_scale(X, tr)
    net, log = D.fit_one(X, yy, f, v, seed, "A", scale)
    return net, scale, log, yy


def main():
    dev = D.gpu()
    y, meta = D.people()
    X = torch.from_numpy(D.raw_series(meta["id"])).to(dev)
    folds = [b for b in D.outer_folds() if b["split"] == 0]
    rows = []
    for b in folds:
        te = b["test_rows"]
        net1, sc1, log1, yy = train_shuffled(X, y, b, 42)
        saved, _, _ = D.load_net(D.ckpt_path(D.MODELS_S3 / "shuffled", "shuffled", b, 0), dev)
        X2 = X.clone()
        g = torch.Generator(device=dev).manual_seed(0)
        X2[torch.as_tensor(te, device=dev)] = torch.randn(len(te), *X.shape[1:], device=dev, generator=g) * 50
        y2 = y.copy()
        y2[te] = np.random.default_rng(7).integers(0, 2, len(te))
        net2, sc2, log2, _ = train_shuffled(X2, y2, b, 42)
        s1, s2, s0 = net1.state_dict(), net2.state_dict(), saved.state_dict()
        rows.append({"split": 0, "fold": b["fold"],
                     "weights_identical_when_test_people_replaced": all(torch.equal(s1[k], s2[k]) for k in s1),
                     "scaling_identical": bool(torch.equal(sc1[0], sc2[0]) and torch.equal(sc1[1], sc2[1])),
                     "weights_identical_to_saved_check_network": all(torch.equal(s1[k], s0[k].to(dev)) for k in s1),
                     "phi_permuted_vs_true_training_labels": float(np.corrcoef(yy[b["train_rows"]], y[b["train_rows"]])[0, 1]),
                     "test_auc": roc_auc_score(y[te], D.dd_score(D.predict_proba(net1, X, te, sc1)))})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(T / "s3_shuffled_diagnostics.csv", index=False)

    F = np.load(ROOT / "out" / "features.npy")[pd.read_csv(ROOT / "out" / "meta.csv")["label"].isin([1, 2]).values]
    null = []
    for ps in [42] + list(range(1, 20)):
        for b in folds:
            tr, te = b["train_rows"], b["test_rows"]
            if ps == 42:
                net, sc, _ = D.load_net(D.ckpt_path(D.MODELS_S3 / "shuffled", "shuffled", b, 0), dev)
                yy = y.copy()
                yy[tr] = np.random.default_rng(42).permutation(y[tr])
            else:
                net, sc, _, yy = train_shuffled(X, y, b, ps)
            ss = StandardScaler().fit(F[tr])
            lr = LogisticRegression(C=0.01, max_iter=5000).fit(ss.transform(F[tr]), yy[tr])
            null.append({"perm_seed": ps, "fold": b["fold"],
                         "net_test_auc": roc_auc_score(y[te], D.dd_score(D.predict_proba(net, X, te, sc))),
                         "logreg_test_auc": roc_auc_score(y[te], lr.decision_function(ss.transform(F[te])))})
        m = pd.DataFrame(null)
        print(ps, round(m[m.perm_seed == ps]["net_test_auc"].mean(), 3), round(m[m.perm_seed == ps]["logreg_test_auc"].mean(), 3), flush=True)
    pd.DataFrame(null).to_csv(T / "s3_shuffled_null.csv", index=False)


if __name__ == "__main__":
    main()
