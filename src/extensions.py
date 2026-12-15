"""Extension experiments, run on the same 50 outer folds as train.py (it reuses the saved fold bundles):
  nn  : the dataset authors' feed-forward network on all 4,092 features, rebuilt in PyTorch on the GPU
        (layers and nodes chosen by inner 5-fold CV over their grid; the five inner folds train as one batched model);
  ae  : nonlinear versions of the PD-only model: PCA reconstruction error and an autoencoder, both fitted on PD only (GPU);
  rda : RDA with M, gamma and lambda all chosen jointly by inner CV and no rule favouring LDA (GPU);
  q   : the 30-item non-motor questionnaire, alone and added to the movement directions, with the same classifiers
        (closed-form LDA and a 30-feature logistic regression; these take about a second and run on the CPU).
Stage "train" fits and saves models to out/models_ext/; stage "predict" only loads them.
Usage: python extensions.py train --parts nn,ae,rda,q [--shard i --nshards n] ; python extensions.py predict"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from config import OUT, SEED, DATA
from data import load, balanced_weights
from models import RDA
import gpu_nets as G
from config import M_GRID, GAMMA_GRID, LAMBDA_GRID
from train import embed

NN_GRID = [(50,), (200,), (200, 20), (500, 100, 20)]        # the authors' grid
K_GRID = [2, 5, 10, 20]
N_DIR = 50
MODELS = OUT / "models_ext"


def questionnaire(meta):
    return np.stack([np.fromfile(DATA / "questionnaire" / f"{int(i):03d}_ml.bin", dtype=np.float32) for i in meta["id"]])


def inner(y):
    return StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)


def whiten_pd(Z, y):
    mu, sd = Z[y == 0].mean(0), Z[y == 0].std(0, ddof=1)
    return mu, sd


def pd_pca(Zw_pd, k):
    return np.linalg.svd(Zw_pd, full_matrices=False)[2][:k]


def pca_resid(Zw, V):
    return np.mean((Zw - Zw @ V.T @ V) ** 2, axis=1)


def standardise(Xa, others):
    mu, sd = Xa.mean(0), Xa.std(0); sd[sd == 0] = 1.0
    return (Xa - mu) / sd, [(o - mu) / sd for o in others], (mu, sd)


def train_nn(X, y, sex, tr, seed):
    Xa, Ya, Wa, Xv, Yv = [], [], [], [], []
    for itr, iva in inner(y[tr]):
        a, v = tr[itr], tr[iva]
        xa, (xv,), _ = standardise(X[a], [X[v]])
        Xa.append(xa); Ya.append(y[a]); Wa.append(balanced_weights(y[a], sex[a])); Xv.append(xv); Yv.append(y[v])
    ba = {}
    for h in NN_GRID:
        nets, _ = G.fit(Xa, Ya, Wa, hidden=h, kind="clf", layout="authors", seed=seed)
        ba[h] = float(np.mean([balanced_accuracy_score(Yv[k], G.predict(nets[k], Xv[k])[1]) for k in range(len(nets))]))
    best = max(NN_GRID, key=lambda h: ba[h])
    xt, _, (mu, sd) = standardise(X[tr], [])
    nets, ep = G.fit([xt], [y[tr]], [balanced_weights(y[tr], sex[tr])], hidden=best, kind="clf", layout="authors", seed=seed)
    return {"nn": nets[0], "nn_mu": mu, "nn_sd": sd, "nn_arch": best, "nn_inner_ba": {str(h): v for h, v in ba.items()},
            "nn_epochs": int(ep[0])}


AE = dict(kind="ae", layout="plain", batch_size=32, max_epochs=200, patience=15)


def train_ae(X, y, tr, seed):
    Wpd, Wv, Yv = [], [], []
    for itr, iva in inner(y[tr]):
        a, v = tr[itr], tr[iva]
        _, _, Za, (Zv,) = embed(X[a], [X[v]], N_DIR)
        mu, sd = whiten_pd(Za, y[a]); Wa = (Za - mu) / sd
        Wpd.append(Wa[y[a] == 0]); Wv.append((Zv - mu) / sd); Yv.append(y[v])
    auc_ae, auc_pc = {}, {}
    for k in K_GRID:
        nets, _ = G.fit(Wpd, hidden=(32, k, 32), seed=seed, **AE)
        auc_ae[k] = np.mean([roc_auc_score(Yv[i], G.predict(nets[i], Wv[i], "ae")) for i in range(len(nets))])
        auc_pc[k] = np.mean([roc_auc_score(Yv[i], pca_resid(Wv[i], pd_pca(Wpd[i], k))) for i in range(len(Wpd))])
    k_ae = max(K_GRID, key=auc_ae.get); k_pc = max(K_GRID, key=auc_pc.get)
    sc, pca, Z, _ = embed(X[tr], [], N_DIR)
    mu, sd = whiten_pd(Z, y[tr]); W = (Z - mu) / sd
    nets, _ = G.fit([W[y[tr] == 0]], hidden=(32, k_ae, 32), seed=seed, **AE)
    return {"ae_scaler": sc, "ae_pca": pca, "ae_mu": mu, "ae_sd": sd, "ae": nets[0], "ae_k": k_ae,
            "pdpca_V": pd_pca(W[y[tr] == 0], k_pc), "pdpca_k": k_pc}


def train_rda_free(X, y, tr):
    """M, gamma and lambda chosen jointly by inner balanced accuracy, with no rule that favours LDA."""
    tot = 0
    for itr, iva in inner(y[tr]):
        a, v = tr[itr], tr[iva]
        _, _, Za, (Zv,) = embed(X[a], [X[v]], max(M_GRID))
        tot = tot + G.balanced_accuracy(G.rda_discriminants(Za, y[a], Zv, M_GRID, GAMMA_GRID, LAMBDA_GRID), y[v])
    tot = (tot / 5).cpu().numpy()
    i, j, l = np.unravel_index(np.argmax(tot), tot.shape)
    lda_best = float(tot[:, :, LAMBDA_GRID.index(1.0)].max())
    sc, pca, Z, _ = embed(X[tr], [], max(M_GRID))
    M, g, lam = M_GRID[i], GAMMA_GRID[j], LAMBDA_GRID[l]
    return {"rf_scaler": sc, "rf_pca": pca, "rf_M": M, "rf_gamma": g, "rf_lam": lam, "rf_inner_ba": float(tot[i, j, l]),
            "rf_inner_ba_best_lda": lda_best, "rda_free": RDA(lam, g).fit(Z[:, :M], y[tr])}


def train_q(X, Q, y, tr, b):
    ch = b["choices"]; M, g = int(ch["M_lda"]), float(ch["gamma_lda"])
    Z = b["pca"].transform(b["scaler"].transform(X[tr]))[:, :M]
    zsd = Z.std(0, ddof=1)
    qmu, qsd = Q[tr].mean(0), Q[tr].std(0, ddof=1); qsd[qsd == 0] = 1.0
    Qz = (Q[tr] - qmu) / qsd
    cba = {}
    for C in (0.01, 0.1, 1.0, 10.0):
        s = []
        for itr, iva in inner(y[tr]):
            mu_, sd_ = Q[tr][itr].mean(0), Q[tr][itr].std(0, ddof=1); sd_[sd_ == 0] = 1.0
            lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit((Q[tr][itr] - mu_) / sd_, y[tr][itr])
            s.append(balanced_accuracy_score(y[tr][iva], lr.predict((Q[tr][iva] - mu_) / sd_)))
        cba[C] = np.mean(s)
    C = max(cba, key=cba.get)
    return {"q_mu": qmu, "q_sd": qsd, "q_zsd": zsd, "q_M": M,
            "lr_q": LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Qz, y[tr]),
            "lda_w": RDA(1.0, g).fit(Z / zsd, y[tr]), "lda_wq": RDA(1.0, g).fit(np.c_[Z / zsd, Qz], y[tr])}


def train(a):
    X, y, meta = load("pd_vs_dd"); sex = meta["gender"].values; Q = questionnaire(meta)
    parts = a.parts.split(",")
    paths = sorted((OUT / "models" / "pd_vs_dd").glob("*.joblib"))
    MODELS.mkdir(exist_ok=True)
    for j, path in enumerate(paths):
        if j % a.nshards != a.shard:
            continue
        b = joblib.load(path); tr = b["train_rows"]; seed = SEED + 10 * b["split"] + b["fold"]
        if (MODELS / f"{a.parts.replace(',', '_')}_{path.name}").exists():
            continue
        out = {"split": b["split"], "fold": b["fold"], "train_rows": tr}
        if "nn" in parts: out.update(train_nn(X, y, sex, tr, seed))
        if "ae" in parts: out.update(train_ae(X, y, tr, seed))
        if "rda" in parts: out.update(train_rda_free(X, y, tr))
        if "q" in parts: out.update(train_q(X, Q, y, tr, b))
        joblib.dump(out, MODELS / f"{a.parts.replace(',', '_')}_{path.name}", compress=3)
        print("done", path.name, flush=True)


def predict(a):
    X, y, meta = load("pd_vs_dd"); Q = questionnaire(meta)
    rows, info = [], []
    def add(b, te, name, score, pred=None):
        rows.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": name, "row": te, "id": meta["id"].values[te],
                                  "condition": meta["condition"].values[te], "y": y[te], "score": score,
                                  "pred": np.nan if pred is None else pred}))
    for path in sorted(MODELS.glob("*.joblib")):
        b = joblib.load(path); te = np.setdiff1d(np.arange(len(y)), b["train_rows"])
        if "nn" in b:
            s_, p_ = G.predict(b["nn"], (X[te] - b["nn_mu"]) / b["nn_sd"]); add(b, te, "NN_all", s_, p_)
            info.append({"split": b["split"], "fold": b["fold"], "nn_arch": str(b["nn_arch"]), "nn_epochs": b["nn_epochs"], **{"inner_" + k: v for k, v in b["nn_inner_ba"].items()}})
        if "ae" in b:
            W = (b["ae_pca"].transform(b["ae_scaler"].transform(X[te])) - b["ae_mu"]) / b["ae_sd"]
            add(b, te, "PD_autoencoder", G.predict(b["ae"], W, "ae")); add(b, te, "PD_pca_residual", pca_resid(W, b["pdpca_V"]))
            info.append({"split": b["split"], "fold": b["fold"], "ae_k": b["ae_k"], "pdpca_k": b["pdpca_k"]})
        if "rda_free" in b:
            Zf = b["rf_pca"].transform(b["rf_scaler"].transform(X[te]))[:, :b["rf_M"]]
            add(b, te, "RDA_free", b["rda_free"].decision_function(Zf), b["rda_free"].predict(Zf))
            info.append({"split": b["split"], "fold": b["fold"], "rf_M": b["rf_M"], "rf_gamma": b["rf_gamma"], "rf_lam": b["rf_lam"],
                         "rf_inner_ba": b["rf_inner_ba"], "rf_inner_ba_best_lda": b["rf_inner_ba_best_lda"]})
        if "lr_q" in b:
            base = joblib.load(OUT / "models" / "pd_vs_dd" / f"split{b['split']}_fold{b['fold']}.joblib")
            Z = base["pca"].transform(base["scaler"].transform(X[te]))[:, :b["q_M"]] / b["q_zsd"]; Qz = (Q[te] - b["q_mu"]) / b["q_sd"]
            add(b, te, "LogReg_Q", b["lr_q"].decision_function(Qz), b["lr_q"].predict(Qz))
            add(b, te, "LDA_w", b["lda_w"].decision_function(Z), b["lda_w"].predict(Z))
            add(b, te, "LDA_w_plus_Q", b["lda_wq"].decision_function(np.c_[Z, Qz]), b["lda_wq"].predict(np.c_[Z, Qz]))
    pd.concat(rows).to_csv(OUT / "predictions_ext.csv", index=False)
    I = pd.DataFrame(info); I.groupby(["split", "fold"]).first().reset_index().to_csv(OUT / "choices_ext.csv", index=False)
    print("predicted", len(rows), "model-folds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "predict"])
    ap.add_argument("--parts", default="nn,ae,rda,q"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        print("nothing to merge")
    elif a.stage == "train":
        train(a)
    else:
        predict(a)
