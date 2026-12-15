# src/deep_raw_arms.py
"""Stage 3 exploratory arms E1 to E6 (PREREGISTRATION_STAGE3.md, Section 8). No verdicts. Each network arm runs on all
50 outer folds with five seeds (the seeds and recipe of T4), using for each outer fold the encoder already chosen for
T4 (out/models/s3/inner_split*_fold*.json); nothing is chosen again. Networks are saved to out/models/s3/ under the
arm's prefix, and `predict` only loads them and adds rows to out/predictions_s3.csv.

  E1  with the clinical block: the columns of blocks.clinical_table (37: the preregistration's "34" miscounts the same
      block as T2), scaled on the training people, pass through one linear layer of 16 units with ReLU and join the attention output before the final layer.
  E2  no augmentation: no crop, rotation, amplitude factor or task drop.
  E3  healthy participants as a helper class: the 79 healthy people join every training set as a third class (also among
      its early-stopping people); they are never test people. Score = P(DD) / (P(PD) + P(DD)).
  E4  training without ambiguous labels: the people listed in docs/LABEL_COMMENTS.md leave the fitting and early-stopping
      people (and the scaling); every test fold keeps all its people. The same arm is run for LDA on the CPU (`lda-e4`):
      the planned-study LDA arm (inner choice of M and gamma at lambda = 1, then the fit) without those people.
  E5  accelerometer only: the six gyroscope channels are removed (input of 6 channels; rotation of the accelerometer).
  E6  average with LDA: the mean of the within-fold fractional ranks of Deep_raw and LDA. AUC only; no training.

Usage: python src/deep_raw_arms.py train --arm E1|E2|E3|E4|E5
       python src/deep_raw_arms.py predict --arm E1|E2|E3|E4|E5|E6
       python src/deep_raw_arms.py lda-e4 [--shard i --nshards n]     (CPU)  ; python src/deep_raw_arms.py lda-e4 --merge"""
import sys, pathlib, argparse, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from config import OUT, SEED, M_GRID, GAMMA_GRID
import deep_raw as D

ARMS = {"E1": "Deep_raw_E1_clinical", "E2": "Deep_raw_E2_no_augmentation", "E3": "Deep_raw_E3_healthy_helper",
        "E4": "Deep_raw_E4_clean_labels", "E5": "Deep_raw_E5_accelerometer", "E6": "Deep_raw_E6_rank_avg_LDA"}
LDA_E4 = "LDA_E4_clean_labels"
ACC_ONLY = [0, 1, 2, 6, 7, 8]                     # within the 12 channels of a task: left and right accelerometer x, y, z
ROOT = pathlib.Path(__file__).resolve().parents[1]


def chosen(b):
    """The encoder chosen for T4 in this outer fold."""
    return json.loads(D.inner_path(D.MODELS_S3, b).read_text())["choice"]


def flagged_rows(meta):
    """Rows (in the 390-person order) of the people listed in docs/LABEL_COMMENTS.md."""
    sys.path.insert(0, str(ROOT / "tools"))
    import label_comments
    pdf, ddf = label_comments.listed()
    ids = set(pdf) | set(ddf)
    assert ids, "docs/LABEL_COMMENTS.md lists nobody: commit it before arm E4"
    return np.where(meta["id"].astype(int).isin(ids).values)[0]


def clinical(meta):
    import blocks
    C, names = blocks.clinical_table(meta)
    assert C.shape[1] == 37, C.shape                    # 30 answers and 7 columns from the four other items
    return C


def setup(arm, dev):
    """Everything an arm needs on the device: X, labels, meta, extra inputs."""
    y, meta = D.people()
    X = D.raw_series(meta["id"])
    extra = {}
    if arm == "E3":
        all_meta = pd.read_csv(OUT / "meta.csv", dtype={"id": str})
        hc = all_meta[all_meta["label"] == 0].reset_index(drop=True)
        X = np.concatenate([X, D.raw_series(hc["id"])])
        extra["hc_rows"] = np.arange(len(y), len(y) + len(hc))
        y = np.r_[y, np.full(len(hc), 2)]                                   # 0 PD, 1 DD, 2 healthy
    if arm == "E5":
        X = np.ascontiguousarray(X[:, :, ACC_ONLY])
    if arm == "E1":
        extra["C"] = clinical(meta)
    if arm == "E4":
        extra["flagged"] = flagged_rows(meta)
    return torch.from_numpy(X).to(dev), y, meta, extra


def fold_inputs(arm, X, y, b, extra):
    """Training rows, the arm's extra network inputs and the clinical scaling of one outer fold."""
    tr = np.asarray(b["train_rows"])
    clin, cscale = None, None
    if arm == "E3":
        tr = np.r_[tr, extra["hc_rows"]]
    if arm == "E4":
        tr = np.setdiff1d(tr, extra["flagged"])
    if arm == "E1":
        import blocks
        mu, sd = blocks.scale(extra["C"], tr)
        clin = torch.as_tensor((extra["C"] - mu) / sd, dtype=X.dtype, device=X.device)
        cscale = [mu.tolist(), sd.tolist()]
    return tr, clin, cscale


def train(a):
    dev = D.gpu()
    X, y, meta, extra = setup(a.arm, dev)
    for b in D.outer_folds():
        assert not set(b["test_rows"].tolist()) & set(extra.get("hc_rows", np.array([], int)).tolist())
        cand = chosen(b)
        tr, clin, cscale = fold_inputs(a.arm, X, y, b, extra)
        scale = D.channel_scale(X, tr)
        n_out = 3 if a.arm == "E3" else 2
        for k in range(D.N_SEEDS):
            p = D.ckpt_path(D.MODELS_S3, a.arm, b, k)
            if p.exists():
                continue
            seed = D.seed_of(b, k)
            f, v = D.split_fit_val(y, tr, seed)
            net, log = D.fit_one(X, y, f, v, seed, cand, scale, augment=a.arm != "E2", clin=clin, n_out=n_out)
            D.save_net(p, net, scale, {**log, "arm": a.arm, "split": b["split"], "fold": b["fold"], "k": k,
                                       "n_train_people": len(tr), "clinical_scale": cscale or []})
        print(f"{a.arm} split{b['split']} fold{b['fold']}: {cand}", flush=True)


def predict_arm(arm, dev):
    X, y, meta, extra = setup(arm, dev)
    frames = []
    for b in D.outer_folds():
        te = np.asarray(b["test_rows"])
        probs = []
        for k in range(D.N_SEEDS):
            net, scale, log = D.load_net(D.ckpt_path(D.MODELS_S3, arm, b, k), dev)
            clin = None
            if arm == "E1":
                mu, sd = (np.asarray(v) for v in log["clinical_scale"])
                clin = torch.as_tensor((extra["C"] - mu) / sd, dtype=X.dtype, device=dev)
            probs.append(D.dd_score(D.predict_proba(net, X, te, scale, clin)))
        s = np.mean(probs, axis=0)
        frames.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": ARMS[arm], "row": te,
                                    "id": meta["id"].values[te], "condition": meta["condition"].values[te],
                                    "y": y[te], "score": s, "pred": D.classes(s)}))
    return pd.concat(frames, ignore_index=True)


def rank_average(P, a, b, name):
    """Mean of the within-test-fold fractional ranks of two saved score columns (AUC only; pred is empty)."""
    d = P[P["model"].isin([a, b])].copy()
    g = d.groupby(["split", "fold", "model"])["score"]
    d["r"] = g.rank() / g.transform("size")
    r = d.groupby(["split", "fold", "row"])["r"].agg(["mean", "size"]).reset_index()
    assert (r["size"] == 2).all(), "both models need a score for every test person"
    out = d[d["model"] == a].drop(columns=["r", "score", "pred"]).merge(r[["split", "fold", "row", "mean"]], on=["split", "fold", "row"])
    return out.rename(columns={"mean": "score"}).assign(model=name, pred=np.nan)[D.COLS]


def predict(a):
    if a.arm == "E6":
        P = pd.concat([pd.read_csv(OUT / "predictions_pd_vs_dd.csv", dtype={"id": str}),
                       pd.read_csv(D.PRED_S3, dtype={"id": str})], ignore_index=True)
        df = rank_average(P, D.NAME, "LDA", ARMS["E6"])
    else:
        df = predict_arm(a.arm, D.gpu())
    D.append_rows(df)
    print("predicted", ARMS[a.arm], len(df), "rows")


# ------------------------------------------------------------------------------------------------ LDA on the CPU
def lda_choice(X, y):
    """The planned-study LDA arm's choice of M and gamma (train.choose with lambda = 1): the highest mean inner balanced
    accuracy over the same inner folds as train.inner_search. Only the lambda = 1 entries are needed for this choice."""
    from train import embed
    from models import RDA
    ba = {}
    for itr, iva in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        _, _, Ztr, (Zva,) = embed(X[itr], [X[iva]], len(itr) - 1)
        for M in M_GRID:
            for g in GAMMA_GRID:
                p = RDA(1.0, g).fit(Ztr[:, :M], y[itr]).predict(Zva[:, :M])
                ba.setdefault((M, g), []).append(balanced_accuracy_score(y[iva], p))
    return max(((M, g) for M in M_GRID for g in GAMMA_GRID), key=lambda k: np.mean(ba[k]))


def lda_fit_score(X, y, tr, te):
    """Choose, fit and score the LDA arm on training rows tr; scores and classes of rows te, with the PCA directions
    stored in float32 as in the saved planned-study bundles."""
    from train import embed
    from models import RDA
    M, g = lda_choice(X[tr], y[tr])
    sc, pca, Ztr, _ = embed(X[tr], [], len(tr) - 1)
    lda = RDA(1.0, g).fit(Ztr[:, :M], y[tr])
    pca.components_ = pca.components_.astype(np.float32)
    Z = pca.transform(sc.transform(X[te]))[:, :M]
    return lda.decision_function(Z), lda.predict(Z), M, g


def lda_e4(a):
    from data import load
    X, y, meta = load("pd_vs_dd")
    flagged = flagged_rows(meta)
    part = OUT / "models" / "s3" / f"lda_e4_shard{a.shard}.csv"
    if a.merge:
        parts = sorted((OUT / "models" / "s3").glob("lda_e4_shard*.csv"))
        df = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in parts], ignore_index=True)
        assert df.groupby(["split", "fold"]).ngroups == 50 and len(df) == 3900, "LDA_E4 needs all 50 folds"
        D.append_rows(df.drop(columns=["M", "gamma"]))
        df[["split", "fold", "M", "gamma"]].drop_duplicates().to_csv(OUT / "tables" / "s3_lda_e4_choices.csv", index=False)
        print("merged", len(parts), "shards into", LDA_E4)
        return
    rows = []
    for j, b in enumerate(D.outer_folds()):
        if j % a.nshards != a.shard:
            continue
        tr = np.setdiff1d(b["train_rows"], flagged)
        te = np.asarray(b["test_rows"])
        s, p, M, g = lda_fit_score(X, y, tr, te)
        rows.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": LDA_E4, "row": te, "id": meta["id"].values[te],
                                  "condition": meta["condition"].values[te], "y": y[te], "score": s, "pred": p, "M": M, "gamma": g}))
        print("LDA_E4", b["split"], b["fold"], M, g, flush=True)
    part.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(part, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "predict", "lda-e4"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.stage == "train" and a.arm in (None, "E6"):
        ap.error("train needs --arm E1 to E5 (E6 has no training)")
    {"train": train, "predict": predict, "lda-e4": lda_e4}[a.stage](a)
