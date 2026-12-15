"""Block models for tests T1 and T2 (PREREGISTRATION.md section 3): the planned-study movement directions plus a tremor
block (T) or a clinical block (QC), classified by the same LDA as LDA_w. Closed-form fits on the CPU.
`train` fits and saves to out/models_v2/; `predict` only loads and appends rows to out/predictions_v2.csv.
Usage: python blocks.py train --part T|QC ; python blocks.py predict --part T|QC"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from config import OUT
from data import load
from models import DualPCA, RDA
from extensions import questionnaire, inner
import v2io

MODELS = OUT / "models_v2"
M_T_GRID = [2, 5, 10, 20]
CLINICAL = ["handedness", "appearance_in_kinship", "appearance_in_first_grade_kinship", "effect_of_alcohol_on_tremor"]


def movement_block(b, X, rows):
    """The LDA_w block: the first M_lda planned-study directions, each divided by its training standard deviation."""
    Z = b["pca"].transform(b["scaler"].transform(X))[:, :int(b["choices"]["M_lda"])]
    return Z[rows] / Z[b["train_rows"]].std(0, ddof=1)


def fit_tremor_block(F, tr):
    """Steps 1 to 3 of the tremor block, fitted on the training rows only and without labels."""
    med = np.full(F.shape[1], np.nan)
    seen = ~np.isnan(F[tr]).all(0)
    med[seen] = np.nanmedian(F[tr][:, seen], axis=0)
    A = np.where(np.isnan(F[tr]), med, F[tr])
    keep = np.where(seen & (A.max(0) - A.min(0) > 0))[0]                # drop columns that are all missing or constant
    mu, sd = A[:, keep].mean(0), A[:, keep].std(0, ddof=1)
    pca = DualPCA(max(M_T_GRID)).fit((A[:, keep] - mu) / sd)
    fit = {"median": med[keep], "keep": keep, "mean": mu, "sd": sd, "pca": pca}
    fit["dir_sd"] = _directions(fit, F, tr).std(0, ddof=1)
    return fit


def _directions(fit, F, rows):
    A = F[rows][:, fit["keep"]]
    return fit["pca"].transform((np.where(np.isnan(A), fit["median"], A) - fit["mean"]) / fit["sd"])


def apply_tremor_block(fit, F, rows, m):
    return (_directions(fit, F, rows) / fit["dir_sd"])[:, :m]


def clinical_table(meta):
    """30 questionnaire items, then the four columns of meta.csv. A true/false column becomes 0/1. Any other
    column (text, or true/false with missing values) becomes one indicator for each level except its most
    frequent one, with missing as its own level."""
    cols = [questionnaire(meta).astype(float)]; names = [f"q{k:02d}" for k in range(1, 31)]
    for c in CLINICAL:
        v = meta[c]
        if v.dtype == bool:
            cols.append(v.values.astype(float)[:, None]); names.append(c)
            continue
        v = v.where(v.notna(), "missing").astype(str)
        for level in v.value_counts().index[1:]:
            cols.append((v == level).values.astype(float)[:, None]); names.append(f"{c}_{level}")
    return np.hstack(cols), names


def scale(C, tr):
    mu, sd = C[tr].mean(0), C[tr].std(0, ddof=1); sd[sd == 0] = 1.0
    return mu, sd


def inner_auc(B, y, gamma):
    """Mean AUC of the LDA on the columns B over the inner 5-fold split of the training people."""
    return float(np.mean([roc_auc_score(y[va], RDA(1.0, gamma).fit(B[it], y[it]).decision_function(B[va])) for it, va in inner(y)]))


def tremor_table(meta_mask):
    return np.load(OUT / "features_tremor.npy")[meta_mask]


def _pd_dd_mask():
    return pd.read_csv(OUT / "meta.csv")["label"].isin([1, 2]).values


def path(part, b):
    return MODELS / f"blocks_{part}_split{b['split']}_fold{b['fold']}.joblib"


def train(part):
    X, y, meta = load("pd_vs_dd"); F = tremor_table(_pd_dd_mask())
    MODELS.mkdir(exist_ok=True); rows = []
    if part == "QC":
        C, names = clinical_table(meta); noalc = [j for j, n in enumerate(names) if not n.startswith("effect_of_alcohol_on_tremor")]
    for b in v2io.bundles():
        tr = b["train_rows"]; g = float(b["choices"]["gamma_lda"]); Zm = movement_block(b, X, tr)
        out = {"split": b["split"], "fold": b["fold"], "train_rows": tr}
        if part == "T":
            fit = fit_tremor_block(F, tr); Tt = apply_tremor_block(fit, F, tr, max(M_T_GRID))
            auc = {m: inner_auc(np.c_[Zm, Tt[:, :m]], y[tr], g) for m in [0] + M_T_GRID}
            M_T = max(M_T_GRID, key=lambda m: (auc[m], -m))             # highest inner AUC; a tie goes to the smaller M_T
            out.update(tremor=fit, M_T=M_T, inner_auc=auc, lda_w_plus_T=RDA(1.0, g).fit(np.c_[Zm, Tt[:, :M_T]], y[tr]))
            rows.append({"split": b["split"], "fold": b["fold"], "M_lda": int(b["choices"]["M_lda"]), "gamma_lda": g, "M_T": M_T,
                         "tremor_columns_kept": len(fit["keep"]), "inner_auc_LDA_w": auc[0],
                         **{f"inner_auc_M_T_{m}": auc[m] for m in M_T_GRID}})
        else:
            t = joblib.load(path("T", b)); Tt = apply_tremor_block(t["tremor"], F, tr, t["M_T"])
            mu, sd = scale(C, tr); Cz = (C[tr] - mu) / sd
            out.update(clin_mean=mu, clin_sd=sd, clin_names=names, noalc=noalc,
                       lda_w_plus_QC=RDA(1.0, g).fit(np.c_[Zm, Cz], y[tr]),
                       lda_w_plus_QC_noalc=RDA(1.0, g).fit(np.c_[Zm, Cz[:, noalc]], y[tr]),
                       lda_w_plus_T_QC=RDA(1.0, g).fit(np.c_[Zm, Tt, Cz], y[tr]))
        joblib.dump(out, path(part, b), compress=3)
    if part == "T":
        pd.DataFrame(rows).to_csv(OUT / "choices_v2_blocks.csv", index=False)
    print("trained", part, "blocks for 50 folds")


def predict(part):
    X, y, meta = load("pd_vs_dd"); F = tremor_table(_pd_dd_mask()); frames = []
    if part == "QC":
        C, _ = clinical_table(meta)
    def add(b, te, name, model, B):
        frames.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": name, "row": te, "id": meta["id"].values[te],
                                    "condition": meta["condition"].values[te], "y": y[te], "score": model.decision_function(B),
                                    "pred": model.predict(B)}))
    for b in v2io.bundles():
        te = v2io.test_rows(b, len(y)); Zm = movement_block(b, X, te)
        t = joblib.load(path("T", b)); Tt = apply_tremor_block(t["tremor"], F, te, t["M_T"])
        if part == "T":
            add(b, te, "LDA_w_plus_T", t["lda_w_plus_T"], np.c_[Zm, Tt])
        else:
            q = joblib.load(path("QC", b)); Cz = (C[te] - q["clin_mean"]) / q["clin_sd"]
            add(b, te, "LDA_w_plus_QC", q["lda_w_plus_QC"], np.c_[Zm, Cz])
            add(b, te, "LDA_w_plus_QC_noalc", q["lda_w_plus_QC_noalc"], np.c_[Zm, Cz[:, q["noalc"]]])
            add(b, te, "LDA_w_plus_T_QC", q["lda_w_plus_T_QC"], np.c_[Zm, Tt, Cz])
    v2io.append_predictions(pd.concat(frames, ignore_index=True))
    print("predicted", part)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "predict"]); ap.add_argument("--part", choices=["T", "QC"], required=True)
    a = ap.parse_args()
    (train if a.stage == "train" else predict)(a.part)
