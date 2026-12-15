# src/deep_raw.py
"""Stage 3 (PREREGISTRATION_STAGE3.md): Deep_raw, a network designed for this dataset and
trained from random weights on the raw signals of all 11 tasks, both wrists, accelerometer and gyroscope
(12 channels), 976 samples at 100 Hz. One encoder is shared by the 11 tasks and turns each task's 12 x 976 tensor
into 128 numbers; a learned task embedding is added; an attention layer (one weight per task, softmax over the
11 tasks) forms the weighted mean; dropout 0.3 and one linear layer give the two outputs (PD, DD).
Three encoder candidates (A residual, B multi-scale, C spectral). Inside each outer training set a stratified
3-fold inner split chooses one; the chosen one is trained five times on the whole outer training set, and the
person score is the mean over the five networks of the probability of DD.

Training and prediction are separate. `train` fits and saves every network to out/models/s3/ and skips work that
is already saved (resume-safe); it never scores an outer test person. `predict` only loads the saved networks and
writes out/predictions_s3.csv. Every run on the PADS data uses the GPU and stops if CUDA is missing (no CPU
fallback). The unit tests (tests/test_deep_raw.py) build tiny networks on the CPU.

Usage, from the repository root:
  python src/deep_raw.py smoke             synthetic data of the real shape (20 people), one fold, train and predict
  python src/deep_raw.py train --limit 1   the first outer fold only (the timing run of the preregistration, Section 7)
  python src/deep_raw.py timing            projected GPU hours for T4 from the first outer fold
  python src/deep_raw.py shuffled          shuffled-label check: repeat 0, five folds, candidate A, one seed
  python src/deep_raw.py train --all       T4: 50 outer folds (inner choice of the encoder, then five final networks)
  python src/deep_raw.py predict --all     test-person scores from the saved networks
  python src/deep_raw.py log               out/tables/s3_history.csv and out/tables/s3_inner.csv
The options --inner-folds and --candidates exist only for the two reductions allowed by Section 7."""
import sys, pathlib, argparse, time, json, math, datetime
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from config import OUT, DATA
from features import TASKS, CHANNELS
from finetune import split_fit_val, seed_of          # stage 2: the 20% early-stopping people and the seed formula

NAME = "Deep_raw"
MODELS_S3 = OUT / "models" / "s3"
PRED_S3 = OUT / "predictions_s3.csv"
TABLES = OUT / "tables"
PROGRESS = OUT / "s3_progress.md"
COLS = ["split", "fold", "model", "row", "id", "condition", "y", "score", "pred"]       # the layout of predictions_v2.csv

N_TASKS, N_CH, T_FULL, CROP = 11, 12, 976, 768
FS, NFFT, HOP, F_MAX, EPS = 100.0, 256, 128, 25.0, 1e-8
_ALL_FREQS = np.arange(NFFT // 2 + 1) * FS / NFFT
N_BIN = int((_ALL_FREQS <= F_MAX).sum())             # 65 bins: 0 to 25 Hz in steps of 100/256 Hz
FREQS = _ALL_FREQS[:N_BIN]
EMB = 128
CANDIDATES, TIE_ORDER = "ABC", "ACB"                 # ties of the mean inner AUC go to A, then C, then B
MAX_EPOCHS, PATIENCE, BATCH, LR, WD = 80, 12, 32, 1e-3, 1e-2
P_TASK_DROP, MAX_DEG, AMP = 0.1, 15.0, (0.9, 1.1)
N_SEEDS, N_INNER = 5, 3


# ------------------------------------------------------------------------------------------------ input
def _index(sensor):
    return np.array([CHANNELS.index(f"{t}_{sensor}_{w}_{a}") for t in TASKS for w in ("LeftWrist", "RightWrist")
                     for a in "XYZ"]).reshape(N_TASKS, 2, 3)


ACC, GYR = _index("Acceleration"), _index("Rotation")                    # the same indices as embed.ACC, finetune_gyro.GYR
CH12 = np.concatenate([ACC, GYR], axis=2).reshape(N_TASKS, N_CH)         # per task: left acc xyz, gyro xyz; right acc xyz, gyro xyz


def raw_one(path):
    """(11, 12, 976) float32 at 100 Hz: the stored series the gyroscope network reads (finetune_gyro.recordings6),
    without its resampling to 30 Hz. Accelerometer in g, gyroscope in rad/s, no rescaling here."""
    d = np.fromfile(path, dtype=np.float32).reshape(-1, T_FULL)
    assert d.shape == (132, T_FULL), f"{path}: {d.shape}, expected (132, {T_FULL})"
    return d[CH12]


def raw_series(ids):
    """(people, 11, 12, 976) in the given order."""
    return np.stack([raw_one(DATA / "movement" / f"{int(i):03d}_ml.bin") for i in ids])


def people():
    """The 390 PD and DD people in meta.csv order (the `row` numbers of out/folds.csv): labels (1 = DD) and meta.
    The same selection as data.load('pd_vs_dd'), without the feature table."""
    meta = pd.read_csv(OUT / "meta.csv", dtype={"id": str})
    m = meta[meta["label"].isin([1, 2])].reset_index(drop=True)
    return (m["label"].values == 2).astype(int), m


def outer_folds(path=OUT / "folds.csv"):
    """The 50 outer folds of out/folds.csv (10 repeats of 5 folds) sorted by split and fold. The file lists the
    test rows of each fold; the training rows are the other people."""
    fo = pd.read_csv(path)
    n = int(fo["row"].max()) + 1
    out = []
    for (s, f), g in fo.groupby(["split", "fold"], sort=True):
        te = np.sort(g["row"].values)
        out.append({"split": int(s), "fold": int(f), "test_rows": te, "train_rows": np.setdiff1d(np.arange(n), te)})
    return out


def channel_scale(X, rows):
    """Mean and SD of each channel over the given people, pooled over tasks and time (computed in float64).
    Called with training people only."""
    Z = X[torch.as_tensor(np.asarray(rows), device=X.device)].double()
    mu, sd = Z.mean(dim=(0, 1, 3)), Z.std(dim=(0, 1, 3), correction=0)
    return mu.to(X.dtype), torch.where(sd > 0, sd, torch.ones_like(sd)).to(X.dtype)


# ------------------------------------------------------------------------------------------------ encoders
class ResBlock(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm1d(cout)
        self.c2, self.b2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False), nn.BatchNorm1d(cout)
        self.short = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                      if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.short(x))


class EncoderA(nn.Module):
    """Residual network. Stem: convolution with 32 filters, kernel 7, stride 2, batch normalisation, ReLU. Three stages
    of two residual blocks with 32, 64 and 128 filters and kernels 7, 5 and 3; the first block of stages two and three
    has stride 2. Global average pooling over time. (batch, 12, T) -> (batch, 128)."""

    def __init__(self, n_in=N_CH):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_in, 32, 7, 2, 3, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        blocks, c = [], 32
        for stage, (w, k) in enumerate([(32, 7), (64, 5), (128, 3)]):
            for j in range(2):
                blocks.append(ResBlock(c, w, k, 2 if stage > 0 and j == 0 else 1))
                c = w
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(self.stem(x)).mean(-1)


class MultiScale(nn.Module):
    """Three parallel convolutions (kernels 9, 19, 39) and a max-pooling branch (pool 3, then a kernel-1 convolution),
    32 filters each, concatenated to 128 channels, batch normalisation, ReLU. The module input is added to the output
    (through a kernel-1 convolution with batch normalisation when the channel counts differ)."""

    def __init__(self, cin, f=32, kernels=(9, 19, 39)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(cin, f, k, 1, k // 2, bias=False) for k in kernels])
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, f, 1, bias=False))
        self.bn = nn.BatchNorm1d(4 * f)
        self.short = (nn.Identity() if cin == 4 * f else
                      nn.Sequential(nn.Conv1d(cin, 4 * f, 1, bias=False), nn.BatchNorm1d(4 * f)))

    def forward(self, x):
        return F.relu(self.bn(torch.cat([c(x) for c in self.convs] + [self.pool(x)], 1))) + self.short(x)


class EncoderB(nn.Module):
    """Multi-scale network: three MultiScale modules in sequence, global average pooling. (batch, 12, T) -> (batch, 128)."""

    def __init__(self, n_in=N_CH):
        super().__init__()
        self.modules_ = nn.Sequential(MultiScale(n_in), MultiScale(128), MultiScale(128))

    def forward(self, x):
        return self.modules_(x).mean(-1)


def welch_logpower(x):
    """(..., T) -> (..., 65): log of the Welch power spectral density of each channel, segments of 256 samples with
    half overlap and a Hann window, each segment's mean removed, one-sided density (scipy.signal.welch defaults),
    bins from 0 to 25 Hz. A fixed transform with no learned part; EPS keeps the logarithm finite."""
    seg = x.unfold(-1, NFFT, HOP)
    seg = seg - seg.mean(-1, keepdim=True)
    win = torch.hann_window(NFFT, periodic=True, dtype=x.dtype, device=x.device)
    P = torch.fft.rfft(seg * win, dim=-1).abs().pow(2).mean(-2)[..., :N_BIN] / (FS * win.pow(2).sum())
    one_sided = torch.full((N_BIN,), 2.0, dtype=x.dtype, device=x.device)
    one_sided[0] = 1.0                                                     # the 0 Hz bin is not doubled
    return torch.log(P * one_sided + EPS)


class EncoderC(nn.Module):
    """Spectral network: the 12 log spectra (65 bins, 0 to 25 Hz) form a 12-channel input; three convolutions over
    frequency with 32, 64 and 128 filters, kernel 5, batch normalisation, ReLU; global average pooling."""

    def __init__(self, n_in=N_CH):
        super().__init__()
        layers, c = [], n_in
        for w in (32, 64, 128):
            layers += [nn.Conv1d(c, w, 5, 1, 2, bias=False), nn.BatchNorm1d(w), nn.ReLU()]
            c = w
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(welch_logpower(x)).mean(-1)


ENCODERS = {"A": EncoderA, "B": EncoderB, "C": EncoderC}


class DeepRaw(nn.Module):
    """(batch, 11, channels, T) -> (batch, n_out) logits. keep: (batch, 11) tasks kept in the attention mean
    (training only; None keeps all). n_clin > 0 adds the clinical branch of arm E1 (a linear layer of 16 units with
    ReLU, concatenated to the attention output before the final layer)."""

    def __init__(self, cand, n_out=2, n_in=N_CH, n_clin=0):
        super().__init__()
        self.cand, self.n_out, self.n_in, self.n_clin = cand, n_out, n_in, n_clin
        self.encoder = ENCODERS[cand](n_in)
        self.task = nn.Embedding(N_TASKS, EMB)
        self.attention = nn.Linear(EMB, 1)
        self.dropout = nn.Dropout(0.3)
        self.clinical = nn.Sequential(nn.Linear(n_clin, 16), nn.ReLU()) if n_clin else None
        self.head = nn.Linear(EMB + (16 if n_clin else 0), n_out)

    def forward(self, x, keep=None, clin=None):
        b, t, c, n = x.shape
        h = self.encoder(x.reshape(b * t, c, n)).reshape(b, t, EMB) + self.task.weight
        a = self.attention(h).squeeze(-1)
        if keep is not None:
            a = a.masked_fill(~keep, float("-inf"))
        z = self.dropout((torch.softmax(a, dim=1).unsqueeze(-1) * h).sum(1))
        if self.clinical is not None:
            z = torch.cat([z, self.clinical(clin)], dim=1)
        return self.head(z)


def n_params(cand, **kw):
    return sum(p.numel() for p in DeepRaw(cand, **kw).parameters())


# ------------------------------------------------------------------------------------------------ augmentation
def small_rotations(rng, n):
    """(n, 2, 3, 3): for each person and wrist, a rotation by an angle drawn uniformly from 0 to 15 degrees about an
    axis drawn uniformly on the sphere (Rodrigues' formula)."""
    ax = rng.normal(size=(n, 2, 3))
    ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
    th = np.deg2rad(rng.uniform(0.0, MAX_DEG, size=(n, 2)))[..., None, None]
    K = np.zeros((n, 2, 3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -ax[..., 2], ax[..., 1], -ax[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = ax[..., 2], -ax[..., 1], ax[..., 0]
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def draw_augment(rng, n, T, n_tasks=N_TASKS):
    """Every random number of one training batch, drawn in this order: crop starts (n, 11), rotations (n, 2, 3, 3),
    amplitude factors (n,), task-keep mask (n, 11). A person whose 11 tasks are all dropped (probability 1e-11)
    keeps them all."""
    start = rng.integers(0, T - CROP + 1, size=(n, n_tasks))
    R = small_rotations(rng, n)
    amp = rng.uniform(AMP[0], AMP[1], size=n)
    keep = rng.random((n, n_tasks)) >= P_TASK_DROP
    keep[~keep.any(1)] = True
    return start, R, amp, keep


def augment_raw(x, start, R):
    """x: (n, 11, C, T) unscaled signals. Each task is cropped to CROP consecutive samples from its start; with R,
    each wrist's 3-axis sensors (accelerometer and gyroscope alike) are turned by that wrist's rotation."""
    n, t, c, T = x.shape
    idx = torch.as_tensor(start, device=x.device)[:, :, None, None] + torch.arange(CROP, device=x.device)
    x = x.gather(-1, idx.expand(n, t, c, CROP))
    if R is not None:
        v = x.reshape(n, t, 2, c // 6, 3, CROP)                             # wrist, sensor, axis
        x = torch.einsum("pwij,ptwsjl->ptwsil", torch.as_tensor(R, dtype=x.dtype, device=x.device), v).reshape(n, t, c, CROP)
    return x


def make_batch(X, rows, scale, rng=None, rotate=True):
    """Scaled input for the given people. Without rng (validation, test): all 976 samples, nothing changed. With rng
    (training): crop and rotation on the unscaled signals (no rotation for candidate C), then the fold's scaling,
    then the person's amplitude factor; also returns the task-keep mask."""
    x = X[torch.as_tensor(np.asarray(rows), device=X.device)]
    mu, sd = scale[0][:, None], scale[1][:, None]
    if rng is None:
        return (x - mu) / sd, None
    start, R, amp, keep = draw_augment(rng, len(rows), x.shape[-1])
    x = (augment_raw(x, start, R if rotate else None) - mu) / sd
    return x * torch.as_tensor(amp, dtype=x.dtype, device=x.device)[:, None, None, None], torch.as_tensor(keep, device=x.device)


# ------------------------------------------------------------------------------------------------ fitting
def class_weights(y, n_classes=2):
    """Inverse to the class counts, scaled so that each class carries the same total weight and the weights of the
    people sum to their number."""
    return len(y) / (n_classes * np.bincount(y, minlength=n_classes).astype(float))


def weighted_ce(logits, y, w):
    """Class-weighted cross-entropy, the weighted mean over people (as torch's cross_entropy with weight=w)."""
    wi = w[y]
    return -(wi * torch.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)).sum() / wi.sum()


@torch.no_grad()
def logits_of(net, X, rows, scale, clin=None, chunk=32):
    net.eval()
    rows = np.asarray(rows)
    out = []
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        xb, _ = make_batch(X, r, scale)
        out.append(net(xb, None, None if clin is None else clin[torch.as_tensor(r, device=clin.device)]))
    return torch.cat(out)


def evaluate_loss(net, X, y_t, rows, scale, w, clin=None):
    return float(weighted_ce(logits_of(net, X, rows, scale, clin), y_t[torch.as_tensor(np.asarray(rows), device=y_t.device)], w))


def predict_proba(net, X, rows, scale, clin=None):
    """(people, n_out) softmax probabilities in evaluation mode: no augmentation, no task dropped, all 976 samples."""
    net = net.to(X.device)
    return torch.softmax(logits_of(net, X, rows, scale, clin), 1).double().cpu().numpy()


def dd_score(p):
    """Probability of DD; with the helper class of arm E3, P(DD) / (P(PD) + P(DD))."""
    return p[:, 1] if p.shape[1] == 2 else p[:, 1] / (p[:, 0] + p[:, 1])


def classes(score):
    """DD (1) when the mean probability of DD is above 0.5."""
    return (np.asarray(score) > 0.5).astype(int)


def fit_one(X, y, fit_rows, val_rows, seed, cand, scale, augment=True, clin=None, n_out=2,
            max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH):
    """Train one network with the fixed recipe of the preregistration, Section 4, on the device of X.
    X: (people, 11, C, T) unscaled; scale: the fold's channel means and SDs (training people only); y: labels.
    Class-weighted cross-entropy (weights from the fitting people); AdamW (lr 0.001, weight decay 0.01) with cosine
    decay to zero over max_epochs; batches of 32 people; early stopping on the validation loss with patience 12 and
    the best weights restored. Returns the network in evaluation mode and a log with the history of every epoch."""
    dev, t0 = X.device, time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit_rows, val_rows = np.asarray(fit_rows), np.asarray(val_rows)
    net = DeepRaw(cand, n_out, X.shape[2], 0 if clin is None else clin.shape[1]).to(dev)
    w = torch.as_tensor(class_weights(y[fit_rows], n_out), dtype=X.dtype, device=dev)
    y_t = torch.as_tensor(y, dtype=torch.long, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=0.0)
    hist, best, best_epoch, state, wait = [], math.inf, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        net.train()
        perm, tot, lr = rng.permutation(len(fit_rows)), 0.0, opt.param_groups[0]["lr"]
        for i in range(0, len(perm), batch):
            r = fit_rows[perm[i:i + batch]]
            xb, keep = make_batch(X, r, scale, rng if augment else None, rotate=cand != "C")
            rt = torch.as_tensor(r, device=dev)
            loss = weighted_ce(net(xb, keep, None if clin is None else clin[rt]), y_t[rt], w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(r)
        sched.step()
        vl = evaluate_loss(net, X, y_t, val_rows, scale, w, clin)
        hist.append({"epoch": epoch, "lr": lr, "train_loss": tot / len(perm), "val_loss": vl})
        if vl < best:
            best, best_epoch, wait = vl, epoch, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if state is None:
        raise RuntimeError(f"validation loss never finite (seed {seed}, candidate {cand})")
    net.load_state_dict(state)
    return net.eval(), {"cand": cand, "seed": int(seed), "n_fit": len(fit_rows), "n_val": len(val_rows), "epochs": epoch,
                        "best_epoch": best_epoch, "best_val_loss": best, "seconds": round(time.time() - t0, 2), "history": hist}


# ------------------------------------------------------------------------------------------------ choosing the encoder
def inner_splits(y, tr, seed, k=N_INNER):
    """Stratified k-fold split of the outer training people (seed 42 + 10 x split + fold)."""
    tr = np.asarray(tr)
    return [(tr[a], tr[b]) for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(tr)), y[tr])]


def choose(runs, candidates=CANDIDATES):
    """The candidate with the highest mean inner AUC; ties go to A, then C, then B."""
    means = {c: float(np.mean([r["inner_auc"] for r in runs if r["cand"] == c])) for c in candidates}
    return max([c for c in TIE_ORDER if c in candidates], key=lambda c: means[c]), means


def select_encoder(X, y, train_rows, seed, candidates=CANDIDATES, k_inner=N_INNER, runs=None, on_run=None):
    """Section 5: each candidate is trained once per inner fold (seed k = 0, the recipe of Section 4, scaling from the
    inner training people) and scored by AUC on the held-out inner part. Receives the outer training rows only.
    `runs` holds results already saved (resume); `on_run` is called after each new one."""
    train_rows = np.asarray(train_rows)
    allowed, runs = set(train_rows.tolist()), list(runs or [])
    done = {(r["cand"], r["inner_fold"]) for r in runs}
    for j, (itr, iva) in enumerate(inner_splits(y, train_rows, seed, k_inner)):
        assert set(itr.tolist()) <= allowed and set(iva.tolist()) <= allowed and not set(itr.tolist()) & set(iva.tolist())
        todo = [c for c in candidates if (c, j) not in done]
        if not todo:
            continue
        scale = channel_scale(X, itr)
        f, v = split_fit_val(y, itr, seed)
        for c in todo:
            net, log = fit_one(X, y, f, v, seed, c, scale)
            auc = roc_auc_score(y[iva], dd_score(predict_proba(net, X, iva, scale)))
            runs.append({"cand": c, "inner_fold": j, "inner_auc": float(auc),
                         **{k: log[k] for k in ("epochs", "best_epoch", "best_val_loss", "seconds", "n_fit", "n_val")}})
            if on_run:
                on_run(runs)
    return choose(runs, candidates)[0], runs


# ------------------------------------------------------------------------------------------------ saving and loading
def save_net(path, net, scale, log):
    path = pathlib.Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({"state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "mu": scale[0].detach().cpu(), "sd": scale[1].detach().cpu(),
                "config": {"cand": net.cand, "n_out": net.n_out, "n_in": net.n_in, "n_clin": net.n_clin}, "log": log}, tmp)
    tmp.replace(path)


def load_net(path, device=None):
    """The saved network in evaluation mode, its scaling constants and its log."""
    dev = device or torch.device("cpu")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net = DeepRaw(**ck["config"])
    net.load_state_dict(ck["state"])
    return net.to(dev).eval(), (ck["mu"].to(dev), ck["sd"].to(dev)), ck["log"]


def ckpt_path(models, arm, b, k):
    return pathlib.Path(models) / f"{arm}_split{b['split']}_fold{b['fold']}_seed{k}.pt"


def inner_path(models, b):
    return pathlib.Path(models) / f"inner_split{b['split']}_fold{b['fold']}.json"


def _write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------ one outer fold
def train_fold(X, y, b, design, models=MODELS_S3, arm="T4"):
    """Inner choice of the encoder (resume-safe), then the five final networks on the whole outer training set
    (seeds k = 0 to 4, each with its own early-stopping people). No outer test person is scored here."""
    tr, te = np.asarray(b["train_rows"]), np.asarray(b["test_rows"])
    assert not set(tr.tolist()) & set(te.tolist())
    models = pathlib.Path(models)
    models.mkdir(parents=True, exist_ok=True)
    ip, seed0 = inner_path(models, b), seed_of(b, 0)
    rec = json.loads(ip.read_text()) if ip.exists() else {"split": b["split"], "fold": b["fold"], "design": design, "runs": []}
    if rec["design"] != design:
        sys.exit(f"stop: {ip.name} was made with design {rec['design']}, not {design}")
    if "choice" not in rec:
        def save(runs):
            rec["runs"] = runs
            _write_json(ip, rec)
        choice, runs = select_encoder(X, y, tr, seed0, design["candidates"], design["inner_folds"], rec["runs"], save)
        rec.update(runs=runs, choice=choice, inner_means=choose(runs, design["candidates"])[1])
        _write_json(ip, rec)
    scale = channel_scale(X, tr)
    for k in range(N_SEEDS):
        p = ckpt_path(models, arm, b, k)
        if p.exists():
            continue
        seed = seed_of(b, k)
        f, v = split_fit_val(y, tr, seed)
        net, log = fit_one(X, y, f, v, seed, rec["choice"], scale)
        save_net(p, net, scale, {**log, "arm": arm, "split": b["split"], "fold": b["fold"], "k": k})
    return rec


def predict_fold(X, y, meta, b, models=MODELS_S3, arm="T4", name=NAME):
    """Loads the five saved networks of the fold and scores its test people: the mean probability of DD."""
    te = np.asarray(b["test_rows"])
    probs = []
    for k in range(N_SEEDS):
        net, scale, _ = load_net(ckpt_path(models, arm, b, k), X.device)
        probs.append(dd_score(predict_proba(net, X, te, scale)))
    s = np.mean(probs, axis=0)
    return pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": name, "row": te, "id": meta["id"].values[te],
                         "condition": meta["condition"].values[te], "y": y[te], "score": s, "pred": classes(s)})


def gpu():
    """Every stage 3 run on the PADS data uses the GPU; there is no CPU fallback. Numerical settings as in stage 2
    (embed.gpu): no TF32, deterministic cuDNN, no benchmarking."""
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available: stage 3 networks are never trained on the CPU")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda")


def append_rows(df, path=PRED_S3):
    """Add rows to out/predictions_s3.csv; rows of the same model names already there are replaced."""
    df = df[COLS]
    if path.exists():
        old = pd.read_csv(path, dtype={"id": str})
        df = pd.concat([old[~old["model"].isin(df["model"].unique())], df])
    df.to_csv(path, index=False)


def _now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")


def gpu_seconds(models=MODELS_S3, pattern="*"):
    """Training seconds of every saved network and inner run in the folder."""
    s = sum(float(r["seconds"]) for p in pathlib.Path(models).glob("inner_split*.json") for r in json.loads(p.read_text())["runs"])
    return s + sum(float(load_net(p)[2]["seconds"]) for p in pathlib.Path(models).glob(f"{pattern}_split*_seed*.pt"))


def _progress(models, design, n_done, n_all):
    recs = [json.loads(p.read_text()) for p in sorted(pathlib.Path(models).glob("inner_split*.json"))]
    recs = [r for r in recs if "choice" in r]
    counts = pd.Series([r["choice"] for r in recs]).value_counts().to_dict()
    means = {c: round(float(np.mean([x["inner_auc"] for r in recs for x in r["runs"] if x["cand"] == c])), 3)
             for c in design["candidates"] if recs}
    line = (f"- {_now()}: {n_done} of {n_all} folds trained; encoder chosen so far {counts}; mean inner AUC by candidate "
            f"{means}; GPU hours so far {gpu_seconds(models, 'T4') / 3600:.2f}\n")
    with open(PROGRESS, "a", encoding="utf-8") as fh:
        fh.write(line)
    print(line.strip(), flush=True)


# ------------------------------------------------------------------------------------------------ commands
def _data(dev):
    y, meta = people()
    return torch.from_numpy(raw_series(meta["id"])).to(dev), y, meta


def cmd_train(a):
    dev = gpu()
    design = {"inner_folds": a.inner_folds, "candidates": a.candidates}
    X, y, meta = _data(dev)
    folds = outer_folds()
    folds = folds[:a.limit] if a.limit else folds
    for i, b in enumerate(folds, 1):
        if all(ckpt_path(MODELS_S3, "T4", b, k).exists() for k in range(N_SEEDS)):
            continue
        t0 = time.time()
        rec = train_fold(X, y, b, design)
        print(f"fold split{b['split']} fold{b['fold']}: chose {rec['choice']} ({time.time() - t0:.0f} s)", flush=True)
        if i % 5 == 0 or i == len(folds):
            _progress(MODELS_S3, design, sum(all(ckpt_path(MODELS_S3, "T4", c, k).exists() for k in range(N_SEEDS))
                                             for c in outer_folds()), 50)


def cmd_timing(a):
    """Section 7: the first outer fold timed in full; projected T4 time = 50 x that fold."""
    b = outer_folds()[0]
    rec = json.loads(inner_path(MODELS_S3, b).read_text())
    inner = pd.DataFrame(rec["runs"])
    final = [load_net(ckpt_path(MODELS_S3, "T4", b, k))[2] for k in range(N_SEEDS)]
    fold_s = inner["seconds"].sum() + sum(f["seconds"] for f in final)
    per_cand = inner.groupby("cand")["seconds"].mean()
    ratio = np.mean([f["seconds"] / f["epochs"] for f in final]) / np.mean(
        [r["seconds"] / r["epochs"] for r in rec["runs"] if r["cand"] == rec["choice"]])
    worst = inner["seconds"].sum() + N_SEEDS * per_cand.max() * ratio
    out = pd.DataFrame([{"inner_folds": rec["design"]["inner_folds"], "candidates": rec["design"]["candidates"],
                         "fold_choice": rec["choice"], "inner_seconds": inner["seconds"].sum(),
                         **{f"inner_seconds_per_network_{c}": v for c, v in per_cand.items()},
                         "final_seconds": sum(f["seconds"] for f in final), "fold_seconds": fold_s,
                         "projected_T4_gpu_hours": 50 * fold_s / 3600,
                         "projected_T4_gpu_hours_if_slowest_candidate_chosen": 50 * worst / 3600}])
    TABLES.mkdir(exist_ok=True)
    out.to_csv(TABLES / "s3_timing.csv", index=False)
    print(out.T.to_string())


def cmd_shuffled(a):
    """Section 7: repeat 0, five folds, candidate A, one seed (k = 0), training labels permuted with seed 42 (as the
    stage 2 control). The test people keep their true labels. Mean test AUC must lie between 0.40 and 0.60."""
    dev = gpu()
    X, y, meta = _data(dev)
    models = MODELS_S3 / "shuffled"
    models.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in [b for b in outer_folds() if b["split"] == 0]:
        tr, te = b["train_rows"], b["test_rows"]
        yy = y.copy()
        yy[tr] = np.random.default_rng(42).permutation(y[tr])
        p = ckpt_path(models, "shuffled", b, 0)
        scale = channel_scale(X, tr)
        if not p.exists():
            seed = seed_of(b, 0)
            f, v = split_fit_val(yy, tr, seed)
            net, log = fit_one(X, yy, f, v, seed, "A", scale)
            save_net(p, net, scale, {**log, "arm": "shuffled", "split": b["split"], "fold": b["fold"], "k": 0})
        net, sc, log = load_net(p, dev)
        rows.append({"split": b["split"], "fold": b["fold"], "auc": roc_auc_score(y[te], dd_score(predict_proba(net, X, te, sc))),
                     "epochs": log["epochs"], "seconds": log["seconds"]})
    df = pd.DataFrame(rows)
    m = float(df["auc"].mean())
    df = pd.concat([df, pd.DataFrame([{"split": "mean", "fold": "", "auc": m, "epochs": df["epochs"].mean(),
                                       "seconds": df["seconds"].sum()}])], ignore_index=True)
    TABLES.mkdir(exist_ok=True)
    df.to_csv(TABLES / "s3_shuffled.csv", index=False)
    print(df.to_string())
    if not 0.40 <= m <= 0.60:
        sys.exit(f"stop: shuffled-label mean AUC {m:.3f} is outside 0.40 to 0.60; something leaks")
    print(f"shuffled-label check passed: mean AUC {m:.3f}")


def cmd_predict(a):
    dev = gpu()
    X, y, meta = _data(dev)
    folds = outer_folds()
    missing = [ckpt_path(MODELS_S3, "T4", b, k).name for b in folds for k in range(N_SEEDS)
               if not ckpt_path(MODELS_S3, "T4", b, k).exists()]
    if missing:
        sys.exit(f"stop: {len(missing)} of 250 final networks are missing (first: {missing[0]}); T4 needs all 50 folds")
    df = pd.concat([predict_fold(X, y, meta, b) for b in folds], ignore_index=True)
    append_rows(df)
    print("predicted", NAME, "for", df.groupby(["split", "fold"]).ngroups, "folds,", len(df), "rows")


def cmd_log(a):
    rows = []
    for p in sorted(MODELS_S3.glob("T4_split*_seed*.pt")):
        lg = load_net(p)[2]
        rows += [{"arm": lg["arm"], "split": lg["split"], "fold": lg["fold"], "k": lg["k"], "cand": lg["cand"],
                  "best_epoch": lg["best_epoch"], **h} for h in lg["history"]]
    TABLES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / "s3_history.csv", index=False)
    inner = [{"split": r["split"], "fold": r["fold"], "choice": r.get("choice", ""), **x}
             for p in sorted(MODELS_S3.glob("inner_split*.json")) for r in [json.loads(p.read_text())] for x in r["runs"]]
    pd.DataFrame(inner).sort_values(["split", "fold", "inner_fold", "cand"]).to_csv(TABLES / "s3_inner.csv", index=False)
    print("history rows", len(rows), "inner runs", len(inner))


def cmd_smoke(a):
    """Synthetic data of the real shape (20 people, 11 x 12 x 976), one fold: inner choice, five final networks,
    prediction from the saved networks. Written to out/models/s3_smoke/; nothing here is a result."""
    dev = gpu()
    rng = np.random.default_rng(0)
    X = torch.from_numpy(rng.normal(size=(20, N_TASKS, N_CH, T_FULL)).astype(np.float32)).to(dev)
    y = np.array([0, 1] * 10)
    meta = pd.DataFrame({"id": [f"{i:03d}" for i in range(20)], "condition": np.where(y == 1, "DD", "PD")})
    b = {"split": 0, "fold": 0, "test_rows": np.arange(16, 20), "train_rows": np.arange(16)}
    models = OUT / "models" / "s3_smoke"
    t0 = time.time()
    rec = train_fold(X, y, b, {"inner_folds": N_INNER, "candidates": CANDIDATES}, models=models)
    df = predict_fold(X, y, meta, b, models=models)
    print("smoke: choice", rec["choice"], "inner runs", len(rec["runs"]), "rows", len(df), "scores in [0,1]",
          bool(df["score"].between(0, 1).all()), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "train", "timing", "shuffled", "predict", "log"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inner-folds", type=int, default=N_INNER, choices=[3, 2])
    ap.add_argument("--candidates", default=CANDIDATES, choices=["ABC", "AC"])
    a = ap.parse_args()
    if a.stage in ("train", "predict") and not (a.all or a.limit):
        ap.error("give --all (or --limit n for train)")
    {"smoke": cmd_smoke, "train": cmd_train, "timing": cmd_timing, "shuffled": cmd_shuffled, "predict": cmd_predict,
     "log": cmd_log}[a.stage](a)
