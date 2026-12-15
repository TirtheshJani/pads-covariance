"""Exploratory network of the follow-up, Scratch_net: the harnet10 architecture trained from random weights on the 22
accelerometer recordings of each person (PREREGISTRATION.md section 5, optional rung 4). Course version:
the pretrained network of test T3 and its shuffled-label control were removed, because the course does not allow
pretrained models (excluded from this submission).
Every network here trains and predicts on the GPU; there is no CPU path.
`train` fits and saves state dicts to out/models_v2/ and skips runs whose file exists; `predict` only loads;
`log` writes out/v2_ft_log.csv from the saved runs.
Usage: python finetune.py train [--seeds 5] [--shard i --nshards n] [--limit n]
       python finetune.py predict [--seeds 5] ; python finetune.py log"""
import sys, pathlib, argparse, time, copy
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedShuffleSplit
from config import OUT
from data import load
from scratch_encoder import gpu, encoder, recordings
import v2io

MODELS = OUT / "models_v2"
NETS = {"scratch": ("scratch", "Scratch_net")}                                    # file prefix, model name


class PersonNet(nn.Module):
    """One logit per person from (batch, 11, 2, 3, 300): the encoder and Linear(1024, 1) give a logit z for each
    recording; person logit = bias + sum over tasks of softmax(a)_task x mean of z over the two wrists."""

    def __init__(self, enc, freeze_bn=False):
        super().__init__()
        self.encoder, self.freeze_bn = enc, freeze_bn
        self.head = nn.Linear(1024, 1)
        self.a = nn.Parameter(torch.zeros(11))
        self.bias = nn.Parameter(torch.zeros(1))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:                                   # BatchNorm keeps its statistics (not used by Scratch_net)
            for m in self.encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def recording_logits(self, x):
        return self.head(self.encoder(x.reshape(-1, 3, x.shape[-1])).flatten(1)).reshape(len(x), 11, 2)

    def forward(self, x):
        return self.bias + (torch.softmax(self.a, 0) * self.recording_logits(x).mean(2)).sum(1)


def rotations(rng, n):
    """(n, 2, 3, 3): one random 3-D rotation (uniform, determinant +1) for each wrist of each person."""
    Q, R = np.linalg.qr(rng.normal(size=(n, 2, 3, 3)))
    Q = Q * np.sign(np.diagonal(R, axis1=-2, axis2=-1))[..., None, :]
    Q[..., 0] *= np.linalg.det(Q)[..., None]
    return Q


def apply_augment(x, R, swap):
    """Rotate all recordings of a wrist by that wrist's rotation, then swap the two wrists where `swap` is true."""
    out = torch.einsum("bwij,btwjn->btwin", torch.as_tensor(R, dtype=x.dtype, device=x.device), x)
    return torch.where(torch.as_tensor(swap, device=x.device)[:, None, None, None, None], out.flip(2), out)


def augment(x, rng):
    """Training people only, drawn anew for every batch of every epoch. No time-warping and no rescaling."""
    return apply_augment(x, rotations(rng, len(x)), rng.random(len(x)) < 0.5)


def split_fit_val(y, tr, seed):
    """20% of the outer training people for early stopping. A person (all 22 recordings) is on one side only.
    Math: PRML section 5.5.2 (see docs/MATH_NOTES.md)"""
    f, v = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(tr, y[tr]))
    return tr[f], tr[v]


def fit_one(R, y, fit_rows, val_rows, seed, max_epochs=50, patience=8):
    """Train one network. R: (people, 11, 2, 3, 300) float32 on the CPU; y: labels (1 = DD).
    patience=None trains for max_epochs without a validation set. Returns the network and a log dict.
    Math: PRML section 5.5.2 (see docs/MATH_NOTES.md)"""
    dev = gpu(); torch.manual_seed(seed); rng = np.random.default_rng(seed); t0 = time.time()
    net = PersonNet(encoder(), freeze_bn=False).to(dev)
    X = torch.from_numpy(R[fit_rows]).to(dev); Y = torch.as_tensor(y[fit_rows], dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y[fit_rows] == 0).sum() / (y[fit_rows] == 1).sum()), device=dev))
    opt = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": 1e-4},
                             {"params": [*net.head.parameters(), net.a, net.bias], "lr": 1e-3}], weight_decay=1e-2)
    if patience is not None:
        Xv = torch.from_numpy(R[val_rows]).to(dev); Yv = torch.as_tensor(y[val_rows], dtype=torch.float32, device=dev)
    best, state, wait, train_loss = float("inf"), None, 0, float("nan")
    for epoch in range(1, max_epochs + 1):
        net.train(); perm = rng.permutation(len(fit_rows)); tot = 0.0
        for i in range(0, len(perm), 16):
            idx = torch.as_tensor(perm[i:i + 16], device=dev)
            loss = loss_fn(net(augment(X[idx], rng)), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
        train_loss = tot / len(perm)
        if patience is None:
            continue
        net.eval()
        with torch.no_grad():
            vl = float(loss_fn(torch.cat([net(Xv[i:i + 64]) for i in range(0, len(Xv), 64)]), Yv))
        if vl < best:
            best, state, wait = vl, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if state is not None:
        net.load_state_dict(state)                           # best weights restored
    return net.eval(), {"epochs": epoch, "best_val_loss": best, "last_train_loss": train_loss, "seconds": round(time.time() - t0, 1)}


def scores(net, R, rows):
    """Sigmoid outputs of one network for the given people."""
    dev = gpu(); net = net.to(dev).eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(torch.from_numpy(R[rows[i:i + 64]]).to(dev))) for i in range(0, len(rows), 64)]).cpu().numpy()


def seed_of(b, k):
    return 42 + 10 * int(b["split"]) + int(b["fold"]) + 1000 * k


def path(net, b, k):
    return MODELS / f"{NETS[net][0]}_split{b['split']}_fold{b['fold']}_seed{k}.pt"


def _folds(a):
    bs = v2io.bundles(a.shard, a.nshards)
    return bs[:a.limit] if a.limit else bs


def train(a):
    X, y, meta = load("pd_vs_dd"); R = recordings(meta); MODELS.mkdir(exist_ok=True)
    for b in _folds(a):
        tr = b["train_rows"]
        for k in range(a.seeds):
            if path(a.net, b, k).exists():
                continue
            seed = seed_of(b, k); f, v = split_fit_val(y, tr, seed)
            net, log = fit_one(R, y, f, v, seed)
            state = {n: (t.half() if t.is_floating_point() else t).cpu() for n, t in net.state_dict().items()}
            tmp = path(a.net, b, k).with_suffix(".tmp")
            torch.save({"state": state, "log": {"split": int(b["split"]), "fold": int(b["fold"]), "k": k, "network": NETS[a.net][1],
                                                 "seed": seed, **log}}, tmp)
            tmp.replace(path(a.net, b, k))
            print("done", path(a.net, b, k).name, log, flush=True)


def load_net(net, b, k):
    m = PersonNet(encoder(), freeze_bn=False)
    m.load_state_dict(torch.load(path(net, b, k), weights_only=True)["state"])
    return m


def predict(a):
    X, y, meta = load("pd_vs_dd"); R = recordings(meta); frames = []; a.shard, a.nshards, a.limit = 0, 1, 0
    for b in _folds(a):
        te = v2io.test_rows(b, len(y)); ks = range(a.seeds)
        s = np.mean([scores(load_net(a.net, b, k), R, te) for k in ks], axis=0)          # mean of the sigmoid outputs
        frames.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": NETS[a.net][1], "row": te, "id": meta["id"].values[te],
                                    "condition": meta["condition"].values[te], "y": y[te], "score": s, "pred": (s > 0.5).astype(int)}))
    v2io.append_predictions(pd.concat(frames, ignore_index=True))
    print("predicted", NETS[a.net][1], "from", len(frames), "folds")


def write_log():
    rows = [torch.load(p, weights_only=True)["log"] for p in sorted(MODELS.glob("scratch_*_seed*.pt"))]
    pd.DataFrame(rows).sort_values(["network", "split", "fold", "k"]).to_csv(OUT / "v2_ft_log.csv", index=False)
    print("log of", len(rows), "runs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "predict", "log"])
    ap.add_argument("--net", choices=list(NETS), default="scratch"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"train": train, "predict": predict}.get(a.stage, lambda a: write_log())(a)
