# src/finetune_gyro.py
"""Exploratory check added after the follow-up results were known (not in PREREGISTRATION.md).
Scratch_gyro_net: the Scratch_net recipe of src/finetune.py with the three gyroscope channels of each wrist added to
the three accelerometer channels. Same folds, seeds, early-stopping people, optimiser, augmentation and stopping rule;
random starting weights and BatchNorm in training mode, as for Scratch_net. The changes are the input (6 channels),
the first convolution (6 input channels) and one gyroscope scale per fold from the training people.
The widened first convolution uses PyTorch's default initialisation, so the starting weights are not the same draws
as for Scratch_net.
src/finetune.py is imported, not copied (course version: Scratch_net only).
GPU only. `train` fits and saves to out/models_extra/ and skips runs whose file exists; `predict` only loads;
`log` writes out/v2_extra_gyro_log.csv; `table` reads predictions only.
Usage: python src/finetune_gyro.py train [--seeds 5] [--limit n] ; python src/finetune_gyro.py predict
       python src/finetune_gyro.py log ; python src/finetune_gyro.py table"""
import sys, pathlib, argparse, time, copy
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.signal import resample_poly
from config import OUT, DATA
from data import load
from features import TASKS, CHANNELS
from scratch_encoder import gpu, encoder, ACC
import finetune as FT
from analysis_v2 import load_predictions, fold_metrics, paired_test
from extra_io import EXTRA, MODELS_X, append_extra
import v2io

NAME, PREFIX = "Scratch_gyro_net", "scratchgyro"
GYR = np.array([CHANNELS.index(f"{t}_Rotation_{w}_{a}") for t in TASKS for w in ("LeftWrist", "RightWrist")
                for a in "XYZ"]).reshape(11, 2, 3)
LEAK_STOP = 0.85                                     # leakage stop threshold for shuffled-label check


def six_channel_recordings_one(data):
    """(132, 976) at 100 Hz -> (11, 2, 6, 300) float32 at 30 Hz: accelerometer X, Y, Z (g), then gyroscope X, Y, Z
    (rad/s) of each wrist. Same resampling and padding as scratch_encoder.accel_recordings; no rescaling here."""
    d = np.asarray(data, dtype=np.float64)
    x = resample_poly(np.concatenate([d[ACC], d[GYR]], axis=2), 3, 10, axis=-1)
    return np.pad(x, [(0, 0)] * 3 + [(0, 300 - x.shape[-1])], mode="reflect").astype(np.float32)


def recordings6(meta):
    """(people, 11, 2, 6, 300) in meta order."""
    return np.stack([six_channel_recordings_one(np.fromfile(DATA / "movement" / f"{int(i):03d}_ml.bin", dtype=np.float32).reshape(-1, 976))
                     for i in meta["id"]])


def gyro_scale(R6, rows):
    """One number per fold, from the training people only: SD of the accelerometer values / SD of the gyroscope values."""
    R = R6[rows]
    return float(R[:, :, :, :3].std() / R[:, :, :, 3:].std())


def scaled(R6, s):
    out = R6.copy(); out[:, :, :, 3:] *= s
    return out


def widen_first_conv(enc, in_channels=6):
    """Replace the encoder's first Conv1d (3 input channels) by a fresh one with in_channels inputs and otherwise the
    same settings. Used only on randomly initialised encoders."""
    name, old = next((n, m) for n, m in enc.named_modules() if isinstance(m, nn.Conv1d))
    assert old.in_channels == 3, f"first Conv1d {name} has {old.in_channels} input channels, expected 3"
    new = nn.Conv1d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding, old.dilation, old.groups,
                    old.bias is not None, old.padding_mode)
    parent, _, child = name.rpartition(".")
    setattr(enc.get_submodule(parent) if parent else enc, child, new)
    return enc


class GyroPersonNet(FT.PersonNet):
    """FT.PersonNet for (batch, 11, 2, 6, 300): each recording enters the encoder with its six channels."""

    def recording_logits(self, x):
        return self.head(self.encoder(x.reshape(-1, x.shape[-2], x.shape[-1])).flatten(1)).reshape(len(x), 11, 2)


def apply_augment6(x, R, swap):
    """FT.apply_augment for six channels: a wrist's rotation turns its accelerometer and gyroscope vectors alike
    (both are measured in the same sensor frame); then the wrists are swapped where `swap` is true."""
    b, t, w, c, n = x.shape
    v = x.reshape(b, t, w, 2, 3, n)
    out = torch.einsum("bwij,btwsjn->btwsin", torch.as_tensor(R, dtype=x.dtype, device=x.device), v).reshape(b, t, w, c, n)
    return torch.where(torch.as_tensor(swap, device=x.device)[:, None, None, None, None], out.flip(2), out)


def augment6(x, rng):
    """Draws its random numbers in the same order as FT.augment, so each batch gets the same rotations and swaps."""
    return apply_augment6(x, FT.rotations(rng, len(x)), rng.random(len(x)) < 0.5)


def fit_one_gyro(R, y, fit_rows, val_rows, seed, max_epochs=50, patience=8):
    """FT.fit_one with the two lines marked `# gyro` changed (checked in tests/test_finetune_gyro.py).
    R: (people, 11, 2, 6, 300) float32 on the CPU, gyroscope already scaled; y: labels (1 = DD)."""
    dev = gpu(); torch.manual_seed(seed); rng = np.random.default_rng(seed); t0 = time.time()
    net = GyroPersonNet(widen_first_conv(encoder()), freeze_bn=False).to(dev)   # gyro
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
            loss = loss_fn(net(augment6(X[idx], rng)), Y[idx])          # gyro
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


def path(b, k):
    return MODELS_X / f"{PREFIX}_split{b['split']}_fold{b['fold']}_seed{k}.pt"


def train(a):
    _, y, meta = load("pd_vs_dd"); R6 = recordings6(meta); MODELS_X.mkdir(exist_ok=True)
    bs = v2io.bundles(a.shard, a.nshards); bs = bs[:a.limit] if a.limit else bs
    for b in bs:
        tr = b["train_rows"]; s = gyro_scale(R6, tr); Rs = scaled(R6, s)
        for k in range(a.seeds):
            p = path(b, k)
            if p.exists():
                continue
            seed = FT.seed_of(b, k); f, v = FT.split_fit_val(y, tr, seed)       # the same people as Scratch_net
            net, log = fit_one_gyro(Rs, y, f, v, seed)
            if not np.isfinite(log["best_val_loss"]):
                sys.exit(f"stop: validation loss is not finite for {p.name}; nothing saved (non-finite loss stop rule)")
            state = {n: (t.half() if t.is_floating_point() else t).cpu() for n, t in net.state_dict().items()}
            tmp = p.with_suffix(".tmp")
            torch.save({"state": state, "gyro_scale": s, "log": {"split": int(b["split"]), "fold": int(b["fold"]), "k": k,
                        "network": NAME, "seed": seed, "gyro_scale": s, **log}}, tmp)
            tmp.replace(p)
            print("done", p.name, log, flush=True)


def load_net(b, k):
    ck = torch.load(path(b, k), weights_only=True)
    m = GyroPersonNet(widen_first_conv(encoder()), freeze_bn=False)
    m.load_state_dict(ck["state"])
    return m, float(ck["gyro_scale"])


def predict(a):
    _, y, meta = load("pd_vs_dd"); R6 = recordings6(meta); frames = []
    for b in v2io.bundles():
        te = v2io.test_rows(b, len(y)); nets = [load_net(b, k) for k in range(a.seeds)]
        assert len({s for _, s in nets}) == 1, "the seeds of one fold must share one gyroscope scale"
        Rs = scaled(R6, nets[0][1])
        s = np.mean([FT.scores(net, Rs, te) for net, _ in nets], axis=0)            # mean of the sigmoid outputs
        frames.append(pd.DataFrame({"split": b["split"], "fold": b["fold"], "model": NAME, "row": te, "id": meta["id"].values[te],
                                    "condition": meta["condition"].values[te], "y": y[te], "score": s, "pred": (s > 0.5).astype(int)}))
    append_extra(pd.concat(frames, ignore_index=True))
    print("predicted", NAME, "from", len(frames), "folds")


def write_log():
    rows = [torch.load(p, weights_only=True)["log"] for p in sorted(MODELS_X.glob(f"{PREFIX}_split*_seed*.pt"))]
    pd.DataFrame(rows).sort_values(["split", "fold", "k"]).to_csv(OUT / "v2_extra_gyro_log.csv", index=False)
    print("log of", len(rows), "runs")


def table():
    P = pd.concat([load_predictions(), pd.read_csv(EXTRA, dtype={"id": str})], ignore_index=True)
    fm = fold_metrics(P[P["model"].isin([NAME, "Scratch_net", "LDA"])])
    rows = [{"new": NAME, "base": b, "metric": "auc", **paired_test(fm, NAME, b, "auc")} for b in ("Scratch_net", "LDA")]
    means = fm.groupby("model")[["auc", "balanced_accuracy"]].mean().reset_index()
    out = pd.concat([pd.DataFrame(rows), means.rename(columns={"model": "new"}).assign(base="", metric="fold mean")], ignore_index=True)
    out.to_csv(OUT / "tables" / "v2_extra_gyro.csv", index=False)
    print(out.round(3).to_string())
    m = float(means.set_index("model").loc[NAME, "auc"])
    if m > LEAK_STOP:
        sys.exit(f"stop: {NAME} mean AUC {m:.3f} is above {LEAK_STOP}; audit for leakage before anything is written up")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "predict", "log", "table"])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"train": lambda: train(a), "predict": lambda: predict(a), "log": write_log, "table": table}[a.stage]()
