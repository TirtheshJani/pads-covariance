import numpy as np
import joblib
import pytest
import torch
import finetune as FT
from scratch_encoder import gpu, encoder
from config import OUT
from data import load


def people(n, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, (n, 11, 2, 3, 300)).astype(np.float32)


def test_forward_shape_and_plain_mean_when_a_is_zero():
    dev = gpu(); net = FT.PersonNet(encoder()).to(dev).eval(); x = torch.from_numpy(people(4)).to(dev)
    with torch.no_grad():
        net.bias.fill_(0.3)
        out, z = net(x), net.recording_logits(x)
        assert out.shape == (4,) and z.shape == (4, 11, 2)
        assert torch.allclose(out, 0.3 + z.reshape(4, 22).mean(1), atol=1e-6)
        net.a[2] = 30.0                                              # all the weight on task 2
        assert torch.allclose(net(x), 0.3 + z[:, 2].mean(1), atol=1e-5)


def test_augment_rotates_each_wrist_once_and_keeps_vector_length():
    x = torch.from_numpy(people(5)); rng = np.random.default_rng(1)
    R = FT.rotations(rng, 5)
    assert np.allclose(R @ R.transpose(0, 1, 3, 2), np.eye(3), atol=1e-12) and np.allclose(np.linalg.det(R), 1)
    y = FT.apply_augment(x, R, np.zeros(5, bool))
    assert torch.allclose(y.norm(dim=3), x.norm(dim=3), atol=1e-5)               # length of every sample
    for b in range(5):
        for w in range(2):
            for t in range(11):                                                  # the same rotation for every task of a wrist
                assert torch.allclose(y[b, t, w], torch.as_tensor(R[b, w], dtype=torch.float32) @ x[b, t, w], atol=1e-5)
    assert not np.allclose(R[:, 0], R[:, 1])                                     # the two wrists get different rotations
    z = FT.augment(x, np.random.default_rng(2))
    assert z.shape == x.shape and torch.allclose(torch.sort(z.norm(dim=3).sum(-1), dim=2)[0], torch.sort(x.norm(dim=3).sum(-1), dim=2)[0], rtol=1e-4)


def test_swap_exchanges_the_wrist_blocks():
    x = torch.from_numpy(people(3)); R = np.tile(np.eye(3), (3, 2, 1, 1))
    y = FT.apply_augment(x, R, np.array([True, False, True]))
    assert torch.equal(y[0, :, 0], x[0, :, 1]) and torch.equal(y[0, :, 1], x[0, :, 0])
    assert torch.equal(y[1], x[1]) and torch.equal(y[2, :, 0], x[2, :, 1])


def test_validation_people_are_separate_and_inside_training():
    X, y, meta = load("pd_vs_dd")
    for name in ("split0_fold0", "split7_fold3"):
        b = joblib.load(OUT / "models" / "pd_vs_dd" / f"{name}.joblib"); tr = b["train_rows"]; te = np.setdiff1d(np.arange(390), tr)
        for k in range(5):
            f, v = FT.split_fit_val(y, tr, FT.seed_of(b, k))
            assert not set(f) & set(v) and set(f) | set(v) == set(tr) and not (set(f) | set(v)) & set(te)
            assert len(v) == 63 and abs(y[v].mean() - y[tr].mean()) < 0.02
    assert FT.seed_of({"split": 3, "fold": 2}, 4) == 42 + 30 + 2 + 4000


def test_scratch_net_trains_its_batchnorm():
    net = FT.PersonNet(encoder()).train()
    bns = [m for m in net.encoder.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    assert len(bns) == 21 and all(m.training for m in bns) and not net.freeze_bn


def test_only_the_network_from_random_weights_is_left():
    assert FT.NETS == {"scratch": ("scratch", "Scratch_net")}


def toy(n=40):
    R = people(n); y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    R[y == 1, :, :, 0] += 0.1 * np.sin(2 * np.pi * 5 * np.arange(300) / 30).astype(np.float32)     # DD: a 5 Hz component
    return R, y


def test_same_seed_gives_the_same_scores():
    R, y = toy(); f, v, te = np.arange(0, 24), np.arange(24, 32), np.arange(32, 40)
    a = FT.scores(FT.fit_one(R, y, f, v, seed=7, max_epochs=3)[0], R, te)
    b = FT.scores(FT.fit_one(R, y, f, v, seed=7, max_epochs=3)[0], R, te)
    c = FT.scores(FT.fit_one(R, y, f, v, seed=8, max_epochs=3)[0], R, te)
    assert np.abs(a - b).max() < 1e-4 and np.abs(a - c).max() > 1e-4
    assert ((a >= 0) & (a <= 1)).all()
    net = FT.fit_one(R, y, f, v, seed=7, max_epochs=3)[0]           # saved weights are float16: the scores barely move
    half = FT.PersonNet(encoder()); half.load_state_dict({n: (t.half() if t.is_floating_point() else t).cpu() for n, t in net.state_dict().items()})
    assert np.abs(FT.scores(half, R, te) - a).max() < 5e-3


def test_overfits_sixteen_people():
    X, y, meta = load("pd_vs_dd"); from scratch_encoder import recordings
    rows = np.r_[np.where(y == 0)[0][:8], np.where(y == 1)[0][:8]]
    R = recordings(meta.iloc[rows]); net, log = FT.fit_one(R, y[rows], np.arange(16), None, seed=0, max_epochs=40, patience=None)
    assert log["epochs"] == 40 and log["last_train_loss"] < 0.1
