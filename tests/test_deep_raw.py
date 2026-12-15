# tests/test_deep_raw.py
"""Tests for src/deep_raw.py (stage 3, PREREGISTRATION_STAGE3.md).
Everything here runs on the CPU with tiny synthetic data. The study itself runs only on the GPU."""
import importlib
import sys
import numpy as np
import pytest
import torch
from scipy import signal
import deep_raw as D
import finetune
from features import CHANNELS, TASKS


def synth(n=8, T=976, seed=0, C=12):
    X = torch.from_numpy(np.random.default_rng(seed).normal(size=(n, 11, C, T)).astype(np.float32))
    return X, np.array([0, 1] * (n // 2))


def same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


# ---------------------------------------------------------------- input
def test_channel_order_is_left_then_right_wrist_accelerometer_then_gyroscope():
    assert D.CH12.shape == (11, 12)
    for t, task in enumerate(TASKS):
        want = [f"{task}_{s}_{w}_{a}" for w in ("LeftWrist", "RightWrist") for s in ("Acceleration", "Rotation") for a in "XYZ"]
        assert [CHANNELS[i] for i in D.CH12[t]] == want


def test_raw_one_reads_the_132_by_976_series_without_resampling(tmp_path):
    d = np.arange(132 * 976, dtype=np.float32).reshape(132, 976)
    p = tmp_path / "001_ml.bin"
    d.tofile(p)
    x = D.raw_one(p)
    assert x.shape == (11, 12, 976) and x.dtype == np.float32
    assert np.array_equal(x, d[D.CH12])


def test_outer_folds_are_the_50_folds_of_folds_csv():
    fo = D.outer_folds()
    assert len(fo) == 50 and [(b["split"], b["fold"]) for b in fo[:6]] == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0)]
    for b in fo:
        assert len(b["test_rows"]) == 78 and len(b["train_rows"]) == 312
        assert not set(b["test_rows"].tolist()) & set(b["train_rows"].tolist())
    for s in range(10):
        assert sorted(np.concatenate([b["test_rows"] for b in fo if b["split"] == s]).tolist()) == list(range(390))


# ---------------------------------------------------------------- shapes
@pytest.mark.parametrize("cand", ["A", "B", "C"])
@pytest.mark.parametrize("T", [976, 768])
def test_each_encoder_maps_12_channels_to_128_numbers(cand, T):
    torch.manual_seed(0)
    enc = D.ENCODERS[cand]().eval()
    with torch.no_grad():
        assert enc(torch.randn(3, 12, T)).shape == (3, 128)


@pytest.mark.parametrize("cand", ["A", "B", "C"])
def test_model_maps_11_task_tensors_to_two_outputs(cand):
    net = D.DeepRaw(cand).eval()
    with torch.no_grad():
        assert net(torch.randn(2, 11, 12, 976)).shape == (2, 2)
    assert D.n_params(cand) == sum(p.numel() for p in net.parameters())


def test_model_variants_needed_by_the_exploratory_arms():
    with torch.no_grad():
        net = D.DeepRaw("A", n_out=3, n_in=6, n_clin=34).eval()                    # E1 clinical, E3 helper class, E5 accelerometer
        assert net(torch.randn(2, 11, 6, 976), None, torch.randn(2, 34)).shape == (2, 3)


# ---------------------------------------------------------------- candidate C
def test_spectrum_of_a_5_hz_sine_peaks_in_the_5_hz_bin_and_stops_at_25_hz():
    t = np.arange(976) / 100.0
    x = torch.from_numpy(np.sin(2 * np.pi * 5.0 * t).astype(np.float32))[None, None].repeat(1, 12, 1)
    P = D.welch_logpower(x)
    assert P.shape == (1, 12, 65) and len(D.FREQS) == 65 and D.FREQS[-1] == 25.0 and (D.FREQS <= 25.0).all()
    assert abs(D.FREQS[int(P[0, 0].argmax())] - 5.0) <= 100 / 256 / 2


def test_spectrum_equals_scipy_welch():
    x = np.random.default_rng(0).normal(size=(2, 12, 976))
    for T in (976, 768):
        f, Pxx = signal.welch(x[..., :T], fs=100, window="hann", nperseg=256, noverlap=128, detrend="constant",
                              scaling="density", axis=-1)
        ours = D.welch_logpower(torch.from_numpy(x[..., :T])).numpy()
        assert np.allclose(ours, np.log(Pxx[..., f <= 25.0] + D.EPS), rtol=0, atol=1e-9)


# ---------------------------------------------------------------- scaling
def test_channel_scale_pools_people_tasks_and_time_per_channel():
    X, _ = synth(6)
    mu, sd = D.channel_scale(X, np.arange(4))
    ref = X[:4].double().permute(2, 0, 1, 3).reshape(12, -1)
    assert torch.allclose(mu.double(), ref.mean(1), atol=1e-6) and torch.allclose(sd.double(), ref.std(1, correction=0), atol=1e-6)


def test_scaling_and_training_use_the_training_rows_only():
    X, y = synth(12)
    tr, te = np.arange(8), np.arange(8, 12)
    X2 = X.clone()
    X2[torch.as_tensor(te)] = torch.randn(4, 11, 12, 976) * 50.0                 # the test people's signals become noise
    s1, s2 = D.channel_scale(X, tr), D.channel_scale(X2, tr)
    assert torch.equal(s1[0], s2[0]) and torch.equal(s1[1], s2[1])
    n1, _ = D.fit_one(X, y, tr[:6], tr[6:], 7, "A", s1, max_epochs=2)
    n2, _ = D.fit_one(X2, y, tr[:6], tr[6:], 7, "A", s2, max_epochs=2)
    assert same_weights(n1, n2)


# ---------------------------------------------------------------- augmentation
def test_training_batches_are_augmented_and_evaluation_batches_are_not():
    X, _ = synth(4)
    scale = D.channel_scale(X, np.arange(4))
    xb, keep = D.make_batch(X, np.arange(4), scale, np.random.default_rng(0))
    assert xb.shape == (4, 11, 12, 768) and keep.shape == (4, 11) and keep.dtype == torch.bool
    xe, ke = D.make_batch(X, np.arange(4), scale)
    assert xe.shape == (4, 11, 12, 976) and ke is None
    assert torch.allclose(xe, (X - scale[0][:, None]) / scale[1][:, None])


def test_evaluation_never_draws_augmentation_and_repeats_exactly(monkeypatch):
    X, y = synth(6)
    scale = D.channel_scale(X, np.arange(6))
    net, _ = D.fit_one(X, y, np.arange(4), np.arange(4, 6), 1, "B", scale, max_epochs=1)

    def boom(*a, **k):
        raise AssertionError("augmentation drawn at evaluation")
    monkeypatch.setattr(D, "draw_augment", boom)
    p1, p2 = D.predict_proba(net, X, np.arange(6), scale), D.predict_proba(net, X, np.arange(6), scale)
    assert np.array_equal(p1, p2) and not net.training and np.allclose(p1.sum(1), 1.0)


def test_crop_takes_768_consecutive_samples():
    x = torch.arange(976, dtype=torch.float64).repeat(2, 11, 12, 1)
    start, R, amp, keep = D.draw_augment(np.random.default_rng(3), 2, 976)
    out = D.augment_raw(x, start, None)
    assert out.shape == (2, 11, 12, 768)
    assert torch.equal(out[..., 0], torch.as_tensor(start, dtype=torch.float64)[:, :, None].expand(2, 11, 12))
    assert torch.equal(out[..., 1:] - out[..., :-1], torch.ones(2, 11, 12, 767, dtype=torch.float64))
    assert (start >= 0).all() and (start <= 976 - 768).all()
    assert ((amp >= 0.9) & (amp <= 1.1)).all() and amp.shape == (2,)


def test_rotation_keeps_vector_norms_and_turns_both_sensors_of_a_wrist_alike():
    x = torch.from_numpy(np.random.default_rng(1).normal(size=(5, 11, 12, 976)))
    start, R, amp, keep = D.draw_augment(np.random.default_rng(2), 5, 976)
    v_in = D.augment_raw(x, start, None).reshape(5, 11, 2, 2, 3, 768)            # person, task, wrist, sensor, axis, time
    v_out = D.augment_raw(x, start, R).reshape(5, 11, 2, 2, 3, 768)
    assert torch.allclose(v_in.norm(dim=4), v_out.norm(dim=4), atol=1e-10)
    Rt = torch.from_numpy(R)
    for s in range(2):                                                            # accelerometer, then gyroscope
        assert torch.allclose(v_out[:, :, :, s], torch.einsum("pwij,ptwjl->ptwil", Rt, v_in[:, :, :, s]))
    angle = np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    assert R.shape == (5, 2, 3, 3) and np.allclose(np.linalg.det(R), 1.0) and (angle <= 15.0 + 1e-9).all()
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3))


def test_task_drop_mask_never_drops_every_task():
    keep = D.draw_augment(np.random.default_rng(0), 4000, 976)[3]
    assert keep.any(1).all() and 0.85 < keep.mean() < 0.95


def test_dropped_tasks_get_no_attention_weight():
    net = D.DeepRaw("A").eval()
    x = torch.randn(2, 11, 12, 768)
    keep = torch.ones(2, 11, dtype=torch.bool)
    keep[:, 3] = False
    with torch.no_grad():
        x2 = x.clone()
        x2[:, 3] = 100.0                                                          # task 3 is dropped: its signal cannot matter
        assert torch.allclose(net(x, keep), net(x2, keep), atol=1e-6)


# ---------------------------------------------------------------- seeds and training
def test_same_seed_gives_the_same_weights_and_seed_formula_is_stage_2():
    X, y = synth(8)
    tr = np.arange(8)
    s = D.channel_scale(X, tr)
    a, _ = D.fit_one(X, y, tr[:6], tr[6:], 3, "C", s, max_epochs=2)
    b, _ = D.fit_one(X, y, tr[:6], tr[6:], 3, "C", s, max_epochs=2)
    c, _ = D.fit_one(X, y, tr[:6], tr[6:], 4, "C", s, max_epochs=2)
    assert same_weights(a, b) and not same_weights(a, c)
    assert D.seed_of is finetune.seed_of and D.split_fit_val is finetune.split_fit_val
    assert D.seed_of({"split": 3, "fold": 2}, 4) == 42 + 10 * 3 + 2 + 1000 * 4


def test_history_has_one_entry_per_epoch_with_training_and_validation_loss():
    X, y = synth(8)
    s = D.channel_scale(X, np.arange(8))
    _, log = D.fit_one(X, y, np.arange(6), np.arange(6, 8), 5, "A", s, max_epochs=3)
    h = log["history"]
    assert len(h) == log["epochs"] == 3 and [e["epoch"] for e in h] == [1, 2, 3]
    assert all(np.isfinite(e["train_loss"]) and np.isfinite(e["val_loss"]) for e in h)
    assert log["best_val_loss"] == min(e["val_loss"] for e in h) and h[log["best_epoch"] - 1]["val_loss"] == log["best_val_loss"]
    assert h[0]["lr"] == D.LR and h[1]["lr"] < h[0]["lr"]                         # cosine decay over the epochs


def test_early_stopping_stops_after_patience_and_keeps_the_best_epoch(monkeypatch):
    X, y = synth(8)
    s = D.channel_scale(X, np.arange(8))
    vals = iter([1.0, 0.5, 0.6, 0.7, 0.8, 0.9])
    monkeypatch.setattr(D, "evaluate_loss", lambda *a, **k: next(vals))
    _, log = D.fit_one(X, y, np.arange(6), np.arange(6, 8), 0, "A", s, max_epochs=10, patience=3)
    assert log["epochs"] == 5 and log["best_epoch"] == 2 and log["best_val_loss"] == 0.5


def test_training_without_augmentation_uses_full_length(monkeypatch):
    X, y = synth(6)
    s = D.channel_scale(X, np.arange(6))
    lengths = []
    real = D.DeepRaw.forward

    def spy(self, x, keep=None, clin=None):
        lengths.append((x.shape[-1], keep is None))
        return real(self, x, keep, clin)
    monkeypatch.setattr(D.DeepRaw, "forward", spy)
    D.fit_one(X, y, np.arange(4), np.arange(4, 6), 0, "A", s, augment=False, max_epochs=1)
    assert set(lengths) == {(976, True)}


# ---------------------------------------------------------------- choosing the encoder
def test_select_encoder_never_receives_outer_test_rows(monkeypatch):
    n = 60
    X, y = synth(n, T=976)
    te = np.arange(0, n, 5)
    tr = np.setdiff1d(np.arange(n), te)
    seen = []
    rng = np.random.default_rng(0)

    def fake_fit(X_, y_, fit_rows, val_rows, seed, cand, scale, **kw):
        seen.extend(np.asarray(fit_rows).tolist() + np.asarray(val_rows).tolist())
        return "net", {"epochs": 1, "best_epoch": 1, "best_val_loss": 0.0, "seconds": 0.0, "n_fit": len(fit_rows), "n_val": len(val_rows)}

    def fake_scale(X_, rows):
        seen.extend(np.asarray(rows).tolist())
        return torch.zeros(12), torch.ones(12)

    def fake_proba(net, X_, rows, scale, clin=None):
        seen.extend(np.asarray(rows).tolist())
        p = rng.random(len(rows))
        return np.c_[1 - p, p]
    monkeypatch.setattr(D, "fit_one", fake_fit)
    monkeypatch.setattr(D, "channel_scale", fake_scale)
    monkeypatch.setattr(D, "predict_proba", fake_proba)
    choice, runs = D.select_encoder(X, y, tr, 42)
    assert seen and set(seen) <= set(tr.tolist()) and not set(seen) & set(te.tolist())
    assert len(runs) == 9 and {r["cand"] for r in runs} == {"A", "B", "C"} and choice in "ABC"


def test_inner_split_is_a_stratified_three_fold_split_of_the_training_people():
    y = np.array([0] * 40 + [1] * 20)
    tr = np.arange(60)[::-1].copy()
    sp = D.inner_splits(y, tr, 42)
    assert len(sp) == 3
    assert sorted(np.concatenate([v for _, v in sp]).tolist()) == sorted(tr.tolist())
    for a, v in sp:
        assert not set(a.tolist()) & set(v.tolist()) and abs(y[v].mean() - 1 / 3) < 0.06


def test_choice_is_the_highest_mean_inner_auc_with_ties_to_A_then_C_then_B():
    def runs(a, b, c):
        return [{"cand": k, "inner_auc": v} for k, v in (("A", a), ("B", b), ("C", c)) for _ in range(3)]
    assert D.choose(runs(0.6, 0.7, 0.65))[0] == "B"
    assert D.choose(runs(0.7, 0.7, 0.7))[0] == "A"
    assert D.choose(runs(0.6, 0.7, 0.7))[0] == "C"
    assert D.choose([r for r in runs(0.6, 0.7, 0.7) if r["cand"] != "B"], "AC")[0] == "C"


# ---------------------------------------------------------------- loss, weights, threshold
def test_class_weights_are_inverse_to_class_counts_and_give_each_class_equal_total_weight():
    y = np.array([0] * 30 + [1] * 10)
    w = D.class_weights(y)
    assert np.isclose(w[y].sum(), len(y)) and np.isclose(w[y][y == 0].sum(), w[y][y == 1].sum())
    assert w[1] / w[0] == pytest.approx(3.0)
    y3 = np.array([0] * 6 + [1] * 3 + [2] * 1)
    w3 = D.class_weights(y3, 3)
    assert np.allclose([w3[y3][y3 == c].sum() for c in range(3)], len(y3) / 3)


def test_weighted_cross_entropy_matches_pytorch():
    logits = torch.randn(7, 2)
    y = torch.tensor([0, 1, 1, 0, 0, 0, 1])
    w = torch.tensor([0.7, 1.9])
    assert torch.allclose(D.weighted_ce(logits, y, w), torch.nn.functional.cross_entropy(logits, y, weight=w))


def test_threshold_one_half_on_the_mean_probability():
    P = np.array([[0.6, 0.6, 0.6], [0.4, 0.4, 0.4], [0.5, 0.5, 0.5], [0.9, 0.3, 0.4], [0.1, 0.2, 0.3]])   # people x networks
    assert D.classes(P.mean(1)).tolist() == [1, 0, 0, 1, 0]


def test_dd_score_with_and_without_the_helper_class():
    assert np.allclose(D.dd_score(np.array([[0.3, 0.7], [0.9, 0.1]])), [0.7, 0.1])
    assert np.allclose(D.dd_score(np.array([[0.2, 0.2, 0.6], [0.1, 0.3, 0.6]])), [0.5, 0.75])


# ---------------------------------------------------------------- no pretrained weights, saving, device
def test_no_pretrained_weights_import_build_and_train(monkeypatch):
    import torch.hub

    def boom(*a, **k):
        raise AssertionError("a hub load or weight download was attempted")
    for f in ("load", "load_state_dict_from_url", "download_url_to_file", "list", "help"):
        monkeypatch.setattr(torch.hub, f, boom)
    monkeypatch.delitem(sys.modules, "deep_raw")
    mod = importlib.import_module("deep_raw")
    X, y = synth(8)
    s = mod.channel_scale(X, np.arange(8))
    for cand in "ABC":
        _, log = mod.fit_one(X, y, np.arange(6), np.arange(6, 8), 1, cand, s, max_epochs=2)
        assert log["epochs"] == 2
    src = open(mod.__file__, encoding="utf-8").read()
    assert "torch.hub" not in src and "load_state_dict_from_url" not in src


def test_saved_network_reloads_to_identical_probabilities(tmp_path):
    X, y = synth(8)
    s = D.channel_scale(X, np.arange(8))
    net, log = D.fit_one(X, y, np.arange(6), np.arange(6, 8), 2, "C", s, max_epochs=1)
    p = tmp_path / "net.pt"
    D.save_net(p, net, s, {**log, "k": 0})
    net2, s2, log2 = D.load_net(p)
    assert np.array_equal(D.predict_proba(net, X, np.arange(8), s), D.predict_proba(net2, X, np.arange(8), s2))
    assert log2["k"] == 0 and len(log2["history"]) == 1


def test_predict_fold_loads_the_five_saved_networks_and_averages_their_dd_probability(tmp_path):
    import pandas as pd
    X, y = synth(10)
    b = {"split": 1, "fold": 2, "train_rows": np.arange(8), "test_rows": np.arange(8, 10)}
    s = D.channel_scale(X, b["train_rows"])
    want = []
    for k in range(D.N_SEEDS):
        net, log = D.fit_one(X, y, np.arange(6), np.arange(6, 8), D.seed_of(b, k), "A", s, max_epochs=1)
        D.save_net(D.ckpt_path(tmp_path, "T4", b, k), net, s, {**log, "k": k})
        want.append(D.dd_score(D.predict_proba(net, X, b["test_rows"], s)))
    meta = pd.DataFrame({"id": [f"{i:03d}" for i in range(10)], "condition": ["c"] * 10})
    df = D.predict_fold(X, y, meta, b, models=tmp_path)
    assert list(df.columns) == D.COLS and len(df) == 2 and (df["model"] == "Deep_raw").all()
    assert np.allclose(df["score"].values, np.mean(want, axis=0)) and df["row"].tolist() == [8, 9]
    assert df["pred"].tolist() == D.classes(df["score"].values).tolist()


def test_train_fold_is_resume_safe_and_never_retrains_saved_work(monkeypatch, tmp_path):
    X, y = synth(24)
    b = {"split": 0, "fold": 0, "train_rows": np.arange(18), "test_rows": np.arange(18, 24)}
    real, calls = D.fit_one, []

    def quick(*a, **k):
        calls.append(a[5])
        return real(*a, **{**k, "max_epochs": 1})
    monkeypatch.setattr(D, "fit_one", quick)
    design = {"inner_folds": 3, "candidates": "ABC"}
    rec = D.train_fold(X, y, b, design, models=tmp_path)
    assert len(calls) == 9 + 5 and calls[9:] == [rec["choice"]] * 5
    assert len(rec["runs"]) == 9 and all(D.ckpt_path(tmp_path, "T4", b, k).exists() for k in range(5))
    calls.clear()
    D.train_fold(X, y, b, design, models=tmp_path)
    assert calls == []
    D.ckpt_path(tmp_path, "T4", b, 3).unlink()                                   # a crash before network k = 3 was saved
    D.train_fold(X, y, b, design, models=tmp_path)
    assert calls == [rec["choice"]]
    with pytest.raises(SystemExit):
        D.train_fold(X, y, b, {"inner_folds": 2, "candidates": "ABC"}, models=tmp_path)


def test_gpu_check_stops_instead_of_falling_back_to_the_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        D.gpu()
