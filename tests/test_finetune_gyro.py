# tests/test_finetune_gyro.py
import numpy as np
import pytest
import torch
import finetune as FT
import finetune_gyro as G
from scratch_encoder import ACC, accel_recordings
from features import CHANNELS


def test_gyro_channels_pair_with_the_accelerometer_channels():
    assert G.GYR.shape == (11, 2, 3) and not set(G.GYR.ravel()) & set(ACC.ravel())
    assert [CHANNELS[i].replace("_Rotation_", "_Acceleration_") for i in G.GYR.ravel()] == [CHANNELS[i] for i in ACC.ravel()]


def test_first_three_channels_are_the_scratch_net_input():
    data = np.random.default_rng(2).normal(size=(132, 976)).astype(np.float32)
    six = G.six_channel_recordings_one(data)
    assert six.shape == (11, 2, 6, 300) and six.dtype == np.float32
    assert np.allclose(six[:, :, :3], accel_recordings(data), atol=1e-6)


def test_gyro_scale_uses_training_people_only_and_equalises_the_sds():
    rng = np.random.default_rng(3); R6 = rng.normal(size=(20, 11, 2, 6, 30)).astype(np.float32)
    R6[:, :, :, 3:] *= 5.0; tr = np.arange(10)
    s = G.gyro_scale(R6, tr)
    R6b = R6.copy(); R6b[10:] *= 100.0                                   # change the test people only
    assert G.gyro_scale(R6b, tr) == s
    Rs = G.scaled(R6, s); acc_sd = Rs[tr][:, :, :, :3].std()
    assert abs(Rs[tr][:, :, :, 3:].std() - acc_sd) < 1e-4 * acc_sd
    assert np.array_equal(Rs[:, :, :, :3], R6[:, :, :, :3])


def test_augment6_turns_both_sensors_with_the_wrist_rotation():
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(4, 11, 2, 6, 300)).astype(np.float32))
    R = FT.rotations(np.random.default_rng(1), 4); swap = np.array([True, False, True, False])
    y = G.apply_augment6(x, R, swap)
    assert torch.allclose(y[:, :, :, :3], FT.apply_augment(x[:, :, :, :3], R, swap), atol=1e-5)
    assert torch.allclose(y[:, :, :, 3:], FT.apply_augment(x[:, :, :, 3:], R, swap), atol=1e-5)


def test_augment6_draws_the_same_random_numbers_as_scratch_net():
    x6 = torch.zeros(5, 11, 2, 6, 300); r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
    G.augment6(x6, r1); FT.augment(x6[:, :, :, :3], r2)
    assert r1.random() == r2.random()


def test_widened_encoder_takes_six_channels_and_rejects_three():
    dev = G.gpu(); torch.manual_seed(0)
    enc = G.widen_first_conv(G.encoder()).to(dev).eval()
    with torch.no_grad():
        assert enc(torch.zeros(2, 6, 300, device=dev)).shape == (2, 1024, 1)
        with pytest.raises(RuntimeError):
            enc(torch.zeros(2, 3, 300, device=dev))
        net = G.GyroPersonNet(enc, freeze_bn=False).to(dev).eval()
        assert net(torch.zeros(3, 11, 2, 6, 300, device=dev)).shape == (3,)
