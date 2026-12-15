from repeatability import column_pairs


def test_column_pairing():
    pairs = column_pairs()
    assert len(pairs) == 3 * 12 * 31 == 1116
    first = {a: b for a, b, _, _ in pairs}
    assert first["Relaxed1_Acceleration_LeftWrist_X__bp_5Hz"] == "Relaxed2_Acceleration_LeftWrist_X__bp_5Hz"
    assert first["RelaxedTask1_Rotation_RightWrist_Z__std_seg3"] == "RelaxedTask2_Rotation_RightWrist_Z__std_seg3"
    assert all(i != j for _, _, i, j in pairs) and len({i for _, _, i, _ in pairs} | {j for _, _, _, j in pairs}) == 2232
