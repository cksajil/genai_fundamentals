import numpy as np
from frontend.energy_gate import noise_floor_db, threshold_db, speech_mask


def test_orient_example():
    db = np.array([-62, -60, -35, -30, -58, -33, -61, -63.0])
    assert speech_mask(db, -45).tolist() == [0, 0, 1, 1, 0, 1, 0, 0]


def test_equal_is_not_speech():
    db = np.array([-70, -44, -45, -20, -46, -10.0])
    assert speech_mask(db, -45).sum() == 3


def test_mask_is_bool_and_same_shape():
    db = np.zeros(7)
    m = speech_mask(db, -1.0)
    assert m.dtype == bool and m.shape == db.shape


def test_threshold_is_floor_plus_margin():
    assert threshold_db(np.array([-50.0]), 10.0).tolist() == [-40.0]


def test_constant_signal_truth():
    # Guaranteed truth: a flat signal's floor is its own level,
    # so with a positive margin nothing counts as speech.
    db = np.full(100, -50.0)
    floor = noise_floor_db(db)
    assert np.allclose(floor, -50.0)
    assert speech_mask(db, threshold_db(floor, 10.0)).sum() == 0


def test_fan_room_floor():
    rng = np.random.default_rng(0)
    db = np.concatenate([rng.uniform(-52, -48, 200), np.full(50, -30.0)])
    floor = noise_floor_db(db)
    assert -52 <= floor.item() <= -48
    assert speech_mask(db, threshold_db(floor, 10.0))[200:].all()


def test_batch_each_row_own_floor():
    # Bug catcher: two signals [B, T] = [2, 4]; each row needs its own floor.
    # Forgetting axis=-1 or keepdims gives one shared floor or a shape error.
    db = np.array([[-70, -70, -70, -50.0], [-40, -40, -40, -20.0]])
    floor = noise_floor_db(db, quantile=0.0)
    assert floor.shape == (2, 1)
    assert floor.ravel().tolist() == [-70.0, -40.0]
    m = speech_mask(db, threshold_db(floor, 10.0))
    assert m.tolist() == [[0, 0, 0, 1], [0, 0, 0, 1]]
