import numpy as np
import pytest

from frontend.energy_gate import apply_hangover


def m(*bits):
    return np.array(bits, dtype=bool)


def test_orient_example():
    got = apply_hangover(m(1, 1, 0, 0, 1, 0, 0, 0, 0, 0), 2)
    assert got.tolist() == m(1, 1, 1, 1, 1, 1, 1, 0, 0, 0).tolist()


def test_gap_longer_than_H_stays_off():  # atom h2
    got = apply_hangover(m(1, 0, 0, 0, 1, 0, 0, 0), 2)
    assert got.tolist() == m(1, 1, 1, 0, 1, 1, 1, 0).tolist()


def test_forward_only():  # atom h3
    got = apply_hangover(m(0, 1, 1, 0, 0, 0), 1)
    assert got.tolist() == m(0, 1, 1, 1, 0, 0).tolist()


def test_speech_near_end_no_overflow():
    got = apply_hangover(m(0, 0, 1, 0, 0, 1, 0), 2)
    assert got.tolist() == m(0, 0, 1, 1, 1, 1, 1).tolist()


def test_H_zero_is_identity():  # guaranteed truth
    rng = np.random.default_rng(0)
    x = rng.random((3, 50)) > 0.7
    assert np.array_equal(apply_hangover(x, 0), x)


def test_never_shrinks_never_starts():  # guaranteed truth
    rng = np.random.default_rng(1)
    x = rng.random((4, 60)) > 0.8
    y = apply_hangover(x, 3)
    assert np.all(y >= x)  # never removes a 1
    assert not apply_hangover(np.zeros(20, bool), 5).any()  # never starts


def test_batch_rows_independent_non_square():  # bug catcher
    x = np.array(
        [[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0]], dtype=bool
    )  # shape (2, 7)
    y = apply_hangover(x, 3)
    assert y.shape == (2, 7)
    assert y[0].tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert not y[1].any()  # no leak into row 1


def test_dtype_and_negative():
    assert apply_hangover(m(1, 0, 0), 1).dtype == bool
    with pytest.raises(ValueError):
        apply_hangover(m(1, 0), -1)


def test_H_longer_than_clip():
    got = apply_hangover(m(1, 0, 0), 5)
    assert got.tolist() == m(1, 1, 1).tolist()
