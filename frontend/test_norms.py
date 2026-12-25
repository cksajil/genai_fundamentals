"""Tests for brick B1. Run: pytest -q test_norms.py"""

import numpy as np
import pytest

from frontend.norms import l1, l2, linf, norms, unit

X = [0.3, -0.4, 0.0, 0.0]  # the frame from atoms 1, 2 and 4


# Exact values from the atoms
def test_frame_x():
    assert l1(X) == pytest.approx(0.7)
    assert l2(X) == pytest.approx(0.5)
    assert linf(X) == pytest.approx(0.4)


def test_three_four():
    assert norms([3, -4]) == pytest.approx((7.0, 5.0, 4.0))  # int input too


def test_hum_320_samples():  # atom 3
    hum = np.full(320, 0.1)
    assert linf(hum) == pytest.approx(0.1)
    assert l2(hum) == pytest.approx(1.7889, abs=1e-4)
    assert l1(hum) == pytest.approx(32.0)


def test_unit_x():  # atom 4
    np.testing.assert_allclose(unit(X), [0.6, -0.8, 0.0, 0.0])


# Guaranteed truths: the math forces these for every vector
def test_order_and_scaling_random():
    rng = np.random.default_rng(0)
    for _ in range(100):
        v = rng.normal(size=320)
        a, b, c = linf(v), l2(v), l1(v)
        assert a <= b + 1e-12 and b <= c + 1e-12          # L∞ ≤ L2 ≤ L1
        assert l2(-3 * v) == pytest.approx(3 * l2(v))     # ‖c·x‖ = |c|·‖x‖
        assert l2(unit(v)) == pytest.approx(1.0)          # unit length


# Bug catchers
def test_negative_peak():  # catches a missing abs() in linf
    assert linf([-5.0, 1.0]) == pytest.approx(5.0)


def test_batch_not_square():  # catches norming over the wrong axis
    frames = np.array([[3.0, -4.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0, 0.0, 1.0],
                       [0.1, 0.1, 0.1, 0.1, 0.1]])  # shape [F, N] = [3, 5]
    assert np.shape(l2(frames)) == (3,)
    np.testing.assert_allclose(l2(frames), [5.0, 1.0, np.sqrt(0.05)])
    np.testing.assert_allclose(l2(unit(frames)), [1.0, 1.0, 1.0])


def test_silence_raises():
    with pytest.raises(ValueError):
        unit(np.zeros(320))
