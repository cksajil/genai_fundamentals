"""Tests for frame_rms.py.  Run:  python -m pytest frontend/test_frame_rms.py -v"""
import numpy as np
import pytest

from frontend.frame_rms import frame_count, frame_signal, frame_rms, rms_to_db

SR = 16_000


# ---------- frame_count (atom 1a) ----------

def test_count_orient_example():
    assert frame_count(1000, 400, 160) == 4


def test_count_one_second():
    assert frame_count(SR, 400, 160) == 98


def test_count_short_signal_is_zero():
    assert frame_count(300, 400, 160) == 0


def test_count_bad_args():
    with pytest.raises(ValueError):
        frame_count(1000, 400, 0)
    with pytest.raises(ValueError):
        frame_count(1000, 0, 160)


# ---------- frame_signal ----------

def test_frames_shape_and_edges():
    x = np.arange(1000)
    fr = frame_signal(x, 400, 160)
    assert fr.shape == (4, 400)
    assert fr[1, 0] == 160          # frame 2 starts at the hop
    assert fr[3, -1] == 879         # last full frame ends at 480 + 399
    assert fr[0, -1] == 399


def test_frames_overlap_is_N_minus_hop():
    x = np.arange(1000)
    fr = frame_signal(x, 400, 160)
    shared = np.intersect1d(fr[0], fr[1])
    assert shared.size == 240       # recall-queue atom: overlap = N - hop


def test_frames_hop_not_dividing_length():
    # Bug catcher: L=10, N=4, hop=3 -> F = 1 + 6//3 = 3, and F != N (not square).
    x = np.arange(10)
    fr = frame_signal(x, 4, 3)
    expected = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]])
    np.testing.assert_array_equal(fr, expected)


def test_frames_short_signal_empty():
    fr = frame_signal(np.zeros(300), 400, 160)
    assert fr.shape == (0, 400)


# ---------- frame_rms (atoms 1b, 1c) ----------

def test_rms_orient_frame():
    np.testing.assert_allclose(frame_rms(np.array([[3.0, 4.0, 0.0, 0.0]])), [2.5])


def test_rms_uses_last_axis():
    # Bug catcher: shape [3, 4] is not square; dividing by sqrt(F) or
    # reducing over axis 0 gives the wrong answer.
    frames = np.array([[3.0, 4.0, 0.0, 0.0],
                       [1.0, 1.0, 1.0, 1.0],
                       [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(frame_rms(frames), [2.5, 1.0, 0.0])


def test_rms_constant_is_abs_value():
    frames = np.full((2, 400), -0.3)
    np.testing.assert_allclose(frame_rms(frames), [0.3, 0.3])


def test_rms_sine_guaranteed_truth():
    # Guaranteed truth: 200 Hz at 16 kHz = 80 samples per cycle, so a
    # 400-sample frame holds exactly 5 cycles and mean(sin^2) = 1/2 exactly.
    t = np.arange(SR) / SR
    x = 0.5 * np.sin(2 * np.pi * 200 * t)
    rms = frame_rms(frame_signal(x, 400, 160))
    np.testing.assert_allclose(rms, 0.5 / np.sqrt(2), atol=1e-9)


# ---------- rms_to_db (atom 1d) ----------

def test_db_full_scale_is_zero():
    np.testing.assert_allclose(rms_to_db(np.array([1.0])), [0.0], atol=1e-6)


def test_db_ten_times_is_20():
    db = rms_to_db(np.array([0.05, 0.5]))
    assert db[1] - db[0] == pytest.approx(20.0, abs=1e-6)


def test_db_doubling_is_6_02():
    db = rms_to_db(np.array([0.25, 0.5]))
    assert db[1] - db[0] == pytest.approx(6.0206, abs=1e-3)


def test_db_silence_is_finite():
    db = rms_to_db(np.array([0.0]))
    assert np.all(np.isfinite(db))
    assert db[0] == pytest.approx(-200.0, abs=1e-6)


# ---------- whole pipeline ----------

def test_pipeline_sine_db_and_shape():
    t = np.arange(SR) / SR
    x = 0.5 * np.sin(2 * np.pi * 200 * t)
    db = rms_to_db(frame_rms(frame_signal(x, 400, 160)))
    assert db.shape == (98,)
    np.testing.assert_allclose(db, -9.0309, atol=1e-3)
