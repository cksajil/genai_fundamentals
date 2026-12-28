import numpy as np
import pytest

from frontend.skipped_fraction_scaffold import skipped_fraction


def test_all_speech_skips_nothing():
    """Guaranteed truth: a mask of all True can only give 0."""
    assert skipped_fraction(np.ones(10, dtype=bool)) == 0.0


def test_all_silence_skips_everything():
    assert skipped_fraction(np.zeros(10, dtype=bool)) == 1.0


def test_single_clip_counts_the_false_frames():
    row = np.array([1, 1, 0, 0, 0, 1, 1, 1, 0, 0], dtype=bool)
    assert skipped_fraction(row) == pytest.approx(0.5)


def test_batch_gives_one_number_per_clip():
    """Bug catcher: averaging over the wrong axis gives shape (10,), not (2,)."""
    mask = np.array(
        [[1, 1, 0, 0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]],
        dtype=bool,
    )
    out = skipped_fraction(mask)
    assert out.shape == (2,)
    assert out == pytest.approx([0.5, 0.4])


def test_result_is_never_outside_zero_and_one():
    rng = np.random.default_rng(0)
    mask = rng.random((5, 13)) > 0.5
    out = skipped_fraction(mask)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_kept_and_skipped_sum_to_one():
    rng = np.random.default_rng(1)
    mask = rng.random((3, 11)) > 0.3
    assert skipped_fraction(mask) + mask.mean(axis=1) == pytest.approx(1.0)


def test_non_square_batch_is_not_transposed():
    """Bug catcher: B and T differ, so a swapped axis changes the shape."""
    mask = np.ones((3, 7), dtype=bool)
    assert skipped_fraction(mask).shape == (3,)


def test_empty_and_wrong_rank_are_rejected():
    with pytest.raises(ValueError):
        skipped_fraction(np.ones((2, 0), dtype=bool))
    with pytest.raises(ValueError):
        skipped_fraction(np.ones((2, 3, 4), dtype=bool))
