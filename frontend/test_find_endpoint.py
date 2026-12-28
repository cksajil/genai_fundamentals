import numpy as np
import pytest

from frontend.find_endpoint_scaffold import find_endpoint

M = lambda s: np.array([c == "1" for c in s], dtype=bool)


def test_endpoint_is_the_first_frame_the_run_reaches_the_wait():
    assert find_endpoint(M("1100100000"), 4) == 8


def test_a_short_gap_does_not_end_the_turn():
    """Guaranteed truth: no run reaches 4, so there is no endpoint."""
    assert find_endpoint(M("1100110010"), 4) is None


def test_speech_resets_the_run():
    """A run of 3 is broken by speech, so the next run has to start again."""
    assert find_endpoint(M("1110001110000"), 4) == 12
    assert find_endpoint(M("1110001110000"), 3) == 5


def test_all_silence_ends_as_early_as_possible():
    assert find_endpoint(M("0000000000"), 4) == 3


def test_all_speech_never_ends():
    assert find_endpoint(M("1111111111"), 1) is None


def test_wait_of_one_ends_at_the_first_silent_frame():
    assert find_endpoint(M("1110000000"), 1) == 3


def test_wait_longer_than_the_clip_gives_none():
    assert find_endpoint(M("1000000000"), 50) is None


def test_it_stops_at_the_first_endpoint_not_the_last():
    """Bug catcher: a later, longer run must not win."""
    assert find_endpoint(M("1000011000000"), 4) == 4


def test_returns_a_plain_int():
    out = find_endpoint(M("1100100000"), 4)
    assert isinstance(out, int)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        find_endpoint(M("1100100000"), 0)
    with pytest.raises(ValueError):
        find_endpoint(np.ones((2, 5), dtype=bool), 4)
