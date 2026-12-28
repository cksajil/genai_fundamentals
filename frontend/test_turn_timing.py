import numpy as np
import pytest

from frontend.turn_timing_scaffold import turn_timing

M = lambda s: np.array([c == "1" for c in s], dtype=bool)
HOP, SR = 160, 16000  # 10 ms per frame


def test_end_time_is_the_endpoint_frame_in_seconds():
    t = turn_timing(M("1100100000"), 4, HOP, SR)
    assert t.end_time == pytest.approx(0.08)


def test_delay_equals_the_wait_when_speech_stops_cleanly():
    """Guaranteed truth: the endpoint is exactly wait_frames after the last speech."""
    t = turn_timing(M("1100100000"), 4, HOP, SR)
    assert t.delay == pytest.approx(0.04)


def test_no_cut_off_when_only_silence_follows():
    assert turn_timing(M("1100100000"), 4, HOP, SR).cut_off is False


def test_cut_off_when_speech_follows_the_endpoint():
    """Bug catcher: the frames before the endpoint are silent either way."""
    assert turn_timing(M("1100100001"), 4, HOP, SR).cut_off is True


def test_turn_that_never_ends_has_no_times():
    t = turn_timing(M("1100110010"), 4, HOP, SR)
    assert t.end_time is None
    assert t.delay is None
    assert t.cut_off is False


def test_silence_only_clip_has_an_end_but_no_delay():
    t = turn_timing(M("0000000000"), 4, HOP, SR)
    assert t.end_time == pytest.approx(0.03)
    assert t.delay is None


def test_delay_uses_the_last_speech_before_the_endpoint():
    """Speech after the endpoint must not shrink the delay."""
    a = turn_timing(M("1100100000"), 4, HOP, SR)
    b = turn_timing(M("1100100001"), 4, HOP, SR)
    assert a.delay == pytest.approx(b.delay)


def test_a_different_sample_rate_changes_the_seconds():
    t = turn_timing(M("1100100000"), 4, 480, 48000)
    assert t.end_time == pytest.approx(0.08)


def test_cut_off_is_a_plain_bool():
    assert isinstance(turn_timing(M("1100100001"), 4, HOP, SR).cut_off, bool)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        turn_timing(M("1100100000"), 4, 0, SR)
    with pytest.raises(ValueError):
        turn_timing(M("1100100000"), 4, HOP, 0)
