import pytest

from frontend.ms_to_frames_scaffold import ms_to_frames


def test_exact_division_is_not_rounded_up():
    """Guaranteed truth: 200 ms at 16 kHz is 3200 samples, exactly 20 hops."""
    assert ms_to_frames(200, hop=160, sr=16000) == 20


def test_partial_frame_rounds_up():
    assert ms_to_frames(205, hop=160, sr=16000) == 21


def test_float_path_would_overshoot_here():
    """Bug catcher: math.ceil(70 / 1000 * 48000 / 480) gives 8, not 7."""
    assert ms_to_frames(70, hop=480, sr=48000) == 7


def test_zero_is_zero_frames():
    assert ms_to_frames(0, hop=160, sr=16000) == 0


def test_any_nonzero_duration_is_at_least_one_frame():
    assert ms_to_frames(1, hop=160, sr=16000) == 1


def test_result_is_an_int():
    out = ms_to_frames(205, hop=160, sr=16000)
    assert isinstance(out, int)
    assert not isinstance(out, float)


def test_longer_hop_means_fewer_frames():
    few = ms_to_frames(200, hop=320, sr=16000)
    many = ms_to_frames(200, hop=160, sr=16000)
    assert few < many


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        ms_to_frames(-1, hop=160, sr=16000)
    with pytest.raises(ValueError):
        ms_to_frames(200, hop=0, sr=16000)
    with pytest.raises(ValueError):
        ms_to_frames(200, hop=160, sr=0)
