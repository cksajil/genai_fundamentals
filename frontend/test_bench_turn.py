import numpy as np
import pytest

from frontend.bench_turn import Bench, GateConfig, compare, run_config

SR, HOP, FRAME = 16000, 160, 400
MINE = GateConfig(wait_ms=300, hangover_ms=100, margin_db=6.0)
BASE = GateConfig(wait_ms=2000, hangover_ms=0, fixed_threshold_db=-45.0)

rng = np.random.default_rng(0)


def tone(seconds, amp=0.2):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 200 * t)).astype(np.float32)


def hush(seconds):
    return (1e-4 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def clean_clip():
    """Half a second of speech, then two and a half seconds of silence."""
    return np.concatenate([tone(0.5), hush(2.5)])


def paused_clip():
    """Speech, a half-second pause in the middle, then more speech."""
    return np.concatenate([tone(0.4), hush(0.5), tone(0.4), hush(2.5)])


def test_both_configs_end_a_clean_clip():
    assert run_config(clean_clip(), SR, HOP, FRAME, MINE).end_time is not None
    assert run_config(clean_clip(), SR, HOP, FRAME, BASE).end_time is not None


def test_the_delay_is_about_the_wait():
    """Guaranteed truth: the endpoint sits wait_ms after the last speech."""
    assert run_config(clean_clip(), SR, HOP, FRAME, MINE).delay == pytest.approx(0.3, abs=0.15)
    assert run_config(clean_clip(), SR, HOP, FRAME, BASE).delay == pytest.approx(2.0, abs=0.15)


def test_neither_config_cuts_off_a_clean_clip():
    assert run_config(clean_clip(), SR, HOP, FRAME, MINE).cut_off is False
    assert run_config(clean_clip(), SR, HOP, FRAME, BASE).cut_off is False


def test_the_short_wait_cuts_off_a_mid_sentence_pause():
    """The cost of being fast: a half-second pause ends the turn early."""
    assert run_config(paused_clip(), SR, HOP, FRAME, MINE).cut_off is True
    assert run_config(paused_clip(), SR, HOP, FRAME, BASE).cut_off is False


def test_the_saving_is_the_difference_in_mean_delay():
    b = compare([clean_clip() for _ in range(4)], SR, HOP, FRAME, MINE, BASE)
    assert b.n == 4
    assert b.mean_saving == pytest.approx(b.mean_delay_base - b.mean_delay_mine)
    assert b.mean_saving == pytest.approx(1.7, abs=0.2)


def test_cutoff_rate_is_a_fraction_of_the_clips():
    """Bug catcher: three clean clips and one paused clip is 0.25, not 1."""
    clips = [clean_clip(), clean_clip(), clean_clip(), paused_clip()]
    b = compare(clips, SR, HOP, FRAME, MINE, BASE)
    assert b.cutoff_rate_mine == pytest.approx(0.25)
    assert b.cutoff_rate_base == pytest.approx(0.0)


def test_rates_stay_between_zero_and_one():
    b = compare([paused_clip(), clean_clip()], SR, HOP, FRAME, MINE, BASE)
    for r in (b.cutoff_rate_mine, b.cutoff_rate_base):
        assert 0.0 <= r <= 1.0


def test_result_is_a_bench():
    assert isinstance(compare([clean_clip()], SR, HOP, FRAME, MINE, BASE), Bench)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        compare([], SR, HOP, FRAME, MINE, BASE)


def test_bad_shapes_are_rejected():
    with pytest.raises(ValueError):
        run_config(np.ones((2, 100), dtype=np.float32), SR, HOP, FRAME, MINE)
    with pytest.raises(ValueError):
        run_config(clean_clip(), SR, 0, FRAME, MINE)
