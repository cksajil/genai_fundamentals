"""A.E B4 Turn bench: how many seconds the gate saves, and what it costs.

New file: frontend/bench_turn.py
"""

import wave
from typing import List, NamedTuple, Optional

import numpy as np

from frontend.energy_gate import (
    apply_hangover,
    find_endpoint,
    ms_to_frames,
    noise_floor_db,
    skipped_fraction,
    speech_mask,
    threshold_db,
    turn_timing,
)
from frontend.frame_rms import frame_rms, frame_signal, rms_to_db


class GateConfig(NamedTuple):
    """One way of deciding that a turn is over.

    wait_ms: silence to wait before declaring the turn over.
    hangover_ms: how long the gate stays on after speech drops.
    fixed_threshold_db: a fixed speech threshold. None means use the
        adaptive one, noise floor plus margin_db.
    margin_db: margin above the noise floor, used only when adaptive.
    """

    wait_ms: int
    hangover_ms: int = 0
    fixed_threshold_db: Optional[float] = None
    margin_db: float = 6.0


class Bench(NamedTuple):
    """The comparison, over a set of clips."""

    n: int
    mean_delay_mine: float
    mean_delay_base: float
    mean_saving: float
    cutoff_rate_mine: float
    cutoff_rate_base: float


def load_wav(path: str) -> tuple:
    """Read a 16-bit PCM wav as mono float in [-1, 1]. Given, not part of the brick."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM")
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return x, sr


def run_config(samples: np.ndarray, sr: int, hop: int, frame_len: int, cfg: GateConfig):
    """Run the whole front end once and return a TurnTiming.

    The steps, in order, all of them already written and tested:
      1. frame the signal and take the RMS of each frame, then dB
      2. the threshold: cfg.fixed_threshold_db, or the noise floor plus
         cfg.margin_db when that is None
      3. the speech mask, then the hangover from cfg.hangover_ms
      4. cfg.wait_ms through ms_to_frames
      5. turn_timing

    Args:
        samples: mono audio in [-1, 1].
        sr: sample rate.
        hop: hop size in samples.
        frame_len: frame length in samples.
        cfg: the configuration to run.

    Returns:
        The TurnTiming for this clip under this configuration.

    Raises:
        ValueError: if samples is not 1-D, or hop or frame_len is not positive.
    """
    if samples.ndim != 1:
        raise ValueError("Samples not 1D")
    if hop <= 0 or frame_len <= 0:
        raise ValueError("Negative parameters")

    sig_frames = frame_signal(samples, frame_len, hop)
    db = rms_to_db(frame_rms(sig_frames))

    if cfg.fixed_threshold_db is not None:
        threshold = cfg.fixed_threshold_db
    else:
        threshold = threshold_db(noise_floor_db(db), margin_db=cfg.margin_db)

    mask = speech_mask(db, threshold)

    hang_frames = ms_to_frames(cfg.hangover_ms, hop, sr)
    gated = apply_hangover(mask, hang_frames)

    wait_frames = ms_to_frames(cfg.wait_ms, hop, sr)

    return turn_timing(gated, wait_frames, hop, sr)


def compare(
    clips: List[np.ndarray],
    sr: int,
    hop: int,
    frame_len: int,
    mine: GateConfig,
    baseline: GateConfig,
) -> Bench:
    """Run both configurations over every clip and average.

    A clip where a configuration never ends the turn counts as a cut-off
    for that configuration and is left out of that configuration's mean
    delay, because there is no delay to average.

    Args:
        clips: one mono array per clip.
        sr, hop, frame_len: as in run_config.
        mine: your gate.
        baseline: the fixed-timeout gate you are claiming to beat.

    Returns:
        A Bench. mean_saving is mean_delay_base minus mean_delay_mine.

    Raises:
        ValueError: if clips is empty.
    """
    n = len(clips)
    if n == 0:
        raise ValueError("Empty clips")

    delays_mine, delays_base = [], []
    cuts_mine, cuts_base = 0, 0

    for clip in clips:
        t_mine = run_config(clip, sr, hop, frame_len, mine)
        t_base = run_config(clip, sr, hop, frame_len, baseline)

        if t_mine.delay is not None:
            delays_mine.append(t_mine.delay)
        if t_mine.cut_off or t_mine.end_time is None:
            cuts_mine += 1

        if t_base.delay is not None:
            delays_base.append(t_base.delay)
        if t_base.cut_off or t_base.end_time is None:
            cuts_base += 1

    mean_delay_mine = np.mean(delays_mine)
    mean_delay_base = np.mean(delays_base)
    mean_saving = mean_delay_base - mean_delay_mine
    cutoff_rate_mine = cuts_mine / n
    cutoff_rate_base = cuts_base / n

    return Bench(
        n,
        mean_delay_mine,
        mean_delay_base,
        mean_saving,
        cutoff_rate_mine,
        cutoff_rate_base,
    )
