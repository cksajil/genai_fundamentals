"""A.E B4 Turn bench: how many seconds the gate saves, and what it costs.

New file: frontend/bench_turn.py
"""

import wave
from typing import List, NamedTuple, Optional

import numpy as np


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
    # TODO
    raise NotImplementedError


def compare(clips: List[np.ndarray], sr: int, hop: int, frame_len: int,
            mine: GateConfig, baseline: GateConfig) -> Bench:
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
    # TODO
    raise NotImplementedError
