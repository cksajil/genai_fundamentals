from typing import NamedTuple, Optional

import numpy as np


def apply_hangover(mask: np.ndarray, hang_frames: int) -> np.ndarray:
    """Keep speech on for `hang_frames` frames after every speech frame.

    Hangover only looks forward in time: a frame becomes True if any of
    the `hang_frames` frames just before it is True. It never turns a
    True into False, and never turns on a frame before the first speech.
    Each row of a batch is independent; hangover must not leak from the
    end of one row into the start of the next.

    Args:
        mask: bool array, shape (T,) or (B, T). True = speech frame.
        hang_frames: H, number of frames to stay on after speech. H >= 0.

    Returns:
        bool array, same shape as `mask`.

    Raises:
        ValueError: if hang_frames < 0.
    """
    if hang_frames < 0:
        raise ValueError("Hang frames less than zero")
    out = mask.copy()
    T = mask.shape[-1]
    for k in range(1, hang_frames + 1):
        if k < T:
            out[..., k:] |= mask[..., : T - k]
    return out


def noise_floor_db(db: np.ndarray, quantile: float = 0.1) -> np.ndarray:
    """Background level: the dB value below which `quantile` of frames fall.

    Args:
        db: frame levels in dB, shape [..., T].
        quantile: share of the quietest frames, e.g. 0.1.

    Returns:
        floor per signal, shape [..., 1] (kept so it broadcasts against db).
    """
    return np.quantile(db, quantile, axis=-1, keepdims=True)


def threshold_db(floor_db: np.ndarray, margin_db: float = 10.0) -> np.ndarray:
    """Threshold = floor + margin. Same shape as floor_db."""
    return floor_db + margin_db


def speech_mask(db: np.ndarray, threshold: np.ndarray | float) -> np.ndarray:
    """True where a frame is louder than the threshold (strictly greater).

    Args:
        db: shape [..., T].
        threshold: scalar or shape [..., 1].

    Returns:
        bool array, same shape as db.
    """

    return db > threshold


def ms_to_frames(ms: int, hop: int, sr: int) -> int:
    """Convert a duration in milliseconds to a whole number of frames.

    A frame starts every `hop` samples, so a duration covers
    ms * sr / (1000 * hop) frames, which is rarely a whole number.
    Round up: a hangover of `ms` must last at least that long, never less.

    Compute it with integers only. Going through float and calling
    math.ceil gives the wrong answer for some inputs, because
    70 / 1000 * 48000 is 3360.0000000000005, not 3360.

    Args:
        ms: duration in milliseconds, zero or more.
        hop: hop size in samples, one or more.
        sr: sample rate in samples per second, one or more.

    Returns:
        The number of frames, rounded up. An int, never a float.

    Raises:
        ValueError: if ms is negative, or hop or sr is not positive.
    """
    if ms < 0 or hop <= 0 or sr <= 0:
        raise ValueError("ms must be non-negative, and hop and sr must be positive.")

    n_frames = -(-(ms * sr) // (1000 * hop))
    return n_frames


def skipped_fraction(mask: np.ndarray) -> np.ndarray:
    """Fraction of frames the gate switched off, one number per clip.

    `mask` is the gate's output: True where the frame holds speech and is
    kept, False where it is skipped. The skipped fraction is how much of
    the time axis was switched off, so it is 1 minus the mean along T.

    Accepts a single clip of shape (T,) or a batch of shape (B, T).
    A single clip gives one number; a batch gives one per clip, shape (B,).

    Args:
        mask: boolean array of shape (T,) or (B, T).

    Returns:
        A float64 array: shape () for (T,) input, shape (B,) for (B, T).

    Raises:
        ValueError: if mask is not 1-D or 2-D, or if T is zero.
    """
    if mask.ndim not in (1, 2):
        raise ValueError("Invalid dimension")
    elif mask.shape[-1] == 0:
        raise ValueError("Invalid dimension")
    else:
        return 1 - mask.mean(axis=-1)


def find_endpoint(mask: np.ndarray, wait_frames: int) -> Optional[int]:
    """Find the frame where the turn can be declared over.

    Walk the mask from the start, counting silent frames in a row. Any
    speech frame resets the count to zero. The endpoint is the first
    frame at which the run reaches `wait_frames`.

    Returns None when no run ever gets that long, which in a live stream
    means the speaker has not finished yet.

    Args:
        mask: boolean array of shape (T,). True is speech, False is silence.
        wait_frames: silent frames in a row before the turn is declared
            over, as given by ms_to_frames. One or more.

    Returns:
        The frame index of the endpoint, or None.

    Raises:
        ValueError: if mask is not 1-D, or wait_frames is not positive.
    """
    if mask.ndim != 1:
        raise ValueError("Invalid dimension")
    elif wait_frames <= 0:
        raise ValueError("Invalid size")
    else:
        n = mask.shape[0]
        count = 0
        ans = None
        for i in range(n):
            if mask[i] == 0:
                count = count + 1
            else:
                count = 0
            if count >= wait_frames:
                ans = i
                break
        return ans


class TurnTiming(NamedTuple):
    """What the end timer decided about one turn.

    end_time: seconds from the start of the clip to the endpoint frame,
        or None if the turn never ended.
    delay: seconds between the last speech frame and the endpoint,
        which is what the speaker experiences as waiting. None if the
        turn never ended, or if there was no speech at all.
    cut_off: True if any speech comes after the endpoint.
    """

    end_time: Optional[float]
    delay: Optional[float]
    cut_off: bool


def turn_timing(mask: np.ndarray, wait_frames: int, hop: int, sr: int) -> TurnTiming:
    """Turn an endpoint decision into seconds, and check whether it cut anyone off.

    Reuses find_endpoint. Frame i starts at i * hop / sr seconds.
    The delay is measured from the last speech frame at or before the
    endpoint, not from the last speech frame in the whole clip.

    Args:
        mask: boolean array of shape (T,). True is speech.
        wait_frames: silent frames in a row before the turn is declared over.
        hop: hop size in samples, one or more.
        sr: sample rate, one or more.

    Returns:
        A TurnTiming.

    Raises:
        ValueError: if hop or sr is not positive. Other bad arguments are
            rejected by find_endpoint.
    """
    if hop <= 0:
        raise ValueError("Hop is not positive")
    if sr <= 0:
        raise ValueError("Sampling rate is not positve")

    end_point = find_endpoint(mask, wait_frames)

    if end_point is None:
        end_time, delay, cut_off = None, None, False
    else:
        is_non_zero = np.flatnonzero(mask[: end_point + 1])
        if is_non_zero.size == 0:
            delay = None
        else:
            last_speech_frame = is_non_zero[-1]
            delay = (end_point - last_speech_frame) * hop / sr

        end_time = end_point * hop / sr

        cut_off = bool(mask[end_point + 1 :].any())

    return TurnTiming(end_time, delay, cut_off)
