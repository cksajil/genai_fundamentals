"""Frame RMS: audio samples -> frames -> one loudness number per frame.

Brick 1 of rung A·E (end-of-speech detection). Reused by C·R6 (audio audit)
and D·R1 (wake-word front end).

Shapes:
    signal [L]  ->  frames [F, N]  ->  rms [F]  ->  db [F]
    F = 1 + floor((L - N) / hop), full frames only, no padding.
"""

from __future__ import annotations

import numpy as np

from frontend.norms import l2  # owned brick D·B1: L2 norm over the last axis


def frame_count(length: int, frame_len: int, hop: int) -> int:
    """Number of full frames that fit in a signal.

    Args:
        length: L, number of samples in the signal.
        frame_len: N, samples per frame (400 = 25 ms at 16 kHz).
        hop: samples between frame starts (160 = 10 ms at 16 kHz).

    Returns:
        F = 1 + floor((L - N) / hop), or 0 when L < N.

    Raises:
        ValueError: if frame_len <= 0 or hop <= 0.
    """
    if frame_len <= 0 or hop <= 0:
        raise ValueError("Either frame length or hop length less than zero")
    elif length < frame_len:
        return 0
    else:
        return 1 + (length - frame_len) // hop

    raise NotImplementedError


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    """Cut a 1-D signal into overlapping frames.

    Args:
        x: signal, shape [L].
        frame_len: N, samples per frame.
        hop: samples between frame starts.

    Returns:
        frames, shape [F, N]. Row f holds x[f*hop : f*hop + N].
        When L < N, shape is [0, N].
    """
    sig_len = x.shape[0]
    F = frame_count(sig_len, frame_len, hop)

    row_starts = np.arange(F)[:, None] * hop  # Shape: [F, 1]
    col_offsets = np.arange(frame_len)[None, :]  # Shape: [1, N]
    indices = row_starts + col_offsets  # Shape: [F, N]

    return x[indices]


def frame_rms(frames: np.ndarray) -> np.ndarray:
    """RMS of each frame: L2 norm over the last axis divided by sqrt(N).

    Args:
        frames: shape [F, N].

    Returns:
        rms, shape [F].
    """
    rms = l2(frames) / np.sqrt(frames.shape[-1])
    return rms


def rms_to_db(rms: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Convert RMS to dBFS: 20 * log10(rms + eps). Full scale 1.0 -> 0 dB.

    Args:
        rms: shape [F], values >= 0.
        eps: keeps silence finite (rms 0 -> -200 dB with the default).

    Returns:
        db, shape [F], always finite.
    """
    return 20 * np.log10(rms + eps)
