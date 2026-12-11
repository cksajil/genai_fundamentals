"""Brick B1: vector norms for audio frames.

Capstone D (Malayalam wake word on ESP32) > R1 Front end: energy gate > B1.
Reused by: B2 frame RMS (L2), B4 feature norm (unit), R3 gradient clipping,
Capstone C cosine distance for leakage checks.

Every function works on one frame of shape [N] or a batch of frames of
shape [F, N]. The norm is always taken over the LAST axis (the sample axis N),
so a batch of shape [F, N] gives one value per frame, shape [F].
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def l1(x: ArrayLike) -> NDArray[np.float64] | float:
    """L1 norm: sum of absolute values over the last axis.

    Example: l1([0.3, -0.4, 0, 0]) == 0.7
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.abs(x)
    l1_norm = np.sum(x, axis=-1)
    return l1_norm


def l2(x: ArrayLike) -> NDArray[np.float64] | float:
    """L2 norm: square root of the sum of squares over the last axis.

    Example: l2([0.3, -0.4, 0, 0]) == 0.5
    Do not call np.linalg.norm; build it from the atoms.
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.square(x)
    l2_norm = np.sqrt(np.sum(x, axis=-1))
    return l2_norm


def linf(x: ArrayLike) -> NDArray[np.float64] | float:
    """L-infinity (max) norm: largest absolute value over the last axis.

    Example: linf([0.3, -0.4, 0, 0]) == 0.4
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.abs(x)
    l_inf = np.max(x, axis=-1)
    return l_inf


def norms(x: ArrayLike) -> tuple:
    """Return (l1, l2, linf) of x, each over the last axis.

    Example: norms([3, -4]) == (7.0, 5.0, 4.0)
    """
    return (l1(x), l2(x), linf(x))


def unit(x: ArrayLike) -> NDArray[np.float64]:
    """Scale x so its L2 norm is 1 (per frame, over the last axis).

    Example: unit([0.3, -0.4, 0, 0]) == [0.6, -0.8, 0, 0]
    Raises ValueError if any frame has L2 norm 0 (digital silence),
    because it has no direction to keep.
    """
    l2_norm = l2(x)
    if np.any(l2_norm == 0):
        raise ValueError("Cannot normalize frame with L2 norm 0 (digital silence).")
    else:
        return x / l2_norm[..., np.newaxis]  # Keep last axis for broadcasting
