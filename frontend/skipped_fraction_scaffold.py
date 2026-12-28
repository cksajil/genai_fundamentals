# Add this to frontend/energy_gate.py

import numpy as np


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
