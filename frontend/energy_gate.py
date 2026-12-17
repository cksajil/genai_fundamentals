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
