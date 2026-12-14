import numpy as np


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
