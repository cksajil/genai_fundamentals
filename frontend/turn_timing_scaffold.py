# Add this to frontend/energy_gate.py

from typing import NamedTuple, Optional
from frontend.find_endpoint_scaffold import find_endpoint
import numpy as np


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
