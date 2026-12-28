# Add this to frontend/energy_gate.py

from typing import Optional

import numpy as np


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
