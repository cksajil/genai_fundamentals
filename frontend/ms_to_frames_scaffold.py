# Add this to frontend/energy_gate.py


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
