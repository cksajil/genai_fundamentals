import jax
import jax.numpy as jnp


def make_causal_mask(seq_len: int) -> jax.Array:
    """Return a [T, T] boolean causal mask where mask[i, j] is True iff j <= i.

    Args:
        seq_len: Sequence length T (must be >= 0).

    Returns:
        Boolean jax.Array of shape (T, T).

    Raises:
        ValueError: If seq_len < 0.
    """
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative.")
    pos_indices = jnp.arange(seq_len)
    mask = pos_indices[:, None] >= pos_indices[None, :]
    mask = mask.astype(jnp.bool_)
    return mask
