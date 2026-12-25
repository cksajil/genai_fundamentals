import jax
import jax.numpy as jnp
import pytest

from minigpt.mask import make_causal_mask


@pytest.mark.parametrize("seq_len", [1, 2, 5, 16])
def test_matches_jnp_tril(seq_len: int) -> None:
    mask = make_causal_mask(seq_len)
    expected = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))

    assert isinstance(mask, jax.Array)
    assert mask.shape == (seq_len, seq_len)
    assert mask.dtype == jnp.bool_
    assert bool(jnp.array_equal(mask, expected))


def test_zero_length() -> None:
    mask = make_causal_mask(0)
    assert mask.shape == (0, 0)
    assert mask.dtype == jnp.bool_


def test_causal_semantics() -> None:
    T = 4
    mask = make_causal_mask(T)
    for i in range(T):
        for j in range(T):
            assert bool(mask[i, j]) is (j <= i), f"Mismatch at ({i}, {j})"


def test_negative_length_raises() -> None:
    with pytest.raises(ValueError):
        make_causal_mask(-1)


def test_jit_compatible() -> None:
    jitted = jax.jit(make_causal_mask, static_argnums=(0,))
    mask = jitted(8)
    expected = jnp.tril(jnp.ones((8, 8), dtype=jnp.bool_))
    assert bool(jnp.array_equal(mask, expected))
