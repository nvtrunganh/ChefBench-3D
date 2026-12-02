"""Pure-JAX 32-bit SplitMix32 PRNG and deterministic seed mixing."""

from __future__ import annotations

import jax
import jax.numpy as jnp

_U32_MASK = 0xFFFFFFFF
_GAMMA_INT = 0x9E3779B9
_MUL1_INT = 0x85EBCA6B
_MUL2_INT = 0xC2B2AE35

_GAMMA = jnp.uint32(_GAMMA_INT)
_MUL1 = jnp.uint32(_MUL1_INT)
_MUL2 = jnp.uint32(_MUL2_INT)


def seed_to_u32(seed: int) -> int:
    """Hash an arbitrary integer seed into a well-mixed uint32 PRNG state."""
    s = (((int(seed) & _U32_MASK) ^ 0xA5A5A5A5) + _GAMMA_INT) & _U32_MASK
    z = s
    z = ((z ^ (z >> 16)) * _MUL1_INT) & _U32_MASK
    z = ((z ^ (z >> 13)) * _MUL2_INT) & _U32_MASK
    return (z ^ (z >> 16)) & _U32_MASK


def jax_splitmix32_next(state: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Advance SplitMix32 uint32 state and return `(next_state, rand_u32)`."""
    s = jnp.uint32(state) + _GAMMA
    z = s
    z = (z ^ (z >> jnp.uint32(16))) * _MUL1
    z = (z ^ (z >> jnp.uint32(13))) * _MUL2
    z = z ^ (z >> jnp.uint32(16))
    return s, z


def jax_splitmix32_uniform(state: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return `(next_state, u)` where `u` is float32 in `[0, 1)`."""
    ns, out = jax_splitmix32_next(state)
    val = (out >> jnp.uint32(8)).astype(jnp.float32) * jnp.float32(1.0 / 16777216.0)
    return ns, val


def jax_splitmix32_randint(state: jax.Array, low: int, high: int) -> tuple[jax.Array, jax.Array]:
    """Return `(next_state, r)` with int32 `r` in `[low, high)`."""
    ns, out = jax_splitmix32_next(state)
    return ns, jnp.int32(low) + (out % jnp.uint32(high - low)).astype(jnp.int32)
