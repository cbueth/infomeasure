"""Surrogate index generation for time-series-aware statistical tests."""

from numpy import arange, integer, issubdtype, ndarray
from numpy.random import Generator


def validate_block_len(block_len) -> int:
    """Check that ``block_len`` is a positive integer.

    Parameters
    ----------
    block_len : int
        Length of the contiguous blocks.

    Returns
    -------
    int
        The validated block length.

    Raises
    ------
    ValueError
        If ``block_len`` is not an integer (booleans included) or is smaller than 1.
    """
    if isinstance(block_len, bool) or not issubdtype(type(block_len), integer):
        raise ValueError(
            f"block_len must be a positive integer, not {block_len!r} ({type(block_len)})."
        )
    if block_len < 1:
        raise ValueError(f"block_len must be at least 1, not {block_len}.")
    return int(block_len)


def block_bootstrap_indices(n: int, block_len: int, rng: Generator) -> ndarray:
    """Draw indices for a moving-block bootstrap of a series of length ``n``.

    Contiguous, non-wrapping blocks of ``block_len`` indices are drawn with
    replacement and concatenated, then cut to length ``n``. Each block start is
    drawn independently and uniformly from ``[0, n - block_len]`` and
    ``ceil(n / block_len)`` blocks are used, so sampled blocks can overlap or
    leave gaps. If ``block_len >= n`` the identity ``0, ..., n - 1`` is
    returned. In ``statistical_test`` this makes every resampled value equal the
    observed value, which yields a ``p_value`` of ``0.0`` and a ``t_score`` of
    ``nan`` rather than a meaningful test.

    Parameters
    ----------
    n : int
        Length of the series to resample.
    block_len : int
        Length of the contiguous blocks.
    rng : Generator
        Random number generator.

    Returns
    -------
    ndarray
        Integer indices of length ``n``.
    """
    block_len = validate_block_len(block_len)
    if block_len >= n:
        return arange(n)
    n_blocks = -(-n // block_len)
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    indices = (starts[:, None] + arange(block_len)).ravel()
    return indices[:n]
