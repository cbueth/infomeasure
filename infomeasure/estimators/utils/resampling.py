"""Resampling utilities for statistical hypothesis testing."""

from typing import Callable

from numpy import arange, concatenate, integer, issubdtype, ndarray
from numpy.random import Generator

STATISTICAL_TEST_METHODS = (
    "permutation_test",
    "bootstrap",
    "block_bootstrap",
    "block_permutation",
    "circular_shift",
)
BLOCK_RESAMPLING_METHODS = ("block_bootstrap", "block_permutation")


def validate_block_len(block_len: int | None, *, required: bool = False) -> int | None:
    """Validate a block length for block-based surrogate resampling.

    Parameters
    ----------
    block_len : int | None
        Number of consecutive samples per block. Must be >= 1 when provided.
    required : bool, optional
        Whether ``None`` should be rejected. Default is False.

    Returns
    -------
    int | None
        Validated integer block length, or ``None`` when optional and omitted.

    Raises
    ------
    ValueError
        If ``block_len`` is missing when required, not an integer, a boolean,
        or less than 1.
    """
    if block_len is None:
        if required:
            raise ValueError(
                "block_len must be provided (and >= 1) for block-based resampling."
            )
        return None
    if isinstance(block_len, bool) or not issubdtype(type(block_len), integer):
        raise ValueError(
            "block_len must be a positive integer (>= 1), "
            f"not {block_len} ({type(block_len)})."
        )
    block_len_int = int(block_len)
    if block_len_int < 1:
        raise ValueError(f"block_len must be at least 1, got {block_len_int}.")
    return block_len_int


def block_permutation_indices(n: int, block_len: int, rng: Generator) -> ndarray:
    """Return source indices for a block permutation of ``n`` samples.

    Contiguous blocks of ``block_len`` samples (the last block may be shorter)
    are shuffled as units. Values ``>= n`` produce a single block, reducing to
    the identity order.
    """
    block_len_int = validate_block_len(block_len, required=True)
    if n <= 0:
        return arange(0, dtype=int)
    starts = arange(0, n, block_len_int)
    rng.shuffle(starts)
    if len(starts) == 1:
        return arange(n)
    return concatenate(
        [arange(int(start), min(int(start) + block_len_int, n)) for start in starts]
    )


def circular_shift_indices(n: int, rng: Generator) -> ndarray:
    """Return source indices for a uniformly random circular shift of ``n`` samples."""
    if n <= 0:
        return arange(0, dtype=int)
    offset = int(rng.integers(0, n))
    return (arange(n) + offset) % n


def block_bootstrap_indices(n: int, block_len: int, rng: Generator) -> ndarray:
    """Return source indices for a non-wrapping block bootstrap of ``n`` samples.

    Contiguous blocks of ``min(block_len, n)`` samples are drawn with
    replacement until at least ``n`` indices are collected, then truncated to
    ``n``. Values ``>= n`` reduce to a single full-length block (identity).
    """
    block_len_int = validate_block_len(block_len, required=True)
    if n <= 0:
        return arange(0, dtype=int)
    eff_len = min(block_len_int, n)
    n_blocks = (n + eff_len - 1) // eff_len
    max_start = n - eff_len
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    offsets = arange(eff_len)
    return (starts[:, None] + offsets[None, :]).ravel()[:n]


def make_axis0_resampler(
    method: str,
    rng: Generator,
    block_len: int | None = None,
) -> Callable[[ndarray], ndarray]:
    """Build an axis-0 resampling function for the given statistical test method.

    Parameters
    ----------
    method : str
        Resampling method name. One of ``"permutation_test"``, ``"bootstrap"``,
        ``"block_bootstrap"``, ``"block_permutation"``, or ``"circular_shift"``.
    rng : Generator
        NumPy random generator used for sampling.
    block_len : int | None, optional
        Block length in samples, required for ``"block_bootstrap"`` and
        ``"block_permutation"``.

    Returns
    -------
    Callable[[ndarray], ndarray]
        Function that resamples an array along ``axis=0``.
    """
    if method not in STATISTICAL_TEST_METHODS:
        raise ValueError(f"Invalid statistical test method: {method}.")

    validated_block_len = validate_block_len(
        block_len, required=method in BLOCK_RESAMPLING_METHODS
    )

    if method == "permutation_test":
        return lambda data_src: rng.permutation(data_src, axis=0)
    if method == "bootstrap":
        return lambda data_src: rng.choice(
            data_src, size=data_src.shape[0], replace=True, axis=0
        )
    if method == "block_permutation":
        return lambda data_src: data_src[
            block_permutation_indices(data_src.shape[0], validated_block_len, rng)
        ]
    if method == "circular_shift":
        return lambda data_src: data_src[circular_shift_indices(data_src.shape[0], rng)]
    return lambda data_src: data_src[
        block_bootstrap_indices(data_src.shape[0], validated_block_len, rng)
    ]
