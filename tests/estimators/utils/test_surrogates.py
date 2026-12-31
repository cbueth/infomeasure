"""Tests for the surrogate index helpers used by the statistical tests."""

import numpy as np
import pytest

from infomeasure.estimators.utils.surrogates import (
    block_bootstrap_indices,
    block_permutation_indices,
    validate_block_len,
)


@pytest.mark.parametrize(
    "n, block_len", [(10, 3), (10, 5), (11, 4), (100, 7), (6, 1), (2, 1)]
)
def test_block_bootstrap_indices_shape_and_contiguity(n, block_len):
    """Indices have length n, stay in range, and come in contiguous blocks."""
    idx = block_bootstrap_indices(n, block_len, np.random.default_rng(0))
    assert len(idx) == n
    assert idx.min() >= 0
    assert idx.max() <= n - 1
    # Every full block (and the cut last block) is a run of consecutive indices.
    for start in range(0, n, block_len):
        block = idx[start : start + block_len]
        assert np.all(np.diff(block) == 1)


@pytest.mark.parametrize("n, block_len", [(5, 5), (5, 7), (1, 1), (1, 3)])
def test_block_bootstrap_indices_identity_when_block_covers_series(n, block_len):
    """A block at least as long as the series gives back the original order."""
    idx = block_bootstrap_indices(n, block_len, np.random.default_rng(0))
    np.testing.assert_array_equal(idx, np.arange(n))


def test_block_bootstrap_indices_seeded_reproducible():
    """The same seed gives the same indices."""
    a = block_bootstrap_indices(50, 4, np.random.default_rng(42))
    b = block_bootstrap_indices(50, 4, np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


def test_block_bootstrap_indices_resamples():
    """With several blocks the result is not always the identity."""
    rng = np.random.default_rng(1)
    draws = [block_bootstrap_indices(30, 3, rng) for _ in range(20)]
    assert any(not np.array_equal(d, np.arange(30)) for d in draws)


@pytest.mark.parametrize(
    "n, block_len", [(10, 3), (10, 5), (11, 4), (100, 7), (6, 1), (2, 1)]
)
def test_block_permutation_indices_is_permutation(n, block_len):
    """Indices contain every original index exactly once."""
    idx = block_permutation_indices(n, block_len, np.random.default_rng(0))
    assert len(idx) == n
    np.testing.assert_array_equal(np.sort(idx), np.arange(n))


@pytest.mark.parametrize(
    "n, block_len", [(10, 3), (10, 5), (11, 4), (100, 7), (6, 1), (2, 1)]
)
def test_block_permutation_indices_preserves_blocks(n, block_len):
    """Original non-overlapping blocks stay intact and internally ordered."""
    idx = block_permutation_indices(n, block_len, np.random.default_rng(0))

    for start in range(0, n, block_len):
        block = np.arange(start, min(start + block_len, n))
        positions = np.array([np.flatnonzero(idx == value)[0] for value in block])
        np.testing.assert_array_equal(
            positions,
            np.arange(positions[0], positions[0] + len(block)),
        )


@pytest.mark.parametrize("n, block_len", [(5, 5), (5, 7), (1, 1), (1, 3)])
def test_block_permutation_indices_identity_when_block_covers_series(n, block_len):
    """A block at least as long as the series gives back the original order."""
    idx = block_permutation_indices(n, block_len, np.random.default_rng(0))
    np.testing.assert_array_equal(idx, np.arange(n))


def test_block_permutation_indices_seeded_reproducible():
    """The same seed gives the same indices."""
    a = block_permutation_indices(50, 4, np.random.default_rng(42))
    b = block_permutation_indices(50, 4, np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


def test_block_permutation_indices_resamples():
    """With several blocks the result is not always the identity."""
    rng = np.random.default_rng(1)
    draws = [block_permutation_indices(30, 3, rng) for _ in range(20)]
    assert any(not np.array_equal(d, np.arange(30)) for d in draws)


@pytest.mark.parametrize("block_len", [1, 5, np.int64(3)])
def test_validate_block_len_valid(block_len):
    """Positive integers, including NumPy integers, are accepted."""
    assert validate_block_len(block_len) == int(block_len)


@pytest.mark.parametrize("block_len", [0, -1, 2.0, "3", None, True, False])
def test_validate_block_len_invalid(block_len):
    """Zero, negatives, floats, strings, None and booleans are rejected."""
    with pytest.raises(ValueError):
        validate_block_len(block_len)


@pytest.mark.parametrize("block_len", [7, 8, 9])
def test_block_bootstrap_indices_boundary_around_n(block_len):
    """Block lengths n - 1, n and n + 1 stay valid; n and above are the identity."""
    n = 8
    idx = block_bootstrap_indices(n, block_len, np.random.default_rng(0))
    assert len(idx) == n
    assert idx.min() >= 0
    assert idx.max() <= n - 1
    for start in range(0, n, block_len):
        block = idx[start : start + block_len]
        assert np.all(np.diff(block) == 1)
    if block_len >= n:
        np.testing.assert_array_equal(idx, np.arange(n))


def test_block_bootstrap_indices_n_minus_one_resamples():
    """A block one shorter than the series can still resample."""
    draws = [
        block_bootstrap_indices(8, 7, np.random.default_rng(seed)) for seed in range(10)
    ]
    assert any(not np.array_equal(draw, np.arange(8)) for draw in draws)


@pytest.mark.parametrize("block_len", [9, 10, 11])
def test_block_permutation_indices_boundary(block_len):
    """Block lengths around the series length preserve permutation properties."""
    n = 10
    rng = np.random.default_rng(42)
    draws = [block_permutation_indices(n, block_len, rng) for _ in range(20)]

    for idx in draws:
        np.testing.assert_array_equal(np.sort(idx), np.arange(n))

        if block_len >= n:
            np.testing.assert_array_equal(idx, np.arange(n))
        else:
            identity = np.arange(n)
            reordered = np.concatenate(([n - 1], np.arange(n - 1)))
            assert np.array_equal(idx, identity) or np.array_equal(idx, reordered)

    if block_len == n - 1:
        assert any(not np.array_equal(idx, np.arange(n)) for idx in draws)
