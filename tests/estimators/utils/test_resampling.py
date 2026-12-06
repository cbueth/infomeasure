"""Tests for block-based and standard axis-0 resampling helpers."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from infomeasure.estimators.utils.resampling import (
    block_bootstrap_indices,
    block_permutation_indices,
    circular_shift_indices,
    make_axis0_resampler,
    validate_block_len,
)


@pytest.mark.parametrize("bad_len", [0, -1, -10, 1.5, True, False, "3"])
def test_validate_block_len_rejects_invalid_values(bad_len):
    """Invalid block_len values must raise ValueError."""
    with pytest.raises(ValueError):
        validate_block_len(bad_len)


def test_validate_block_len_required_none_raises():
    """Omitting block_len when required must raise ValueError."""
    with pytest.raises(ValueError, match="block_len must be provided"):
        validate_block_len(None, required=True)
    assert validate_block_len(None, required=False) is None


@pytest.mark.parametrize("n,block_len", [(10, 1), (10, 3), (10, 4), (10, 10), (10, 17)])
def test_block_permutation_preserves_multiset_and_blocks(n, block_len):
    """Block permutation preserves the multiset and within-block contiguous order."""
    rng = np.random.default_rng(17)
    order = block_permutation_indices(n, block_len, rng)
    assert len(order) == n
    assert_array_equal(np.sort(order), np.arange(n))

    if block_len >= n:
        assert_array_equal(order, np.arange(n))
        return

    pos = 0
    seen_blocks = set()
    while pos < n:
        start = int(order[pos])
        assert start % block_len == 0
        block_id = start // block_len
        assert block_id not in seen_blocks
        seen_blocks.add(block_id)
        expected = np.arange(start, min(start + block_len, n))
        assert_array_equal(order[pos : pos + len(expected)], expected)
        pos += len(expected)


@pytest.mark.parametrize("n,block_len", [(10, 1), (10, 3), (10, 4), (10, 10), (10, 17)])
def test_block_bootstrap_contiguous_blocks_and_identity_clamp(n, block_len):
    """Block bootstrap draws contiguous blocks and clamps block_len >= n to identity."""
    rng = np.random.default_rng(29)
    order = block_bootstrap_indices(n, block_len, rng)
    assert len(order) == n
    assert np.all((order >= 0) & (order < n))

    if block_len >= n:
        assert_array_equal(order, np.arange(n))
        return

    # Every drawn block (except possibly the final truncated block) advances by +1.
    for block_start in range(0, n, block_len):
        chunk = order[block_start : min(block_start + block_len, n)]
        assert_array_equal(chunk, np.arange(chunk[0], chunk[0] + len(chunk)))


@pytest.mark.parametrize("n", [1, 2, 5, 12])
def test_circular_shift_preserves_circular_order(n):
    """Circular shift rotates indices modulo n."""
    rng = np.random.default_rng(7)
    order = circular_shift_indices(n, rng)
    assert len(order) == n
    assert_array_equal(np.sort(order), np.arange(n))
    offset = int(order[0])
    assert_array_equal(order, (np.arange(n) + offset) % n)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize(
    "method", ["block_permutation", "block_bootstrap", "circular_shift"]
)
def test_short_series_resampling(n, method):
    """Short series (including n=1) work cleanly and block_len >= n is identity."""
    data = np.arange(n * 2).reshape(n, 2)
    resampler = make_axis0_resampler(method, np.random.default_rng(11), block_len=n + 3)
    out = resampler(data)
    assert out.shape == data.shape
    if method != "circular_shift" or n == 1:
        assert_array_equal(out, data)


def test_block_permutation_preserves_ar1_autocorrelation():
    """Block permutation retains short-range autocorrelation of an AR(1) series."""
    rng = np.random.default_rng(12345)
    n = 500
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + rng.uniform(-1.0, 1.0)

    def lag1_corr(arr):
        centered = arr - arr.mean()
        return np.dot(centered[1:], centered[:-1]) / np.dot(centered, centered)

    rho = lag1_corr(x)
    assert rho > 0.6
    resampler = make_axis0_resampler(
        "block_permutation", np.random.default_rng(7), block_len=20
    )
    rho_block = lag1_corr(resampler(x))
    assert abs(rho_block - rho) <= 0.1
