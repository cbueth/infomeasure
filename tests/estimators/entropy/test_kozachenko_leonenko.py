"""Explicit Kozachenko-Leonenko entropy estimator tests."""

import numpy as np
import pytest
from numpy import inf
from scipy.spatial import KDTree
from scipy.special import digamma

from infomeasure import cross_entropy, entropy
from infomeasure.estimators.entropy import KozachenkoLeonenkoEntropyEstimator
from infomeasure.estimators.utils.unit_ball_volume import unit_ball_volume


def _kl_cross_entropy_reference(
    data_p, data_q, *, k, ksg_id=1, minkowski_p=inf, base="e"
):
    """Evaluate the documented Kozachenko-Leonenko cross-entropy formula."""
    p = np.asarray(data_p, dtype=float)
    q = np.asarray(data_q, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if q.ndim == 1:
        q = q[:, None]
    N = p.shape[0]
    M = q.shape[0]
    d = q.shape[1]
    if N == 0 or M == 0:
        return np.nan
    distances, _ = KDTree(q).query(p, k, p=minkowski_p)
    if distances.ndim > 1:
        distances = distances[:, -1]
    c_d = unit_ball_volume(d, r=1 / 2, p=minkowski_p)
    psi_k = digamma(k)
    if ksg_id == 2:
        psi_k -= 1.0 / k
    hx = (
        -psi_k
        + digamma(M)
        + np.log(c_d)
        + d * np.sum(np.log(2 * distances[distances > 0])) / N
    )
    return hx / np.log(base) if base != "e" else hx


@pytest.mark.parametrize("data_len", [100, 1000])
@pytest.mark.parametrize("noise_level", [0, 1e-5])
@pytest.mark.parametrize("minkowski_p", [1.0, 1.5, inf])
@pytest.mark.parametrize("k", [1, 4, 10])
def test_kl_entropy(data_len, noise_level, minkowski_p, k, default_rng):
    """Test the discrete entropy estimator."""
    data = default_rng.integers(0, 10, data_len)
    est = KozachenkoLeonenkoEntropyEstimator(
        data, k=k, noise_level=noise_level, minkowski_p=minkowski_p
    )
    est.result()


@pytest.mark.parametrize(
    "data,minkowski_p,k,expected",
    [
        ([1, 0, 1, 1, 1, 4, 23, 6, 1], inf, 4, 1.941190518),
        ([1, 0, 1, 0, 1, 0], inf, 3, 2.130111115363),
        ([1, 0, 1, 0, 1, 0], inf, 1, 0.0),
        ([1, 2, 3, 4, 5], inf, 2, 2.96291962762),
        ([1, 2, 3, 4, 5], inf, 3, 3.0755571074),
        ([1, 2, 3, 4, 5], 2, 2, 2.9629196276),
        ([1, 2, 3, 4, 5], 2, 3, 3.0755571074),
        (
            [
                [1, 4, 2],
                [3, 2, 1],
                [1, 2, 3],
                [2, 3, 1],
                [3, 1, 2],
                [2, 1, 3],
                [1, 3, 2],
                [2, 3, 1],
                [10, 20, 30],
                [30, 20, 10],
                [-7, 5, 1],
            ],
            inf,
            4,
            9.4310220245,
        ),
        (
            [
                [1, 4, 2],
                [3, 2, 1],
                [1, 2, 3],
                [2, 3, 1],
                [3, 1, 2],
                [2, 1, 3],
                [1, 3, 2],
                [2, 3, 1],
                [10, 20, 30],
                [30, 20, 10],
                [-7, 5, 1],
            ],
            2,
            4,
            9.5907392025,
        ),
    ],
)
def test_kl_entropy_explicit(data, minkowski_p, k, expected):
    """Test the Kozachenko-Leonenko entropy estimator with specific values."""
    est = KozachenkoLeonenkoEntropyEstimator(
        data, k=k, minkowski_p=minkowski_p, noise_level=0, base=2
    )
    assert est.global_val() == pytest.approx(expected)


# invalid values
@pytest.mark.parametrize(
    "noise_level,minkowski_p,k,match",
    [
        (-1, 1.0, 1, "noise level must be non-negative"),  # noise_level < 0
        (-1e-4, 1.0, 1, "noise level must be non-negative"),  # noise_level < 0
        (0, 0.999, 1, "Minkowski power parameter must be positive"),  # minkowski_p < 1
        (0, 0, 1, "Minkowski power parameter must be positive"),  # minkowski_p < 1
        (0, -inf, 1, "Minkowski power parameter must be positive"),  # minkowski_p < 1
        (0, 1.0, 0, "The number of nearest neighbors"),  # k < 1
        (0, 1.0, 0.5, "The number of nearest neighbors"),  # k < 1
        (0, 1.0, -1, "The number of nearest neighbors"),  # k < 1
        (1, 1.0, 1.0, "The number of nearest neighbors"),  # type(k) != int
        (1, 1.0, 4.0, "The number of nearest neighbors"),  # type(k) != int
    ],
)
def test_invalid_values(noise_level, minkowski_p, k, match, default_rng):
    """Test for invalid values."""
    data = default_rng.integers(0, 10, 100)
    with pytest.raises(ValueError, match=match):
        KozachenkoLeonenkoEntropyEstimator(
            data, k=k, noise_level=noise_level, minkowski_p=minkowski_p
        ).result()


def test_kl_entropy_variants():
    """Test Kozachenko-Leonenko entropy variants."""
    x = np.random.rand(100)

    h1 = entropy(x, approach="kl", k=4, ksg_id=1, base=2)
    h2 = entropy(x, approach="kl", k=4, ksg_id=2, base=2)

    # h1 - h2 = (psi(k) - (psi(k) - 1/k)) / log(2) = -1/k / log(2)
    diff = h1 - h2
    expected_diff = -0.25 / np.log(2)
    assert diff == pytest.approx(expected_diff)


def test_ksg_invalid_id():
    """Test that invalid ksg_id raises ValueError."""
    x = np.random.rand(10)
    with pytest.raises(ValueError, match="ksg_id must be 1 or 2"):
        KozachenkoLeonenkoEntropyEstimator(x, ksg_id=3)
    with pytest.raises(ValueError, match="ksg_id must be 1 or 2"):
        KozachenkoLeonenkoEntropyEstimator(x, ksg_id="1")


@pytest.mark.parametrize("approach", ["metric", "kl"])
def test_kl_cross_entropy_k1(approach):
    """Test cross-entropy with a single nearest neighbor."""
    data_p = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]
    data_q = [0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]

    result = cross_entropy(
        data_p,
        data_q,
        approach=approach,
        k=1,
        noise_level=0,
    )

    assert result == pytest.approx(1.243349423133024)


@pytest.mark.parametrize(
    "data_p,data_q,k,minkowski_p,ksg_id,base,expected",
    [
        (
            [0.0, 1.0, 3.0],
            [0.1, 1.2, 2.9, 6.1, 9.8],
            1,
            inf,
            1,
            "e",
            0.7049444810858814,
        ),
        (
            [0.0, 1.0, 3.0, 6.0, 10.0],
            [0.1, 1.2, 2.9],
            1,
            inf,
            1,
            "e",
            1.568524939983181,
        ),
        (
            [0.0, 1.0, 3.0],
            [0.1, 1.2, 2.9, 6.1, 9.8],
            2,
            inf,
            2,
            2,
            3.603943221055423,
        ),
        (
            [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]],
            [[0.2, 0.1], [1.1, 1.9], [2.8, 1.2], [5.0, 5.0]],
            1,
            inf,
            1,
            "e",
            -0.4613462507882726,
        ),
        (
            [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]],
            [[0.2, 0.1], [1.1, 1.9], [2.8, 1.2], [5.0, 5.0]],
            2,
            2,
            1,
            10,
            1.498162285340893,
        ),
    ],
)
def test_kl_cross_entropy_unequal_lengths_explicit(
    data_p, data_q, k, minkowski_p, ksg_id, base, expected
):
    """Test unequal-length cross-entropy against the documented normalization."""
    est = KozachenkoLeonenkoEntropyEstimator(
        data_p,
        data_q,
        k=k,
        ksg_id=ksg_id,
        noise_level=0,
        minkowski_p=minkowski_p,
        base=base,
    )
    assert est.result() == pytest.approx(expected)
    assert est.result() == pytest.approx(
        _kl_cross_entropy_reference(
            data_p,
            data_q,
            k=k,
            ksg_id=ksg_id,
            minkowski_p=minkowski_p,
            base=base,
        )
    )


@pytest.mark.parametrize(
    "data_p,data_q,k,ksg_id,base,expected",
    [
        (
            [0.0, 1.0, 3.0, 6.0, 10.0],
            [0.1, 1.2, 2.9, 6.1, 9.8],
            2,
            1,
            "e",
            2.4079057880262678,
        ),
        (
            [0.0, 1.0, 3.0, 6.0, 10.0],
            [0.1, 1.2, 2.9, 6.1, 9.8],
            2,
            2,
            2,
            4.19522125975781,
        ),
        (
            [0.0, 1.0, 3.0, 6.0, 10.0],
            [0.1, 1.2, 2.9, 6.1, 9.8],
            4,
            1,
            2,
            3.7590962871908213,
        ),
    ],
)
def test_kl_cross_entropy_equal_lengths_unchanged(
    data_p, data_q, k, ksg_id, base, expected
):
    """Test equal-length cross-entropy values remain unchanged."""
    est = KozachenkoLeonenkoEntropyEstimator(
        data_p, data_q, k=k, ksg_id=ksg_id, noise_level=0, base=base
    )
    assert est.result() == pytest.approx(expected)
    assert est.result() == pytest.approx(
        _kl_cross_entropy_reference(data_p, data_q, k=k, ksg_id=ksg_id, base=base)
    )


@pytest.mark.parametrize("base", ["e", 2, 10, 3])
def test_kl_cross_entropy_unequal_ksg_variants(base):
    """Test both ksg_id variants on unequal-length samples."""
    data_p = [0.0, 1.0, 3.0]
    data_q = [0.1, 1.2, 2.9, 6.1, 9.8]
    scale = 1.0 if base == "e" else np.log(base)
    h1 = cross_entropy(
        data_p,
        data_q,
        approach="kl",
        k=2,
        ksg_id=1,
        noise_level=0,
        base=base,
    )
    h2 = cross_entropy(
        data_p,
        data_q,
        approach="kl",
        k=2,
        ksg_id=2,
        noise_level=0,
        base=base,
    )
    assert h1 - h2 == pytest.approx((-1.0 / 2) / scale)


@pytest.mark.parametrize("base", [2, 10, 3])
def test_kl_cross_entropy_unequal_base_scaling(base):
    """Test base scaling of unequal-length cross-entropy."""
    data_p = [0.0, 1.0, 3.0]
    data_q = [0.1, 1.2, 2.9, 6.1, 9.8]
    h_e = cross_entropy(
        data_p,
        data_q,
        approach="metric",
        k=2,
        noise_level=0,
        base="e",
    )
    h_base = cross_entropy(
        data_p,
        data_q,
        approach="metric",
        k=2,
        noise_level=0,
        base=base,
    )
    assert h_base == pytest.approx(h_e / np.log(base))


@pytest.mark.parametrize(
    "data_p,data_q,k,expected",
    [
        (
            [0.0, 1.0, 2.0, 10.0],
            [0.0, 1.0, 2.0],
            1,
            2.1931471805599454,
        ),
        (
            [0.0, 1.0, 10.0],
            [0.0, 0.0, 1.0, 1.0],
            2,
            1.7967905859653879,
        ),
    ],
)
def test_kl_cross_entropy_zero_distances_use_query_sample_size(
    data_p, data_q, k, expected
):
    """Test zero and duplicate distances are filtered but normalized by N."""
    est = KozachenkoLeonenkoEntropyEstimator(
        data_p, data_q, k=k, noise_level=0, base="e"
    )
    assert est.result() == pytest.approx(expected)
    assert est.result() == pytest.approx(
        _kl_cross_entropy_reference(data_p, data_q, k=k, base="e")
    )


@pytest.mark.parametrize(
    "data_p,data_q",
    [
        ([], [0.0, 1.0, 2.0]),
        ([0.0, 1.0, 2.0], []),
        ([], []),
    ],
)
@pytest.mark.parametrize("approach", ["metric", "kl"])
@pytest.mark.parametrize("noise_level", [0, 1e-10])
@pytest.mark.parametrize("base", ["e", 2, 10])
@pytest.mark.parametrize("ksg_id", [1, 2])
def test_kl_cross_entropy_empty_data_is_nan(
    data_p, data_q, approach, noise_level, base, ksg_id
):
    """Test empty query or reference samples return NaN without warnings."""
    assert np.isnan(
        cross_entropy(
            data_p,
            data_q,
            approach=approach,
            k=2,
            ksg_id=ksg_id,
            noise_level=noise_level,
            base=base,
        )
    )
    est = KozachenkoLeonenkoEntropyEstimator(
        data_p,
        data_q,
        k=2,
        ksg_id=ksg_id,
        noise_level=noise_level,
        base=base,
    )
    assert np.isnan(est.result())


@pytest.mark.parametrize("approach", ["metric", "kl"])
def test_kl_cross_entropy_k_greater_than_reference_size(approach):
    """Test k larger than the reference sample size gives infinite values."""
    data_p = [0.0, 1.0, 2.0]
    data_q = [0.1, 1.2, 2.9]
    result = cross_entropy(
        data_p,
        data_q,
        approach=approach,
        k=4,
        noise_level=0,
        base="e",
    )
    assert np.isinf(result)
    est = KozachenkoLeonenkoEntropyEstimator(
        data_p, data_q, k=4, noise_level=0, base="e"
    )
    assert np.isinf(est.result())


@pytest.mark.parametrize("approach", ["metric", "kl"])
@pytest.mark.parametrize("ksg_id", [1, 2])
@pytest.mark.parametrize("base", ["e", 2])
def test_kl_cross_entropy_k_greater_than_query_size_finite(approach, ksg_id, base):
    """Test k larger than N but not M stays finite and matches the formula."""
    data_p = [0.0, 1.0]
    data_q = [0.1, 1.2, 2.9, 6.1, 9.8]
    result = cross_entropy(
        data_p,
        data_q,
        approach=approach,
        k=3,
        ksg_id=ksg_id,
        noise_level=0,
        base=base,
    )
    assert np.isfinite(result)
    assert result == pytest.approx(
        _kl_cross_entropy_reference(data_p, data_q, k=3, ksg_id=ksg_id, base=base)
    )
