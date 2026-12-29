"""Explicit SENECA entropy estimator tests."""

import pytest
from numpy import arange, bincount, e, log, repeat, sum as np_sum

from infomeasure import entropy
from infomeasure.estimators.entropy import SenecaEntropyEstimator


@pytest.mark.parametrize(
    "data,K,expected_upsilon",
    [
        ([1, 1, 2, 3], 4, 1),
        ([1, 1, 2, 3], 5, 2),
        ([1, 1, 2, 3], 10, 2.25),  # Seven unobserved, capped by B(4) = 2.25
        ([1, 1, 2], 10, 1.5),  # Eight unobserved, capped by N/2 = 1.5
        # Joint data, as in test_chao_shen_joint_entropy
        (([1, 1, 7, 2, 3, 6, 6, 3], [2, 3, 6, 6, 3, 6, 5, 7]), 10, 2),
        (list(range(20)), 1000, ((21 / 19) ** 19 - e + 1) * 20),  # Capped by B(20)
    ],
)
def test_seneca_upsilon_from_k(data, K, expected_upsilon):
    """Test that upsilon is K - K_obs, clipped as needed."""
    est = SenecaEntropyEstimator(data, K=K)
    assert est.upsilon == pytest.approx(expected_upsilon)


@pytest.mark.parametrize("K", [4, 5])
def test_seneca_k_not_larger_than_observed(K, caplog):
    """Test that a K not larger than the observed support size is replaced."""
    # Chao1 estimates 10 unobserved categories, capped by B(5) = 4.8.
    # Using K=4 or K=5 directly gives upsilon = 1, so equal results verifies that K
    # is replaced under the hood.
    data = [1, 2, 3, 4, 5]
    result = entropy(data, approach="seneca", K=K)
    assert "must be larger than the observed support size" in caplog.text
    assert result == pytest.approx(entropy(data, approach="seneca"), rel=1e-10)


def test_seneca_single_value():
    """Test SENECA entropy with single repeated value."""
    data = [5] * 10
    result = entropy(data, approach="seneca", base=2)

    # Entropy estimate of 0 when there is only one unique observed category.
    assert result == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize(
    "data,K",
    [
        # The fixed point is ~1.6e-9, which is small enough for the fixed-point
        # iteration to potentially fail to converge
        (list(range(4)) * 31, None),
        # The fixed point is ~0 with large N and upsilon
        ([0] * 104458 + [1] * 51939, 1468092),
    ],
)
def test_seneca_near_zero_missing_mass(data, K):
    """Test that a near-zero missing mass is found without error and is non-negative.

    When the missing mass is negligible, SENECA should be approximately equal to the
    plug-in estimate.
    """
    est = SenecaEntropyEstimator(data, K=K, base="e")
    assert 0 <= est._missing_mass() < 1e-6
    p = bincount(data) / len(data)
    assert est.result() == pytest.approx(-np_sum(p * log(p)), rel=1e-6)


@pytest.mark.parametrize(
    "categories,count,expected_m,rel",
    [
        # expected_m: root of m - mu(m) solved independently at 60-digit precision,
        # then rounded to a float
        (5000, 40, 4.898465451952446e-09, 1e-4),
        (50000, 20, 1.0821336737893084e-04, 1e-7),
    ],
)
def test_seneca_missing_mass_accuracy(categories, count, expected_m, rel):
    """Our implementation reformulates the m - mu(m) expression for accuracy when
    m / upsilon is very small (in comparison to direct root-finding on m - mu(m)).
    Here, we check the accuracy in two such scenarios, where upsilon is very large.
    """
    data = repeat(arange(categories), count)
    est = SenecaEntropyEstimator(data, K=10**12)
    assert est._missing_mass() == pytest.approx(expected_m, rel=rel)


@pytest.mark.parametrize(
    "data,base,expected,description",
    [
        (
            [0, 1, 0, 5, 2, 2, 0, 3, 4, 1],
            "e",
            2.148484399624947,
            "six categories, three of which are singletons",
        ),
        (
            [0] * 3 + [1] * 3,
            "e",
            0.7273505920005241,
            "two equally frequent categories, no singletons",
        ),
        (
            list(range(10)),
            "e",
            4.233086062869816,
            "all singletons: upsilon capped by B(N), large missing mass",
        ),
        (
            [0, 1],
            "e",
            1.465277177582088,
            "smallest valid sample (N = 2, upsilon = 1)",
        ),
    ],
)
def test_seneca_hardcoded_values(data, base, expected, description):
    """Test SENECA entropy with hardcoded expected values."""
    result = entropy(data, approach="seneca", base=base)
    assert result == pytest.approx(expected, rel=1e-10), f"Failed for {description}"
