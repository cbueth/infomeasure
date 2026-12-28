"""Explicit SENECA entropy estimator tests."""

import pytest
from numpy import e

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
    "data,base,expected,description",
    [
        (
            [0, 1, 0, 5, 2, 2, 0, 3, 4, 1],
            "e",
            2.148484399624947,
            "six categories, three of which are singletons",
        ),
    ],
)
def test_seneca_hardcoded_values(data, base, expected, description):
    """Test SENECA entropy with hardcoded expected values."""
    result = entropy(data, approach="seneca", base=base)
    assert result == pytest.approx(expected, rel=1e-10), f"Failed for {description}"
