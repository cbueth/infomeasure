"""Tests for the spacings-family entropy estimators.

The test cases and reference values were adapted by Carlson Büth (2026)
from the reference MATLAB implementations by Erik G. Learned-Miller.
"""

from io import UnsupportedOperation

import numpy as np
import pytest
from scipy.stats import differential_entropy

import infomeasure as im
from infomeasure.estimators.entropy import SpacingsEntropyEstimator
from infomeasure.utils.exceptions import TheoreticalInconsistencyError


DATA = [0.05, 0.2, 0.22, 0.7, 0.71, 0.8, 1.2, 1.5, 2.0, 3.0]

EXPECTED = {
    "spacing1": 1.0125783809167512,
    "m_spacing": 1.0410521359612848,
    "van_es": 1.1707374057992777,
    "ebrahimi": 1.055258803299242,
}


@pytest.mark.parametrize("method,expected", EXPECTED.items())
def test_spacings_entropy_explicit(method, expected):
    """Test explicit values for each spacings variant in nats."""
    m = None if method == "spacing1" else 3
    est = SpacingsEntropyEstimator(DATA, method=method, m=m, base="e")
    assert est.result() == pytest.approx(expected)


@pytest.mark.parametrize("method,expected", EXPECTED.items())
def test_spacings_entropy_base_conversion(method, expected):
    """Test base conversion for each variant."""
    m = None if method == "spacing1" else 3
    result_e = SpacingsEntropyEstimator(DATA, method=method, m=m, base="e").result()
    result_2 = SpacingsEntropyEstimator(DATA, method=method, m=m, base=2).result()
    result_10 = SpacingsEntropyEstimator(DATA, method=method, m=m, base=10).result()
    assert result_e == pytest.approx(expected)
    assert result_2 == pytest.approx(expected / np.log(2))
    assert result_10 == pytest.approx(expected / np.log(10))


@pytest.mark.parametrize("method", ["m_spacing", "van_es", "ebrahimi"])
def test_spacings_default_m_matches_scipy_heuristic(method):
    """The default m uses floor(sqrt(N) + 0.5) and matches explicit m=3 for N=10."""
    default_est = SpacingsEntropyEstimator(DATA, method=method)
    explicit_est = SpacingsEntropyEstimator(DATA, method=method, m=3)
    assert default_est.result() == pytest.approx(explicit_est.result())


def test_spacings_default_method_is_m_spacing():
    """The default variant is the overlapping m-spacing estimator."""
    est = SpacingsEntropyEstimator(DATA, m=3)
    assert est.method == "m_spacing"
    assert est.result() == pytest.approx(EXPECTED["m_spacing"])


@pytest.mark.parametrize("method", ["van_es", "ebrahimi"])
@pytest.mark.parametrize("n", [20, 50])
def test_spacings_matches_scipy(method, n):
    """van Es and Ebrahimi variants match SciPy's differential entropy."""
    data = np.random.default_rng(42).normal(size=n)
    m = int(np.floor(np.sqrt(n) + 0.5))
    result = SpacingsEntropyEstimator(data, method=method, m=m).result()
    scipy_method = "van es" if method == "van_es" else method
    expected = differential_entropy(data, window_length=m, method=scipy_method)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("method", ["spacing1", "m_spacing", "van_es", "ebrahimi"])
def test_spacings_order_invariant(method):
    """Sorting means the result does not depend on the input order."""
    m = None if method == "spacing1" else 3
    shuffled = list(DATA)[::-1]
    est_original = SpacingsEntropyEstimator(DATA, method=method, m=m)
    est_shuffled = SpacingsEntropyEstimator(shuffled, method=method, m=m)
    assert est_original.result() == pytest.approx(est_shuffled.result())


@pytest.mark.parametrize("method", ["spacing1", "m_spacing", "van_es", "ebrahimi"])
def test_spacings_returns_neg_inf_for_zero_spacing(method, caplog):
    """Duplicate values produce a zero spacing and a -inf entropy estimate."""
    data = [0.1, 0.2, 0.2, 0.2, 0.8]
    m = None if method == "spacing1" else 1
    est = SpacingsEntropyEstimator(data, method=method, m=m)
    assert np.isneginf(est.result())
    assert "Zero spacing encountered" in caplog.text


@pytest.mark.parametrize("method", ["spacing1", "m_spacing", "van_es", "ebrahimi"])
def test_spacings_functional_and_class_api(method):
    """Both the functional and estimator APIs work for every variant."""
    m = None if method == "spacing1" else 3
    kwargs = {"method": method}
    if m is not None:
        kwargs["m"] = m
    result = im.entropy(DATA, approach="spacings", **kwargs)
    assert isinstance(result, float)
    est = im.estimator(DATA, measure="h", approach="spacings", **kwargs)
    assert isinstance(est, SpacingsEntropyEstimator)
    assert est.result() == pytest.approx(result)


@pytest.mark.parametrize("method", [None, "unknown", "", 3])
def test_spacings_invalid_method(method):
    """Unknown methods raise a ValueError."""
    with pytest.raises(ValueError, match="Unknown spacings method"):
        SpacingsEntropyEstimator(DATA, method=method)


@pytest.mark.parametrize("m", [0, -1, 1.5, True, False, "3"])
@pytest.mark.parametrize("method", ["m_spacing", "van_es", "ebrahimi"])
def test_spacings_invalid_m(method, m):
    """Invalid spacing orders raise a ValueError."""
    with pytest.raises(ValueError, match="m must be"):
        SpacingsEntropyEstimator(DATA, method=method, m=m)


def test_spacings_invalid_m_for_spacing1():
    """spacing1 fixes m=1 and rejects other values."""
    with pytest.raises(ValueError, match="m must be 1 or omitted"):
        SpacingsEntropyEstimator(DATA, method="spacing1", m=2)
    assert SpacingsEntropyEstimator(
        DATA, method="spacing1", m=1
    ).result() == pytest.approx(EXPECTED["spacing1"])


@pytest.mark.parametrize("method", ["m_spacing", "van_es"])
@pytest.mark.parametrize("m", [10, 11])
def test_spacings_invalid_large_m(method, m):
    """One-sided variants require m < N."""
    with pytest.raises(ValueError, match="m must be smaller than"):
        SpacingsEntropyEstimator(DATA, method=method, m=m)


@pytest.mark.parametrize("m", [5, 6])
def test_spacings_ebrahimi_invalid_large_m(m):
    """Ebrahimi requires 2 * m < N."""
    with pytest.raises(ValueError, match="2 \\* m < N"):
        SpacingsEntropyEstimator(DATA, method="ebrahimi", m=m)


def test_spacings_ebrahimi_small_sample():
    """Ebrahimi requires enough samples for a valid default m."""
    with pytest.raises(ValueError, match="2 \\* m < N"):
        SpacingsEntropyEstimator([0.1, 0.2, 0.3, 0.4], method="ebrahimi")
    assert np.isfinite(
        SpacingsEntropyEstimator([0.1, 0.2, 0.3, 0.4], method="ebrahimi", m=1).result()
    )


def test_spacings_small_samples():
    """Spacing estimators need at least two samples."""
    for method in ["spacing1", "m_spacing", "van_es", "ebrahimi"]:
        with pytest.raises(ValueError):
            SpacingsEntropyEstimator([0.5], method=method)
    assert np.isfinite(SpacingsEntropyEstimator([0.5, 1.5], method="spacing1").result())
    assert np.isfinite(
        SpacingsEntropyEstimator([0.5, 1.5], method="m_spacing").result()
    )
    assert np.isfinite(SpacingsEntropyEstimator([0.5, 1.5], method="van_es").result())


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_spacings_non_finite_input(bad_value):
    """Non-finite input data raises a ValueError."""
    with pytest.raises(ValueError, match="finite input data"):
        SpacingsEntropyEstimator([0.1, bad_value, 0.5])


def test_spacings_rejects_multidimensional_data():
    """Spacings estimators only support one-dimensional data."""
    data = np.random.default_rng(1).normal(size=(10, 2))
    with pytest.raises(TypeError, match="one-dimensional data"):
        SpacingsEntropyEstimator(data)


def test_spacings_unsupported_combinations():
    """Joint entropy, cross-entropy and local values are unsupported."""
    data = np.linspace(0, 1, 20)

    with pytest.raises(TheoreticalInconsistencyError, match="joint or multivariate"):
        im.entropy((data, data), approach="spacings")
    with pytest.raises(TheoreticalInconsistencyError, match="Cross-entropy"):
        im.entropy(data, data, approach="spacings")

    est = SpacingsEntropyEstimator(data)
    est.result()
    with pytest.raises(UnsupportedOperation):
        est.local_vals()


def test_spacings_rejects_multidimensional_joint_marginals():
    """Joint tuple input with a multidimensional marginal is rejected."""
    data = np.random.default_rng(1).normal(size=(10, 2))
    with pytest.raises(TypeError, match="one-dimensional data"):
        SpacingsEntropyEstimator((data, data))


def test_spacings_rejects_non_finite_joint_marginals():
    """Joint tuple input with a non-finite marginal is rejected."""
    data = np.array([0.1, np.nan, 0.5])
    with pytest.raises(ValueError, match="finite input data"):
        SpacingsEntropyEstimator((data, data))
