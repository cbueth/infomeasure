"""Tests for the spacings-family entropy estimators."""

from io import UnsupportedOperation

import numpy as np
import pytest

import infomeasure as im
from infomeasure.estimators.entropy import SpacingsEntropyEstimator
from infomeasure.utils.exceptions import TheoreticalInconsistencyError


DATA = [0.05, 0.2, 0.22, 0.7, 0.71, 0.8, 1.2, 1.5, 2.0, 3.0]

EXPECTED = {
    "spacing1": 1.0125783809167512,
}


@pytest.mark.parametrize("method,expected", EXPECTED.items())
def test_spacings_entropy_explicit(method, expected):
    """Test explicit values for the spacings variant in nats."""
    est = SpacingsEntropyEstimator(DATA, method=method, base="e")
    assert est.result() == pytest.approx(expected)


def test_spacings_entropy_base_conversion():
    """Test base conversion."""
    expected = EXPECTED["spacing1"]
    result_e = SpacingsEntropyEstimator(DATA, base="e").result()
    result_2 = SpacingsEntropyEstimator(DATA, base=2).result()
    result_10 = SpacingsEntropyEstimator(DATA, base=10).result()
    assert result_e == pytest.approx(expected)
    assert result_2 == pytest.approx(expected / np.log(2))
    assert result_10 == pytest.approx(expected / np.log(10))


def test_spacings_order_invariant():
    """Sorting means the result does not depend on the input order."""
    shuffled = list(DATA)[::-1]
    est_original = SpacingsEntropyEstimator(DATA)
    est_shuffled = SpacingsEntropyEstimator(shuffled)
    assert est_original.result() == pytest.approx(est_shuffled.result())


def test_spacings_returns_neg_inf_for_zero_spacing(caplog):
    """Duplicate values produce a zero spacing and a -inf entropy estimate."""
    data = [0.1, 0.2, 0.2, 0.5, 0.8]
    est = SpacingsEntropyEstimator(data)
    assert np.isneginf(est.result())
    assert "Zero spacing encountered" in caplog.text


def test_spacings_functional_and_class_api():
    """Both the functional and estimator APIs work."""
    result = im.entropy(DATA, approach="spacings")
    assert isinstance(result, float)
    est = im.estimator(DATA, measure="h", approach="spacings")
    assert isinstance(est, SpacingsEntropyEstimator)
    assert est.result() == pytest.approx(result)


@pytest.mark.parametrize("method", [None, "unknown", "", 3])
def test_spacings_invalid_method(method):
    """Unknown methods raise a ValueError."""
    with pytest.raises(ValueError, match="Unknown spacings method"):
        SpacingsEntropyEstimator(DATA, method=method)


@pytest.mark.parametrize("m", [0, -1, 1.5, True, False, "3"])
def test_spacings_invalid_m(m):
    """Invalid spacing orders raise a ValueError."""
    with pytest.raises(ValueError, match="m must be"):
        SpacingsEntropyEstimator(DATA, m=m)


def test_spacings_invalid_m_for_spacing1():
    """spacing1 fixes m=1 and rejects other values."""
    with pytest.raises(ValueError, match="m must be 1 or omitted"):
        SpacingsEntropyEstimator(DATA, method="spacing1", m=2)
    assert SpacingsEntropyEstimator(
        DATA, method="spacing1", m=1
    ).result() == pytest.approx(EXPECTED["spacing1"])


def test_spacings_small_samples():
    """Spacing estimators need at least two samples."""
    with pytest.raises(ValueError):
        SpacingsEntropyEstimator([0.5])
    assert np.isfinite(SpacingsEntropyEstimator([0.5, 1.5]).result())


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
