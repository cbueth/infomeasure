"""Focused tests for shared entropy/cross validation helper branches."""

from types import SimpleNamespace

import pytest
from numpy import array, int64, nan

from infomeasure.backends import discrete_cross_entropy as ce_adapter
from infomeasure.backends.validation import (
    observation_n_bound,
    observation_n_k_pairs,
    validate_ansb_parameters,
    validate_bayes_parameters,
    validate_observations,
    validate_supported_base,
)
from infomeasure.utils.data import DiscreteData


COUNT_DATA_1 = DiscreteData.from_counts(uniq=[0], counts=[2])
COUNT_DATA_2 = DiscreteData.from_counts(uniq=[0, 1], counts=[2, 1])
PAIR_TWO = (array([1, 2], dtype=int64), array([1, 2, 3], dtype=int64))
UNSIZED_PAIR = (array(1, dtype=int64), array(2, dtype=int64))

ENTROPY_NUMERIC_REASON = (
    "Native Bayes entropy requires a finite non-negative numeric alpha."
)
ENTROPY_OVERFLOW_REASON = "Native Bayes entropy alpha would overflow in f64."
CROSS_NUMERIC_REASON = (
    "Native Bayes cross-entropy requires a finite non-negative numeric alpha "
    "representable by the core."
)


def _raw_estimator(raw, **attrs):
    attrs.setdefault("base", "e")
    attrs["_native_raw_inputs"] = lambda: raw
    return SimpleNamespace(**attrs)


def _bayes_entropy(alpha, k_param, n_bound):
    return validate_bayes_parameters(
        alpha,
        k_param,
        measure="entropy",
        n_bound=n_bound,
        numeric_as_float=True,
        numeric_reason=ENTROPY_NUMERIC_REASON,
        overflow_reason=ENTROPY_OVERFLOW_REASON,
    )


def _bayes_cross(alpha, k_param, n_k_pairs):
    return validate_bayes_parameters(
        alpha,
        k_param,
        measure="cross-entropy",
        k_pairs=n_k_pairs,
        numeric_as_float=False,
        numeric_reason=CROSS_NUMERIC_REASON,
        count_first=False,
    )


@pytest.mark.parametrize(
    "estimator,expected",
    [
        (_raw_estimator(None), None),
        (_raw_estimator(None, _discrete_data=()), None),
        (_raw_estimator(None, _discrete_data=(COUNT_DATA_2,)), None),
        (
            _raw_estimator(None, _discrete_data=(COUNT_DATA_1, COUNT_DATA_2)),
            [(2, 1), (3, 2)],
        ),
        (_raw_estimator(()), None),
        (_raw_estimator((array([1, 2], dtype=int64),)), None),
        (
            _raw_estimator(
                (
                    array([1, 2], dtype=int64),
                    array([1, 2], dtype=int64),
                    array([1, 2], dtype=int64),
                )
            ),
            None,
        ),
        (_raw_estimator(UNSIZED_PAIR), None),
        (_raw_estimator(PAIR_TWO), [(2, 3), (3, 3)]),
    ],
)
def test_observation_n_k_pairs_bounds_and_defensive_edges(estimator, expected):
    assert observation_n_k_pairs(estimator, 2) == expected


@pytest.mark.parametrize(
    "estimator,expected",
    [
        (_raw_estimator(None), 0),
        (_raw_estimator(None, _discrete_data=()), 0),
        (_raw_estimator(None, _discrete_data=(COUNT_DATA_2,)), 3),
        (
            _raw_estimator(None, _discrete_data=(COUNT_DATA_1, COUNT_DATA_2)),
            0,
        ),
        (_raw_estimator(()), 0),
        (
            _raw_estimator(
                (
                    array([1, 2], dtype=int64),
                    array([3, 4], dtype=int64),
                )
            ),
            0,
        ),
        (_raw_estimator((array([1, 2, 3], dtype=int64),)), 3),
        (_raw_estimator((array(1, dtype=int64),)), 0),
    ],
)
def test_observation_n_bound_and_defensive_edges(estimator, expected):
    assert observation_n_bound(estimator, 1) == expected


@pytest.mark.parametrize(
    "alpha,k_param,n_k_pairs,expected",
    [
        (
            "jeffrey",
            -1,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a non-negative integer K.",
            ),
        ),
        (
            "jeffrey",
            2.5,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a non-negative integer K.",
            ),
        ),
        (
            "jeffrey",
            True,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a non-negative integer K.",
            ),
        ),
        (
            "jeffrey",
            2**64,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a non-negative integer K.",
            ),
        ),
        (
            -1,
            None,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a finite non-negative numeric "
                "alpha representable by the core.",
            ),
        ),
        (
            "sch-grass",
            0,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a positive K for adaptive alpha.",
            ),
        ),
        (
            "min-max",
            0,
            [(2, 2), (2, 2)],
            (
                None,
                "Native Bayes cross-entropy requires a positive K for adaptive alpha.",
            ),
        ),
        ("jeffrey", 0, [(2, 2), (2, 2)], (("jeffrey", 0.0, 0), None)),
        ("sch-grass", 2, [(2, 2), (2, 2)], (("sch-grass", 0.0, 2), None)),
        (0.5, None, [(2, 3), (4, 3)], (("value", 0.5, None), None)),
        (
            "jeffrey",
            None,
            [(2, 3), (4, 3)],
            (("jeffrey", 0.0, None), None),
        ),
    ],
)
def test_bayes_cross_parameters_validation_edges(alpha, k_param, n_k_pairs, expected):
    assert _bayes_cross(alpha, k_param, n_k_pairs) == expected


@pytest.mark.parametrize(
    "estimator,expected",
    [
        (
            _raw_estimator(None),
            "Native discrete estimator requires observations, not counts or "
            "probabilities.",
        ),
        (
            _raw_estimator(PAIR_TWO, base=0),
            "Native discrete cross-entropy requires a positive base other than 1.",
        ),
        (
            _raw_estimator(PAIR_TWO),
            None,
        ),
        (
            _raw_estimator((PAIR_TWO[0],)),
            "Native discrete cross-entropy requires two data arrays.",
        ),
    ],
)
def test_validate_cross_entropy_edges(estimator, expected):
    assert ce_adapter._validate_cross_entropy(estimator) == expected


@pytest.mark.parametrize(
    "estimator,expected",
    [
        (
            _raw_estimator(PAIR_TWO, alpha=-1, K_param=None),
            "Native Bayes cross-entropy requires a finite non-negative numeric "
            "alpha representable by the core.",
        ),
        (
            _raw_estimator(PAIR_TWO, alpha=0.5, K_param=-1),
            "Native Bayes cross-entropy requires a non-negative integer K.",
        ),
        (
            _raw_estimator(PAIR_TWO, alpha="jeffrey", K_param=None),
            None,
        ),
        (
            _raw_estimator(None, alpha="jeffrey", K_param=None),
            "Native discrete estimator requires observations, not counts or "
            "probabilities.",
        ),
    ],
)
def test_validate_bayes_cross_entropy_edges(estimator, expected):
    assert ce_adapter._validate_bayes_cross_entropy(estimator) == expected


@pytest.mark.parametrize(
    "alpha,k_param,n_bound,expected",
    [
        (0.5, None, 7, (("value", 0.5, None), None)),
        (0, 4, 7, (("value", 0.0, 4), None)),
        ("jeffrey", None, 7, (("jeffrey", 0.0, None), None)),
        (
            0.5,
            -1,
            7,
            (
                None,
                "Native Bayes entropy requires a non-negative integer K.",
            ),
        ),
        (
            -1,
            None,
            7,
            (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            ),
        ),
        (
            2**63 - 1,
            None,
            7,
            (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            ),
        ),
        (
            -0.5,
            None,
            7,
            (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            ),
        ),
        (
            nan,
            None,
            7,
            (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            ),
        ),
        (
            float("inf"),
            None,
            7,
            (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            ),
        ),
        (
            1e308,
            None,
            7,
            (None, "Native Bayes entropy alpha would overflow in f64."),
        ),
        (
            "sch-grass",
            0,
            7,
            (
                None,
                "Native Bayes entropy requires a positive K for adaptive alpha.",
            ),
        ),
        (
            "min-max",
            0,
            7,
            (
                None,
                "Native Bayes entropy requires a positive K for adaptive alpha.",
            ),
        ),
        ("jeffrey", 0, 7, (("jeffrey", 0.0, 0), None)),
        ("sch-grass", 2, 7, (("sch-grass", 0.0, 2), None)),
    ],
)
def test_bayes_entropy_parameters_validation_edges(alpha, k_param, n_bound, expected):
    assert _bayes_entropy(alpha, k_param, n_bound) == expected


@pytest.mark.parametrize(
    "base,measure,expected",
    [
        ("e", "discrete entropy", None),
        (2, "discrete entropy", None),
        (2.5, "discrete entropy", None),
        (
            0,
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            1,
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            -2,
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            True,
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            float("nan"),
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            "10",
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            10**400,
            "discrete entropy",
            "Native discrete entropy requires a positive base other than 1.",
        ),
        (
            10**400,
            "discrete cross-entropy",
            "Native discrete cross-entropy requires a positive base other than 1.",
        ),
        (
            10**400,
            "discrete mutual information",
            "Native discrete mutual information requires a positive base other than 1.",
        ),
        (
            10**400,
            "discrete conditional mutual information",
            "Native discrete conditional mutual information requires a positive base "
            "other than 1.",
        ),
    ],
)
def test_shared_base_validation(base, measure, expected):
    assert validate_supported_base(base, measure=measure) == expected


ANSB_PARAMETER_REASON = (
    "Native ANSB entropy requires a positive integer K and numeric "
    "undersampled threshold."
)


@pytest.mark.parametrize(
    "k_value,threshold,expected",
    [
        (None, 10, ((None, 10), None)),
        (3, 10, ((3, 10), None)),
        (0, 10, (None, ANSB_PARAMETER_REASON)),
        (-1, 10, (None, ANSB_PARAMETER_REASON)),
        (2**64, 10, (None, ANSB_PARAMETER_REASON)),
        (3, True, (None, ANSB_PARAMETER_REASON)),
        (3, "bad", (None, ANSB_PARAMETER_REASON)),
    ],
)
def test_shared_ansb_validation(k_value, threshold, expected):
    assert validate_ansb_parameters(k_value, threshold, measure="entropy") == expected


@pytest.mark.parametrize(
    "estimator,expected_count,expected",
    [
        (
            _raw_estimator(None),
            None,
            "Native discrete estimator requires observations, not counts or "
            "probabilities.",
        ),
        (_raw_estimator(PAIR_TWO), None, None),
        (
            _raw_estimator((PAIR_TWO[0],)),
            2,
            "Native discrete estimator requires 2 data arrays.",
        ),
    ],
)
def test_shared_observation_validation(estimator, expected_count, expected):
    assert validate_observations(estimator, expected_count=expected_count) == expected


def test_bayes_validation_preserves_entropy_and_cross_error_precedence():
    # Cross-entropy parses alpha before K validation (historical precedence):
    # an invalid alpha string raises even when K is also invalid.
    with pytest.raises(ValueError, match="Concentration parameter must be a float"):
        _bayes_cross("bogus", -1, [(2, 2), (2, 2)])

    # Cross-entropy checks K before numeric alpha bounds.
    params, reason = _bayes_cross(-1, -1, [(2, 2), (2, 2)])
    assert params is None
    assert reason == ("Native Bayes cross-entropy requires a non-negative integer K.")

    # Entropy validates K first, so invalid K wins over an invalid alpha string.
    params, reason = _bayes_entropy("bogus", -1, 4)
    assert params is None
    assert reason == "Native Bayes entropy requires a non-negative integer K."

    # With valid K, entropy still surfaces invalid alpha as a ValueError.
    with pytest.raises(ValueError, match="Concentration parameter must be a float"):
        _bayes_entropy("bogus", None, 4)
