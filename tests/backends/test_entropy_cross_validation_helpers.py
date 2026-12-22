"""Focused tests for entropy/cross-entropy validation helper branches."""

from types import SimpleNamespace

import pytest
from numpy import array, int64, nan

from infomeasure.backends import discrete_cross_entropy as ce_adapter
from infomeasure.backends import discrete_entropy as entropy_adapter
from infomeasure.utils.data import DiscreteData


COUNT_DATA_1 = DiscreteData.from_counts(uniq=[0], counts=[2])
COUNT_DATA_2 = DiscreteData.from_counts(uniq=[0, 1], counts=[2, 1])
PAIR_TWO = (array([1, 2], dtype=int64), array([1, 2, 3], dtype=int64))
UNSIZED_PAIR = (array(1, dtype=int64), array(2, dtype=int64))


def _raw_estimator(raw, **attrs):
    attrs.setdefault("base", "e")
    attrs["_native_raw_inputs"] = lambda: raw
    return SimpleNamespace(**attrs)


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
def test_cross_n_k_pairs_bounds_and_defensive_edges(estimator, expected):
    assert ce_adapter._cross_n_k_pairs(estimator) == expected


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
def test_entropy_n_bound_and_defensive_edges(estimator, expected):
    assert entropy_adapter._entropy_n_bound(estimator) == expected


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
    assert ce_adapter._bayes_cross_parameters(alpha, k_param, n_k_pairs) == expected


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
    assert (
        entropy_adapter._bayes_entropy_parameters(alpha, k_param, n_bound) == expected
    )
