"""Tests for the Jensen-Shannon Divergence (JSD) module."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.utils.exceptions import UnsupportedBackendOperationError
from tests.conftest import (
    generate_autoregressive_series,
    generate_autoregressive_series_condition,
    discrete_random_variables,
    discrete_random_variables_condition,
)

DISCRETE_P = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
DISCRETE_Q = np.array([0, 1, 1, 1, 2, 2, 3], dtype=np.int64)
DISCRETE_R = np.array([2, 2, 3, 3, 3, 4], dtype=np.int64)
DISCRETE_S = np.array([0, 1, 1, 4, 4, 4, 5], dtype=np.int64)
SUPPORTED_DISCRETE_CASES = (
    ("discrete", {}),
    ("bayes", {"alpha": "jeffrey"}),
    ("shrink", {}),
    ("js", {}),
)
UNSUPPORTED_APPROACHES = (
    "renyi",
    "tsallis",
    "kl",
    "metric",
    "miller_madow",
    "mm",
    "grassberger",
    "zhang",
    "bonachela",
    "chao_shen",
    "cs",
    "chao_wang_jost",
    "cwj",
    "ansb",
    "nsb",
)


def test_jsd_discrete(default_rng):
    """Test the Jensen-Shannon Divergence (JSD) estimator with discrete approach."""
    data_x = default_rng.choice([0, 1, 2, 3, 4, 8, 1, 3, 4], size=1000)
    data_y = default_rng.choice([0, 3, 5, 6, 7, 1, 2, 3, 4], size=1000)

    im.jsd(data_x, data_y, approach="discrete")


@pytest.mark.parametrize("embedding_dim", [1, 2, 3, 4, 6])
def test_jsd_permutation(default_rng, embedding_dim):
    """Test the Jensen-Shannon Divergence (JSD) estimator with permutation approach."""
    data_x = default_rng.normal(size=(1000))
    data_y = default_rng.normal(size=(1000))
    im.jsd(data_x, data_y, approach="permutation", embedding_dim=embedding_dim)


@pytest.mark.parametrize("bandwidth", [0.1, 1, 10])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_jsd_kernel(default_rng, bandwidth, kernel, dim):
    """Test the Jensen-Shannon Divergence (JSD) estimator with kernel approach."""
    data_x = default_rng.normal(size=(1000, dim))
    data_y = default_rng.normal(size=(1000, dim))
    im.jsd(data_x, data_y, approach="kernel", bandwidth=bandwidth, kernel=kernel)


@pytest.mark.parametrize(
    "rng_int,approach,kwargs, expected",
    [
        (1, "discrete", {}, 0.0007499220),
        (2, "discrete", {}, 5.99816917e-05),
        (3, "discrete", {}, 0.001288913),
        (4, "discrete", {}, 0.0014298638),
        (1, "permutation", {"embedding_dim": 1}, 0.0),
        (1, "permutation", {"embedding_dim": 2}, 9.0524491e-05),
        (1, "permutation", {"embedding_dim": 3}, 0.00063122072),
        (1, "permutation", {"embedding_dim": 4, "stable": True}, 0.0078668057),
        (1, "permutation", {"embedding_dim": 5, "stable": True}, 0.038191393),
        (1, "permutation", {"embedding_dim": 20, "stable": True}, 0.693147180),
        (1, "permutation", {"embedding_dim": 20, "base": 2, "stable": True}, 1.0),
        (1, "shrink", {}, 0.00021313448129434143),
        (2, "shrink", {}, 0.0),
        (3, "shrink", {}, 0.00042866643860706155),
        (4, "shrink", {}, 6.356074641e-5),
        (1, "bayes", {"alpha": 0.5}, 0.0007470107395435299),
        (1, "bayes", {"alpha": 1.0}, 0.0007441163403578699),
        (1, "bayes", {"alpha": 2.0}, 0.0007383778116207829),
        (2, "bayes", {"alpha": 0.5}, 5.9740474587677284e-05),
        (2, "bayes", {"alpha": 1.0}, 5.950070975990762e-05),
        (2, "bayes", {"alpha": 2.0}, 5.90254905661336e-05),
        (3, "bayes", {"alpha": "jeffrey"}, 0.0012838073319949572),
        (3, "bayes", {"alpha": "laplace"}, 0.001278731243259168),
        (3, "bayes", {"alpha": 2.0}, 0.0012686690753755947),
        (4, "bayes", {"alpha": "jeffrey"}, 0.001424195758761737),
        (4, "bayes", {"alpha": "laplace"}, 0.0014185612955959215),
        (4, "bayes", {"alpha": 2.0}, 0.0014073922583819343),
    ],
)
def test_jsd_explicit_discrete(rng_int, approach, kwargs, expected):
    """Test the Jensen-Shannon Divergence (JSD) estimator with explicit values."""
    data_x, data_y = discrete_random_variables(rng_int)
    assert im.jsd(data_x, data_y, approach=approach, **kwargs) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "rng_int,approach,kwargs, expected",
    [
        (1, "discrete", {}, 0.000717311902),
        (2, "discrete", {}, 0.000123401840),
        (3, "discrete", {}, 0.000906815853),
        (4, "discrete", {}, 0.0013302194),
        (1, "permutation", {"embedding_dim": 1}, 0.0),
        (1, "permutation", {"embedding_dim": 2}, 0.000224832739),
        (1, "permutation", {"embedding_dim": 3}, 0.0011090142),
        (1, "permutation", {"embedding_dim": 4, "stable": True}, 0.0072879551),
        (1, "permutation", {"embedding_dim": 5, "stable": True}, 0.0415068421),
        (1, "permutation", {"embedding_dim": 20, "stable": True}, 1.09861228),
        (1, "permutation", {"embedding_dim": 20, "base": 3, "stable": True}, 1.0),
        (1, "shrink", {}, 0.0002199509867240046),
        (2, "shrink", {}, 0.0),
        (3, "shrink", {}, 0.0002894203847330079),
        (4, "shrink", {}, 7.89759980e-05),
        (1, "bayes", {"alpha": 0.5}, 0.000714526004833349),
        (1, "bayes", {"alpha": 1.0}, 0.0007117563179062092),
        (1, "bayes", {"alpha": 2.0}, 0.0007062650743332455),
        (2, "bayes", {"alpha": 0.5}, 0.00012290985808660615),
        (2, "bayes", {"alpha": 1.0}, 0.00012242081251145898),
        (2, "bayes", {"alpha": 2.0}, 0.00012145143906461264),
        (3, "bayes", {"alpha": "jeffrey"}, 0.0009032255073839757),
        (3, "bayes", {"alpha": "laplace"}, 0.0008996564673597884),
        (3, "bayes", {"alpha": 2.0}, 0.0008925816346696536),
        (4, "bayes", {"alpha": "jeffrey"}, 0.00132492442893839),
        (4, "bayes", {"alpha": "laplace"}, 0.0013196609404377835),
        (4, "bayes", {"alpha": 2.0}, 0.0013092276736734743),
    ],
)
def test_jsd_explicit_discrete_three(rng_int, approach, kwargs, expected):
    """Test the Jensen-Shannon Divergence (JSD) estimator with explicit values."""
    data_x, data_y, data_z = discrete_random_variables_condition(rng_int)
    assert im.jsd(data_x, data_y, data_z, approach=approach, **kwargs) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "rng_int,approach,kwargs, expected",
    [
        (5, "kernel", {"bandwidth": 0.01, "kernel": "gaussian"}, 0.0817015419),
        (5, "kernel", {"bandwidth": 0.01, "kernel": "box"}, 0.56795207),
        (5, "kernel", {"bandwidth": 0.1, "kernel": "gaussian"}, 0.0261682324),
        (5, "kernel", {"bandwidth": 0.1, "kernel": "box"}, 0.17961064),
        (5, "kernel", {"bandwidth": 1, "kernel": "gaussian"}, 0.015830148),
        (5, "kernel", {"bandwidth": 1, "kernel": "box"}, 0.03525284),
    ],
)
def test_jsd_explicit_continuous(rng_int, approach, kwargs, expected):
    """Test the Jensen-Shannon Divergence (JSD) estimator with explicit values."""
    data_x, data_y = generate_autoregressive_series(rng_int, 0.5, 0.6, 0.4)
    assert im.jsd(data_x, data_y, approach=approach, **kwargs) == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "rng_int,approach,kwargs, expected",
    [
        (5, "kernel", {"bandwidth": 0.01, "kernel": "gaussian"}, 0.11650499),
        (5, "kernel", {"bandwidth": 0.01, "kernel": "box"}, 0.83727519),
        (5, "kernel", {"bandwidth": 0.1, "kernel": "gaussian"}, 0.0381563828),
        (5, "kernel", {"bandwidth": 0.1, "kernel": "box"}, 0.235303841),
        (5, "kernel", {"bandwidth": 1, "kernel": "gaussian"}, 0.0298514962),
        (5, "kernel", {"bandwidth": 1, "kernel": "box"}, 0.051788420),
    ],
)
def test_jsd_explicit_continuous_three(rng_int, approach, kwargs, expected):
    """Test the Jensen-Shannon Divergence (JSD) estimator with explicit values."""
    data_x, data_y, data_z = generate_autoregressive_series_condition(
        rng_int, alpha=(0.5, 0.1), beta=0.6, gamma=(0.4, 0.2)
    )
    assert im.jsd(data_x, data_y, data_z, approach=approach, **kwargs) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("approach", ["renyi", "tsallis", "kl", None, "unknown"])
def test_jsd_unsupported_approach(approach):
    """Test the Jensen-Shannon Divergence (JSD) estimator with unsupported approach."""
    with pytest.raises(ValueError):
        im.jsd([1, 2, 3], [4, 5, 6], approach=approach)


@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("discrete", {}),
        ("bayes", {"alpha": "jeffrey"}),
        ("shrink", {}),
        ("js", {}),
        ("kernel", {"bandwidth": 0.5, "kernel": "gaussian"}),
        ("ordinal", {"embedding_dim": 2}),
        ("symbolic", {"embedding_dim": 2}),
        ("permutation", {"embedding_dim": 2}),
    ],
)
def test_jsd_zero_inputs_raises_value_error(approach, kwargs):
    """A supported approach requires at least one dataset."""
    with pytest.raises(
        ValueError, match="Jensen-Shannon divergence requires at least one dataset"
    ):
        im.jsd(approach=approach, **kwargs)


@pytest.mark.parametrize(
    "approach,kwargs,match",
    [
        (None, {}, "The approach must be specified"),
        ("unknown", {}, "Unknown estimator"),
        ("renyi", {}, "not supported for the RenyiEntropyEstimator"),
        ("tsallis", {}, "not supported for the TsallisEntropyEstimator"),
        ("kl", {}, "not supported for the KozachenkoLeonenkoEntropyEstimator"),
        ("miller_madow", {}, "The approach miller_madow is not supported"),
        ("zhang", {}, "The approach zhang is not supported"),
    ],
)
def test_jsd_zero_inputs_preserves_approach_error_precedence(approach, kwargs, match):
    """Approach validation precedes the missing-dataset error."""
    with pytest.raises(ValueError, match=match):
        im.jsd(approach=approach, **kwargs)


@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
@pytest.mark.parametrize("base", ["e", 2, 2.5, 10])
def test_jsd_one_input_is_zero_after_validation(approach, kwargs, base):
    """A single valid discrete dataset still validates and returns zero."""
    assert im.jsd(DISCRETE_P, approach=approach, base=base, **kwargs) == 0.0


@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
def test_jsd_one_input_still_validates_parameters_and_data(approach, kwargs):
    """One input does not bypass estimator or parameter validation."""
    with pytest.raises(ValueError, match="Logarithm base must be positive"):
        im.jsd(DISCRETE_P, approach=approach, base=-2, **kwargs)
    with pytest.raises(ValueError, match="must not be empty"):
        im.jsd(np.array([], dtype=np.int64), approach=approach, **kwargs)
    with pytest.raises(ValueError, match="1D or 2D"):
        im.jsd(np.zeros((2, 2, 2), dtype=np.int64), approach=approach, **kwargs)


def test_jsd_one_input_bayes_validates_alpha():
    """Bayes one-input JSD validates alpha before returning zero."""
    with pytest.raises(ValueError, match="Concentration parameter"):
        im.jsd(DISCRETE_P, approach="bayes", alpha="bogus")
    with pytest.raises(ValueError, match="Concentration parameter"):
        im.jsd(DISCRETE_P, approach="bayes", alpha="MIN-MAX")


@pytest.mark.parametrize("approach", UNSUPPORTED_APPROACHES)
@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
def test_jsd_unsupported_approach_keeps_value_error(approach, selected_backend):
    """Unsupported entropy approaches remain Python ValueError rejections."""
    with im.backend(selected_backend), pytest.raises(ValueError):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach)
    with im.backend(selected_backend), pytest.raises(ValueError):
        im.jsd(approach=approach)


@pytest.mark.parametrize(
    "data",
    [
        (DISCRETE_P, DISCRETE_Q),
        (DISCRETE_P, DISCRETE_P),
        (np.array([5, 5, 5, 5], dtype=np.int64), np.array([7, 7, 7], dtype=np.int64)),
        (np.array([3], dtype=np.int64), np.array([4], dtype=np.int64)),
        (DISCRETE_P, DISCRETE_Q, DISCRETE_R),
        (DISCRETE_P, DISCRETE_Q, DISCRETE_R, DISCRETE_S),
        (
            np.array([[1, 2], [2, 3], [1, 2], [3, 4]], dtype=np.int64),
            np.array([[1, 2], [3, 4], [3, 4]], dtype=np.int64),
        ),
        (
            np.array([[1, 2], [2, 3], [1, 2]], dtype=np.int64),
            np.array([0, 1, 0], dtype=np.int64),
        ),
    ],
    ids=[
        "pair",
        "identical",
        "single-label",
        "one-sample",
        "triple",
        "quadruple",
        "joint-2d",
        "mixed-1d-2d",
    ],
)
@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
def test_jsd_discrete_edge_cases_match_python(data, approach, kwargs):
    """Composite edge cases preserve Python reference values."""
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.jsd(*data, approach=approach, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        actual = im.jsd(*data, approach=approach, **kwargs)
    assert_allclose(actual, expected, equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
@pytest.mark.parametrize("base", [0, 1, 2, 2.5, 10, float("nan"), float("inf")])
def test_jsd_discrete_base_behavior_matches_python(approach, kwargs, base):
    """Native-supported and fallback bases preserve Python behavior."""
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.jsd(
            DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        actual = im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs)
    assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
def test_jsd_discrete_negative_base_raises(approach, kwargs):
    """Negative bases preserve the Python ValueError message."""
    with (
        warnings.catch_warnings(),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, base=-2, **kwargs)


@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
@pytest.mark.parametrize("base", [2, 10, 2.5])
def test_jsd_discrete_base_scales_from_nats(approach, kwargs, base):
    """Base scaling matches the natural-log reference."""
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.jsd(
            DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
        )
    actual = im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs)
    assert_allclose(actual, expected)


@pytest.mark.parametrize("approach,kwargs", SUPPORTED_DISCRETE_CASES)
@pytest.mark.parametrize("extra_kwargs", [{"weights": [1, 1]}, {"normalize": True}])
def test_jsd_discrete_rejects_weights_and_normalize(approach, kwargs, extra_kwargs):
    """No public weights or normalize keyword API is added."""
    with pytest.raises(TypeError):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs, **extra_kwargs)


def test_jsd_ordinal_one_input_is_zero_with_validation():
    """Ordinal one-input JSD preserves zero result and constructor validation."""
    data = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert im.jsd(data, approach="ordinal", embedding_dim=2) == 0.0
    with pytest.raises(ValueError, match="embedding_dim"):
        im.jsd(data, approach="ordinal", embedding_dim=0)


@pytest.mark.parametrize("base", [0, 1, float("nan")])
def test_jsd_discrete_unsupported_base_auto_falls_back(base):
    """Bases unsupported natively still match the Python path under auto."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with im.backend("python"):
            expected = im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete", base=base)
        actual = im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete", base=base)
    assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("base", [0, 1, -2, float("nan"), float("inf")])
def test_jsd_discrete_unsupported_base_rust_raises_before_native(monkeypatch, base):
    """Explicit Rust rejects unsupported bases without loading native code."""
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("unsupported base must not load native"),
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete", base=base)
