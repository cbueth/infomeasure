"""Integration tests for native discrete cross-entropy adapters."""

import warnings
from io import UnsupportedOperation

import pytest
from numpy import array, e, float64, inf as np_inf, nan, ndarray
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.utils.data import DiscreteData
from infomeasure.utils.exceptions import UnsupportedBackendOperationError

APPROACHES = [
    ("discrete", {}),
    ("miller_madow", {}),
    ("bayes", {"alpha": 1.0}),
]

SAMPLE_P = [1, 1, 2, 2, 3, 3, 3, 4]
SAMPLE_Q = [2, 3, 3, 5, 6]


def _python_cross_entropy(p, q, approach, **kwargs):
    with im.backend("python"):
        estimator = im.estimator(
            p, q, measure="cross_entropy", approach=approach, **kwargs
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    return value


def _with_counts_only(estimator, side):
    data = list(estimator.data)
    data[side] = DiscreteData.from_counts(
        uniq=data[side].uniq, counts=data[side].counts
    )
    estimator.data = tuple(data)
    return estimator


def test_native_registers_cross_entropy_capabilities(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "cross_entropy.discrete.mle.global",
        "cross_entropy.discrete.miller_madow",
        "cross_entropy.discrete.bayes",
    } <= capabilities
    assert "cross_entropy.discrete.mle" not in capabilities
    for name in (
        "discrete_cross_entropy_mle_global",
        "discrete_cross_entropy_miller_madow",
        "discrete_cross_entropy_bayes",
    ):
        assert callable(getattr(require_native, name))
    assert not hasattr(require_native, "discrete_cross_entropy_mle")


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize(
    "p,q",
    [
        (SAMPLE_P, SAMPLE_Q),
        ([1, 1, 2, 2], [2, 2, 3, 3]),
        (["b", "a", "b", "c", "a"], ["a", "c", "c", "d"]),
        (
            array([1.0, nan, 2.0, nan, 1.0], dtype=float64),
            array([nan, 1.0, 2.0, nan], dtype=float64),
        ),
    ],
)
def test_cross_entropy_matches_python(require_native, approach, kwargs, p, q):
    expected = _python_cross_entropy(p, q, approach, **kwargs)
    with im.backend("auto"):
        native = im.estimator(
            p, q, measure="cross_entropy", approach=approach, **kwargs
        )
        value = native.global_val()

    unsupported_mle_input = approach == "discrete" and (
        isinstance(p, ndarray) or isinstance(p[0], str)
    )
    assert native.backend_used == ("python" if unsupported_mle_input else "rust")
    assert_allclose(value, expected)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
def test_cross_entropy_is_not_symmetric(require_native, approach, kwargs):
    p = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    q = [0, 1, 1, 1, 2, 3]
    expected = _python_cross_entropy(p, q, approach, **kwargs)
    with im.backend("rust"):
        native = im.estimator(
            p, q, measure="cross_entropy", approach=approach, **kwargs
        )
        value = native.global_val()
    assert native.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize("base", [2, 10, e, 2.5])
def test_cross_entropy_base_handling(require_native, approach, kwargs, base):
    expected = _python_cross_entropy(SAMPLE_P, SAMPLE_Q, approach, base=base, **kwargs)
    with im.backend("rust"):
        native = im.estimator(
            SAMPLE_P,
            SAMPLE_Q,
            measure="cross_entropy",
            approach=approach,
            base=base,
            **kwargs,
        )
        value = native.global_val()
    assert native.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize("base", [0, 1, 0.0, 1.0])
def test_cross_entropy_invalid_base_falls_back(require_native, approach, kwargs, base):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = _python_cross_entropy(
            SAMPLE_P, SAMPLE_Q, approach, base=base, **kwargs
        )
        with im.backend("auto"):
            auto = im.estimator(
                SAMPLE_P,
                SAMPLE_Q,
                measure="cross_entropy",
                approach=approach,
                base=base,
                **kwargs,
            )
            value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach=approach, base=base, **kwargs)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize("base", [True, False])
def test_cross_entropy_bool_base_falls_back(require_native, approach, kwargs, base):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = _python_cross_entropy(
            SAMPLE_P, SAMPLE_Q, approach, base=base, **kwargs
        )
        with im.backend("auto"):
            auto = im.estimator(
                SAMPLE_P,
                SAMPLE_Q,
                measure="cross_entropy",
                approach=approach,
                base=base,
                **kwargs,
            )
            value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach=approach, base=base, **kwargs)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize("base", [float("nan"), float("inf"), np_inf])
def test_cross_entropy_nonfinite_base_falls_back(
    require_native, approach, kwargs, base
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = _python_cross_entropy(
            SAMPLE_P, SAMPLE_Q, approach, base=base, **kwargs
        )
        with im.backend("auto"):
            auto = im.estimator(
                SAMPLE_P,
                SAMPLE_Q,
                measure="cross_entropy",
                approach=approach,
                base=base,
                **kwargs,
            )
            value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected, equal_nan=True)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach=approach, base=base, **kwargs)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize("base", ["invalid", None, object()])
def test_cross_entropy_invalid_type_base_falls_back(
    require_native, approach, kwargs, base
):
    with im.backend("python"), pytest.raises(TypeError):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach=approach, base=base, **kwargs)

    with im.backend("auto"):
        auto = im.estimator(
            SAMPLE_P,
            SAMPLE_Q,
            measure="cross_entropy",
            approach=approach,
            base=base,
            **kwargs,
        )
        with pytest.raises(TypeError):
            auto.global_val()
    assert auto.backend_used == "python"

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach=approach, base=base, **kwargs)


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
def test_cross_entropy_no_common_support_warns(
    require_native, caplog, approach, kwargs
):
    caplog.clear()
    with im.backend("auto"):
        native = im.estimator(
            [1, 1, 1], [2, 2, 2], measure="cross_entropy", approach=approach, **kwargs
        )
        value = native.global_val()

    assert native.backend_used == "rust"
    assert value == 0.0
    assert "No common support between the two distributions." in caplog.text


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
@pytest.mark.parametrize("side", [0, 1])
def test_cross_entropy_counts_only_data_falls_back(
    require_native, approach, kwargs, side
):
    p, q = [1, 1, 2, 2], [1, 2, 2, 2]
    with im.backend("python"):
        python_est = _with_counts_only(
            im.estimator(p, q, measure="cross_entropy", approach=approach, **kwargs),
            side,
        )
        expected = python_est.global_val()
    assert python_est.backend_used == "python"

    with im.backend("auto"):
        auto = _with_counts_only(
            im.estimator(p, q, measure="cross_entropy", approach=approach, **kwargs),
            side,
        )
        value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="requires observations"),
    ):
        _with_counts_only(
            im.estimator(p, q, measure="cross_entropy", approach=approach, **kwargs),
            side,
        ).global_val()


def test_cross_entropy_negative_base(require_native):
    with im.backend("auto"):
        no_support = im.estimator(
            [1, 1, 1],
            [2, 2, 2],
            measure="cross_entropy",
            approach="discrete",
            base=-2,
        )
        assert no_support.global_val() == 0.0
    assert no_support.backend_used == "python"

    with (
        im.backend("auto"),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        im.cross_entropy([1, 1, 2], [1, 2, 2], approach="discrete", base=-2)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.cross_entropy([1, 1, 2], [1, 2, 2], approach="discrete", base=-2)

    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            [1, 1, 1],
            [2, 2, 2],
            measure="cross_entropy",
            approach="discrete",
            base=-2,
        ).global_val()


@pytest.mark.parametrize("approach,kwargs", APPROACHES)
def test_cross_entropy_has_no_local_values(require_native, approach, kwargs):
    with im.backend("rust"):
        native = im.estimator(
            SAMPLE_P, SAMPLE_Q, measure="cross_entropy", approach=approach, **kwargs
        )
        native.global_val()
        with pytest.raises(UnsupportedOperation):
            native.local_vals()


@pytest.mark.parametrize(
    "alpha",
    [
        "jeffrey",
        "laplace",
        "sch-grass",
        "min-max",
        "Jeffrey",
        "SCH-GRASS",
        0.0,
        0.5,
        2,
        10**18,
        True,
    ],
)
@pytest.mark.parametrize("K", [None, 3, 2**32])
def test_bayes_cross_entropy_parameters(require_native, alpha, K):
    kwargs = {"alpha": alpha, "K": K}
    expected = _python_cross_entropy(SAMPLE_P, SAMPLE_Q, "bayes", **kwargs)
    with im.backend("rust"):
        native = im.estimator(
            SAMPLE_P,
            SAMPLE_Q,
            measure="cross_entropy",
            approach="bayes",
            **kwargs,
        )
        value = native.global_val()
    assert native.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize("alpha", [0.0, 1.0, "jeffrey", "laplace"])
def test_bayes_cross_entropy_zero_K(require_native, alpha):
    kwargs = {"alpha": alpha, "K": 0}
    expected = _python_cross_entropy(SAMPLE_P, SAMPLE_Q, "bayes", **kwargs)
    with im.backend("rust"):
        native = im.estimator(
            SAMPLE_P,
            SAMPLE_Q,
            measure="cross_entropy",
            approach="bayes",
            **kwargs,
        )
        value = native.global_val()
    assert native.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 1.0, "K": 2.5},
        {"alpha": 1.0, "K": -1},
        {"alpha": 1.0, "K": True},
        {"alpha": 1.0, "K": 2**64},
        {"alpha": 1.0, "K": 10**100},
        {"alpha": -0.5},
    ],
)
def test_bayes_unsupported_parameters_fall_back(require_native, kwargs):
    p, q = [1, 1, 2, 2], [1, 2, 2, 3]
    expected = _python_cross_entropy(p, q, "bayes", **kwargs)
    with im.backend("auto"):
        auto = im.estimator(p, q, measure="cross_entropy", approach="bayes", **kwargs)
        value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.cross_entropy(p, q, approach="bayes", **kwargs)


@pytest.mark.parametrize("alpha", [10**100, 10**400])
def test_bayes_huge_int_alpha_falls_back(require_native, alpha):
    p, q = [1, 1, 2, 2], [1, 2, 2, 3]
    for backend_name in ("python", "auto"):
        with im.backend(backend_name):
            estimator = im.estimator(
                p, q, measure="cross_entropy", approach="bayes", alpha=alpha
            )
            with pytest.raises(OverflowError):
                estimator.global_val()
        assert estimator.backend_used == "python"

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.cross_entropy(p, q, approach="bayes", alpha=alpha)


@pytest.mark.parametrize("alpha", [-1, float("nan"), float("inf")])
def test_bayes_nonfinite_or_negative_int_alpha_falls_back(require_native, alpha):
    p, q = [1, 1, 2, 2], [1, 2, 2, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with im.backend("python"):
            python_est = im.estimator(
                p, q, measure="cross_entropy", approach="bayes", alpha=alpha
            )
            expected = python_est.global_val()
        assert python_est.backend_used == "python"

        with im.backend("auto"):
            auto = im.estimator(
                p, q, measure="cross_entropy", approach="bayes", alpha=alpha
            )
            value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected, equal_nan=True)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.cross_entropy(p, q, approach="bayes", alpha=alpha)


def test_bayes_float_alpha_denominator_overflow_falls_back(require_native):
    p, q = [1, 1, 2, 2], [1, 2, 2, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with im.backend("python"):
            estimator = im.estimator(
                p, q, measure="cross_entropy", approach="bayes", alpha=1e308
            )
            expected = estimator.global_val()
        assert estimator.backend_used == "python"
        assert expected != expected  # NaN in Python.

        with im.backend("auto"):
            auto = im.estimator(
                p, q, measure="cross_entropy", approach="bayes", alpha=1e308
            )
            value = auto.global_val()
        assert auto.backend_used == "python"
        assert value != value

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.cross_entropy(p, q, approach="bayes", alpha=1e308)


@pytest.mark.parametrize("alpha", ["sch-grass", "min-max"])
def test_bayes_zero_K_adaptive_alpha_falls_back(require_native, alpha):
    with (
        im.backend("auto"),
        pytest.raises(ZeroDivisionError),
    ):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach="bayes", alpha=alpha, K=0)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.cross_entropy(SAMPLE_P, SAMPLE_Q, approach="bayes", alpha=alpha, K=0)


@pytest.mark.parametrize(
    "alpha,match",
    [
        ("bogus", "Concentration parameter must be a float or one of the following"),
        ("MIN-MAX", "Concentration parameter 'MIN-MAX' not recognized."),
        (["bad"], "Concentration parameter must be a float or one of the following"),
    ],
)
def test_invalid_bayes_alpha_matches_python(require_native, alpha, match):
    p, q = [1, 1, 2], [1, 2, 2]
    with im.backend("python"), pytest.raises(ValueError) as python_error:
        im.cross_entropy(p, q, approach="bayes", alpha=alpha)
    with im.backend("auto"), pytest.raises(ValueError) as auto_error:
        im.cross_entropy(p, q, approach="bayes", alpha=alpha)
    with im.backend("rust"), pytest.raises(ValueError) as rust_error:
        im.cross_entropy(p, q, approach="bayes", alpha=alpha)

    message = str(python_error.value)
    assert match in message
    assert str(auto_error.value) == message
    assert str(rust_error.value) == message


def test_cross_entropy_falls_back_without_capability(monkeypatch, require_native):
    p, q = [1, 1, 2], [1, 2, 2]

    class NoCrossCapabilities:
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

    expected = _python_cross_entropy(p, q, "discrete")
    monkeypatch.setattr(common, "load_native", lambda: NoCrossCapabilities())
    with im.backend("auto"):
        auto = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.cross_entropy(p, q, approach="discrete")


def test_cross_entropy_missing_extension_falls_back(monkeypatch):
    p, q = [1, 1, 2], [1, 2, 2]
    expected = _python_cross_entropy(p, q, "discrete")
    monkeypatch.setattr(common, "load_native", lambda: None)
    with im.backend("auto"):
        auto = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(value, expected)


def test_adapter_calls_direct_cross_entropy_with_different_lengths(
    monkeypatch, require_native
):
    calls = []

    class RecordingNative:
        CAPABILITIES = (
            "cross_entropy.discrete.mle.global",
            "cross_entropy.discrete.miller_madow",
            "cross_entropy.discrete.bayes",
        )

        @staticmethod
        def discrete_cross_entropy_mle_global(p_ptr, p_n, p_dtype, q_ptr, q_n, q_dtype):
            calls.append(("mle", p_n, q_n))
            return 1.0, True

        @staticmethod
        def discrete_cross_entropy_miller_madow(p_ptr, p_n, q_ptr, q_n):
            calls.append(("miller_madow", p_n, q_n))
            return 1.0

        @staticmethod
        def discrete_cross_entropy_bayes(
            p_ptr, p_n, q_ptr, q_n, alpha_kind, alpha_value, k_override
        ):
            calls.append(("bayes", p_n, q_n, alpha_kind, alpha_value, k_override))
            return 1.0

    monkeypatch.setattr(common, "load_native", lambda: RecordingNative())
    with im.backend("rust"):
        mle = im.estimator(
            [1, 2, 1], [1, 2, 2, 3, 3], measure="cross_entropy", approach="discrete"
        )
        assert mle.global_val() == 1.0
        mm = im.estimator(
            [1, 2, 1],
            [1, 2, 2, 3, 3],
            measure="cross_entropy",
            approach="miller_madow",
        )
        assert mm.global_val() == 1.0
        bayes = im.estimator(
            [1, 2, 1],
            [1, 2, 2, 3, 3],
            measure="cross_entropy",
            approach="bayes",
            alpha="laplace",
            K=4,
        )
        assert bayes.global_val() == 1.0

    assert calls == [
        ("mle", 3, 5),
        ("miller_madow", 3, 5),
        ("bayes", 3, 5, "laplace", 0.0, 4),
    ]
    assert mle.backend_used == mm.backend_used == bayes.backend_used == "rust"
