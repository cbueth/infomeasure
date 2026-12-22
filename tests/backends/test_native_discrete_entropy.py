"""Real-extension integration tests for migrated discrete entropy approaches."""

import logging
import math
from types import SimpleNamespace
import warnings

import pytest
from numpy import (
    array,
    bool_,
    complex128,
    float64,
    frombuffer,
    int8,
    int16,
    int32,
    int64,
    isnan,
    nan,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends.descriptors import (
    discrete_array_descriptor,
    discrete_variable_descriptor,
    typed_array_descriptor,
)
from infomeasure.backends.discrete_entropy import (
    _PreparedAnsbEntropy,
    _ansb_entropy_global,
)
from infomeasure.backends.preparation import PreparedVariable
from infomeasure.estimators import entropy as entropy_module
from infomeasure.utils.exceptions import UnsupportedBackendOperationError


DATA = array([1, 1, 2, 3, 3, 4, 5], dtype=int64)
NON_CONTIGUOUS_2D = array([[0, 1, 2], [3, 4, 5], [3, 4, 5], [0, 1, 2]], dtype=int64)[
    :, ::2
]
COINCIDENCES = array([1, 1, 2, 3], dtype=int64)
UNIQUE = array([1, 2, 3, 4, 5], dtype=int64)
LOCAL_ENTROPY_CASES = (
    ("miller_madow", {}),
    ("shrink", {}),
    ("grassberger", {}),
    ("zhang", {}),
)
GLOBAL_ENTROPY_CASES = (
    ("bonachela", {}),
    ("chao_shen", {}),
    ("chao_wang_jost", {}),
    ("bayes", {"alpha": "jeffrey"}),
    ("ansb", {"undersampled": 10}),
)
ENTROPY_APPROACHES = LOCAL_ENTROPY_CASES + GLOBAL_ENTROPY_CASES
LOCAL_APPROACHES = tuple(name for name, _ in LOCAL_ENTROPY_CASES)
GLOBAL_APPROACHES = tuple(name for name, _ in GLOBAL_ENTROPY_CASES)
ENTROPY_ESTIMATOR_CLASSES = {
    "miller_madow": entropy_module.MillerMadowEntropyEstimator,
    "shrink": entropy_module.ShrinkEntropyEstimator,
    "grassberger": entropy_module.GrassbergerEntropyEstimator,
    "zhang": entropy_module.ZhangEntropyEstimator,
    "bonachela": entropy_module.BonachelaEntropyEstimator,
    "chao_shen": entropy_module.ChaoShenEntropyEstimator,
    "chao_wang_jost": entropy_module.ChaoWangJostEntropyEstimator,
    "bayes": entropy_module.BayesEntropyEstimator,
    "ansb": entropy_module.AnsbEntropyEstimator,
}
SUPPORTED_DTYPE_CASES = (
    (int8, (0, 1, 2, -1, 1, 0, 2)),
    (int16, (0, 1, 2, -1, 1, 0, 2)),
    (int32, (0, 1, 2, -1, 1, 0, 2)),
    (int64, (0, 1, 2, 1, 0, 2, 2)),
    (uint8, (0, 1, 2, 1, 0, 2, 2)),
    (uint16, (0, 1, 2, 1, 0, 2, 2)),
    (uint32, (0, 1, 2, 1, 0, 2, 2)),
    (uint64, (0, 1, 2, 1, 0, 2, 2)),
    (bool_, (True, True, False, True, False, True)),
)
ANSB_WARNING_PREFIXES = (
    "Data is not sufficiently undersampled",
    "No coincidences in data - ANSB estimator is undefined",
)
BAYES_VALUE_FALLBACK_KWARGS = (
    {"alpha": 1.0, "K": 2.5},
    {"alpha": 1.0, "K": -1},
    {"alpha": 1.0, "K": True},
    {"alpha": 1.0, "K": 2**64},
    {"alpha": 1.0, "K": 10**100},
    {"alpha": -0.5},
    {"alpha": -1},
    {"alpha": nan},
    {"alpha": float("inf")},
    {"alpha": 1e308},
)
BAYES_ERROR_FALLBACK_KWARGS = (
    {"alpha": 10**100},
    {"alpha": 10**30},
    {"alpha": "sch-grass", "K": 0},
    {"alpha": "min-max", "K": 0},
)
COUNTS_VALUE_CASES = (
    ("miller_madow", {}),
    ("shrink", {}),
    ("zhang", {}),
    ("bonachela", {}),
    ("chao_shen", {}),
    ("chao_wang_jost", {}),
    ("bayes", {"alpha": "jeffrey"}),
    ("ansb", {"undersampled": 10}),
)


def _python_entropy(data, approach, *, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach=approach, base=base, **kwargs
        )
        return estimator.global_val()


def _python_entropy_local(data, approach, *, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach=approach, base=base, **kwargs
        )
        return estimator.local_vals()


def _outcome(backend, data, approach, *, base="e", **kwargs):
    estimator = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend(backend):
                estimator = im.estimator(
                    data, measure="h", approach=approach, base=base, **kwargs
                )
                value = estimator.global_val()
        except Exception as error:
            return (
                "error",
                None,
                None if estimator is None else estimator.backend_used,
                (type(error), str(error)),
            )
    return ("ok", value, estimator.backend_used, None)


def _counts_outcome(backend, approach, kwargs):
    cls = ENTROPY_ESTIMATOR_CLASSES[approach]
    estimator = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend(backend):
                estimator = cls.from_counts(uniq=[0, 1], counts=[2, 1], **kwargs)
                value = estimator.global_val()
        except Exception as error:
            return (
                "error",
                None,
                None if estimator is None else estimator.backend_used,
                (type(error), str(error)),
            )
    return ("ok", value, estimator.backend_used, None)


def _assert_fallback_matches_python(py_outcome, auto_outcome):
    assert auto_outcome[0] == py_outcome[0]
    assert auto_outcome[2] == "python"
    if py_outcome[0] == "error":
        assert auto_outcome[3] == py_outcome[3]
    else:
        assert_allclose(auto_outcome[1], py_outcome[1], equal_nan=True)


def _unaligned_int32():
    raw = bytearray(64)
    base = frombuffer(raw, dtype=uint8).ctypes.data
    offset = next(i for i in (1, 2, 3) if (base + i) % 4 != 0)
    data = frombuffer(raw, dtype=int32, offset=offset, count=4)
    data[:] = [1, 2, 1, 2]
    assert not data.flags.aligned
    return data


def _ansb_warning_messages(caplog):
    return [
        record.message
        for record in caplog.records
        if record.message.startswith(ANSB_WARNING_PREFIXES)
    ]


def test_native_entropy_capabilities_and_direct_abi(require_native):
    capabilities = set(require_native.CAPABILITIES)
    expected = {
        "entropy.discrete.mle.global",
        "entropy.discrete.mle.local",
        "entropy.discrete.miller_madow.global",
        "entropy.discrete.miller_madow.local",
        "entropy.discrete.shrink.global",
        "entropy.discrete.shrink.local",
        "entropy.discrete.grassberger.global",
        "entropy.discrete.grassberger.local",
        "entropy.discrete.zhang.global",
        "entropy.discrete.zhang.local",
        "entropy.discrete.bonachela.global",
        "entropy.discrete.chao_shen.global",
        "entropy.discrete.chao_wang_jost.global",
        "entropy.discrete.bayes.global",
        "entropy.discrete.ansb.global",
    }
    assert expected <= capabilities
    for approach in LOCAL_APPROACHES:
        assert f"entropy.discrete.{approach}" not in capabilities
        assert not hasattr(require_native, f"discrete_entropy_{approach}")
        assert callable(getattr(require_native, f"discrete_entropy_{approach}_global"))
        assert callable(getattr(require_native, f"discrete_entropy_{approach}_local"))
    for approach in GLOBAL_APPROACHES:
        assert f"entropy.discrete.{approach}" not in capabilities
        assert not hasattr(require_native, f"discrete_entropy_{approach}")
        assert callable(getattr(require_native, f"discrete_entropy_{approach}_global"))

    wire = (discrete_array_descriptor(DATA).wire,)
    for approach in LOCAL_APPROACHES:
        global_fn = getattr(require_native, f"discrete_entropy_{approach}_global")
        local_fn = getattr(require_native, f"discrete_entropy_{approach}_local")
        assert global_fn(wire) == pytest.approx(_python_entropy(DATA, approach))
        local_scaled = zeros(len(DATA), dtype=float64)
        global_scaled = local_fn(wire, int(local_scaled.ctypes.data), 1.0)
        assert isinstance(global_scaled, float)
        assert global_scaled == pytest.approx(_python_entropy(DATA, approach))
        assert_allclose(local_scaled, _python_entropy_local(DATA, approach))

    for approach in ("bonachela", "chao_shen"):
        value = getattr(require_native, f"discrete_entropy_{approach}_global")(wire)
        assert isinstance(value, float)
        assert value == pytest.approx(_python_entropy(DATA, approach))

    cwj_value, stats = require_native.discrete_entropy_chao_wang_jost_global(wire)
    assert cwj_value == pytest.approx(_python_entropy(DATA, "chao_wang_jost"))
    assert stats[0] == len(DATA)
    assert stats[1] == 5
    assert (stats[2], stats[3]) == (3, 2)

    coincidences_wire = (discrete_array_descriptor(COINCIDENCES).wire,)
    ansb_value, stats = require_native.discrete_entropy_ansb_global(
        coincidences_wire, None
    )
    assert stats[0] == len(COINCIDENCES)
    assert stats[1] == 3
    assert ansb_value == pytest.approx(
        _python_entropy(COINCIDENCES, "ansb", undersampled=10)
    )
    unique_wire = (discrete_array_descriptor(UNIQUE).wire,)
    undefined_value, stats = require_native.discrete_entropy_ansb_global(
        unique_wire, None
    )
    assert math.isnan(undefined_value)
    assert stats[0] == len(UNIQUE)
    assert stats[1] == len(UNIQUE)

    assert require_native.discrete_entropy_bayes_global(
        wire, "laplace", 0.0, 4
    ) == pytest.approx(_python_entropy(DATA, "bayes", alpha="laplace", K=4))

    float_wire = (typed_array_descriptor(array([1.0, 2.0])).wire,)
    with pytest.raises(ValueError, match="Unsupported discrete label dtype"):
        require_native.discrete_entropy_shrink_global(float_wire)
    with pytest.raises(ValueError, match="must not be empty"):
        require_native.discrete_entropy_zhang_global(
            ((int(DATA.ctypes.data), 0, 1, 5, 8, 0),)
        )
    with pytest.raises(ValueError, match="must not be null"):
        require_native.discrete_entropy_grassberger_global(((0, 1, 1, 5, 8, 0),))


@pytest.mark.parametrize("approach,kwargs", LOCAL_ENTROPY_CASES)
@pytest.mark.parametrize("dtype,values", SUPPORTED_DTYPE_CASES)
def test_local_entropy_supported_dtypes(
    require_native, prep_guard, approach, kwargs, dtype, values
):
    data = array(values, dtype=dtype)
    expected_global = _python_entropy(data, approach, **kwargs)
    expected_local = _python_entropy_local(data, approach, **kwargs)
    prep_guard()

    with im.backend("auto"):
        estimator = im.estimator(data, measure="h", approach=approach, **kwargs)
        value = estimator.global_val()
        local_values = estimator.local_vals()

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-12, atol=1e-12)
    assert_allclose(local_values, expected_local, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("approach,kwargs", GLOBAL_ENTROPY_CASES)
@pytest.mark.parametrize("dtype,values", SUPPORTED_DTYPE_CASES)
def test_global_only_entropy_supported_dtypes(
    require_native, prep_guard, approach, kwargs, dtype, values
):
    data = array(values, dtype=dtype)
    expected_global = _python_entropy(data, approach, **kwargs)
    prep_guard()

    with im.backend("auto"):
        estimator = im.estimator(data, measure="h", approach=approach, **kwargs)
        value = estimator.global_val()

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("approach", LOCAL_APPROACHES)
@pytest.mark.parametrize("base", ["e", 2, 10, 0])
def test_local_entropy_global_then_local(require_native, prep_guard, approach, base):
    expected_global = _python_entropy(DATA, approach, base=base)
    expected_local = _python_entropy_local(DATA, approach, base=base)
    prep_guard()

    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach=approach, base=base)
        global_value = estimator.global_val()
        assert estimator.res_local is None
        local_values = estimator.local_vals()

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global)
    assert_allclose(local_values, expected_local)


@pytest.mark.parametrize("approach", LOCAL_APPROACHES)
@pytest.mark.parametrize("base", ["e", 2, 10, 0])
def test_local_entropy_local_first(require_native, prep_guard, approach, base):
    expected_global = _python_entropy(DATA, approach, base=base)
    expected_local = _python_entropy_local(DATA, approach, base=base)
    prep_guard()

    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach=approach, base=base)
        local_values = estimator.local_vals()
        global_value = estimator.global_val()

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global)
    assert_allclose(local_values, expected_local)


@pytest.mark.parametrize("approach,kwargs", ENTROPY_APPROACHES)
@pytest.mark.parametrize("base", ["e", 2, 10, 0])
def test_native_entropy_global_values(
    require_native, prep_guard, approach, kwargs, base
):
    expected = _python_entropy(DATA, approach, base=base, **kwargs)
    prep_guard()

    with im.backend("auto"):
        estimator = im.estimator(
            DATA, measure="h", approach=approach, base=base, **kwargs
        )
        value = estimator.global_val()

    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected)


@pytest.mark.parametrize("approach,kwargs", GLOBAL_ENTROPY_CASES)
def test_native_global_only_entropy_unavailable_locals(
    require_native, prep_guard, approach, kwargs
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        py_est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        with pytest.raises(Exception) as py_exc:
            py_est.local_vals()

    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        estimator.global_val()

    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    estimator._extract_local_values = lambda: pytest.fail("Python extraction")
    with pytest.raises(type(py_exc.value)) as rust_exc:
        estimator.local_vals()
    assert str(rust_exc.value) == str(py_exc.value)


@pytest.mark.parametrize(
    "alpha,K",
    [
        ("jeffrey", None),
        ("Jeffrey", None),
        ("JEFFREY", None),
        ("laplace", None),
        ("sch-grass", None),
        ("min-max", None),
        (0.5, None),
        (1, None),
        (2.0, None),
        (0, None),
        (0.25, None),
        (True, None),
        (False, None),
        ("jeffrey", 1),
        ("jeffrey", 2),
        ("min-max", 5),
        ("sch-grass", 10),
        (1.0, 30),
        ("jeffrey", 10**6),
    ],
)
def test_bayes_entropy_valid_parameters_route_to_rust(require_native, alpha, K):
    expected = _python_entropy(DATA, "bayes", alpha=alpha, K=K)
    with im.backend("auto"):
        auto = im.estimator(DATA, measure="h", approach="bayes", alpha=alpha, K=K)
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "rust"

    with im.backend("rust"):
        rust = im.estimator(DATA, measure="h", approach="bayes", alpha=alpha, K=K)
        assert_allclose(rust.global_val(), expected)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize("kwargs", BAYES_VALUE_FALLBACK_KWARGS)
def test_bayes_entropy_unsupported_parameters_fall_back(require_native, kwargs):
    py_outcome = _outcome("python", DATA, "bayes", **kwargs)
    auto_outcome = _outcome("auto", DATA, "bayes", **kwargs)
    _assert_fallback_matches_python(py_outcome, auto_outcome)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(DATA, measure="h", approach="bayes", **kwargs).global_val()


@pytest.mark.parametrize("kwargs", BAYES_ERROR_FALLBACK_KWARGS)
def test_bayes_entropy_invalid_parameters_match_python_errors(require_native, kwargs):
    py_outcome = _outcome("python", DATA, "bayes", **kwargs)
    auto_outcome = _outcome("auto", DATA, "bayes", **kwargs)
    assert auto_outcome[0] == py_outcome[0] == "error"
    assert auto_outcome[3] == py_outcome[3]
    assert auto_outcome[2] == "python"

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(DATA, measure="h", approach="bayes", **kwargs).global_val()


def test_bayes_huge_int_alpha_preserves_overflow_error(require_native):
    alpha = 10**400
    with pytest.raises(OverflowError):
        im.entropy(DATA, approach="bayes", alpha=alpha)
    with im.backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach="bayes", alpha=alpha)
        with pytest.raises(OverflowError):
            estimator.global_val()
    assert estimator.backend_used is None
    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach="bayes", alpha=alpha)
        with pytest.raises(OverflowError):
            estimator.global_val()
    assert estimator.backend_used is None


@pytest.mark.parametrize(
    "alpha,match",
    [
        ("bogus", "Concentration parameter must be a float or one of the following"),
        ("MIN-MAX", "Concentration parameter 'MIN-MAX' not recognized."),
        (["bad"], "Concentration parameter must be a float or one of the following"),
    ],
)
def test_invalid_bayes_alpha_matches_python(require_native, alpha, match):
    with pytest.raises(ValueError) as python_error:
        im.entropy(DATA, approach="bayes", alpha=alpha)
    with im.backend("auto"), pytest.raises(ValueError) as auto_error:
        im.entropy(DATA, approach="bayes", alpha=alpha)
    with im.backend("rust"), pytest.raises(ValueError) as rust_error:
        im.entropy(DATA, approach="bayes", alpha=alpha)

    message = str(python_error.value)
    assert match in message
    assert str(auto_error.value) == message
    assert str(rust_error.value) == message


@pytest.mark.parametrize(
    "alpha,match",
    [
        ("bogus", "Concentration parameter must be a float or one of the following"),
        ("MIN-MAX", "Concentration parameter 'MIN-MAX' not recognized."),
        (["bad"], "Concentration parameter must be a float or one of the following"),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_counts_only_invalid_bayes_alpha_preserves_value_error(alpha, match, backend):
    cls = entropy_module.BayesEntropyEstimator
    with pytest.raises(ValueError) as python_error:
        cls.from_counts(uniq=[0, 1], counts=[2, 1], alpha=alpha).global_val()
    message = str(python_error.value)
    assert match in message

    with (
        im.backend(backend),
        pytest.raises(ValueError) as native_error,
    ):
        cls.from_counts(uniq=[0, 1], counts=[2, 1], alpha=alpha).global_val()
    assert str(native_error.value) == message


def test_counts_only_invalid_bayes_k_reports_parameter_reason():
    cls = entropy_module.BayesEntropyEstimator
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="non-negative integer K",
        ),
    ):
        cls.from_counts(uniq=[0, 1], counts=[2, 1], alpha="jeffrey", K=-1).global_val()


def test_counts_only_invalid_ansb_parameters_report_parameter_reason():
    cls = entropy_module.AnsbEntropyEstimator
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="positive integer K and numeric undersampled threshold",
        ),
    ):
        cls.from_counts(uniq=[0, 1], counts=[2, 1], undersampled=True).global_val()


@pytest.mark.parametrize("K", [None, 1, 2, 3])
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_ansb_entropy_parameters_and_bases(require_native, K, base):
    expected = _python_entropy(COINCIDENCES, "ansb", base=base, K=K, undersampled=10)
    with im.backend("rust"):
        estimator = im.estimator(
            COINCIDENCES,
            measure="h",
            approach="ansb",
            base=base,
            K=K,
            undersampled=10,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, equal_nan=True)


@pytest.mark.parametrize(
    "data,kwargs",
    [
        (DATA, {"undersampled": 0.5}),
        (DATA, {"undersampled": 10}),
        (COINCIDENCES, {"undersampled": 0.5, "K": 2}),
        (UNIQUE, {"undersampled": 10}),
        (UNIQUE, {"undersampled": 0.5}),
        (UNIQUE, {"undersampled": 0.5, "K": 3}),
        (UNIQUE, {"undersampled": 10, "K": 3}),
        (UNIQUE, {"undersampled": 10, "K": 5}),
    ],
)
def test_ansb_entropy_warnings_match_python_and_no_core_stderr(
    require_native, caplog, capfd, data, kwargs
):
    with caplog.at_level(logging.WARNING):
        py = _outcome("python", data, "ansb", **kwargs)
    py_messages = _ansb_warning_messages(caplog)
    caplog.clear()
    capfd.readouterr()

    with caplog.at_level(logging.WARNING):
        rust = _outcome("rust", data, "ansb", **kwargs)
    rust_messages = _ansb_warning_messages(caplog)
    captured = capfd.readouterr()

    assert rust[0] == py[0] == "ok"
    assert rust[2] == "rust"
    assert rust_messages == py_messages
    assert_allclose(rust[1], py[1], equal_nan=True)
    assert not any(
        prefix in captured.err
        for prefix in (
            "Warning: Data is not sufficiently undersampled",
            "Warning: No coincidences in data - ANSB estimator is undefined",
        )
    )


def test_ansb_entropy_undefined_base_zero_and_defined_base_zero(require_native, caplog):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        py_undefined = im.entropy(UNIQUE, approach="ansb", base=0, undersampled=10)
    assert isnan(py_undefined)

    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        value = im.entropy(UNIQUE, approach="ansb", base=0, undersampled=10)
    assert isnan(value)
    assert any(
        "No coincidences in data - ANSB estimator is undefined" in record.message
        for record in caplog.records
    )

    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        py_defined = im.entropy(COINCIDENCES, approach="ansb", base=0, undersampled=10)
    with im.backend("rust"):
        est = im.estimator(
            COINCIDENCES, measure="h", approach="ansb", base=0, undersampled=10
        )
        assert est.global_val() == 0.0
    assert py_defined == 0.0


@pytest.mark.parametrize(
    "k_override,expected_nan,expect_no_coincidences",
    [(6, True, False), (5, True, True), (3, False, False)],
)
def test_ansb_known_k_guards(
    require_native,
    caplog,
    k_override,
    expected_nan,
    expect_no_coincidences,
):
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        est = im.estimator(
            UNIQUE,
            measure="h",
            approach="ansb",
            K=k_override,
            undersampled=10,
        )
        value = est.global_val()
    assert bool(isnan(value)) is expected_nan
    has_no_coincidences = any(
        "No coincidences in data - ANSB estimator is undefined" in record.message
        for record in caplog.records
    )
    assert has_no_coincidences is expect_no_coincidences


def test_cwj_entropy_warning_metadata_matches_python(require_native, caplog):
    data = array([1, 1, 1, 2, 2, 2], dtype=int64)
    with caplog.at_level(logging.WARNING):
        expected = _python_entropy(data, "chao_wang_jost")
    py_messages = [record.message for record in caplog.records]
    caplog.clear()

    with caplog.at_level(logging.WARNING), im.backend("rust"):
        est = im.estimator(data, measure="h", approach="chao_wang_jost")
        value = est.global_val()
    rust_messages = [record.message for record in caplog.records]
    assert est.backend_used == "rust"
    assert value == pytest.approx(expected)
    assert rust_messages == py_messages
    assert any(
        "There are no singletons and doubletons in the data, "
        "the corrections becomes negible." in message
        for message in rust_messages
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        normal = im.estimator(DATA, measure="h", approach="chao_wang_jost")
        normal.global_val()
    assert not [
        record
        for record in caplog.records
        if "no singletons and doubletons" in record.message
    ]


@pytest.mark.parametrize("approach,kwargs", ENTROPY_APPROACHES)
def test_native_entropy_unsupported_inputs_fall_back_to_python(
    require_native, approach, kwargs
):
    cases = [
        array(["b", "a", "b", "c"], dtype=object),
        array(["b", "a", "b", "c"]),
        array([1.0, 2.0, 1.0, 3.0]),
        array([1.0, nan, 2.0, nan, 1.0]),
        array([1 + 1j, 2 + 0j, 1 + 1j], dtype=complex128),
        _unaligned_int32(),
        NON_CONTIGUOUS_2D,
        (
            array([1, 2, 1, 2], dtype=int64),
            NON_CONTIGUOUS_2D,
        ),
    ]
    for data in cases:
        py_outcome = _outcome("python", data, approach, **kwargs)
        auto_outcome = _outcome("auto", data, approach, **kwargs)
        _assert_fallback_matches_python(py_outcome, auto_outcome)
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.estimator(data, measure="h", approach=approach, **kwargs).global_val()


@pytest.mark.parametrize("approach,kwargs", COUNTS_VALUE_CASES)
def test_native_entropy_counts_only_value_fallback(require_native, approach, kwargs):
    py_outcome = _counts_outcome("python", approach, kwargs)
    auto_outcome = _counts_outcome("auto", approach, kwargs)
    _assert_fallback_matches_python(py_outcome, auto_outcome)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="requires observations"),
    ):
        ENTROPY_ESTIMATOR_CLASSES[approach].from_counts(
            uniq=[0, 1], counts=[2, 1], **kwargs
        ).global_val()


@pytest.mark.parametrize("approach,kwargs", [("grassberger", {})])
def test_native_entropy_counts_only_error_fallback(require_native, approach, kwargs):
    py_outcome = _counts_outcome("python", approach, kwargs)
    auto_outcome = _counts_outcome("auto", approach, kwargs)
    assert py_outcome[0] == auto_outcome[0] == "error"
    assert auto_outcome[3] == py_outcome[3]
    assert auto_outcome[2] == "python"
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="requires observations"),
    ):
        ENTROPY_ESTIMATOR_CLASSES[approach].from_counts(
            uniq=[0, 1], counts=[2, 1], **kwargs
        ).global_val()


@pytest.mark.parametrize("approach,kwargs", ENTROPY_APPROACHES)
@pytest.mark.parametrize("base", [float("nan"), float("inf")])
def test_native_entropy_nonfinite_base_semantics(
    require_native, approach, kwargs, base
):
    expected = _python_entropy(DATA, approach, base=base, **kwargs)
    with im.backend("rust"):
        estimator = im.estimator(
            DATA, measure="h", approach=approach, base=base, **kwargs
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, equal_nan=True)


@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("miller_madow", {}),
        ("bonachela", {}),
        ("chao_wang_jost", {}),
        ("bayes", {"alpha": "jeffrey"}),
        ("ansb", {"undersampled": 10}),
    ],
)
def test_native_entropy_negative_base_error(require_native, approach, kwargs):
    with (
        im.backend("auto"),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        im.entropy(DATA, approach=approach, base=-2, **kwargs)
    with (
        im.backend("rust"),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        im.entropy(DATA, approach=approach, base=-2, **kwargs)


def test_native_entropy_runtime_error_does_not_fallback(monkeypatch):
    from tests.backends.fake_native import FakeLazyNative

    class BrokenNative(FakeLazyNative):
        CAPABILITIES = ("entropy.discrete.shrink.global",)

        def discrete_entropy_shrink_global(self, data):
            raise RuntimeError("native shrink failure")

    native = BrokenNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach="shrink")
        with pytest.raises(RuntimeError, match="native shrink failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


@pytest.mark.parametrize("approach,kwargs", ENTROPY_APPROACHES)
def test_pure_python_entropy_does_not_call_native(monkeypatch, approach, kwargs):
    class FailingNative:
        CAPABILITIES = ()

        def __getattr__(self, name):
            raise AssertionError(f"unexpected native call: {name}")

    monkeypatch.setattr(common, "load_native", lambda: FailingNative())
    expected = _python_entropy(DATA, approach, **kwargs)
    with im.backend("python"):
        estimator = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        value = estimator.global_val()
    assert value == pytest.approx(expected)
    assert estimator.backend_used == "python"


def test_ansb_global_returns_nan_when_effective_k_exceeds_n():
    prepared_var = PreparedVariable(
        discrete_variable_descriptor(array([1, 2, 1], dtype=int32))
    )
    override = _PreparedAnsbEntropy(prepared_var, 4, 10.0)
    assert math.isnan(_ansb_entropy_global(None, override, SimpleNamespace()))

    def _inferred_ansb(_wire, k_override):
        assert k_override is None
        return 0.0, (3, 4, 1, 1)

    native = SimpleNamespace(discrete_entropy_ansb_global=_inferred_ansb)
    inferred = _PreparedAnsbEntropy(prepared_var, None, 10.0)
    assert math.isnan(_ansb_entropy_global(native, inferred, SimpleNamespace()))
