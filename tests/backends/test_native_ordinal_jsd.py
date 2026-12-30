"""Native backend tests for ordinal Jensen-Shannon divergence."""

import gc
import math
import sys
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy import (
    array,
    bool_,
    complex128,
    dtype as np_dtype,
    float32,
    float64,
    frombuffer,
    full,
    int8,
    int64,
    nan,
    uint8,
    uint64,
    zeros,
)
from numpy.random import default_rng
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import ordinal_jsd as ordinal_jsd_module
from infomeasure.backends.descriptors import continuous_variable_descriptor
from infomeasure.composite_measures import jsd as jsd_module
from infomeasure.estimators.base import Estimator
from infomeasure.estimators.entropy.ordinal import OrdinalEntropyEstimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

_RNG = default_rng(20261230)
P = _RNG.normal(size=37)
Q = _RNG.normal(size=29)
R = _RNG.normal(size=23)
S = _RNG.normal(size=41)
P_TIES = array(
    [0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 0.0, 2.0, 2.0, 1.0, 0.0, 1.0] * 3,
    dtype=float64,
)
Q_TIES = array(
    [2.0, 2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 2.0, 1.0] * 3,
    dtype=float64,
)
CONSTANT_P = full(24, 3.5, dtype=float64)
CONSTANT_Q = full(21, -1.25, dtype=float64)
RAMP = np.arange(31, dtype=float64)
DESCENDING = RAMP[::-1]
SINGLE_ASCENDING = array([1.0, 2.0, 3.0], dtype=float64)
SINGLE_DESCENDING = array([3.0, 2.0, 1.0], dtype=float64)
SINGLE_LONG_ASCENDING = np.arange(17, dtype=float64)
SINGLE_LONG_DESCENDING = SINGLE_LONG_ASCENDING[::-1]
SINGLE_TIE_16 = array([0.0, 1.0, 0.0, 1.0] * 4, dtype=float64)
SINGLE_TIE_16_OTHER = array([1.0, 0.0, 1.0, 0.0] * 4, dtype=float64)
WIDE_INT_CASES = (
    (
        "int64-2^53",
        array(
            [
                2**53,
                2**53 + 1,
                2**53 + 2,
                2**53,
                2**53 + 1,
                2**53,
                2**53 + 2,
                2**53 + 1,
            ],
            dtype=int64,
        ),
    ),
    (
        "uint64-2^63",
        array(
            [
                2**63,
                2**63 + 1,
                2**63 + 2,
                2**63,
                2**63 + 1,
                2**63,
                2**63 + 2,
                2**63 + 1,
            ],
            dtype=uint64,
        ),
    ),
)
DTYPE8_VALUES = [1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0]
DTYPE_CASES = (
    ("float64", array(DTYPE8_VALUES, dtype=float64)),
    ("float32", array(DTYPE8_VALUES, dtype=float32)),
    ("int8", array([-2, -2, 0, -2, 0, 0, -2, 0], dtype=int8)),
    ("uint8", array([0, 0, 255, 0, 255, 255, 0, 255], dtype=uint8)),
    ("bool", array([True, True, False, True, False, False, True, False], dtype=bool_)),
)
DTYPE_IDS = tuple(name for name, _ in DTYPE_CASES)
FOREIGN_FLOAT64 = np_dtype(">f8" if sys.byteorder == "little" else "<f8")
NON_CONTIGUOUS_2D = zeros((4, 2), dtype=float64)[:, ::2]
SOFT_DTYPE_CASES = (
    array(["a", "b", "a", "b", "a", "b"], dtype="<U1"),
    array(["a", "b", "a", "b", "a", "b"], dtype=object),
    array([1 + 0j, 2 + 0j, 1 + 0j, 2 + 0j], dtype=complex128),
)
SOFT_DTYPE_IDS = ("string", "object", "complex")
PARITY_PARAMETERS = (
    (1, 1, False),
    (1, 1, True),
    (2, 1, False),
    (2, 1, True),
    (3, 1, False),
    (3, 1, True),
    (4, 1, False),
    (4, 1, True),
    (5, 1, False),
    (5, 1, True),
    (16, 1, False),
    (16, 1, True),
    (17, 1, True),
    (20, 1, True),
)
DATASET_CASES = (
    (P, Q),
    (P, Q, R),
    (P, Q, R, S),
    (R, Q),
    (P_TIES, Q_TIES),
    (CONSTANT_P, CONSTANT_Q),
    (RAMP, DESCENDING),
)
DATASET_IDS = (
    "pair-unequal",
    "triple-unequal",
    "quadruple-unequal",
    "pair-short-first",
    "tie-heavy",
    "constant",
    "ramp-descending",
)
PARAMS_IDS = tuple(
    f"order{order}-step{step}-stable{stable}"
    for order, step, stable in PARITY_PARAMETERS
)
UNSUPPORTED_BASES = (0, 1, -2, float("nan"), float("inf"))
SUPPORTED_BASES = ("e", 2, 10, 3, 2.5)


class NativeCallSpy:
    """Recording proxy around the real native extension module."""

    def __init__(self, native):
        self._native = native
        self.calls = []
        self.arguments = []

    def __getattr__(self, name):
        attribute = getattr(self._native, name)
        if not callable(attribute):
            return attribute

        def recorded(*args, **kwargs):
            self.calls.append(name)
            self.arguments.append((name, args, kwargs))
            return attribute(*args, **kwargs)

        return recorded

    def reset(self):
        self.calls.clear()
        self.arguments.clear()


class _BrokenOrdinalJsdNative(FakeLazyNative):
    def ordinal_jsd_global(self, groups, order, step_size, stable):
        self.jsd_ordinal_global_calls += 1
        raise RuntimeError("ordinal jsd native runtime failure")


class _MissingCapabilityNative(FakeLazyNative):
    CAPABILITIES = tuple(
        capability
        for capability in FakeLazyNative.CAPABILITIES
        if capability != "jsd.ordinal.global"
    )


@pytest.fixture
def fake_native(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    return native


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


@pytest.fixture
def captured_ordinal_estimators(monkeypatch):
    instances = []
    original_init = OrdinalEntropyEstimator.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(OrdinalEntropyEstimator, "__init__", recording_init)
    return instances


def _python_jsd(*data, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.jsd(*data, approach="ordinal", **kwargs)


def _outcome(backend, *data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend(backend):
                value = im.jsd(*data, approach="ordinal", **kwargs)
        except Exception as error:
            return ("error", type(error), str(error))
    return ("ok", value)


def _assert_same_outcome(expected, actual):
    assert actual[0] == expected[0]
    if expected[0] == "ok":
        assert_allclose(actual[1], expected[1], equal_nan=True)
    else:
        assert actual[1] is expected[1]
        assert actual[2] == expected[2]


def _warning_messages(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]


def _group_wires(*arrays):
    return tuple(continuous_variable_descriptor(value).wire for value in arrays)


def _assert_no_other_native_calls(fake_native):
    assert fake_native.ordinal_global_calls == 0
    assert fake_native.global_calls == 0
    assert fake_native.local_calls == 0


def _assert_no_ordinal_jsd_calls(fake_native):
    assert fake_native.jsd_ordinal_global_calls == 0
    _assert_no_other_native_calls(fake_native)


# --- Fake native parity and all-or-nothing preparation ---------------------


@pytest.mark.parametrize("data", DATASET_CASES, ids=DATASET_IDS)
@pytest.mark.parametrize("order,step_size,stable", PARITY_PARAMETERS, ids=PARAMS_IDS)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_fake_native_ordinal_jsd_parity_single_call(
    fake_native,
    selected_backend,
    data,
    order,
    step_size,
    stable,
):
    expected = _python_jsd(
        *data,
        embedding_dim=order,
        step_size=step_size,
        stable=stable,
    )
    fake_native.reset_calls()

    with im.backend(selected_backend):
        value = im.jsd(
            *data,
            approach="ordinal",
            embedding_dim=order,
            step_size=step_size,
            stable=stable,
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_ordinal_global_calls == 1
    assert fake_native.ordinal_jsd_args == (order, step_size, stable)
    _assert_no_other_native_calls(fake_native)


@pytest.mark.parametrize(
    "order,step_size,stable",
    [
        (2, 2, False),
        (2, 2, True),
        (3, 2, False),
        (3, 2, True),
        (4, 3, True),
        (5, 2, False),
        (5, 2, True),
        (5, 3, True),
    ],
)
def test_fake_native_ordinal_jsd_step_sizes(fake_native, order, step_size, stable):
    expected = _python_jsd(
        P, Q, R, embedding_dim=order, step_size=step_size, stable=stable
    )
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(
            P,
            Q,
            R,
            approach="ordinal",
            embedding_dim=order,
            step_size=step_size,
            stable=stable,
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_ordinal_global_calls == 1
    assert fake_native.ordinal_jsd_args == (order, step_size, stable)


@pytest.mark.parametrize("approach", ["ordinal", "symbolic", "permutation"])
def test_fake_native_ordinal_jsd_approach_aliases(fake_native, approach):
    expected = _python_jsd(P, Q, embedding_dim=3, stable=True)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(P, Q, approach=approach, embedding_dim=3, stable=True, base=2)

    assert_allclose(value, expected / math.log(2), rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_ordinal_global_calls == 1


def test_fake_native_ordinal_jsd_python_compatible_mixture_not_compact_keys(
    fake_native,
):
    p = array([1.0, 2.0, 1.0, 2.0], dtype=float64)
    q = array([3.0, 1.0, 2.0, 3.0], dtype=float64)
    expected = _python_jsd(p, q, embedding_dim=2, stable=True)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(p, q, approach="ordinal", embedding_dim=2, stable=True)

    assert expected == pytest.approx(0.0)
    assert value == pytest.approx(expected)
    assert fake_native.jsd_ordinal_global_calls == 1


@pytest.mark.parametrize("base", SUPPORTED_BASES)
def test_fake_native_ordinal_jsd_base_scaling(fake_native, base):
    expected = _python_jsd(
        P, Q, R, embedding_dim=3, step_size=2, stable=True, base=base
    )
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(
            P,
            Q,
            R,
            approach="ordinal",
            embedding_dim=3,
            step_size=2,
            stable=True,
            base=base,
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_ordinal_global_calls == 1


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_fake_native_ordinal_jsd_one_dataset_returns_zero(
    fake_native, selected_backend
):
    fake_native.reset_calls()

    with im.backend(selected_backend):
        value = im.jsd(P, approach="ordinal", embedding_dim=3, stable=True, base=2)

    assert value == 0.0
    assert fake_native.jsd_ordinal_global_calls == 1


@pytest.mark.parametrize(
    "bad_value",
    [nan, float("inf"), float("-inf")],
    ids=("nan", "pos-inf", "neg-inf"),
)
def test_python_ordinal_jsd_still_handles_non_finite(bad_value):
    data = P.copy()
    data[4] = bad_value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value = _python_jsd(data, Q, embedding_dim=3, stable=True)
    assert isinstance(value, (float, np.floating))
    assert math.isfinite(float(value))


# --- Validation order, input shape and constructor errors ------------------


@pytest.mark.parametrize("approach", ["ordinal", "symbolic", "permutation"])
@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
def test_zero_datasets_raise_before_prepare_and_native_load(
    monkeypatch, approach, selected_backend
):
    monkeypatch.setattr(
        jsd_module,
        "prepare_ordinal_jsd",
        lambda *args, **kwargs: pytest.fail("zero inputs must not prepare"),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("zero inputs must not load native"),
    )
    with (
        im.backend(selected_backend),
        pytest.raises(
            ValueError,
            match="Jensen-Shannon divergence requires at least one dataset",
        ),
    ):
        im.jsd(approach=approach, embedding_dim=2)


@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "data",
    [
        np.zeros((2, 2), dtype=float64),
        np.zeros((2, 2, 2), dtype=float64),
        NON_CONTIGUOUS_2D,
    ],
    ids=("2d", "3d", "non-contiguous-2d"),
)
def test_2d_3d_dataset_errors_precede_native_load(monkeypatch, selected_backend, data):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("constructor errors must not load native"),
    )
    with (
        im.backend(selected_backend),
        pytest.raises(TypeError, match="must be a 1D array"),
    ):
        im.jsd(data, data, approach="ordinal", embedding_dim=2)


@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "data",
    [
        ((P, Q),),
        (P, (Q, R)),
        ([[1.0, 2.0], [3.0]],),
    ],
    ids=("tuple-dataset", "second-tuple", "ragged-list"),
)
def test_top_level_array_like_check_and_ragged_errors(
    monkeypatch, selected_backend, data
):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("top-level errors must not load native"),
    )
    expected = _outcome("python", *data, embedding_dim=2)
    actual = _outcome(selected_backend, *data, embedding_dim=2)
    _assert_same_outcome(expected, actual)


@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"embedding_dim": 2, "weights": [1, 1]}, "unexpected keyword"),
        ({"embedding_dim": 2, "normalize": True}, "unexpected keyword"),
        ({"embedding_dim": 2, "unknown": 1}, "unexpected keyword"),
        ({"embedding_dim": 0}, "embedding_dim must be a positive integer"),
        ({"embedding_dim": -1}, "non-negative integer"),
        ({"embedding_dim": 2.0}, "non-negative integer"),
        ({"embedding_dim": 2, "step_size": 0}, "step_size must be a positive"),
        ({"embedding_dim": 2, "step_size": 1.0}, "step_size must be a positive"),
        ({"embedding_dim": 50, "step_size": 1}, "too large"),
        ({"embedding_dim": 2, "step_size": 40}, "too large"),
    ],
    ids=(
        "weights",
        "normalize",
        "unknown",
        "order-zero",
        "order-negative",
        "order-float",
        "step-zero",
        "step-float",
        "order-too-large",
        "step-too-large",
    ),
)
def test_constructor_and_parameter_errors_match_without_native_load(
    fake_native, selected_backend, kwargs, message
):
    with (
        im.backend("python"),
        pytest.raises((TypeError, ValueError)) as python_error,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(P, Q, approach="ordinal", **kwargs)
    fake_native.reset_calls()
    with (
        im.backend(selected_backend),
        pytest.raises((TypeError, ValueError)) as native_error,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(P, Q, approach="ordinal", **kwargs)
    assert type(native_error.value) is type(python_error.value)
    assert str(native_error.value) == str(python_error.value)
    assert message in str(native_error.value)
    _assert_no_ordinal_jsd_calls(fake_native)


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_one_dataset_preserves_validation_errors(selected_backend):
    with (
        im.backend(selected_backend),
        pytest.raises(ValueError, match="embedding_dim must be a positive"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(P, approach="ordinal", embedding_dim=0)
    with (
        im.backend(selected_backend),
        pytest.raises((ValueError, UnsupportedBackendOperationError), match="positive"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(P, approach="ordinal", embedding_dim=2, base=-2)


def test_python_backend_short_circuits_without_prepare_or_native_load(monkeypatch):
    expected = _python_jsd(P, Q, embedding_dim=3, stable=True, base=2)
    monkeypatch.setattr(
        jsd_module,
        "prepare_ordinal_jsd",
        lambda *args, **kwargs: pytest.fail(
            "Python backend ordinal JSD must not prepare native"
        ),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("Python backend ordinal JSD must not load native"),
    )
    with im.backend("python"):
        value = im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True, base=2)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)


# --- Stable and order policy gates -----------------------------------------


@pytest.mark.parametrize(
    "data,kwargs,message",
    [
        (
            (np.arange(37, dtype=float64), np.arange(29, dtype=float64)),
            {"embedding_dim": 21, "stable": True},
            "embedding_dim <= 20",
        ),
        (
            (P, Q),
            {"embedding_dim": 17, "stable": False},
            "stable=True",
        ),
        (
            (P, Q),
            {"embedding_dim": 20, "stable": False},
            "stable=True",
        ),
        (
            (SINGLE_LONG_ASCENDING, SINGLE_LONG_DESCENDING),
            {"embedding_dim": 17, "stable": True},
            "single-window",
        ),
        (
            (SINGLE_LONG_ASCENDING, SINGLE_LONG_DESCENDING),
            {"embedding_dim": 17, "stable": False},
            "stable=True",
        ),
        (
            (np.arange(17, dtype=float64), np.arange(16, -1, -1, dtype=float64)),
            {"embedding_dim": 2, "step_size": 16, "stable": True},
            "single-window",
        ),
        (
            (P, np.arange(17, dtype=float64)),
            {"embedding_dim": 17, "stable": True},
            "single-window",
        ),
    ],
    ids=(
        "order-21",
        "order-17-unstable",
        "order-20-unstable",
        "single-window-17",
        "single-window-17-unstable",
        "single-window-step-16",
        "mixed-single-window-17",
    ),
)
def test_policy_gate_auto_falls_back_once_and_rust_unsupported(
    fake_native, caplog, data, kwargs, message
):
    expected = _outcome("python", *data, **kwargs)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        actual = _outcome("auto", *data, **kwargs)
    _assert_same_outcome(expected, actual)
    _assert_no_ordinal_jsd_calls(fake_native)
    messages = _warning_messages(caplog)
    fallback = [item for item in messages if "using the Python backend instead" in item]
    assert len(fallback) == 1
    assert message in fallback[0]

    caplog.clear()
    fake_native.reset_calls()
    with caplog.at_level("WARNING"):
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError, match=message),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                im.jsd(*data, approach="ordinal", **kwargs)
    _assert_no_ordinal_jsd_calls(fake_native)
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


def test_policy_helper_covers_boundary_decisions():
    assert ordinal_jsd_module._policy_rejection(21, 1, True, 30) is not None
    assert ordinal_jsd_module._policy_rejection(17, 1, False, 30) is not None
    assert ordinal_jsd_module._policy_rejection(17, 1, True, 17) is not None
    assert ordinal_jsd_module._policy_rejection(2, 16, True, 17) is not None
    assert ordinal_jsd_module._policy_rejection(17, 1, True, 30) is None
    assert ordinal_jsd_module._policy_rejection(20, 1, True, 21) is None
    assert ordinal_jsd_module._policy_rejection(16, 1, False, 16) is None
    assert ordinal_jsd_module._policy_rejection(1, 1, False, 30) is None


def test_multiple_soft_policy_rejections_warn_only_once(fake_native, caplog):
    data = (SINGLE_LONG_ASCENDING, SINGLE_LONG_DESCENDING)
    expected = _python_jsd(*data, embedding_dim=17, stable=True)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(*data, approach="ordinal", embedding_dim=17, stable=True)
    assert_allclose(value, expected)
    _assert_no_ordinal_jsd_calls(fake_native)
    fallback = [
        item
        for item in _warning_messages(caplog)
        if "using the Python backend instead" in item
    ]
    assert len(fallback) == 1


# --- Descriptor policy, bases, missing extension and capability ------------


@pytest.mark.parametrize("bad_value", SOFT_DTYPE_CASES, ids=SOFT_DTYPE_IDS)
def test_soft_dtype_auto_falls_back_with_one_warning_and_rust_raises(
    fake_native, caplog, bad_value
):
    expected = _outcome("python", bad_value, bad_value.copy(), embedding_dim=2)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        actual = _outcome("auto", bad_value, bad_value.copy(), embedding_dim=2)
    _assert_same_outcome(expected, actual)
    _assert_no_ordinal_jsd_calls(fake_native)
    fallback = [
        item
        for item in _warning_messages(caplog)
        if "using the Python backend instead" in item
    ]
    assert len(fallback) == 1
    assert "does not support dtype" in fallback[0]

    caplog.clear()
    fake_native.reset_calls()
    with caplog.at_level("WARNING"):
        with (
            im.backend("rust"),
            pytest.raises(
                UnsupportedBackendOperationError, match="does not support dtype"
            ),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                im.jsd(bad_value, bad_value.copy(), approach="ordinal", embedding_dim=2)
    _assert_no_ordinal_jsd_calls(fake_native)
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


@pytest.mark.parametrize(
    "case",
    [
        ("foreign-endian", lambda: array([1.0, 2.0, 1.0, 2.0], dtype=FOREIGN_FLOAT64)),
        (
            "unaligned",
            lambda: frombuffer(
                bytearray(65),
                dtype=float64,
                offset=1,
                count=4,
            ),
        ),
    ],
    ids=("foreign-endian", "unaligned"),
)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_hard_descriptor_rejections_raise_without_fallback(
    fake_native, caplog, selected_backend, case
):
    _, builder = case
    bad = builder()
    if bad.dtype == float64:
        bad[:] = [1.0, 2.0, 1.0, 2.0]
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        with (
            im.backend(selected_backend),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.jsd(P, bad, approach="ordinal", embedding_dim=2)
    _assert_no_ordinal_jsd_calls(fake_native)
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


@pytest.mark.parametrize(
    "soft_first", [True, False], ids=("soft-then-hard", "hard-then-soft")
)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_hard_descriptor_rejection_precedes_soft_even_in_other_dataset(
    fake_native, caplog, selected_backend, soft_first
):
    soft = array(["a", "b", "a", "b", "a", "b"], dtype="<U1")
    hard = array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0], dtype=FOREIGN_FLOAT64)
    data = (soft, hard) if soft_first else (hard, soft)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        with (
            im.backend(selected_backend),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.jsd(*data, approach="ordinal", embedding_dim=2)
    _assert_no_ordinal_jsd_calls(fake_native)
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


@pytest.mark.parametrize(
    "data",
    [
        (P, SOFT_DTYPE_CASES[0], Q),
        (P, P, SOFT_DTYPE_CASES[1]),
    ],
    ids=("middle-soft", "last-soft"),
)
def test_later_descriptor_rejection_falls_back_whole_composite(
    fake_native, caplog, data
):
    expected = _outcome("python", *data, embedding_dim=2)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        actual = _outcome("auto", *data, embedding_dim=2)
    _assert_same_outcome(expected, actual)
    _assert_no_ordinal_jsd_calls(fake_native)
    messages = _warning_messages(caplog)
    assert sum("using the Python backend instead" in item for item in messages) == 1


@pytest.mark.parametrize("base", UNSUPPORTED_BASES)
def test_unsupported_base_auto_falls_back_without_native_load(
    monkeypatch, caplog, base
):
    expected = _outcome("python", P, Q, embedding_dim=2, base=base)
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("unsupported base must not load native"),
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        actual = _outcome("auto", P, Q, embedding_dim=2, base=base)
    _assert_same_outcome(expected, actual)
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


@pytest.mark.parametrize("base", UNSUPPORTED_BASES)
def test_unsupported_base_rust_raises_without_native_load(monkeypatch, caplog, base):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("unsupported base must not load native"),
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError, match="positive base"),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                im.jsd(P, Q, approach="ordinal", embedding_dim=2, base=base)
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


def test_missing_native_extension_auto_fallback_and_rust_error(monkeypatch, caplog):
    expected = _python_jsd(P, Q, embedding_dim=3, stable=True)
    monkeypatch.setattr(common, "load_native", lambda: None)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected)
    assert _warning_messages(caplog) == []
    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert _warning_messages(caplog) == []


def test_missing_capability_auto_fallback_and_rust_error(monkeypatch, caplog):
    native = _MissingCapabilityNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected = _python_jsd(P, Q, embedding_dim=3, stable=True)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected)
    assert native.jsd_ordinal_global_calls == 0
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )
    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert native.jsd_ordinal_global_calls == 0
    assert not any(
        "using the Python backend instead" in item for item in _warning_messages(caplog)
    )


# --- Warnings, fallback reuse and runtime errors ---------------------------


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_order_one_warning_once_per_estimator_without_fallback_warning(
    fake_native, caplog, selected_backend, count
):
    data = tuple(P[:8] for _ in range(count))
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend(selected_backend):
        value = im.jsd(*data, approach="ordinal", embedding_dim=1)
    assert value == 0.0
    messages = _warning_messages(caplog)
    assert (
        sum(
            "Ordinal entropy is always 0 for embedding_dim=1" in item
            for item in messages
        )
        == count
    )
    assert not any("using the Python backend instead" in item for item in messages)
    assert fake_native.jsd_ordinal_global_calls == 1


def test_order_one_soft_fallback_has_single_descriptor_warning(fake_native, caplog):
    data = (
        array(["a", "b", "a", "b", "a", "b"], dtype="<U1"),
        array(["b", "a", "b", "a", "b", "a"], dtype="<U1"),
    )
    expected = _python_jsd(*data, embedding_dim=1)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(*data, approach="ordinal", embedding_dim=1)
    assert_allclose(value, expected)
    _assert_no_ordinal_jsd_calls(fake_native)
    messages = _warning_messages(caplog)
    assert sum(
        "Ordinal entropy is always 0 for embedding_dim=1" in item for item in messages
    ) == len(data)
    assert sum("using the Python backend instead" in item for item in messages) == 1


def test_soft_fallback_warns_once_and_reuses_constructed_estimators(
    fake_native,
    captured_ordinal_estimators,
    caplog,
    monkeypatch,
):
    expected = _python_jsd(P, Q, R, embedding_dim=17, stable=False)
    captured_ordinal_estimators.clear()
    simple_calls = []
    original_simple = OrdinalEntropyEstimator._simple_entropy

    def counting_simple(self):
        simple_calls.append(self)
        return original_simple(self)

    monkeypatch.setattr(OrdinalEntropyEstimator, "_simple_entropy", counting_simple)
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(P, Q, R, approach="ordinal", embedding_dim=17, stable=False)
    assert_allclose(value, expected)
    assert len(captured_ordinal_estimators) == 3
    assert len(simple_calls) == 3
    assert all(
        estimator.backend_used == "python" for estimator in captured_ordinal_estimators
    )
    _assert_no_ordinal_jsd_calls(fake_native)
    fallback = [
        item
        for item in _warning_messages(caplog)
        if "using the Python backend instead" in item
    ]
    assert len(fallback) == 1


def test_python_selection_reuses_constructed_estimators_without_native(
    monkeypatch, captured_ordinal_estimators
):
    expected = _python_jsd(P, Q, embedding_dim=3, stable=True)
    captured_ordinal_estimators.clear()
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("Python selection must not load native"),
    )
    with im.backend("python"):
        value = im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected)
    assert len(captured_ordinal_estimators) == 2
    assert all(
        estimator.backend_used == "python" for estimator in captured_ordinal_estimators
    )


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_native_runtime_error_propagates_without_retry_or_fallback(
    monkeypatch, caplog, selected_backend
):
    native = _BrokenOrdinalJsdNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native runtime error must not fall back"),
    )
    monkeypatch.setattr(
        OrdinalEntropyEstimator,
        "_simple_entropy",
        lambda self: pytest.fail("native runtime error must not calculate in Python"),
    )
    caplog.clear()
    with (
        caplog.at_level("WARNING"),
        im.backend(selected_backend),
        pytest.raises(RuntimeError, match="ordinal jsd native runtime failure"),
    ):
        im.jsd(P, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert native.jsd_ordinal_global_calls == 1
    assert _warning_messages(caplog) == []


# --- Direct preparation, retention and metadata-only guards ----------------


def test_prepare_ordinal_jsd_direct_validation_paths(monkeypatch):
    estimator = OrdinalEntropyEstimator(P, embedding_dim=2)
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("direct validation errors must not load native"),
    )
    with (
        im.backend("auto"),
        pytest.raises(ValueError, match="requires at least one dataset"),
    ):
        ordinal_jsd_module.prepare_ordinal_jsd((), selected_backend="auto")
    with im.backend("auto"), pytest.raises(TypeError, match="OrdinalEntropyEstimator"):
        ordinal_jsd_module.prepare_ordinal_jsd(
            (SimpleNamespace(base="e"),), selected_backend="auto"
        )
    with im.backend("auto"), pytest.raises(TypeError, match="homogeneous"):
        ordinal_jsd_module.prepare_ordinal_jsd(
            (estimator, OrdinalEntropyEstimator(Q, embedding_dim=3)),
            selected_backend="auto",
        )
    with im.backend("auto"), pytest.raises(ValueError, match="Invalid backend"):
        ordinal_jsd_module.prepare_ordinal_jsd((estimator,), selected_backend="invalid")
    assert (
        ordinal_jsd_module.prepare_ordinal_jsd((estimator,), selected_backend="python")
        is None
    )

    cross = OrdinalEntropyEstimator(P, Q, embedding_dim=2)
    assert (
        ordinal_jsd_module.prepare_ordinal_jsd((cross,), selected_backend="auto")
        is None
    )
    with pytest.raises(UnsupportedBackendOperationError, match="single-input"):
        ordinal_jsd_module.prepare_ordinal_jsd((cross,), selected_backend="rust")

    joint = OrdinalEntropyEstimator((P, P.copy()), embedding_dim=2)
    assert (
        ordinal_jsd_module.prepare_ordinal_jsd((joint,), selected_backend="auto")
        is None
    )
    with pytest.raises(UnsupportedBackendOperationError, match="single-input"):
        ordinal_jsd_module.prepare_ordinal_jsd((joint,), selected_backend="rust")

    no_raw = OrdinalEntropyEstimator(P, embedding_dim=2)
    monkeypatch.setattr(no_raw, "_native_raw_inputs", lambda: None)
    assert (
        ordinal_jsd_module.prepare_ordinal_jsd((no_raw,), selected_backend="auto")
        is None
    )
    short = OrdinalEntropyEstimator(P, embedding_dim=2)
    monkeypatch.setattr(short, "_native_raw_inputs", lambda: (array([1.0]),))
    with pytest.raises(ValueError, match="too large"):
        ordinal_jsd_module.prepare_ordinal_jsd((short,), selected_backend="auto")
    non_array = OrdinalEntropyEstimator(P, embedding_dim=2)
    monkeypatch.setattr(non_array, "_native_raw_inputs", lambda: (P.tolist(),))
    with pytest.raises(TypeError, match="must be a 1D array"):
        ordinal_jsd_module.prepare_ordinal_jsd((non_array,), selected_backend="auto")


def test_prepared_ordinal_jsd_zero_scale_preserves_nonfinite():
    class ScaledNative:
        def ordinal_jsd_global(self, wires, order, step_size, stable):
            return float("nan")

    prepared = ordinal_jsd_module.PreparedOrdinalJSD(
        method="ordinal_jsd_global",
        variables=(),
        native=ScaledNative(),
        scale=0.0,
        order=2,
        step_size=1,
        stable=True,
    )
    assert math.isnan(prepared.execute())


def test_prepared_ordinal_jsd_retains_owner_arrays_after_drop(fake_native):
    p = P.copy()
    q = Q.copy()
    expected = _python_jsd(p, q, embedding_dim=3, stable=True)
    p_ref = weakref.ref(p)
    q_ref = weakref.ref(q)
    estimators = (
        OrdinalEntropyEstimator(p, embedding_dim=3, stable=True),
        OrdinalEntropyEstimator(q, embedding_dim=3, stable=True),
    )
    prepared = ordinal_jsd_module.prepare_ordinal_jsd(
        estimators, selected_backend="auto"
    )
    assert prepared is not None
    assert prepared.variables[0].group.arrays[0].owner is p
    assert prepared.variables[1].group.arrays[0].owner is q
    assert prepared.wires == tuple(variable.wire for variable in prepared.variables)

    del estimators, p, q
    gc.collect()
    assert p_ref() is not None
    assert q_ref() is not None
    assert_allclose(prepared.execute(), expected)

    del prepared
    gc.collect()
    assert p_ref() is None
    assert q_ref() is None


def test_ordinal_jsd_adapter_source_avoids_python_data_scans():
    source = Path(ordinal_jsd_module.__file__).read_text()
    for token in (
        ".unique(",
        ".dist_dict",
        ".symbolize_series",
        "symbolize_series(",
        "np.argsort",
        ".argsort(",
        "apply_along_axis",
        "reduce_joint_space",
        "global_val(",
        "ascontiguousarray",
        "np.copy",
        "np.unique",
        "DiscreteData",
    ):
        assert token not in source


def test_fake_native_ordinal_jsd_native_path_avoids_python_prep_and_metadata(
    fake_native, prep_guard, monkeypatch
):
    expected = _python_jsd(P[::2], Q[::-1], embedding_dim=4, stable=True)
    guard = prep_guard()

    def fail(name):
        def wrapped(*args, **kwargs):
            raise AssertionError(f"unexpected Python preparation call: {name}")

        return wrapped

    monkeypatch.setattr(Estimator, "global_val", fail("Estimator.global_val"))
    for name in (
        "_simple_entropy",
        "_joint_entropy",
        "_ensure_metadata",
        "_estimate_probabilities",
    ):
        monkeypatch.setattr(OrdinalEntropyEstimator, name, fail(f"Ordinal.{name}"))
    monkeypatch.setattr(
        OrdinalEntropyEstimator,
        "dist_dict",
        property(fail("Ordinal.dist_dict")),
    )
    monkeypatch.setattr(
        OrdinalEntropyEstimator,
        "patterns",
        property(fail("Ordinal.patterns")),
    )
    fake_native.reset_calls()
    with im.backend("auto"):
        value = im.jsd(
            P[::2],
            Q[::-1],
            approach="ordinal",
            embedding_dim=4,
            stable=True,
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_ordinal_global_calls == 1
    assert guard.calls == []


# --- Direct real native ABI, parity, dtypes, bases and errors --------------


def test_real_native_ordinal_jsd_capability_and_direct_abi(native_spy):
    capabilities = set(native_spy._native.CAPABILITIES)
    assert "jsd.ordinal.global" in capabilities
    assert callable(getattr(native_spy._native, "ordinal_jsd_global"))
    expected = _python_jsd(P, Q, embedding_dim=3, stable=True)
    value = native_spy._native.ordinal_jsd_global(_group_wires(P, Q), 3, 1, True)
    assert_allclose(value, expected, rtol=1e-10, atol=1e-12)
    assert native_spy._native.ordinal_jsd_global(_group_wires(P), 3, 1, True) == 0.0


@pytest.mark.parametrize("order,step_size,stable", PARITY_PARAMETERS, ids=PARAMS_IDS)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_real_native_ordinal_jsd_order_and_stability_parity(
    native_spy, selected_backend, order, step_size, stable
):
    expected = _python_jsd(
        P, Q, embedding_dim=order, step_size=step_size, stable=stable
    )
    native_spy.reset()
    with im.backend(selected_backend):
        value = im.jsd(
            P,
            Q,
            approach="ordinal",
            embedding_dim=order,
            step_size=step_size,
            stable=stable,
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]
    assert native_spy.arguments[0][1][1:] == (order, step_size, stable)


@pytest.mark.parametrize("data", DATASET_CASES, ids=DATASET_IDS)
def test_real_native_ordinal_jsd_dataset_shapes_parity(native_spy, data):
    expected = _python_jsd(*data, embedding_dim=3, stable=True)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(*data, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize(
    "data",
    [
        (P_TIES, Q_TIES),
        (CONSTANT_P, CONSTANT_Q),
        (RAMP, DESCENDING),
    ],
    ids=("tie-heavy", "constant", "ramp-descending"),
)
@pytest.mark.parametrize(
    "order,step_size,stable",
    [
        (2, 1, False),
        (2, 1, True),
        (3, 1, False),
        (3, 1, True),
        (4, 2, False),
        (5, 1, False),
        (5, 1, True),
        (16, 1, False),
        (16, 1, True),
        (17, 1, True),
        (20, 1, True),
    ],
)
def test_real_native_ordinal_jsd_tie_paths_parity(
    native_spy, data, order, step_size, stable
):
    expected = _python_jsd(
        *data, embedding_dim=order, step_size=step_size, stable=stable
    )
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(
            *data,
            approach="ordinal",
            embedding_dim=order,
            step_size=step_size,
            stable=stable,
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize("stable", [False, True])
def test_real_native_ordinal_jsd_single_window_sixteen_parity(native_spy, stable):
    expected = _python_jsd(
        SINGLE_TIE_16, SINGLE_TIE_16_OTHER, embedding_dim=16, stable=stable
    )
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(
            SINGLE_TIE_16,
            SINGLE_TIE_16_OTHER,
            approach="ordinal",
            embedding_dim=16,
            stable=stable,
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


def test_real_native_ordinal_jsd_disjoint_single_window_is_ln_two(native_spy):
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(
            SINGLE_ASCENDING,
            SINGLE_DESCENDING,
            approach="ordinal",
            embedding_dim=3,
            stable=True,
        )
    assert value == pytest.approx(math.log(2))
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize(
    "order,step_size,stable",
    [
        (2, 2, False),
        (2, 2, True),
        (3, 2, False),
        (3, 2, True),
        (4, 3, True),
        (5, 2, False),
        (5, 2, True),
        (5, 3, True),
    ],
)
def test_real_native_ordinal_jsd_step_parity(native_spy, order, step_size, stable):
    expected = _python_jsd(
        P, Q, R, embedding_dim=order, step_size=step_size, stable=stable
    )
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(
            P,
            Q,
            R,
            approach="ordinal",
            embedding_dim=order,
            step_size=step_size,
            stable=stable,
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize(
    "data",
    [(SINGLE_ASCENDING, SINGLE_DESCENDING), (SINGLE_ASCENDING, P[:8])],
    ids=("disjoint", "mixed-length"),
)
@pytest.mark.parametrize("stable", [False, True])
def test_real_native_ordinal_jsd_small_single_window_parity(native_spy, data, stable):
    expected = _python_jsd(*data, embedding_dim=3, stable=stable)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(*data, approach="ordinal", embedding_dim=3, stable=stable)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize("dtype,values", DTYPE_CASES, ids=DTYPE_IDS)
def test_real_native_ordinal_jsd_dtype_parity(native_spy, dtype, values):
    data = array(values, dtype=values.dtype)
    other = array(values[::-1], dtype=values.dtype)
    expected = _python_jsd(data, other, embedding_dim=3, stable=True)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(data, other, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize("case", WIDE_INT_CASES, ids=("int64", "uint64"))
def test_real_native_ordinal_jsd_wide_integer_parity(native_spy, case):
    _, data = case
    other = data[::-1]
    expected = _python_jsd(data, other, embedding_dim=3, stable=True)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(data, other, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize(
    "data",
    [P[::2], Q[::-1], P[1:][::-2]],
    ids=("stride-step2", "reversed", "reversed-step2"),
)
def test_real_native_ordinal_jsd_strided_views_parity(native_spy, data):
    expected = _python_jsd(data, Q, embedding_dim=3, stable=True)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(data, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


def test_real_native_ordinal_jsd_list_input_parity(native_spy):
    p = [1.0, 3.0, 2.0, 4.0, 1.0, 2.0, 3.0, 2.0]
    q = [2.0, 1.0, 4.0, 2.0, 3.0, 1.0, 2.0, 4.0]
    expected = _python_jsd(p, q, embedding_dim=3, stable=True)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(p, q, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize("base", SUPPORTED_BASES)
def test_real_native_ordinal_jsd_base_scaling_parity(native_spy, base):
    expected = _python_jsd(P, Q, R, embedding_dim=3, stable=True, base=base)
    native_spy.reset()
    with im.backend("auto"):
        value = im.jsd(
            P,
            Q,
            R,
            approach="ordinal",
            embedding_dim=3,
            stable=True,
            base=base,
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-11)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_real_native_ordinal_jsd_one_dataset_returns_zero(native_spy, selected_backend):
    native_spy.reset()
    with im.backend(selected_backend):
        value = im.jsd(P, approach="ordinal", embedding_dim=3, stable=True, base=2)
    assert value == 0.0
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "bad_value",
    [nan, float("inf"), float("-inf")],
    ids=("nan", "pos-inf", "neg-inf"),
)
def test_real_native_ordinal_jsd_non_finite_rejected(
    native_spy, selected_backend, bad_value
):
    bad = P.copy()
    bad[3] = bad_value
    native_spy.reset()
    with (
        im.backend(selected_backend),
        pytest.raises(
            ValueError,
            match="Native ordinal Jensen-Shannon divergence does not support non-finite",
        ),
    ):
        im.jsd(bad, Q, approach="ordinal", embedding_dim=3, stable=True)
    assert native_spy.calls == ["ordinal_jsd_global"]


@pytest.mark.parametrize(
    "data,kwargs,message",
    [
        ((P, Q), {"embedding_dim": 17, "stable": False}, "stable=True"),
        (
            (SINGLE_LONG_ASCENDING, SINGLE_LONG_DESCENDING),
            {"embedding_dim": 17, "stable": True},
            "single-window",
        ),
        ((P, Q), {"embedding_dim": 21, "stable": True}, "embedding_dim <= 20"),
    ],
    ids=("unstable-17", "single-window-17", "order-21"),
)
def test_real_native_ordinal_jsd_policy_gate_skips_native_calls(
    native_spy, caplog, data, kwargs, message
):
    expected = _outcome("python", *data, **kwargs)
    native_spy.reset()
    caplog.clear()
    with caplog.at_level("WARNING"):
        actual = _outcome("auto", *data, **kwargs)
    _assert_same_outcome(expected, actual)
    assert native_spy.calls == []
    fallback = [
        item
        for item in _warning_messages(caplog)
        if "using the Python backend instead" in item
    ]
    assert len(fallback) == 1
    assert message in fallback[0]


@pytest.mark.parametrize(
    "order,step_size,stable,data,message",
    [
        (0, 1, True, P, "embedding_dim must be a positive"),
        (2, 0, True, P, "step_size must be a positive"),
        (21, 1, True, P, "Jensen-Shannon divergence supports embedding_dim at most 20"),
        (17, 1, False, P, "stable=True"),
        (2, 16, True, np.arange(17, dtype=float64), "single-window"),
    ],
    ids=("order-zero", "step-zero", "order-limit", "unstable", "single-window"),
)
def test_direct_ordinal_jsd_parameter_validation(
    require_native, order, step_size, stable, data, message
):
    with pytest.raises(ValueError, match=message):
        require_native.ordinal_jsd_global(_group_wires(data), order, step_size, stable)


def test_direct_ordinal_jsd_validates_descriptors_and_policy_errors(require_native):
    raw = array([1.0, 2.0, 3.0], dtype=float64)
    base = int(raw.ctypes.data)
    with pytest.raises(ValueError, match="At least one data buffer"):
        require_native.ordinal_jsd_global((), 2, 1, True)
    with pytest.raises(ValueError, match="pointer must not be null"):
        require_native.ordinal_jsd_global((((0, 1, 1, 5, 8, 0),),), 2, 1, True)
    with pytest.raises(ValueError, match="must have 6 fields"):
        require_native.ordinal_jsd_global((((base, 3, 1, 11, 8),),), 2, 1, True)
    with pytest.raises(ValueError, match="must be 1D arrays"):
        require_native.ordinal_jsd_global((((base, 2, 2, 11, 16, 8),),), 2, 1, True)
    descriptor = (base, 3, 1, 11, 8, 0)
    with pytest.raises(ValueError, match="expected a single 1D array"):
        require_native.ordinal_jsd_global(((descriptor, descriptor),), 2, 1, True)
    with pytest.raises(ValueError, match="descriptor tuple"):
        require_native.ordinal_jsd_global(((123,),), 2, 1, True)
    with pytest.raises(ValueError, match="too large"):
        require_native.ordinal_jsd_global(
            _group_wires(array([1.0, 2.0], dtype=float64)), 4, 1, True
        )
    with pytest.raises(
        ValueError,
        match="Native ordinal Jensen-Shannon divergence does not support non-finite",
    ):
        require_native.ordinal_jsd_global(
            _group_wires(array([1.0, nan, 2.0, 3.0], dtype=float64)),
            2,
            1,
            True,
        )
    with pytest.raises(ValueError, match="stable=True"):
        require_native.ordinal_jsd_global(_group_wires(P), 17, 1, False)
    with pytest.raises(ValueError, match="single-window"):
        require_native.ordinal_jsd_global(
            _group_wires(SINGLE_LONG_ASCENDING), 17, 1, True
        )


# --- Estimated values and statistical-test ownership -----------------------


def test_explicit_legacy_ordinal_jsd_values_match_under_native(
    require_native, native_spy
):
    from tests.conftest import discrete_random_variables

    data_x, data_y = discrete_random_variables(1)
    cases = (
        ({"embedding_dim": 1}, 0.0),
        ({"embedding_dim": 2}, 9.0524491e-05),
        ({"embedding_dim": 3}, 0.00063122072),
        ({"embedding_dim": 4, "stable": True}, 0.0078668057),
        ({"embedding_dim": 5, "stable": True}, 0.038191393),
    )
    for kwargs, expected in cases:
        native_spy.reset()
        with im.backend("auto"):
            value = im.jsd(data_x, data_y, approach="permutation", **kwargs)
        assert value == pytest.approx(expected)
        assert native_spy.calls == ["ordinal_jsd_global"]


def test_ordinal_statistical_test_remains_python_owned(require_native):
    estimator = im.estimator(
        P[:16], Q[:16], measure="mi", approach="ordinal", embedding_dim=2
    )
    with im.backend("rust"):
        result = estimator.statistical_test(n_tests=5, method="permutation_test")
    assert result.method == "permutation_test"
    assert len(result.test_values) == 5
