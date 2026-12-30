"""Native backend tests for discrete Jensen-Shannon divergence orchestration."""

import gc
import math
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy import (
    array,
    float64,
    int8,
    int64,
    nan,
    uint64,
)
from numpy.testing import assert_allclose, assert_array_equal

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import discrete_jsd as discrete_jsd_module
from infomeasure.backends.descriptors import DescriptorRejection
from infomeasure.composite_measures import jsd as jsd_module
from infomeasure.estimators.base import Estimator
from infomeasure.estimators.entropy.bayes import BayesEntropyEstimator
from infomeasure.estimators.entropy.discrete import DiscreteEntropyEstimator
from infomeasure.estimators.entropy.shrink import ShrinkEntropyEstimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

DISCRETE_P = array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=int64)
DISCRETE_Q = array([0, 1, 1, 1, 2, 2, 3], dtype=int64)
DISCRETE_R = array([2, 2, 3, 3, 3, 4], dtype=int64)
DISCRETE_S = array([0, 1, 1, 4, 4, 4, 5], dtype=int64)
JOINT_P = array([[1, 2], [3, 1], [1, 2], [2, 0], [3, 1]], dtype=int64)
JOINT_Q = array([[2, 0], [3, 1], [3, 1]], dtype=int64)
SPARSE_P = array([-5, 0, 7, 2**40, -5], dtype=int64)
SPARSE_Q = array([-5, 2**40, 2**40, 7], dtype=int64)
LARGE_P = array([2**64 - 2, 2**64 - 1, 2**64 - 2], dtype=uint64)
LARGE_Q = array([2**64 - 1, 2**64 - 2, 2**64 - 2], dtype=uint64)

APPROACH_CASES = (
    ("discrete", {}, "jsd_mle_global_calls", "discrete_jsd_mle_global"),
    (
        "bayes",
        {"alpha": "jeffrey"},
        "jsd_bayes_global_calls",
        "discrete_jsd_bayes_global",
    ),
    ("shrink", {}, "jsd_shrink_global_calls", "discrete_jsd_shrink_global"),
    ("js", {}, "jsd_shrink_global_calls", "discrete_jsd_shrink_global"),
)
DISCRETE_APPROACH_CASES = (
    ("discrete", {}, "discrete_jsd_mle_global"),
    ("bayes", {"alpha": "laplace"}, "discrete_jsd_bayes_global"),
    ("shrink", {}, "discrete_jsd_shrink_global"),
)
DATASET_CASES = (
    (DISCRETE_P, DISCRETE_Q),
    (DISCRETE_P, DISCRETE_Q, DISCRETE_R),
    (DISCRETE_P, DISCRETE_Q, DISCRETE_R, DISCRETE_S),
    (array([1, 1, 1], dtype=int64), array([2, 2, 2], dtype=int64)),
    (DISCRETE_P, DISCRETE_P.copy()),
    (array([5, 5, 5, 5], dtype=int64), array([5, 5, 5], dtype=int64)),
    (array([3], dtype=int64), array([4], dtype=int64)),
    (SPARSE_P, SPARSE_Q),
    (LARGE_P, LARGE_Q),
    (array([True, False, True, False]), array([1, 0, 1, 1], dtype=int8)),
    (array([0, 1, 2], dtype=int8), array([0, 1, 2], dtype=uint64)),
    (JOINT_P, JOINT_Q),
    (JOINT_P, array([0, 1, 0], dtype=int64)),
)
DATASET_IDS = (
    "pair",
    "triple",
    "quadruple",
    "disjoint",
    "identical",
    "single-label",
    "one-sample",
    "negative-sparse-64",
    "large-uint64",
    "bool-int",
    "mixed-signed-unsigned",
    "joint-2d",
    "mixed-1d-2d",
)
BASE_CASES = ("e", 2, 10, 2.5)
UNSUPPORTED_BASE_CASES = (0, 1, -2, float("nan"), float("inf"))
BAYES_PARAMETER_CASES = (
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
    {"alpha": 10**100},
    {"alpha": 10**400},
    {"alpha": "sch-grass", "K": 0},
    {"alpha": "min-max", "K": 0},
)
INVALID_ALPHA_CASES = ("bogus", "MIN-MAX", ["bad"], None)
DESCRIPTOR_FALLBACK_DATA_CASES = (
    (DISCRETE_P, array([0.0, 1.0, 0.0, 1.0, 2.0], dtype=float64)),
    (DISCRETE_P, array(["a", "b", "a"], dtype="<U1")),
    (DISCRETE_P, array([nan, 1.0, nan, 2.0], dtype=float64)),
    (DISCRETE_P, array(["a", "b", "a"], dtype=object)),
)
DESCRIPTOR_FALLBACK_IDS = ("float", "string", "nan-float", "object")
INVALID_DATA_CASES = (
    (array([], dtype=int64), "must not be empty"),
    (np.zeros((2, 2, 2), dtype=int64), "Data array must be 1D or 2D"),
)


class NativeCallSpy:
    """Recording proxy around the real native extension module."""

    def __init__(self, native):
        self._native = native
        self.calls = []

    def __getattr__(self, name):
        attribute = getattr(self._native, name)
        if not callable(attribute):
            return attribute

        def recorded(*args, **kwargs):
            self.calls.append(name)
            return attribute(*args, **kwargs)

        return recorded

    def reset(self):
        self.calls.clear()


class _BrokenJsdNative(FakeLazyNative):
    def discrete_jsd_mle_global(self, groups):
        self.jsd_calls += 1
        self.jsd_global_calls += 1
        self.jsd_mle_global_calls += 1
        raise RuntimeError("jsd native runtime failure")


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
def captured_estimators(monkeypatch):
    instances = []
    classes = (
        DiscreteEntropyEstimator,
        BayesEntropyEstimator,
        ShrinkEntropyEstimator,
    )

    for cls in classes:
        original_init = cls.__init__

        def recording_init(self, *args, _original=original_init, **kwargs):
            _original(self, *args, **kwargs)
            instances.append(self)

        monkeypatch.setattr(cls, "__init__", recording_init)
    return instances


def _python_jsd(*data, approach, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.jsd(*data, approach=approach, **kwargs)


def _outcome(backend, *data, approach, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend(backend):
                value = im.jsd(*data, approach=approach, **kwargs)
        except Exception as error:
            return ("error", (type(error), str(error)))
    return ("ok", value)


def _assert_same_outcome(expected, actual):
    assert actual[0] == expected[0]
    if expected[0] == "ok":
        assert_allclose(actual[1], expected[1], equal_nan=True)
    else:
        assert actual[1] == expected[1]


def _assert_discrete_instances_lazy(instances):
    assert len(instances) == 2
    for estimator in instances:
        assert estimator._discrete_data is None
        assert estimator.res_global is None
        assert estimator.res_local is None
        assert estimator.backend_used is None
        if estimator._needs_reduction[0]:
            assert estimator._lazy_values == (None,)
        else:
            assert all(holder._resolved is None for holder in estimator._lazy_values)


def _assert_no_native_calls(fake_native):
    assert fake_native.jsd_calls == 0
    assert fake_native.jsd_global_calls == 0
    assert fake_native.jsd_mle_global_calls == 0
    assert fake_native.jsd_bayes_global_calls == 0
    assert fake_native.jsd_shrink_global_calls == 0
    assert fake_native.global_calls == 0
    assert fake_native.local_calls == 0
    assert fake_native.shrink_global_calls == 0
    assert fake_native.bayes_entropy_calls == 0


@pytest.mark.parametrize("data", DATASET_CASES, ids=DATASET_IDS)
@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
def test_fake_native_jsd_matches_python_with_single_native_call(
    fake_native, data, approach, kwargs, counter, method_name
):
    expected = _python_jsd(*data, approach=approach, **kwargs)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(*data, approach=approach, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_calls == 1
    assert getattr(fake_native, counter) == 1
    assert fake_native.global_calls == 0
    assert fake_native.local_calls == 0
    assert fake_native.shrink_global_calls == 0
    assert fake_native.bayes_entropy_calls == 0
    assert method_name.startswith("discrete_jsd_")


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("base", BASE_CASES)
def test_fake_native_jsd_base_scaling_matches_python(
    fake_native, approach, kwargs, counter, method_name, base
):
    expected = _python_jsd(
        DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
    )
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_calls == 1
    assert getattr(fake_native, counter) == 1


@pytest.mark.parametrize(
    "alpha,alpha_kind,alpha_value",
    [
        ("jeffrey", "jeffrey", 0.0),
        ("Laplace", "laplace", 0.0),
        ("sch-grass", "sch-grass", 0.0),
        ("min-max", "min-max", 0.0),
        (1.0, "value", 1.0),
        (0, "value", 0.0),
    ],
)
@pytest.mark.parametrize("k_override", [None, 4])
@pytest.mark.parametrize("base", ["e", 2])
def test_fake_native_jsd_bayes_forwards_arguments_and_scales(
    fake_native, alpha, alpha_kind, alpha_value, k_override, base
):
    kwargs = {"alpha": alpha, "K": k_override}
    expected = _python_jsd(
        DISCRETE_P,
        DISCRETE_Q,
        DISCRETE_R,
        approach="bayes",
        base=base,
        **kwargs,
    )
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(
            DISCRETE_P,
            DISCRETE_Q,
            DISCRETE_R,
            approach="bayes",
            base=base,
            **kwargs,
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert fake_native.jsd_bayes_global_calls == 1
    assert fake_native.jsd_bayes_args == (alpha_kind, alpha_value, k_override)
    assert fake_native.jsd_calls == 1


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
def test_fake_native_jsd_one_dataset_invokes_native_and_returns_zero(
    fake_native, approach, kwargs, counter, method_name
):
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(DISCRETE_P, approach=approach, base=2, **kwargs)

    assert value == 0.0
    assert fake_native.jsd_calls == 1
    assert getattr(fake_native, counter) == 1


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_zero_datasets_raise_before_prepare_and_native_load(
    monkeypatch, approach, kwargs, counter, method_name, selected_backend
):
    monkeypatch.setattr(
        jsd_module,
        "prepare_discrete_jsd",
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
        im.jsd(approach=approach, **kwargs)


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
def test_python_backend_short_circuits_without_prepare_or_native_load(
    monkeypatch, approach, kwargs, counter, method_name
):
    expected = _python_jsd(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)
    monkeypatch.setattr(
        jsd_module,
        "prepare_discrete_jsd",
        lambda *args, **kwargs: pytest.fail(
            "Python backend JSD must not prepare native"
        ),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("Python backend JSD must not load native"),
    )

    with im.backend("python"):
        value = im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)

    assert_allclose(value, expected)


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("base", UNSUPPORTED_BASE_CASES)
def test_fake_native_jsd_unsupported_base_auto_falls_back(
    fake_native, approach, kwargs, counter, method_name, base
):
    expected = _outcome(
        "python", DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
    )
    fake_native.reset_calls()
    actual = _outcome(
        "auto", DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
    )
    _assert_same_outcome(expected, actual)
    _assert_no_native_calls(fake_native)


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("base", UNSUPPORTED_BASE_CASES)
def test_fake_native_jsd_unsupported_base_rust_raises(
    fake_native, approach, kwargs, counter, method_name, base
):
    fake_native.reset_calls()
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(
                DISCRETE_P,
                DISCRETE_Q,
                approach=approach,
                base=base,
                **kwargs,
            )
    _assert_no_native_calls(fake_native)


@pytest.mark.parametrize("base", UNSUPPORTED_BASE_CASES)
def test_fake_native_jsd_unsupported_base_auto_skips_native_load(monkeypatch, base):
    expected = _outcome(
        "python", DISCRETE_P, DISCRETE_Q, approach="discrete", base=base
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("unsupported base must not load native"),
    )

    actual = _outcome("auto", DISCRETE_P, DISCRETE_Q, approach="discrete", base=base)
    _assert_same_outcome(expected, actual)


@pytest.mark.parametrize("alpha", INVALID_ALPHA_CASES)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_bayes_invalid_alpha_value_error_precedes_native_load(
    monkeypatch, alpha, selected_backend
):
    with im.backend("python"), pytest.raises(ValueError) as python_error:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(DISCRETE_P, DISCRETE_Q, approach="bayes", alpha=alpha)
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("invalid alpha must not load native"),
    )

    with im.backend(selected_backend), pytest.raises(ValueError) as native_error:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(DISCRETE_P, DISCRETE_Q, approach="bayes", alpha=alpha)
    assert str(native_error.value) == str(python_error.value)


@pytest.mark.parametrize("kwargs", BAYES_PARAMETER_CASES)
def test_bayes_unsupported_parameters_fall_back_and_rust_raises(fake_native, kwargs):
    expected = _outcome("python", DISCRETE_P, DISCRETE_Q, approach="bayes", **kwargs)
    fake_native.reset_calls()
    actual = _outcome("auto", DISCRETE_P, DISCRETE_Q, approach="bayes", **kwargs)
    _assert_same_outcome(expected, actual)
    _assert_no_native_calls(fake_native)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(DISCRETE_P, DISCRETE_Q, approach="bayes", **kwargs)
    _assert_no_native_calls(fake_native)


def test_missing_native_extension_auto_fallback_and_rust_error(monkeypatch):
    expected = _python_jsd(DISCRETE_P, DISCRETE_Q, approach="discrete")
    monkeypatch.setattr(common, "load_native", lambda: None)

    with im.backend("auto"):
        value = im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete")
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete")


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
def test_missing_capability_auto_falls_back_and_rust_raises_without_calls(
    monkeypatch, approach, kwargs, counter, method_name
):
    capability = method_name.replace("discrete_jsd_", "jsd.discrete.").replace(
        "_global", ".global"
    )
    native = FakeLazyNative()
    native.CAPABILITIES = tuple(
        item for item in FakeLazyNative.CAPABILITIES if item != capability
    )
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected = _python_jsd(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)

    with im.backend("auto"):
        value = im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)
    assert_allclose(value, expected)
    assert native.jsd_calls == 0
    assert getattr(native, counter) == 0

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)
    assert native.jsd_calls == 0
    assert getattr(native, counter) == 0


@pytest.mark.parametrize(
    "data",
    DESCRIPTOR_FALLBACK_DATA_CASES,
    ids=DESCRIPTOR_FALLBACK_IDS,
)
@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
def test_descriptor_rejection_auto_falls_back_without_native_calls(
    fake_native,
    caplog,
    data,
    approach,
    kwargs,
    counter,
    method_name,
):
    expected = _python_jsd(*data, approach=approach, **kwargs)
    fake_native.reset_calls()
    caplog.clear()

    with (
        warnings.catch_warnings(),
        caplog.at_level("WARNING"),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(*data, approach=approach, **kwargs)

    assert_allclose(value, expected, equal_nan=True)
    _assert_no_native_calls(fake_native)
    assert any(
        "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "data",
    DESCRIPTOR_FALLBACK_DATA_CASES,
    ids=DESCRIPTOR_FALLBACK_IDS,
)
@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
def test_descriptor_rejection_rust_raises_without_native_calls(
    fake_native, caplog, data, approach, kwargs, counter, method_name
):
    fake_native.reset_calls()
    caplog.clear()

    with (
        warnings.catch_warnings(),
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="does not support label dtype",
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.jsd(*data, approach=approach, **kwargs)

    _assert_no_native_calls(fake_native)
    assert not any(
        "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )


def test_later_descriptor_rejection_auto_falls_back_whole_python(fake_native, caplog):
    bad = array([0.0, 1.0, 0.0, 1.0, 2.0], dtype=float64)
    data = (DISCRETE_P, bad, DISCRETE_R)
    expected = _python_jsd(*data, approach="discrete")
    fake_native.reset_calls()
    caplog.clear()

    with warnings.catch_warnings(), caplog.at_level("WARNING"), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(*data, approach="discrete")
    assert_allclose(value, expected)
    _assert_no_native_calls(fake_native)
    assert any(
        "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )


def test_later_descriptor_rejection_rust_raises_without_native_calls(
    fake_native,
):
    bad = array([0.0, 1.0, 0.0, 1.0, 2.0], dtype=float64)
    data = (DISCRETE_P, bad, DISCRETE_R)
    fake_native.reset_calls()

    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="does not support label dtype",
        ),
    ):
        im.jsd(*data, approach="discrete")
    _assert_no_native_calls(fake_native)


def test_descriptor_fallback_preserves_constructor_and_descriptor_warning_order(
    fake_native, caplog
):
    p = array([0.0, 1.0, 0.0, 1.0], dtype=float64)
    q = array([1.0, 0.0, 1.0, 1.0], dtype=float64)
    expected = _python_jsd(p, q, approach="discrete")
    fake_native.reset_calls()
    caplog.clear()

    with warnings.catch_warnings(), caplog.at_level("WARNING"), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(p, q, approach="discrete")

    float_warning = (
        "The data looks like a float array (float64). Make sure it is properly "
        "symbolized or discretized for the entropy estimation."
    )
    descriptor_warning = (
        "The Rust discrete descriptor does not support label dtype float64; "
        "using the Python backend instead. Encode categorical labels as "
        "integers to use the Rust backend."
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    assert messages == [float_warning, float_warning, descriptor_warning]
    assert_allclose(value, expected)
    _assert_no_native_calls(fake_native)


def test_hard_descriptor_rejection_raises_under_auto(monkeypatch, fake_native):
    rejection = DescriptorRejection("synthetic hard rejection", hard=True)
    monkeypatch.setattr(
        discrete_jsd_module,
        "prepare_variable",
        lambda value: rejection,
    )

    with (
        im.backend("auto"),
        pytest.raises(
            UnsupportedBackendOperationError, match="synthetic hard rejection"
        ),
    ):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete")
    _assert_no_native_calls(fake_native)


def test_soft_then_hard_descriptor_rejection_prefers_hard(monkeypatch, fake_native):
    soft = DescriptorRejection("soft rejection", "soft warning")
    hard = DescriptorRejection("hard rejection", hard=True)
    outcomes = iter((soft, hard))

    def fake_prepare_variable(value):
        return next(outcomes)

    monkeypatch.setattr(discrete_jsd_module, "prepare_variable", fake_prepare_variable)

    with (
        im.backend("auto"),
        pytest.raises(UnsupportedBackendOperationError, match="hard rejection"),
    ):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete")
    _assert_no_native_calls(fake_native)


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_native_runtime_error_propagates_without_fallback(
    monkeypatch, selected_backend
):
    native = _BrokenJsdNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native runtime error must not fall back to Python"),
    )

    with (
        im.backend(selected_backend),
        pytest.raises(RuntimeError, match="jsd native runtime failure"),
    ):
        im.jsd(DISCRETE_P, DISCRETE_Q, approach="discrete")

    assert native.jsd_calls == 1
    assert native.jsd_global_calls == 1


@pytest.mark.parametrize("data", [DATASET_CASES[0], DATASET_CASES[12]])
def test_native_jsd_prep_is_metadata_only_and_leaves_estimators_lazy(
    fake_native,
    captured_estimators,
    prep_guard,
    monkeypatch,
    data,
):
    expected = _python_jsd(*data, approach="discrete")
    captured_estimators.clear()
    snapshots = tuple(values.copy() for values in data)
    guard = prep_guard()
    fake_native.reset_calls()
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native JSD must not call global_val"),
    )
    for cls in (
        DiscreteEntropyEstimator,
        BayesEntropyEstimator,
        ShrinkEntropyEstimator,
    ):
        monkeypatch.setattr(
            cls,
            "dist_dict",
            property(lambda self: pytest.fail("native JSD must not read dist_dict")),
        )

    with im.backend("auto"):
        value = im.jsd(*data, approach="discrete")

    assert_allclose(value, expected)
    for current, snapshot in zip(data, snapshots):
        assert_array_equal(current, snapshot)
    _assert_discrete_instances_lazy(captured_estimators)
    assert guard.calls == []
    assert fake_native.jsd_calls == 1
    assert fake_native.jsd_global_calls == 1


def test_discrete_jsd_adapter_source_avoids_python_data_scans():
    source = Path(discrete_jsd_module.__file__).read_text()
    for token in (
        ".unique(",
        ".dist_dict",
        ".from_data",
        ".resolve(",
        "global_val(",
        "ascontiguousarray",
        "np.copy",
        "np.unique",
    ):
        assert token not in source


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("base", BASE_CASES)
def test_real_native_jsd_approaches_and_bases_match_python(
    native_spy, approach, kwargs, counter, method_name, base
):
    expected = _python_jsd(
        DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
    )
    native_spy.reset()

    with im.backend("auto"):
        value = im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert native_spy.calls == [method_name]


@pytest.mark.parametrize("approach,kwargs,method_name", DISCRETE_APPROACH_CASES)
@pytest.mark.parametrize("data", DATASET_CASES, ids=DATASET_IDS)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_real_native_jsd_shapes_labels_and_aliases_match_python(
    native_spy, selected_backend, data, approach, kwargs, method_name
):
    expected = _python_jsd(*data, approach=approach, **kwargs)
    native_spy.reset()

    with im.backend(selected_backend):
        value = im.jsd(*data, approach=approach, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert native_spy.calls == [method_name]


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_real_native_jsd_one_dataset_invokes_native(
    native_spy, selected_backend, approach, kwargs, counter, method_name
):
    native_spy.reset()

    with im.backend(selected_backend):
        value = im.jsd(DISCRETE_P, approach=approach, base=2, **kwargs)

    assert value == 0.0
    assert native_spy.calls == [method_name]


@pytest.mark.parametrize(
    "alpha,kwargs",
    [
        ("jeffrey", {}),
        ("Jeffrey", {}),
        ("laplace", {}),
        ("sch-grass", {}),
        ("min-max", {}),
        (0.5, {}),
        (0, {}),
        ("laplace", {"K": 0}),
        ("jeffrey", {"K": 4}),
        ("sch-grass", {"K": 3}),
    ],
)
def test_real_native_jsd_bayes_parameter_forms_match_python(native_spy, alpha, kwargs):
    expected = _python_jsd(
        DISCRETE_P,
        DISCRETE_Q,
        approach="bayes",
        alpha=alpha,
        **kwargs,
    )
    native_spy.reset()

    with im.backend("auto"):
        value = im.jsd(
            DISCRETE_P,
            DISCRETE_Q,
            approach="bayes",
            alpha=alpha,
            **kwargs,
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)
    assert native_spy.calls == ["discrete_jsd_bayes_global"]


@pytest.mark.parametrize("approach,kwargs,counter,method_name", APPROACH_CASES)
@pytest.mark.parametrize("base", UNSUPPORTED_BASE_CASES)
def test_real_native_jsd_unsupported_base_auto_falls_back_without_native_calls(
    native_spy, approach, kwargs, counter, method_name, base
):
    expected = _outcome(
        "python", DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
    )
    native_spy.reset()
    actual = _outcome(
        "auto", DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs
    )
    _assert_same_outcome(expected, actual)
    assert native_spy.calls == []

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im.jsd(DISCRETE_P, DISCRETE_Q, approach=approach, base=base, **kwargs)
    assert native_spy.calls == []


@pytest.mark.parametrize(
    "data",
    DESCRIPTOR_FALLBACK_DATA_CASES,
    ids=DESCRIPTOR_FALLBACK_IDS,
)
def test_real_native_jsd_descriptor_fallback_and_rust_error(native_spy, data, caplog):
    expected = _python_jsd(*data, approach="discrete")
    native_spy.reset()
    caplog.clear()

    with (
        warnings.catch_warnings(),
        caplog.at_level("WARNING"),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(*data, approach="discrete")
    assert_allclose(value, expected, equal_nan=True)
    assert native_spy.calls == []
    assert any(
        "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )

    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="does not support label dtype",
        ),
    ):
        im.jsd(*data, approach="discrete")
    assert native_spy.calls == []


def test_real_native_jsd_warning_order_preserves_constructor_warnings(
    native_spy, caplog
):
    p = array([0.0, 1.0, 0.0, 1.0], dtype=float64)
    q = array([1.0, 0.0, 1.0, 1.0], dtype=float64)
    expected = _python_jsd(p, q, approach="discrete")
    native_spy.reset()
    caplog.clear()

    with warnings.catch_warnings(), caplog.at_level("WARNING"), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(p, q, approach="discrete")

    float_warning = (
        "The data looks like a float array (float64). Make sure it is properly "
        "symbolized or discretized for the entropy estimation."
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    assert messages[:2] == [float_warning, float_warning]
    assert len(messages) == 3
    assert "using the Python backend instead" in messages[2]
    assert_allclose(value, expected)
    assert native_spy.calls == []


@pytest.mark.parametrize(
    "data,match",
    INVALID_DATA_CASES,
    ids=("empty", "3d"),
)
@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
def test_invalid_data_errors_match_without_native_calls(
    fake_native, data, match, selected_backend
):
    fake_native.reset_calls()
    with (
        im.backend(selected_backend),
        pytest.raises(ValueError, match=match),
    ):
        im.jsd(DISCRETE_P, data, approach="discrete")
    _assert_no_native_calls(fake_native)


def test_native_jsd_capabilities_and_bindings_registered(require_native):
    assert {
        "jsd.discrete.mle.global",
        "jsd.discrete.bayes.global",
        "jsd.discrete.shrink.global",
    } <= set(require_native.CAPABILITIES)
    for name in (
        "discrete_jsd_mle_global",
        "discrete_jsd_bayes_global",
        "discrete_jsd_shrink_global",
    ):
        assert callable(getattr(require_native, name))


def test_native_jsd_maps_descriptor_and_alpha_errors_to_value_error(require_native):
    with pytest.raises(ValueError, match="At least one data buffer"):
        require_native.discrete_jsd_mle_global(())
    null_wire = ((0, 1, 1, 5, 8, 0),)
    with pytest.raises(ValueError, match="pointer must not be null"):
        require_native.discrete_jsd_mle_global((null_wire,))

    data = array([0, 1, 0], dtype=int64)
    wire = ((data.ctypes.data, 3, 1, 5, 8, 0),)
    with pytest.raises(ValueError, match="Unknown Bayes alpha kind"):
        require_native.discrete_jsd_bayes_global((wire,), "bogus", 0.0, None)


def test_prepare_discrete_jsd_direct_validation_paths(fake_native):
    estimator = DiscreteEntropyEstimator(array([0, 1, 0], dtype=int64), base="e")
    with im.backend("auto"):
        prepared = discrete_jsd_module.prepare_discrete_jsd((estimator,))
    assert prepared is not None
    assert prepared.execute() == 0.0

    with pytest.raises(ValueError, match="requires at least one dataset"):
        discrete_jsd_module.prepare_discrete_jsd((), selected_backend="auto")

    with pytest.raises(TypeError, match="homogeneous"):
        discrete_jsd_module.prepare_discrete_jsd(
            (SimpleNamespace(base="e"),), selected_backend="auto"
        )

    with pytest.raises(TypeError, match="homogeneous"):
        discrete_jsd_module.prepare_discrete_jsd(
            (estimator, SimpleNamespace(base="e")), selected_backend="auto"
        )

    with pytest.raises(TypeError, match="homogeneous"):
        discrete_jsd_module.prepare_discrete_jsd(
            (
                estimator,
                BayesEntropyEstimator(array([0, 1, 0], dtype=int64), alpha="jeffrey"),
            ),
            selected_backend="auto",
        )

    with pytest.raises(ValueError, match="Invalid backend"):
        discrete_jsd_module.prepare_discrete_jsd(
            (estimator,), selected_backend="invalid"
        )

    counts_only = DiscreteEntropyEstimator.from_counts(
        uniq=array([0, 1]), counts=array([2, 1])
    )
    assert (
        discrete_jsd_module.prepare_discrete_jsd(
            (counts_only,), selected_backend="auto"
        )
        is None
    )
    with pytest.raises(UnsupportedBackendOperationError, match="requires observations"):
        discrete_jsd_module.prepare_discrete_jsd(
            (counts_only,), selected_backend="rust"
        )

    cross = DiscreteEntropyEstimator(
        array([0, 1, 0], dtype=int64), array([0, 1, 1], dtype=int64)
    )
    assert (
        discrete_jsd_module.prepare_discrete_jsd((cross,), selected_backend="auto")
        is None
    )
    with pytest.raises(UnsupportedBackendOperationError, match="requires observations"):
        discrete_jsd_module.prepare_discrete_jsd((cross,), selected_backend="rust")


def test_prepare_discrete_jsd_python_selected_short_circuits(monkeypatch):
    estimator = DiscreteEntropyEstimator(array([0, 1, 0], dtype=int64))
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("selected python must not load native"),
    )
    assert (
        discrete_jsd_module.prepare_discrete_jsd(
            (estimator,), selected_backend="python"
        )
        is None
    )


def test_prepared_discrete_jsd_zero_scale_preserves_nonfinite():
    class ScaledNative:
        def discrete_jsd_mle_global(self, wires):
            return float("nan")

    prepared = discrete_jsd_module.PreparedDiscreteJSD(
        method="discrete_jsd_mle_global",
        variables=(),
        native=ScaledNative(),
        scale=0.0,
    )
    assert math.isnan(prepared.execute())


def test_prepared_discrete_jsd_retains_owners_after_sources_dropped(fake_native):
    p = array([0, 0, 1, 1, 2], dtype=int64)
    q = array([0, 1, 2, 2], dtype=int64)
    expected = _python_jsd(p, q, approach="discrete")
    p_ref = weakref.ref(p)
    q_ref = weakref.ref(q)
    estimators = (
        DiscreteEntropyEstimator(p),
        DiscreteEntropyEstimator(q),
    )
    prepared = discrete_jsd_module.prepare_discrete_jsd(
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


def test_prepare_discrete_jsd_tuple_group_bayes_observation_bound(fake_native):
    estimator = BayesEntropyEstimator(
        (
            array([0, 1, 2, 0], dtype=int64),
            array([1, 0, 1, 1], dtype=int64),
        ),
        alpha="jeffrey",
    )
    prepared = discrete_jsd_module.prepare_discrete_jsd(
        (estimator,), selected_backend="auto"
    )
    assert prepared is not None
    assert prepared.execute() == 0.0


def test_prepare_discrete_jsd_bayes_counts_only_and_non_sized_raw(fake_native):
    counts_only = BayesEntropyEstimator.from_counts(
        uniq=array([0, 1]), counts=array([2, 1]), alpha="jeffrey"
    )
    assert (
        discrete_jsd_module.prepare_discrete_jsd(
            (counts_only,), selected_backend="auto"
        )
        is None
    )
    with pytest.raises(UnsupportedBackendOperationError, match="requires observations"):
        discrete_jsd_module.prepare_discrete_jsd(
            (counts_only,), selected_backend="rust"
        )

    estimator = BayesEntropyEstimator(array([0, 1, 0], dtype=int64), alpha="jeffrey")
    estimator._raw_inputs = (SimpleNamespace(),)
    assert (
        discrete_jsd_module.prepare_discrete_jsd((estimator,), selected_backend="auto")
        is None
    )
    with pytest.raises(UnsupportedBackendOperationError, match="numpy ndarray"):
        discrete_jsd_module.prepare_discrete_jsd((estimator,), selected_backend="rust")
