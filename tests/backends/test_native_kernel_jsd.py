"""Native backend tests for kernel Jensen-Shannon divergence orchestration."""

import gc
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy import (
    array,
    complex128,
    float32,
    float64,
    int32,
    nan,
    uint64,
)
from numpy.testing import assert_allclose, assert_array_equal

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import kernel_jsd as kernel_jsd_module
from infomeasure.backends.descriptors import continuous_variable_descriptor
from infomeasure.backends.models import BackendResult
from infomeasure.composite_measures import jsd as jsd_module
from infomeasure.estimators.base import Estimator
from infomeasure.estimators.entropy.kernel import KernelEntropyEstimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

P = array(
    [-0.6, 0.1, 0.4, 0.9, 1.3, -0.2, 0.7, 1.1, 0.3, -0.4, 0.8, 0.2],
    dtype=float64,
)
Q = array([-0.3, 0.2, 0.5, 1.0, 0.1, 0.6, -0.1], dtype=float64)
R = array([0.0, 0.9, -0.5, 0.4, 1.2], dtype=float64)
S = array([-0.8, 0.3, 0.7, -0.2, 1.5, 0.0, 0.5, 0.9, -0.1], dtype=float64)
MATRIX_P = array(
    [
        [-0.6, 0.1],
        [0.4, 0.9],
        [1.3, -0.2],
        [0.7, 1.1],
        [0.3, -0.4],
        [0.8, 0.2],
        [-0.1, 0.5],
    ],
    dtype=float64,
)
MATRIX_Q = array(
    [
        [-0.3, 0.2],
        [0.5, 1.0],
        [0.1, 0.6],
        [-0.2, 0.4],
        [0.9, -0.1],
    ],
    dtype=float64,
)
SINGLE_SAMPLE = array([0.25], dtype=float64)
NEGATIVE_P = array([0.1, 0.5, 0.9], dtype=float64)
NEGATIVE_Q = array([0.2, 0.7], dtype=float64)
DIM_RNG = np.random.default_rng(20261230)
DIM_32_P = DIM_RNG.normal(size=(12, 32))
DIM_32_Q = DIM_RNG.normal(size=(8, 32))
DIM_33_P = DIM_RNG.normal(size=(5, 33))
DIM_33_Q = DIM_RNG.normal(size=(4, 33))
FOREIGN_FLOAT64 = np.dtype(">f8" if np.little_endian else "<f8")
NON_CONTIGUOUS_2D = array([[0.0, 1.0, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0]], dtype=float64)[
    :, ::2
]
STRIDED_STORAGE = array([0.1, 99.0, 0.5, 99.0, 0.9, 99.0, 0.2, 99.0])
STRIDED = STRIDED_STORAGE[::2]
SOFT_REPRO = array([0.1, 0.5, 0.9, 0.2], dtype=object).reshape(4, 1)
HARD_REPRO = array([[0.1, 9.0], [0.5, 9.0], [0.9, 9.0], [0.2, 9.0]], dtype=float64)[
    :, ::2
]
SOFT_2D = array([[0.1, 0.2], [0.5, 0.6], [0.9, 1.0], [0.2, 0.3]], dtype=object)
HARD_2D = array(
    [
        [0.1, 9.0, 0.2, 9.0],
        [0.5, 9.0, 0.6, 9.0],
        [0.9, 9.0, 1.0, 9.0],
        [0.2, 9.0, 0.3, 9.0],
    ],
    dtype=float64,
)[:, ::2]
MASKED_HARD_CASES = (
    (SOFT_REPRO, HARD_REPRO),
    (HARD_REPRO, SOFT_REPRO),
    (SOFT_2D, HARD_2D),
    (HARD_2D, SOFT_2D),
)
MASKED_HARD_IDS = (
    "soft-then-hard-1d",
    "hard-then-soft-1d",
    "soft-then-hard-2d",
    "hard-then-soft-2d",
)

DATASET_CASES = (
    (P,),
    (P, Q),
    (P, Q, R),
    (P, Q, R, S),
    (MATRIX_P, MATRIX_Q),
)
DATASET_IDS = (
    "one",
    "pair-unequal",
    "triple-unequal",
    "quadruple-unequal",
    "2d-unequal",
)
KERNELS = ("box", "gaussian")
SELECTED_BACKENDS = ("auto", "rust")
UNSUPPORTED_BASES = (0, 1, -2, float("nan"), float("inf"))
INVALID_WORKERS = (0, -2, 1.5, "2", True)
SOFT_DTYPE_CASES = (
    array(["a", "b", "a", "b"], dtype="<U1"),
    array(["a", "b", "a", "b"], dtype=object),
    array([1 + 0j, 2 + 0j, 1 + 0j, 2 + 0j], dtype=complex128),
)
SOFT_DTYPE_IDS = ("string", "object", "complex")
HARD_LAYOUT_CASES = (
    (NON_CONTIGUOUS_2D, NON_CONTIGUOUS_2D),
    (np.zeros((2, 2, 2), dtype=float64), np.zeros((3, 2, 2), dtype=float64)),
    (
        array([1.0, 2.0, 1.0, 2.0], dtype=FOREIGN_FLOAT64),
        array([1.0, 2.0, 1.0, 2.0], dtype=FOREIGN_FLOAT64),
    ),
)
HARD_LAYOUT_IDS = ("non-contiguous", "3d", "foreign-endian")
INVALID_KWARGS = (
    {"weights": [1, 1]},
    {"normalize": True},
    {"unknown": 1},
)
INVALID_KWARGS_IDS = ("weights", "normalize", "unknown")
CONCATENATE_ERROR_CASES = (
    (P, MATRIX_Q),
    (MATRIX_P, array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], dtype=float64)),
)
CONCATENATE_ERROR_IDS = ("mixed-ndim", "column-mismatch")


def _python_jsd(*data, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.jsd(*data, approach="kernel", **kwargs)


def _outcome(backend, *data, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend(backend):
                value = im.jsd(*data, approach="kernel", **kwargs)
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
def captured_kernel_estimators(monkeypatch):
    instances = []
    original_init = KernelEntropyEstimator.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(KernelEntropyEstimator, "__init__", recording_init)
    return instances


def _kernel_wires(*arrays):
    return tuple(continuous_variable_descriptor(value).wire for value in arrays)


def _call_rows(native_spy):
    return [
        args[0][0][1]
        for name, args, _ in native_spy.arguments
        if name == "kernel_entropy_global"
    ]


def _kernel_estimators(*data, **kwargs):
    pooled = KernelEntropyEstimator(np.concatenate(data, axis=0), **kwargs)
    marginals = tuple(KernelEntropyEstimator(value, **kwargs) for value in data)
    return pooled, marginals


# --- Direct adapter preparation and execution -----------------------------


def test_prepare_kernel_jsd_direct_validation_precedes_native_load(monkeypatch):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("adapter validation must not load native"),
    )
    estimator = KernelEntropyEstimator(P, bandwidth=0.5, kernel="box")

    with pytest.raises(ValueError, match="pooled estimator and at least one marginal"):
        kernel_jsd_module.prepare_kernel_jsd((), selected_backend="auto")
    with pytest.raises(ValueError, match="pooled estimator and at least one marginal"):
        kernel_jsd_module.prepare_kernel_jsd((estimator,), selected_backend="auto")
    with pytest.raises(TypeError, match="KernelEntropyEstimator"):
        kernel_jsd_module.prepare_kernel_jsd(
            (estimator, SimpleNamespace()), selected_backend="auto"
        )
    with pytest.raises(ValueError, match="Invalid backend"):
        kernel_jsd_module.prepare_kernel_jsd(
            (estimator, estimator), selected_backend="invalid"
        )


def test_prepare_kernel_jsd_python_selected_short_circuits_before_load(monkeypatch):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("selected python must not load native"),
    )
    assert kernel_jsd_module.prepare_kernel_jsd((), selected_backend="python") is None


@pytest.mark.parametrize("cross_first", (False, True), ids=("marginal", "pooled"))
def test_prepare_kernel_jsd_rejects_cross_entropy_components(
    monkeypatch, caplog, cross_first
):
    pooled = KernelEntropyEstimator(np.concatenate((P, Q)), bandwidth=0.5, kernel="box")
    cross = KernelEntropyEstimator(P, Q, bandwidth=0.5, kernel="box")
    estimators = (cross, pooled) if cross_first else (pooled, cross)
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("cross-entropy component rejection must not load native"),
    )
    assert (
        kernel_jsd_module.prepare_kernel_jsd(estimators, selected_backend="python")
        is None
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert (
            kernel_jsd_module.prepare_kernel_jsd(estimators, selected_backend="auto")
            is None
        )
    assert _warning_messages(caplog) == []

    with (
        caplog.at_level("WARNING"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="single-input kernel entropy estimators",
        ),
    ):
        kernel_jsd_module.prepare_kernel_jsd(estimators, selected_backend="rust")
    assert _warning_messages(caplog) == []


@pytest.mark.parametrize("soft_first", (False, True), ids=("hard-first", "soft-first"))
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_prepare_kernel_jsd_deferred_hard_rejection_precedes_soft_in_either_order(
    fake_native, caplog, selected_backend, soft_first
):
    soft = KernelEntropyEstimator(SOFT_REPRO, bandwidth=0.5, kernel="box")
    hard = KernelEntropyEstimator(HARD_REPRO, bandwidth=0.5, kernel="box")
    estimators = (soft, hard) if soft_first else (hard, soft)
    fake_native.reset_calls()
    caplog.clear()

    with (
        caplog.at_level("WARNING"),
        im.backend(selected_backend),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="non-contiguous multi-dimensional input",
        ),
    ):
        kernel_jsd_module.prepare_kernel_jsd(
            estimators, selected_backend=selected_backend
        )

    assert fake_native.kernel_global_calls == 0
    assert _warning_messages(caplog) == []


def test_prepare_kernel_jsd_all_soft_rejections_warn_once_and_fallback(
    fake_native, caplog
):
    first = KernelEntropyEstimator(SOFT_REPRO, bandwidth=0.5, kernel="box")
    second = KernelEntropyEstimator(SOFT_REPRO.copy(), bandwidth=0.5, kernel="box")
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"):
        prepared = kernel_jsd_module.prepare_kernel_jsd(
            (first, second), selected_backend="auto"
        )

    assert prepared is None
    assert fake_native.kernel_global_calls == 0
    messages = [
        message
        for message in _warning_messages(caplog)
        if "using the Python backend instead" in message
    ]
    assert len(messages) == 1
    assert "does not support dtype" in messages[0]

    caplog.clear()
    with (
        caplog.at_level("WARNING"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        kernel_jsd_module.prepare_kernel_jsd((first, second), selected_backend="rust")
    assert _warning_messages(caplog) == []
    assert fake_native.kernel_global_calls == 0


def test_prepare_kernel_jsd_prepares_all_components_without_native_calls(fake_native):
    pooled, marginals = _kernel_estimators(P, Q, bandwidth=0.5, kernel="box")
    fake_native.reset_calls()

    with im.backend("auto"):
        prepared = kernel_jsd_module.prepare_kernel_jsd((pooled, *marginals))

    assert isinstance(prepared, kernel_jsd_module.PreparedKernelJSD)
    assert prepared.marginal_count == 2
    assert len(prepared.composite) == 3
    assert fake_native.kernel_global_calls == 0
    assert fake_native.kernel_local_calls == 0
    expected = _python_jsd(P, Q, bandwidth=0.5, kernel="box")
    assert prepared.execute() == pytest.approx(expected)
    assert fake_native.kernel_global_calls == 3


def test_prepare_kernel_jsd_retains_owners_until_prepared_is_dropped(fake_native):
    p = P.copy()
    q = Q.copy()
    expected = _python_jsd(p, q, bandwidth=0.5, kernel="box")
    p_ref = weakref.ref(p)
    q_ref = weakref.ref(q)
    pooled, marginals = _kernel_estimators(p, q, bandwidth=0.5, kernel="box")
    prepared = kernel_jsd_module.prepare_kernel_jsd(
        (pooled, *marginals), selected_backend="auto"
    )
    assert prepared is not None
    assert prepared.execute() == pytest.approx(expected)

    del pooled, marginals, p, q
    gc.collect()
    assert p_ref() is not None
    assert q_ref() is not None
    assert prepared.execute() == pytest.approx(expected)

    del prepared
    gc.collect()
    assert p_ref() is None
    assert q_ref() is None


def test_prepared_kernel_jsd_uses_pooled_minus_uniform_marginal_mean():
    class _Composite:
        def execute(self):
            return (
                BackendResult(5.0, None, "rust"),
                BackendResult(1.0, None, "rust"),
                BackendResult(2.0, None, "rust"),
            )

    prepared = kernel_jsd_module.PreparedKernelJSD(_Composite(), 2)
    assert prepared.execute() == pytest.approx(3.5)


# --- Fake native parity and semantics -------------------------------------


@pytest.mark.parametrize("data", DATASET_CASES, ids=DATASET_IDS)
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_fake_native_kernel_jsd_matches_python_and_calls_components(
    fake_native, selected_backend, kernel, data
):
    expected = _python_jsd(*data, bandwidth=0.5, kernel=kernel)
    fake_native.reset_calls()

    with im.backend(selected_backend):
        value = im.jsd(*data, approach="kernel", bandwidth=0.5, kernel=kernel)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.kernel_global_calls == len(data) + 1
    assert fake_native.kernel_call_rows == [
        sum(len(item) for item in data),
        *[len(item) for item in data],
    ]
    assert fake_native.kernel_local_calls == 0
    assert fake_native.kernel_cross_global_calls == 0


def test_fake_native_kernel_jsd_negative_result_and_unequal_length_weights(fake_native):
    expected = _python_jsd(NEGATIVE_P, NEGATIVE_Q, bandwidth=0.5, kernel="box")
    assert expected < 0.0
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(
            NEGATIVE_P,
            NEGATIVE_Q,
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )

    assert value < 0.0
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.kernel_call_rows == [
        len(NEGATIVE_P) + len(NEGATIVE_Q),
        len(NEGATIVE_P),
        len(NEGATIVE_Q),
    ]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_fake_native_kernel_jsd_base_scaling_matches_python(fake_native, kernel, base):
    expected = _python_jsd(P, Q, R, bandwidth=0.5, kernel=kernel, base=base)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(
            P, Q, R, approach="kernel", bandwidth=0.5, kernel=kernel, base=base
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.kernel_global_calls == 4


@pytest.mark.parametrize("base", UNSUPPORTED_BASES)
def test_fake_native_kernel_jsd_unsupported_base_auto_falls_back(
    fake_native, caplog, base
):
    expected = _outcome("python", P, Q, bandwidth=0.5, kernel="box", base=base)
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"):
        actual = _outcome("auto", P, Q, bandwidth=0.5, kernel="box", base=base)

    _assert_same_outcome(expected, actual)
    assert fake_native.kernel_global_calls == 0
    assert not any(
        "using the Python backend instead" in message
        for message in _warning_messages(caplog)
    )


@pytest.mark.parametrize("base", UNSUPPORTED_BASES)
def test_fake_native_kernel_jsd_unsupported_base_rust_raises(fake_native, caplog, base):
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        with pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ):
            with im.backend("rust"):
                im.jsd(
                    P,
                    Q,
                    approach="kernel",
                    bandwidth=0.5,
                    kernel="box",
                    base=base,
                )

    assert fake_native.kernel_global_calls == 0
    assert not any(
        "using the Python backend instead" in message
        for message in _warning_messages(caplog)
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_fake_native_kernel_jsd_one_input_evaluates_pooled_and_marginal(
    fake_native, kernel
):
    expected = _python_jsd(P, bandwidth=0.5, kernel=kernel, base=2)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(P, approach="kernel", bandwidth=0.5, kernel=kernel, base=2)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert value == pytest.approx(0.0)
    assert fake_native.kernel_global_calls == 2
    assert fake_native.kernel_call_rows == [len(P), len(P)]


@pytest.mark.parametrize("selected_backend", ("python", "auto", "rust"))
def test_zero_inputs_raise_before_prepare_and_native_load(
    monkeypatch, selected_backend
):
    monkeypatch.setattr(
        jsd_module,
        "prepare_kernel_jsd",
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
        im.jsd(approach="kernel", bandwidth=0.5, kernel="box")


@pytest.mark.parametrize("extra_kwargs", INVALID_KWARGS, ids=INVALID_KWARGS_IDS)
@pytest.mark.parametrize("selected_backend", ("auto", "rust"))
def test_kernel_jsd_invalid_keywords_error_before_prepare_and_native_load(
    monkeypatch, selected_backend, extra_kwargs
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(TypeError) as python_error:
            im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box", **extra_kwargs)
    monkeypatch.setattr(
        jsd_module,
        "prepare_kernel_jsd",
        lambda *args, **kwargs: pytest.fail("invalid kwargs must not prepare"),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("invalid kwargs must not load native"),
    )

    with im.backend(selected_backend), pytest.raises(TypeError) as native_error:
        im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box", **extra_kwargs)
    assert str(native_error.value) == str(python_error.value)


@pytest.mark.parametrize("data", CONCATENATE_ERROR_CASES, ids=CONCATENATE_ERROR_IDS)
@pytest.mark.parametrize("selected_backend", ("python", "auto", "rust"))
def test_kernel_jsd_concatenate_errors_precede_prepare_and_native_load(
    monkeypatch, selected_backend, data
):
    expected = _outcome("python", *data, bandwidth=0.5, kernel="box")
    monkeypatch.setattr(
        jsd_module,
        "prepare_kernel_jsd",
        lambda *args, **kwargs: pytest.fail("concat errors must not prepare"),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("concat errors must not load native"),
    )

    actual = _outcome(selected_backend, *data, bandwidth=0.5, kernel="box")
    _assert_same_outcome(expected, actual)


# --- Workers, validation order and policies --------------------------------


@pytest.mark.parametrize(
    "workers,expected_argument",
    [(1, 1), (2, 2), (-1, None), (None, None), ("omitted", 1)],
)
def test_fake_native_kernel_jsd_worker_modes_match_python(
    fake_native, workers, expected_argument
):
    kwargs = {"bandwidth": 0.5, "kernel": "gaussian", "base": 2}
    if workers != "omitted":
        kwargs["workers"] = workers
    expected = _python_jsd(P, Q, **kwargs)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.jsd(P, Q, approach="kernel", **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.kernel_global_calls == 3
    assert fake_native.kernel_args == (0.5, "gaussian", expected_argument, False)


@pytest.mark.parametrize("workers", INVALID_WORKERS)
def test_fake_native_kernel_jsd_invalid_workers_auto_falls_back_once(
    fake_native, caplog, workers
):
    expected = _outcome(
        "python",
        P,
        Q,
        bandwidth=0.5,
        kernel="box",
        workers=workers,
    )
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"):
        actual = _outcome(
            "auto",
            P,
            Q,
            bandwidth=0.5,
            kernel="box",
            workers=workers,
        )

    _assert_same_outcome(expected, actual)
    assert fake_native.kernel_global_calls == 0
    assert _warning_messages(caplog) == [
        "Native kernel entropy does not support this worker request, "
        "using the Python backend instead."
    ]


@pytest.mark.parametrize("workers", INVALID_WORKERS)
def test_fake_native_kernel_jsd_invalid_workers_rust_raises_without_warning(
    fake_native, caplog, workers
):
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        with pytest.raises(UnsupportedBackendOperationError, match="worker request"):
            with im.backend("rust"):
                im.jsd(
                    P,
                    Q,
                    approach="kernel",
                    bandwidth=0.5,
                    kernel="box",
                    workers=workers,
                )

    assert fake_native.kernel_global_calls == 0
    assert _warning_messages(caplog) == []


@pytest.mark.parametrize(
    "bandwidth,kernel,expected_message",
    [
        (0, "bad", "The bandwidth must be a positive number."),
        (-1, "Box", "The bandwidth must be a positive number."),
        ("bad", "box", "The bandwidth must be a positive number."),
        (True, "box", "The bandwidth must be a positive number."),
        (None, "box", "The bandwidth must be a positive number."),
        (0.5, "Box", "Unsupported kernel type: Box."),
        (0.5, "Gaussian", "Unsupported kernel type: Gaussian."),
        (0.5, "bad", "Unsupported kernel type: bad."),
        (0.5, None, "Unsupported kernel type: None."),
    ],
)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_kernel_jsd_bandwidth_and_kernel_validation_order(
    fake_native, selected_backend, bandwidth, kernel, expected_message
):
    fake_native.reset_calls()
    with (
        warnings.catch_warnings(),
        im.backend(selected_backend),
        pytest.raises(ValueError, match=expected_message),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.jsd(
            P,
            Q,
            approach="kernel",
            bandwidth=bandwidth,
            kernel=kernel,
            base=2,
        )
    assert fake_native.kernel_global_calls == 0


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_jsd_soft_dtype_auto_falls_back_with_one_warning(
    fake_native, caplog, kernel
):
    data = (SOFT_DTYPE_CASES[0], SOFT_DTYPE_CASES[0])
    expected = _outcome("python", *data, bandwidth=0.5, kernel=kernel)
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"):
        actual = _outcome("auto", *data, bandwidth=0.5, kernel=kernel)

    _assert_same_outcome(expected, actual)
    assert fake_native.kernel_global_calls == 0
    messages = [
        message
        for message in _warning_messages(caplog)
        if "using the Python backend instead" in message
    ]
    assert len(messages) == 1
    assert "does not support dtype" in messages[0]


@pytest.mark.parametrize(
    "bad_value",
    SOFT_DTYPE_CASES,
    ids=SOFT_DTYPE_IDS,
)
def test_kernel_jsd_soft_dtype_auto_policy_matches_python(
    fake_native, caplog, bad_value
):
    data = (bad_value, bad_value.copy())
    expected = _outcome("python", *data, bandwidth=0.5, kernel="box")
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"):
        actual = _outcome("auto", *data, bandwidth=0.5, kernel="box")

    _assert_same_outcome(expected, actual)
    messages = [
        message
        for message in _warning_messages(caplog)
        if "using the Python backend instead" in message
    ]
    assert len(messages) == 1
    assert "does not support dtype" in messages[0]
    assert fake_native.kernel_global_calls == 0


@pytest.mark.parametrize(
    "bad_value",
    SOFT_DTYPE_CASES,
    ids=SOFT_DTYPE_IDS,
)
def test_kernel_jsd_soft_dtype_rust_raises_without_warning(
    fake_native, caplog, bad_value
):
    data = (bad_value, bad_value.copy())
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"):
        with pytest.raises(
            UnsupportedBackendOperationError, match="does not support dtype"
        ):
            with im.backend("rust"):
                im.jsd(
                    *data,
                    approach="kernel",
                    bandwidth=0.5,
                    kernel="box",
                )
    assert _warning_messages(caplog) == []
    assert fake_native.kernel_global_calls == 0


@pytest.mark.parametrize("data", HARD_LAYOUT_CASES, ids=HARD_LAYOUT_IDS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_kernel_jsd_hard_layout_errors_without_fallback_or_warning(
    fake_native, caplog, selected_backend, data
):
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        with pytest.raises(UnsupportedBackendOperationError) as error:
            with im.backend(selected_backend):
                im.jsd(
                    *data,
                    approach="kernel",
                    bandwidth=0.5,
                    kernel="box",
                )

    assert "does not support" in str(error.value)
    assert fake_native.kernel_global_calls == 0
    assert _warning_messages(caplog) == []


@pytest.mark.parametrize("data", MASKED_HARD_CASES, ids=MASKED_HARD_IDS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_kernel_jsd_hard_layout_not_masked_by_earlier_soft_rejection(
    fake_native, caplog, selected_backend, data
):
    fake_native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"):
        with (
            im.backend(selected_backend),
            pytest.raises(
                UnsupportedBackendOperationError,
                match="non-contiguous multi-dimensional input",
            ),
        ):
            im.jsd(
                *data,
                approach="kernel",
                bandwidth=0.5,
                kernel="box",
            )

    assert fake_native.kernel_global_calls == 0
    assert _warning_messages(caplog) == []


# --- Soft fallback reuse, warnings and runtime errors ----------------------


def test_kernel_jsd_soft_fallback_warns_once_and_reuses_estimators(
    fake_native, captured_kernel_estimators, caplog, monkeypatch
):
    expected = _python_jsd(P, Q, R, bandwidth=0.5, kernel="box", workers=True)
    captured_kernel_estimators.clear()
    simple_calls = []
    original_simple = KernelEntropyEstimator._simple_entropy

    def counting_simple(self):
        simple_calls.append(self)
        return original_simple(self)

    monkeypatch.setattr(KernelEntropyEstimator, "_simple_entropy", counting_simple)
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(
            P, Q, R, approach="kernel", bandwidth=0.5, kernel="box", workers=True
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert len(captured_kernel_estimators) == 4
    assert len(simple_calls) == 4
    assert all(
        estimator.backend_used == "python" for estimator in captured_kernel_estimators
    )
    assert fake_native.kernel_global_calls == 0
    assert _warning_messages(caplog) == [
        "Native kernel entropy does not support this worker request, "
        "using the Python backend instead."
    ]


def test_kernel_jsd_later_component_soft_rejection_warns_once(fake_native, caplog):
    pooled, marginals = _kernel_estimators(P, Q, R, bandwidth=0.5, kernel="box")
    marginals[-1].bandwidth = float("nan")
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        prepared = kernel_jsd_module.prepare_kernel_jsd(
            (pooled, *marginals), selected_backend="auto"
        )

    assert prepared is None
    assert fake_native.kernel_global_calls == 0
    messages = [
        message
        for message in _warning_messages(caplog)
        if "using the Python backend instead" in message
    ]
    assert len(messages) == 1
    assert "non-finite bandwidth" in messages[0]


@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
@pytest.mark.parametrize("fail_on_call", (1, 2))
def test_native_runtime_error_propagates_without_retry_or_fallback(
    monkeypatch, caplog, selected_backend, fail_on_call
):
    class _BrokenNative(FakeLazyNative):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        def kernel_entropy_global(
            self, data, bandwidth, kernel, workers=None, force_cpu=False
        ):
            self.attempts += 1
            if self.attempts == fail_on_call:
                self.kernel_global_calls += 1
                raise RuntimeError("kernel jsd native failure")
            return super().kernel_entropy_global(
                data, bandwidth, kernel, workers, force_cpu
            )

    native = _BrokenNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native runtime error must not fall back"),
    )
    monkeypatch.setattr(
        KernelEntropyEstimator,
        "_simple_entropy",
        lambda self: pytest.fail("native runtime error must not calculate in Python"),
    )
    caplog.clear()

    with (
        caplog.at_level("WARNING"),
        im.backend(selected_backend),
        pytest.raises(RuntimeError, match="kernel jsd native failure"),
    ):
        im.jsd(P, Q, R, approach="kernel", bandwidth=0.5, kernel="box")

    assert native.attempts == fail_on_call
    assert native.kernel_global_calls == fail_on_call
    assert _warning_messages(caplog) == []


# --- Missing extension, capability and Python short circuit ----------------


def test_kernel_jsd_missing_native_extension_auto_fallback_and_rust_error(
    monkeypatch, caplog
):
    expected = _python_jsd(P, Q, bandwidth=0.5, kernel="box")
    monkeypatch.setattr(common, "load_native", lambda: None)
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box")
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert _warning_messages(caplog) == []

    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box")
    assert _warning_messages(caplog) == []


def test_kernel_jsd_missing_capability_auto_fallback_and_rust_error(
    monkeypatch, caplog
):
    class _MissingGlobalCapability(FakeLazyNative):
        CAPABILITIES = tuple(
            capability
            for capability in FakeLazyNative.CAPABILITIES
            if capability != "entropy.kernel.global"
        )

    native = _MissingGlobalCapability()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected = _python_jsd(P, Q, bandwidth=0.5, kernel="box")
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box")
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native.kernel_global_calls == 0

    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box")
    assert native.kernel_global_calls == 0
    assert _warning_messages(caplog) == []


def test_python_backend_kernel_jsd_does_not_prepare_or_load_native(monkeypatch):
    expected = _python_jsd(P, Q, bandwidth=0.5, kernel="box")
    monkeypatch.setattr(
        jsd_module,
        "prepare_kernel_jsd",
        lambda *args, **kwargs: pytest.fail(
            "Python backend kernel JSD must not prepare native"
        ),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("Python backend kernel JSD must not load native"),
    )

    with im.backend("python"):
        value = im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box")

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


# --- Real native parity, capabilities and edge cases -----------------------


@pytest.mark.parametrize("data", DATASET_CASES, ids=DATASET_IDS)
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_parity_and_call_order(
    native_spy, selected_backend, kernel, data
):
    expected = _python_jsd(*data, bandwidth=0.6, kernel=kernel)
    native_spy.reset()

    with im.backend(selected_backend):
        value = im.jsd(*data, approach="kernel", bandwidth=0.6, kernel=kernel)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == ["kernel_entropy_global"] * (len(data) + 1)
    assert _call_rows(native_spy) == [
        sum(len(item) for item in data),
        *[len(item) for item in data],
    ]


@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_real_native_kernel_jsd_base_scaling_matches_python(native_spy, base):
    expected = _python_jsd(P, Q, R, bandwidth=0.5, kernel="box", base=base)
    native_spy.reset()

    with im.backend("rust"):
        value = im.jsd(
            P, Q, R, approach="kernel", bandwidth=0.5, kernel="box", base=base
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == ["kernel_entropy_global"] * 4


@pytest.mark.parametrize(
    "workers,expected_argument",
    [(1, 1), (2, 2), (-1, None), (None, None), ("omitted", 1)],
)
def test_real_native_kernel_jsd_worker_modes_map_requested_counts(
    native_spy, workers, expected_argument
):
    kwargs = {"bandwidth": 0.5, "kernel": "gaussian", "base": 2}
    if workers != "omitted":
        kwargs["workers"] = workers
    expected = _python_jsd(P, Q, **kwargs)
    native_spy.reset()

    with im.backend("auto"):
        value = im.jsd(P, Q, approach="kernel", **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == ["kernel_entropy_global"] * 3
    worker_arguments = [
        args[3]
        for name, args, _ in native_spy.arguments
        if name == "kernel_entropy_global"
    ]
    assert worker_arguments == [expected_argument] * 3


@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_one_input_evaluates_pooled_and_marginal(
    native_spy, selected_backend
):
    expected = _python_jsd(P, bandwidth=0.5, kernel="box", base=2)
    native_spy.reset()

    with im.backend(selected_backend):
        value = im.jsd(P, approach="kernel", bandwidth=0.5, kernel="box", base=2)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert value == pytest.approx(0.0)
    assert native_spy.calls == ["kernel_entropy_global"] * 2
    assert _call_rows(native_spy) == [len(P), len(P)]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_singleton_box_and_gaussian_errors(
    native_spy, selected_backend, kernel
):
    native_spy.reset()
    if kernel == "box":
        with im.backend(selected_backend):
            value = im.jsd(
                SINGLE_SAMPLE,
                approach="kernel",
                bandwidth=1.0,
                kernel="box",
            )
        assert value == pytest.approx(0.0)
        assert native_spy.calls == ["kernel_entropy_global"] * 2
    else:
        with (
            im.backend(selected_backend),
            pytest.raises(
                ValueError,
                match=r"Gaussian kernel requires at least 2 samples, got 1",
            ),
        ):
            im.jsd(
                SINGLE_SAMPLE,
                approach="kernel",
                bandwidth=1.0,
                kernel="gaussian",
            )
        assert native_spy.calls == ["kernel_entropy_global"]


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_nonfinite_error_propagates(
    native_spy, selected_backend, kernel
):
    bad = P.copy()
    bad[3] = nan
    native_spy.reset()
    with (
        im.backend(selected_backend),
        pytest.raises(ValueError, match="data must be finite"),
    ):
        im.jsd(bad, Q, approach="kernel", bandwidth=0.5, kernel=kernel)
    assert native_spy.calls == ["kernel_entropy_global"]


@pytest.mark.parametrize("empty", (array([], dtype=float64), []))
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_empty_error_without_native_calls(
    native_spy, selected_backend, kernel, empty
):
    native_spy.reset()
    with (
        im.backend(selected_backend),
        pytest.raises(ValueError, match="kernel estimator requires non-empty data"),
    ):
        im.jsd(empty, empty, approach="kernel", bandwidth=0.5, kernel=kernel)
    assert native_spy.calls == []


@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_constant_gaussian_rank_zero_error(
    native_spy, selected_backend
):
    native_spy.reset()
    with (
        im.backend(selected_backend),
        pytest.raises(
            ValueError,
            match=r"Gaussian covariance has effective rank zero",
        ),
    ):
        im.jsd(
            np.ones(4),
            np.ones(3),
            approach="kernel",
            bandwidth=1.0,
            kernel="gaussian",
        )
    assert native_spy.calls == ["kernel_entropy_global"]


def test_real_native_kernel_jsd_vectorized_nonfinite_error_propagates(
    native_spy, monkeypatch
):
    bad = array([[0.0, 1.0], [2.0, np.inf], [4.0, 5.0]], dtype=float64)
    native_spy.reset()
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native runtime error must not fall back"),
    )
    monkeypatch.setattr(
        KernelEntropyEstimator,
        "_simple_entropy",
        lambda self: pytest.fail("native runtime error must not calculate in Python"),
    )
    with (
        im.backend("auto"),
        pytest.raises(ValueError, match="data must be finite"),
    ):
        im.jsd(bad, MATRIX_Q, approach="kernel", bandwidth=0.5, kernel="box")
    assert native_spy.calls == ["kernel_entropy_global"]


def test_real_native_kernel_jsd_partial_runtime_error_does_not_retry(
    native_spy, monkeypatch
):
    native_spy.reset()
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native runtime error must not fall back"),
    )
    monkeypatch.setattr(
        KernelEntropyEstimator,
        "_simple_entropy",
        lambda self: pytest.fail("native runtime error must not calculate in Python"),
    )
    with (
        im.backend("auto"),
        pytest.raises(
            ValueError,
            match=r"Gaussian covariance has effective rank zero",
        ),
    ):
        im.jsd(
            P,
            np.zeros(4),
            approach="kernel",
            bandwidth=1.0,
            kernel="gaussian",
        )
    assert native_spy.calls == [
        "kernel_entropy_global",
        "kernel_entropy_global",
        "kernel_entropy_global",
    ]


@pytest.mark.parametrize("kernel", KERNELS)
def test_real_native_kernel_jsd_dimension_32_parity(native_spy, kernel):
    expected = _python_jsd(DIM_32_P, DIM_32_Q, bandwidth=1.0, kernel=kernel)
    native_spy.reset()

    with im.backend("rust"):
        value = im.jsd(
            DIM_32_P, DIM_32_Q, approach="kernel", bandwidth=1.0, kernel=kernel
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == ["kernel_entropy_global"] * 3


@pytest.mark.parametrize("kernel", KERNELS)
def test_real_native_kernel_jsd_dimension_33_soft_fallback_and_rust_error(
    native_spy, caplog, kernel
):
    expected = _python_jsd(DIM_33_P, DIM_33_Q, bandwidth=1.0, kernel=kernel)
    native_spy.reset()
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.jsd(
            DIM_33_P, DIM_33_Q, approach="kernel", bandwidth=1.0, kernel=kernel
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == []
    assert _warning_messages(caplog) == [
        "Native kernel entropy supports at most 32 dimensions per density space, "
        "using the Python backend instead."
    ]

    caplog.clear()
    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="supports at most 32 dimensions",
        ),
    ):
        im.jsd(DIM_33_P, DIM_33_Q, approach="kernel", bandwidth=1.0, kernel=kernel)
    assert native_spy.calls == []
    assert _warning_messages(caplog) == []


@pytest.mark.parametrize(
    "data,kernel",
    [
        ((STRIDED, array([0.2, 0.7, 0.4, 0.9], dtype=float64)), "gaussian"),
        (
            (
                array([0, 1, 2, 1, 0, 2], dtype=int32),
                array([0, 2, 1, 1, 0, 2, 2], dtype=int32),
            ),
            "gaussian",
        ),
        (
            (
                array([0, 1, 2, 1, 0, 2], dtype=uint64),
                array([0, 2, 1, 1, 0, 2, 2], dtype=uint64),
            ),
            "gaussian",
        ),
        (
            (
                array([True, False, True, True, False, True]),
                array([False, True, False, True, True, False]),
            ),
            "box",
        ),
        (
            (
                array([0.1, 0.5, 0.9, 0.3], dtype=float32),
                array([0.2, 0.7, 0.4, 0.8, 0.6], dtype=float32),
            ),
            "gaussian",
        ),
    ],
    ids=["strided", "int32", "uint64", "bool", "float32"],
)
def test_real_native_kernel_jsd_supported_numeric_inputs_parity(
    native_spy, data, kernel
):
    expected = _python_jsd(*data, bandwidth=0.7, kernel=kernel)
    native_spy.reset()

    with im.backend("rust"):
        value = im.jsd(*data, approach="kernel", bandwidth=0.7, kernel=kernel)

    assert_allclose(value, expected, rtol=1e-8, atol=1e-9)
    assert native_spy.calls == ["kernel_entropy_global"] * 3


@pytest.mark.parametrize("selected_backend", SELECTED_BACKENDS)
def test_real_native_kernel_jsd_list_inputs_keep_python_conversion(
    native_spy, selected_backend
):
    data = ([0.1, 0.5, 0.9, 0.2], [0.2, 0.7, 0.4])
    expected = _python_jsd(*data, bandwidth=0.5, kernel="box")
    native_spy.reset()

    with im.backend(selected_backend):
        value = im.jsd(*data, approach="kernel", bandwidth=0.5, kernel="box")

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == ["kernel_entropy_global"] * 3
    assert _call_rows(native_spy) == [7, 4, 3]


def test_real_native_kernel_jsd_uses_existing_entropy_capability_directly(
    require_native,
):
    assert "entropy.kernel.global" in require_native.CAPABILITIES
    assert not any(
        capability.startswith("jsd.kernel")
        for capability in require_native.CAPABILITIES
    )
    pooled = np.concatenate((P, Q))
    pooled_wire, p_wire, q_wire = _kernel_wires(pooled, P, Q)
    direct_pooled = require_native.kernel_entropy_global(pooled_wire, 0.5, "box", 1)
    direct_marginal = (
        require_native.kernel_entropy_global(p_wire, 0.5, "box", 1)
        + require_native.kernel_entropy_global(q_wire, 0.5, "box", 1)
    ) / 2
    expected_direct = direct_pooled - direct_marginal

    with im.backend("rust"):
        value = im.jsd(P, Q, approach="kernel", bandwidth=0.5, kernel="box", workers=1)

    assert_allclose(value, expected_direct, rtol=1e-12, atol=1e-12)


# --- Structural guards and source checks -----------------------------------


@pytest.mark.parametrize(
    "case",
    [(P, Q), (MATRIX_P, MATRIX_Q)],
    ids=("1d", "2d"),
)
@pytest.mark.parametrize("kernel", KERNELS)
def test_real_native_kernel_jsd_paths_avoid_python_calculation_and_prep(
    native_spy, prep_guard, monkeypatch, case, kernel
):
    expected = _python_jsd(*case, bandwidth=0.5, kernel=kernel)
    snapshots = tuple(value.copy() for value in case)
    guard = prep_guard()
    native_spy.reset()
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native JSD must not call global_val"),
    )
    monkeypatch.setattr(
        KernelEntropyEstimator,
        "_simple_entropy",
        lambda self: pytest.fail("native JSD must not calculate in Python"),
    )
    monkeypatch.setattr(
        KernelEntropyEstimator,
        "_joint_entropy",
        lambda self: pytest.fail("native JSD must not calculate in Python"),
    )

    with im.backend("rust"):
        value = im.jsd(*case, approach="kernel", bandwidth=0.5, kernel=kernel)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    for current, snapshot in zip(case, snapshots):
        assert_array_equal(current, snapshot)
    assert native_spy.calls == ["kernel_entropy_global"] * (len(case) + 1)
    assert guard.calls == []


def test_kernel_jsd_adapter_source_avoids_python_scans_and_calculations():
    source = Path(kernel_jsd_module.__file__).read_text()
    for token in (
        ".unique(",
        ".dist_dict",
        "np.copy",
        "np.unique",
        "ascontiguousarray",
        "KDTree",
        "kde_probability_density_function",
        "column_stack",
        "isnan",
        "global_val(",
    ):
        assert token not in source
