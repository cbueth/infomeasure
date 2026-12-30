"""Real-extension and protocol tests for native kernel entropy operations."""

from io import UnsupportedOperation
import math
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from numpy import (
    array,
    ascontiguousarray,
    bool_,
    complex128,
    dtype as np_dtype,
    e,
    empty,
    float32,
    float64,
    frombuffer,
    full,
    inf,
    int8,
    int16,
    int32,
    int64,
    nan,
    ndarray,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.lib.stride_tricks import as_strided
from numpy.random import default_rng
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import kernel_entropy as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    NativeGroup,
    continuous_array_descriptor,
    continuous_variable_descriptor,
    discrete_array_descriptor,
    discrete_variable_descriptor,
)
from infomeasure.backends.models import LocalResult, NOT_APPLICABLE, ResultRequest
from infomeasure.backends.preparation import prepare_continuous_variable
from infomeasure.estimators.entropy import kernel as kernel_estimator_module
from infomeasure.estimators.entropy.kernel import KernelEntropyEstimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    CROSS_ENTROPY_LOCAL_VALUES_ERROR as _CROSS_LOCAL_MESSAGE,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

DATA = array(
    [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8, 1.1, 0.0, 0.4, 0.6],
    dtype=float64,
)
OTHER = array(
    [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9, -0.1, 0.5, 0.4, -0.2],
    dtype=float64,
)
P_CROSS = array([0.0, 0.4, 1.0, 1.6, 0.2, 0.9, -0.5], dtype=float64)
Q_CROSS = array(
    [0.1, 0.5, 1.1, 1.3, 0.3, -0.2, 0.8, 1.5, 0.0, 0.6, 1.0],
    dtype=float64,
)
MATRIX_2 = array(
    [
        [0.1, 0.2],
        [0.9, 0.5],
        [0.2, -0.3],
        [1.4, 0.7],
        [-0.3, 0.1],
        [0.5, -0.4],
        [0.3, 0.8],
        [-0.7, 0.2],
        [0.6, -0.1],
        [1.1, 0.4],
        [-0.2, 0.9],
        [0.8, -0.5],
    ],
    dtype=float64,
)
MATRIX_3 = array(
    [
        [0.1, 0.2, -0.4],
        [0.9, 0.5, 0.3],
        [0.2, -0.3, 0.8],
        [1.4, 0.7, -0.1],
        [-0.3, 0.1, 0.6],
        [0.5, -0.4, 0.2],
        [0.3, 0.8, -0.2],
        [-0.7, 0.2, 0.5],
        [0.6, -0.1, 0.9],
        [1.1, 0.4, -0.6],
        [-0.2, 0.9, 0.3],
        [0.8, -0.5, 0.1],
    ],
    dtype=float64,
)
MATRIX_2_P = array([[0.0, 0.3], [0.5, 1.0], [1.2, -0.2], [0.7, 0.4]], dtype=float64)
MATRIX_2_Q = array(
    [[0.1, 0.2], [0.4, 0.9], [1.1, 0.5], [0.8, -0.3], [0.2, 0.7], [1.3, 0.1]],
    dtype=float64,
)
NON_CONTIGUOUS_2D = array([[0.0, 1.0, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0]], dtype=float64)[
    :, ::2
]
FOREIGN_FLOAT64 = np_dtype(">f8" if sys.byteorder == "little" else "<f8")
FOREIGN_INT32 = np_dtype(">i4" if sys.byteorder == "little" else "<i4")

SUPPORTED_DTYPES = (
    bool_,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    float32,
    float64,
)


def _python_entropy(data, *, base="e", local=False, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="kernel", base=base, **kwargs
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _native_entropy(data, *, base="e", local=False, backend="rust", **kwargs):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="kernel", base=base, **kwargs
        )
        if local:
            value = estimator.global_val()
            local_values = estimator.local_vals()
            return value, local_values, estimator
        return estimator.global_val(), estimator


def _python_cross(p, q, *, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.cross_entropy(p, q, approach="kernel", base=base, **kwargs)


def _native_cross(p, q, *, base="e", backend="rust", **kwargs):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            p,
            q,
            measure="cross_entropy",
            approach="kernel",
            base=base,
            **kwargs,
        )
        return estimator.global_val(), estimator


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _assert_layout_message(message):
    assert "materialize or reshape" in message
    assert "tuple" in message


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

    def count_suffix(self, suffix):
        return sum(1 for name in self.calls if name.endswith(suffix))


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


# --- Descriptor layer and validation helpers ------------------------------


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_continuous_descriptor_accepts_numeric_dtypes_and_metadata(dtype):
    values = array([0, 1, 2, 1, 0, 2], dtype=dtype)
    descriptor = continuous_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.address == int(values.ctypes.data)
    assert descriptor.rows == len(values)
    assert descriptor.cols == 1
    assert descriptor.owner is values
    group = continuous_variable_descriptor(values)
    assert isinstance(group, NativeGroup)
    assert group.wire == (descriptor.wire,)


def test_continuous_descriptor_2d_and_joint_tuple_metadata():
    matrix = array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=float64)
    descriptor = continuous_array_descriptor(matrix)
    assert isinstance(descriptor, NativeArray)
    assert (descriptor.rows, descriptor.cols) == (3, 2)
    assert descriptor.row_stride == 16
    assert descriptor.col_stride == 8
    group = continuous_variable_descriptor(matrix)
    assert group.rows == 3
    assert group.column_count == 2

    tuple_group = continuous_variable_descriptor((DATA, OTHER))
    assert isinstance(tuple_group, NativeGroup)
    assert tuple_group.rows == len(DATA)
    assert tuple_group.column_count == 2
    assert len(tuple_group.wire) == 2
    mixed_group = continuous_variable_descriptor((DATA, MATRIX_2))
    assert mixed_group.column_count == 3
    prepared = prepare_continuous_variable(matrix)
    assert prepared.wire == group.wire


@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b", "a"], dtype="<U1"),
        array(["a", "b", "a"], dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j], dtype=complex128),
    ],
)
def test_continuous_descriptor_non_numeric_fallback_warning(bad_value):
    rejection = continuous_variable_descriptor(bad_value)
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is False
    assert "does not support dtype" in rejection.reason
    assert "does not support dtype" in rejection.warning
    assert "using the Python backend instead" in rejection.warning
    assert "numeric" in rejection.warning


@pytest.mark.parametrize(
    "bad_value",
    [
        NON_CONTIGUOUS_2D,
        zeros((2, 2, 2), dtype=float64),
        array([1.0, 2.0], dtype=FOREIGN_FLOAT64),
        array([1, 2, 1], dtype=FOREIGN_INT32),
    ],
)
def test_continuous_descriptor_numeric_layout_and_endian_hard_rejection(bad_value):
    rejection = continuous_variable_descriptor(bad_value)
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True
    assert rejection.warning is None
    if bad_value.dtype.itemsize and bad_value.dtype.isnative is False:
        assert "non-native byte order" in rejection.reason
    else:
        _assert_layout_message(rejection.reason)


def test_continuous_descriptor_edge_rejections():
    for bad_value, message in [
        ((), "at least one array"),
        ([1.0, 2.0], "numpy ndarray"),
        ((DATA, OTHER[:4]), "same number of rows"),
    ]:
        rejection = continuous_variable_descriptor(bad_value)
        assert isinstance(rejection, DescriptorRejection)
        assert message in rejection.reason


def test_adapter_helpers_validation_and_worker_mapping():
    estimator = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA,),
    )
    assert adapter._validate_kernel_entropy(estimator) is None
    assert adapter._validate_kernel_entropy(SimpleNamespace(base=0)) is not None
    assert adapter._is_entropy(estimator)
    assert not adapter._is_cross_entropy(estimator)
    value, rejection = adapter._parse_bandwidth(2)
    assert value == 2.0 and rejection is None
    value, rejection = adapter._parse_bandwidth(np.float32(0.5))
    assert value == pytest.approx(0.5) and rejection is None
    for bad in [0, -1, -inf, None, "1", True, np.bool_(True)]:
        with pytest.raises(ValueError, match="bandwidth must be a positive"):
            adapter._parse_bandwidth(bad)
    for bad in [nan, inf, 10**400]:
        value, rejection = adapter._parse_bandwidth(bad)
        assert value is None
        assert isinstance(rejection, DescriptorRejection)
        assert rejection.hard is False
        assert "bandwidth" in rejection.reason
        assert "using the Python backend instead" in rejection.warning
    for kernel in ["box", "gaussian"]:
        assert adapter._validate_kernel(kernel) == kernel
    for kernel in ["Box", "Gaussian", "bad", None, 1, ""]:
        with pytest.raises(ValueError, match="Unsupported kernel type"):
            adapter._validate_kernel(kernel)

    assert adapter._worker_request(SimpleNamespace(_requested_workers=1)) == 1
    assert adapter._worker_request(SimpleNamespace(_requested_workers=-1)) is None
    assert adapter._worker_request(SimpleNamespace(_requested_workers=None)) is None
    assert adapter._worker_request(SimpleNamespace(_requested_workers=3)) == 3
    assert adapter._worker_request(SimpleNamespace(_requested_workers=np.int64(4))) == 4
    for bad, message in [
        (0, "Invalid number of workers 0"),
        (-2, "Invalid number of workers -2"),
        (1.5, "positive integer"),
        ("2", "positive integer"),
        (True, "positive integer"),
    ]:
        with pytest.raises(ValueError, match=message):
            adapter._worker_request(SimpleNamespace(_requested_workers=bad))

    prepared = adapter._prepare_kernel_entropy(estimator)
    assert isinstance(prepared, adapter._PreparedKernelEntropy)
    assert prepared.rows == len(DATA)
    assert prepared.bandwidth == 0.5
    assert prepared.kernel == "box"
    assert prepared.workers == 1

    cross_est = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="gaussian",
        _requested_workers=-1,
        _native_raw_inputs=lambda: (P_CROSS, Q_CROSS),
    )
    assert adapter._is_cross_entropy(cross_est)
    assert not adapter._is_entropy(cross_est)
    assert adapter._validate_kernel_cross_entropy(cross_est) is None
    prepared_cross = adapter._prepare_kernel_cross_entropy(cross_est)
    assert isinstance(prepared_cross, adapter._PreparedKernelCross)
    assert prepared_cross.p_rows == len(P_CROSS)
    assert prepared_cross.q_rows == len(Q_CROSS)
    assert prepared_cross.workers is None

    empty_raw = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: None,
    )
    assert adapter._prepare_kernel_entropy(empty_raw) is NOT_APPLICABLE
    assert adapter._prepare_kernel_cross_entropy(empty_raw) is NOT_APPLICABLE

    wrong_count = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA, OTHER),
    )
    assert adapter._prepare_kernel_entropy(wrong_count) is NOT_APPLICABLE
    wrong_count._native_raw_inputs = lambda: (DATA,)
    assert adapter._prepare_kernel_cross_entropy(wrong_count) is NOT_APPLICABLE


def test_adapter_prepare_rejections_and_error_precedence():
    def estimator(**overrides):
        attrs = dict(
            base="e",
            bandwidth=0.5,
            kernel="box",
            _requested_workers=1,
            _native_raw_inputs=lambda: (DATA,),
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    issue = adapter._prepare_kernel_entropy(
        estimator(_native_raw_inputs=lambda: (array(["a", "b"]),))
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "does not support dtype" in issue.reason

    issue = adapter._prepare_kernel_entropy(
        estimator(_native_raw_inputs=lambda: (NON_CONTIGUOUS_2D,))
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True

    with pytest.raises(ValueError, match="kernel estimator requires non-empty"):
        adapter._prepare_kernel_entropy(
            estimator(_native_raw_inputs=lambda: (array([], dtype=float64),))
        )
    with pytest.raises(ValueError, match="The bandwidth must be a positive"):
        adapter._prepare_kernel_entropy(
            estimator(bandwidth=0, _native_raw_inputs=lambda: (array([]),))
        )
    with pytest.raises(ValueError, match="Unsupported kernel type: bad"):
        adapter._prepare_kernel_entropy(estimator(kernel="bad"))

    cross = estimator(_native_raw_inputs=lambda: (P_CROSS, Q_CROSS))
    assert isinstance(
        adapter._prepare_kernel_cross_entropy(cross), adapter._PreparedKernelCross
    )

    with pytest.raises(ValueError, match="kernel estimator requires non-empty data"):
        adapter._prepare_kernel_cross_entropy(
            estimator(_native_raw_inputs=lambda: (P_CROSS, array([], dtype=float64)))
        )
    with pytest.raises(ValueError, match="query points must not be empty"):
        adapter._prepare_kernel_cross_entropy(
            estimator(_native_raw_inputs=lambda: (array([], dtype=float64), Q_CROSS))
        )
    with pytest.raises(ValueError, match="same number of dimensions"):
        adapter._prepare_kernel_cross_entropy(
            estimator(
                _native_raw_inputs=lambda: (
                    array([[0.0, 1.0]]),
                    array([[0.0, 1.0, 2.0]]),
                )
            )
        )

    hard_p = array([1.0, 2.0], dtype=FOREIGN_FLOAT64)
    rejection = adapter._prepare_kernel_cross_entropy(
        estimator(_native_raw_inputs=lambda: (hard_p, DATA))
    )
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True

    error = adapter._cross_local_error()
    assert isinstance(error, UnsupportedOperation)
    assert str(error) == _CROSS_LOCAL_MESSAGE


# --- Real native capabilities and direct ABI ------------------------------


def test_native_kernel_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "entropy.kernel.global",
        "entropy.kernel.local",
        "cross_entropy.kernel.global",
    } <= capabilities
    for name in (
        "kernel_entropy_global",
        "kernel_entropy_local",
        "kernel_cross_entropy_global",
    ):
        assert callable(getattr(require_native, name))


def test_native_kernel_direct_abi_and_output_scaling(require_native):
    data_wire = _wire(DATA)
    expected_global = _python_entropy(DATA, bandwidth=0.7, kernel="box")
    expected_local = _python_entropy(DATA, bandwidth=0.7, kernel="box", local=True)[1]
    assert require_native.kernel_entropy_global(data_wire, 0.7, "box") == pytest.approx(
        expected_global
    )
    assert require_native.kernel_entropy_global(
        data_wire, 0.7, "box", 1, True
    ) == pytest.approx(expected_global)
    assert require_native.kernel_entropy_global(
        data_wire, 0.7, "box", -1, False
    ) == pytest.approx(expected_global)

    output = full(len(DATA), 424242.0, dtype=float64)
    global_value = require_native.kernel_entropy_local(
        data_wire,
        0.7,
        "box",
        int(output.ctypes.data),
        1.0,
    )
    assert_allclose(output, expected_local)
    assert global_value == pytest.approx(expected_global)

    scaled = full(len(DATA), 424242.0, dtype=float64)
    scaled_global = require_native.kernel_entropy_local(
        data_wire,
        0.7,
        "box",
        int(scaled.ctypes.data),
        2.0,
        1,
    )
    assert_allclose(scaled, expected_local * 2.0)
    assert scaled_global == pytest.approx(expected_global * 2.0)

    expected_cross = _python_cross(P_CROSS, Q_CROSS, bandwidth=0.7, kernel="gaussian")
    assert require_native.kernel_cross_entropy_global(
        _wire(P_CROSS),
        _wire(Q_CROSS),
        0.7,
        "gaussian",
        -1,
        True,
    ) == pytest.approx(expected_cross)


def test_native_kernel_direct_2d_tuple_strided_and_dtype_decoding(require_native):
    strided_storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0])
    strided = strided_storage[::2]
    expected = _python_entropy(strided, bandwidth=0.6, kernel="gaussian")
    assert require_native.kernel_entropy_global(
        _wire(strided), 0.6, "gaussian"
    ) == pytest.approx(expected)

    expected_2d = _python_entropy(MATRIX_2, bandwidth=0.8, kernel="box")
    assert require_native.kernel_entropy_global(
        _wire(MATRIX_2), 0.8, "box"
    ) == pytest.approx(expected_2d)

    tuple_data = (DATA, OTHER)
    expected_tuple = _python_entropy(tuple_data, bandwidth=0.8, kernel="gaussian")
    assert require_native.kernel_entropy_global(
        _wire(tuple_data), 0.8, "gaussian"
    ) == pytest.approx(expected_tuple)

    mixed = (DATA, MATRIX_2)
    expected_mixed = _python_entropy(mixed, bandwidth=0.6, kernel="gaussian")
    assert require_native.kernel_entropy_global(
        _wire(mixed), 0.6, "gaussian"
    ) == pytest.approx(expected_mixed)

    for dtype, values in [
        (bool_, [True, False, True, True, False, True]),
        (int16, [-3, 0, 5, 5, -3, 1]),
        (uint64, [0, 2**40, 2**40 + 1, 0, 2**40, 1]),
        (float32, [0.1, 0.7, -0.2, 0.7, 0.1, -0.5]),
    ]:
        native_data = array(values, dtype=dtype)
        expected_dtype = _python_entropy(native_data, bandwidth=0.5, kernel="box")
        assert require_native.kernel_entropy_global(
            _wire(native_data), 0.5, "box"
        ) == pytest.approx(expected_dtype, rel=1e-9, abs=1e-10)


def test_native_kernel_direct_output_pointer_and_error_validation(require_native):
    data_wire = _wire(DATA)
    output = zeros(len(DATA), dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.kernel_entropy_local(data_wire, 0.5, "box", 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.kernel_entropy_local(
            data_wire, 0.5, "box", int(output.ctypes.data) + 1, 1.0
        )
    with pytest.raises(ValueError, match="The bandwidth must be a positive"):
        require_native.kernel_entropy_global(data_wire, 0.0, "box")
    with pytest.raises(ValueError, match="The bandwidth must be a positive"):
        require_native.kernel_entropy_global(data_wire, nan, "box")
    with pytest.raises(ValueError, match="Unsupported kernel type: Box"):
        require_native.kernel_entropy_global(data_wire, 1.0, "Box")
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        require_native.kernel_entropy_global(data_wire, 1.0, "box", 0)
    with pytest.raises(ValueError, match="Invalid number of workers -2"):
        require_native.kernel_entropy_global(data_wire, 1.0, "box", -2)
    with pytest.raises(ValueError, match="Gaussian kernel requires at least 2"):
        require_native.kernel_entropy_global(
            _wire(array([1.0], dtype=float64)), 1.0, "gaussian"
        )
    with pytest.raises(ValueError, match="effective rank zero"):
        require_native.kernel_entropy_global(
            _wire(zeros(4, dtype=float64)), 1.0, "gaussian"
        )
    with pytest.raises(ValueError, match="same number of dimensions"):
        require_native.kernel_cross_entropy_global(
            _wire(P_CROSS),
            _wire(MATRIX_2),
            0.5,
            "box",
        )
    with pytest.raises(ValueError, match="data must be finite"):
        require_native.kernel_entropy_global(
            _wire(array([1.0, nan, 2.0], dtype=float64)), 1.0, "box"
        )
    with pytest.raises(ValueError, match="query points must not be empty"):
        require_native.kernel_cross_entropy_global(
            (((0, 0, 1, 11, 8, 0),)),
            _wire(Q_CROSS),
            0.5,
            "box",
        )
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        require_native.kernel_entropy_global(
            _wire(zeros((4, 33), dtype=float64)), 1.0, "box"
        )


# --- Public API parity ----------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        DATA,
        MATRIX_2,
        MATRIX_3,
        (DATA, OTHER),
        (DATA, MATRIX_2),
        (MATRIX_2, MATRIX_3),
    ],
    ids=["1d", "2d", "3d", "tuple-1d", "tuple-mixed", "tuple-2d"],
)
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_native_kernel_entropy_global_local_parity(
    require_native, native_spy, prep_guard, data, kernel, base
):
    expected_global = _python_entropy(data, bandwidth=0.7, kernel=kernel, base=base)
    expected_local = _python_entropy(
        data, bandwidth=0.7, kernel=kernel, base=base, local=True
    )[1]
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_entropy(data, bandwidth=0.7, kernel=kernel, base=base)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert local_values.shape == (
        len(data) if not isinstance(data, tuple) else len(data[0]),
    )
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1


@pytest.mark.parametrize(
    "p,q,kernel,base",
    [
        (P_CROSS, Q_CROSS, "box", "e"),
        (P_CROSS, Q_CROSS, "gaussian", "e"),
        (P_CROSS, Q_CROSS, "box", 2),
        (P_CROSS, Q_CROSS, "gaussian", 10),
        (P_CROSS, Q_CROSS, "gaussian", 3.7),
        (MATRIX_2_P, MATRIX_2_Q, "box", "e"),
        (MATRIX_2_P, MATRIX_2_Q, "gaussian", 2),
        (array([0.0]), Q_CROSS, "box", "e"),
        (array([0.0]), Q_CROSS, "gaussian", "e"),
    ],
)
def test_native_kernel_cross_entropy_parity(
    require_native, native_spy, prep_guard, p, q, kernel, base
):
    expected = _python_cross(p, q, bandwidth=0.8, kernel=kernel, base=base)
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_cross(p, q, bandwidth=0.8, kernel=kernel, base=base)
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_native_kernel_cross_local_unavailable_paths(require_native, native_spy):
    expected = _python_cross(P_CROSS, Q_CROSS, bandwidth=0.6, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kernel",
            bandwidth=0.6,
            kernel="box",
        )
        assert_allclose(estimator.global_val(), expected)
        with pytest.raises(UnsupportedOperation) as error:
            estimator.local_vals()
        assert str(error.value) == _CROSS_LOCAL_MESSAGE
        assert estimator.res_local is None
        assert estimator.res_global == pytest.approx(expected)

    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        local_first = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kernel",
            bandwidth=0.6,
            kernel="box",
        )
        with pytest.raises(UnsupportedOperation):
            local_first.local_vals()
        assert local_first.backend_used is None
        assert local_first.res_local is None
        assert local_first.res_global is None

        local_request = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kernel",
            bandwidth=0.6,
            kernel="box",
        )
        local_request._calculate_requested(ResultRequest.LOCAL)
        assert local_request.backend_used == "rust"
        assert local_request.res_local is None
        assert local_request.res_global == pytest.approx(expected)
        assert local_request._local.state == "unavailable_estimator"
        with pytest.raises(UnsupportedOperation) as error:
            raise local_request._local.unavailable_error()
        assert str(error.value) == _CROSS_LOCAL_MESSAGE


@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("global", 1, 1),
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_kernel_lazy_flow_and_caching(
    require_native,
    native_spy,
    prep_guard,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global = _python_entropy(
        (DATA, OTHER), bandwidth=0.5, kernel="gaussian", base=2
    )
    expected_local = _python_entropy(
        (DATA, OTHER), bandwidth=0.5, kernel="gaussian", base=2, local=True
    )[1]
    guard = prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            (DATA, OTHER),
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="gaussian",
            base=2,
        )
        if intent == "global":
            global_value = estimator.global_val()
            assert estimator.res_local is None
            assert native_spy.count_suffix("_global") == 1
            assert native_spy.count_suffix("_local") == 0
            local_values = estimator.local_vals()
        elif intent in ("local", "local_first"):
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
        else:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
        assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert cached_global == pytest.approx(global_value)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


def test_native_kernel_data_attribute_not_mutated_by_joint_native_path(require_native):
    raw = (DATA, OTHER)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        value = estimator.global_val()
        data_after = estimator.data
    expected = _python_entropy(raw, bandwidth=0.5, kernel="box")
    assert value == pytest.approx(expected)
    assert len(data_after) == 1
    assert isinstance(data_after[0], tuple)
    assert len(data_after[0]) == 2
    assert data_after[0][0].shape == (len(DATA), 1)
    assert data_after[0][1].shape == (len(OTHER), 1)

    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_estimator = im.estimator(
            raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        python_estimator.global_val()
        assert python_estimator.data[0].shape == (len(DATA), 2)


@pytest.mark.parametrize(
    "workers,requested",
    [(1, 1), (2, 2), (3, 3), (-1, -1), (None, None), ("omitted", 1)],
)
def test_native_kernel_worker_modes_parity_and_request_tracking(
    require_native, prep_guard, workers, requested
):
    kwargs = dict(bandwidth=0.5, kernel="gaussian", base=2)
    estimator_args = {} if workers == "omitted" else {"workers": workers}
    expected_global, expected_local = _python_entropy(DATA, local=True, **kwargs)
    guard = prep_guard()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kernel", **kwargs, **estimator_args
        )
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert estimator._requested_workers == requested
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize(
    "workers,requested,expected_argument",
    [
        (1, 1, 1),
        (2, 2, 2),
        (3, 3, 3),
        (-1, -1, None),
        (None, None, None),
        ("omitted", 1, 1),
    ],
)
def test_native_kernel_cross_entropy_worker_modes_parity(
    require_native,
    native_spy,
    prep_guard,
    workers,
    requested,
    expected_argument,
):
    kwargs = dict(bandwidth=0.6, kernel="gaussian", base=2)
    estimator_args = {} if workers == "omitted" else {"workers": workers}
    expected = _python_cross(P_CROSS, Q_CROSS, **kwargs)
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_cross(P_CROSS, Q_CROSS, **kwargs, **estimator_args)
    assert estimator.backend_used == "rust"
    assert estimator._requested_workers == requested
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == "kernel_cross_entropy_global"
    ]
    assert calls
    assert calls[-1][-1] == expected_argument
    assert guard.calls == []


def test_native_kernel_worker_mapping_uses_requested_not_resolved(
    require_native, native_spy
):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        all_cpu = im.estimator(
            DATA,
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
            workers=-1,
        )
        assert all_cpu._requested_workers == -1
        assert all_cpu.n_workers != -1
        all_cpu.global_val()
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == "kernel_entropy_global"
    ]
    assert calls
    assert calls[-1][3] is None

    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        serial = im.estimator(
            DATA,
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )
        serial.global_val()
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == "kernel_entropy_global"
    ]
    assert calls[-1][3] == 1

    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        scoped = im.estimator(
            DATA,
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
            workers=3,
        )
        scoped.global_val()
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == "kernel_entropy_global"
    ]
    assert calls[-1][3] == 3


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_native_kernel_supported_dtypes_parity(
    require_native, native_spy, prep_guard, dtype
):
    values = [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0]
    data = array(values, dtype=dtype)
    expected_global = _python_entropy(data, bandwidth=0.7, kernel="box")
    expected_local = _python_entropy(data, bandwidth=0.7, kernel="box", local=True)[1]
    guard = prep_guard()
    native_spy.reset()
    global_value, estimator = _native_entropy(data, bandwidth=0.7, kernel="box")
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize(
    "data",
    [
        array([0.1, 9.0, 0.6, 9.0, -0.2, 9.0, 0.9, 9.0, 0.4, 9.0, 0.7])[::2],
        array([0.1, 0.6, -0.2, 0.9, 0.4, 0.7])[::-1],
        array([True, False, False, True, True, False, True, False, False, True])[::2],
        array([1, 9, 2, 9, 1, 9, 3, 9, 2, 9, 1], dtype=int32)[::2],
    ],
    ids=["strided-f64", "reversed-f64", "strided-bool", "strided-i32"],
)
def test_native_kernel_strided_views_parity(require_native, prep_guard, data):
    kernel = "box" if data.dtype == np.bool_ else "gaussian"
    expected_global = _python_entropy(data, bandwidth=0.8, kernel=kernel)
    expected_local = _python_entropy(data, bandwidth=0.8, kernel=kernel, local=True)[1]
    guard = prep_guard()
    global_value, estimator = _native_entropy(data, bandwidth=0.8, kernel=kernel)
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


# --- Validation, policy, errors and fallback ------------------------------


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("bandwidth", [0, -1, -10, -inf, None, "1", True])
def test_native_kernel_invalid_bandwidth_errors(require_native, kernel, bandwidth):
    for backend in ("auto", "rust"):
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="The bandwidth must be a positive number."),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.entropy(
                DATA,
                approach="kernel",
                bandwidth=bandwidth,
                kernel=kernel,
            )


@pytest.mark.parametrize("kernel", ["invalid_kernel", None, 1, "Box", "Gaussian", ""])
def test_native_kernel_invalid_kernel_errors(require_native, kernel):
    for backend in ("auto", "rust"):
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(
                ValueError,
                match=f"Unsupported kernel type: {kernel}. Use 'gaussian' or 'box'.",
            ),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.entropy(DATA, approach="kernel", bandwidth=1.0, kernel=kernel)


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_empty_and_dimension_errors(require_native, kernel):
    for backend in ("auto", "rust"):
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="kernel estimator requires non-empty data"),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.entropy([], approach="kernel", bandwidth=1.0, kernel=kernel)
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="kernel estimator requires non-empty data"),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.entropy(
                zeros((0, 2)),
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="query points must not be empty"),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.cross_entropy(
                [],
                Q_CROSS,
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="kernel estimator requires non-empty data"),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.cross_entropy(
                P_CROSS,
                [],
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(
                ValueError,
                match="The data and at must have the same number of dimensions.",
            ),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.cross_entropy(
                array([[0.0, 1.0]]),
                array([[0.0, 1.0, 2.0]]),
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_degenerate_and_rank_zero_errors(require_native, kernel):
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(ValueError, match="kernel estimator requires non-empty data"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy([], approach="kernel", bandwidth=1.0, kernel=kernel)

    if kernel == "box":
        with warnings.catch_warnings(), im.backend("rust"):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                [1.0], measure="h", approach="kernel", bandwidth=1.0, kernel="box"
            )
            assert estimator.global_val() == pytest.approx(0.0)
            local_values = estimator.local_vals()
            assert local_values.shape == (1,)
            assert local_values[0] == pytest.approx(0.0)
    else:
        for backend in ("auto", "rust"):
            with (
                warnings.catch_warnings(),
                im.backend(backend),
                pytest.raises(
                    ValueError,
                    match=r"Gaussian kernel requires at least 2 samples, got 1",
                ),
            ):
                warnings.simplefilter("ignore", RuntimeWarning)
                im.entropy([1.0], approach="kernel", bandwidth=1.0, kernel="gaussian")
        for data in (
            array([1.0, 1.0, 1.0]),
            array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]),
        ):
            for backend in ("auto", "rust"):
                with (
                    warnings.catch_warnings(),
                    im.backend(backend),
                    pytest.raises(
                        ValueError,
                        match="Gaussian covariance has effective rank zero "
                        r"\(all eigenvalues <= 1e-10\), data are constant or degenerate",
                    ),
                ):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    im.entropy(
                        data,
                        approach="kernel",
                        bandwidth=1.0,
                        kernel="gaussian",
                    )


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_nonfinite_values_rejected_without_fallback(
    require_native, kernel, backend
):
    for bad_value in (nan, inf, -inf):
        data = array(DATA, dtype=float64)
        data[3] = bad_value
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                data,
                measure="h",
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
            with pytest.raises(ValueError, match="data must be finite"):
                estimator.global_val()
            assert estimator.backend_used is None

        matrix = array(MATRIX_2, dtype=float64)
        matrix[2, 1] = bad_value
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                (DATA, matrix),
                measure="h",
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
            with pytest.raises(ValueError, match="data must be finite"):
                estimator.global_val()
            assert estimator.backend_used is None

        q_bad = array(Q_CROSS, dtype=float64)
        q_bad[1] = bad_value
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                P_CROSS,
                q_bad,
                measure="cross_entropy",
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
            with pytest.raises(ValueError, match="data must be finite"):
                estimator.global_val()
            assert estimator.backend_used is None


@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
def test_native_kernel_invalid_base_policy(require_native, base):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            expected = im.entropy(
                DATA, approach="kernel", bandwidth=0.5, kernel="box", base=base
            )
            python_error = None
        except Exception as error:
            expected = None
            python_error = (type(error), str(error))
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                DATA,
                measure="h",
                approach="kernel",
                bandwidth=0.5,
                kernel="box",
                base=base,
            )
            value = estimator.global_val()
            auto_error = None
        except Exception as error:
            estimator = None
            value = None
            auto_error = (type(error), str(error))
    assert estimator is not None or python_error is not None
    if python_error is None:
        assert estimator.backend_used == "python"
        assert_allclose(value, expected, equal_nan=True)
    else:
        assert auto_error == python_error
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        im.estimator(
            DATA,
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
            base=base,
        ).global_val()


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "data",
    [
        NON_CONTIGUOUS_2D,
        zeros((2, 2, 2), dtype=float64),
        array([1.0, 2.0, 1.0], dtype=FOREIGN_FLOAT64),
        array([1, 2, 1], dtype=FOREIGN_INT32),
    ],
    ids=["column-sliced", "3d", "foreign-f64", "foreign-i32"],
)
def test_native_kernel_numeric_layout_hard_errors(require_native, backend, data):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(UnsupportedBackendOperationError) as error:
            im.entropy(data, approach="kernel", bandwidth=0.5, kernel="box")
    if data is NON_CONTIGUOUS_2D or data.ndim == 3:
        _assert_layout_message(str(error.value))
    else:
        assert "non-native byte order" in str(error.value)


@pytest.mark.parametrize(
    "bad_data",
    [
        array(["a", "b", "a", "b"], dtype="<U1"),
        array(["a", "b", "a", "b"], dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j, 2 + 0j], dtype=complex128),
    ],
)
def test_native_kernel_nonnumeric_fallback_and_rust_error(
    require_native, caplog, bad_data
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            expected = im.entropy(
                bad_data, approach="kernel", bandwidth=0.5, kernel="box"
            )
            python_error = None
        except Exception as error:
            expected = None
            python_error = (type(error), str(error))
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        try:
            estimator = im.estimator(
                bad_data,
                measure="h",
                approach="kernel",
                bandwidth=0.5,
                kernel="box",
            )
            value = estimator.global_val()
            auto_error = None
        except Exception as error:
            estimator = None
            value = None
            auto_error = (type(error), str(error))
    if python_error is None:
        assert estimator.backend_used == "python"
        assert_allclose(value, expected)
    else:
        assert auto_error == python_error
    assert any(
        "using the Python backend instead" in record.message
        and "does not support dtype" in record.message
        for record in caplog.records
    )
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        im.entropy(bad_data, approach="kernel", bandwidth=0.5, kernel="box")


def test_native_kernel_missing_extension_fallback_and_explicit_error(
    monkeypatch, require_native
):
    expected = _python_entropy(DATA, bandwidth=0.5, kernel="box")
    monkeypatch.setattr(common, "load_native", lambda: None)
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected)
    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.entropy(DATA, approach="kernel", bandwidth=0.5, kernel="box")


def test_native_kernel_runtime_error_does_not_fallback(monkeypatch, require_native):
    class BrokenNative:
        BINDING_API_VERSION = 2
        CAPABILITIES = (
            "entropy.kernel.global",
            "entropy.kernel.local",
            "cross_entropy.kernel.global",
        )

        @staticmethod
        def kernel_entropy_global(*args, **kwargs):
            raise RuntimeError("kernel native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        with pytest.raises(RuntimeError, match="kernel native failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


def test_native_kernel_missing_capability_falls_back_or_raises(monkeypatch):
    class GlobalOnlyNative(FakeLazyNative):
        CAPABILITIES = ("entropy.kernel.global",)

        def reset_calls(self):
            super().reset_calls()
            self.kernel_global_calls = 0

        def kernel_entropy_global(
            self, data, bandwidth, kernel, workers=None, force_cpu=False
        ):
            self.kernel_global_calls += 1
            return 1.0

    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_local = _python_entropy(DATA, bandwidth=0.5, kernel="box", local=True)[1]
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        local_first = im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        local_values = local_first.local_vals()
    assert local_first.backend_used == "python"
    assert_allclose(local_values, expected_local)
    assert native.kernel_global_calls == 0

    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        assert estimator.global_val() == pytest.approx(1.0)
        assert estimator.backend_used == "rust"
        with pytest.raises(
            UnsupportedOperation,
            match="not available for KernelEntropyEstimator from the Rust backend",
        ):
            estimator.local_vals()
    assert native.kernel_global_calls == 1

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        ).local_vals()


def test_fake_native_kernel_protocol_flow(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global = _python_entropy(DATA, bandwidth=0.5, kernel="box")
    expected_local = _python_entropy(DATA, bandwidth=0.5, kernel="box", local=True)[1]
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.backend_used == "rust"
        assert native.kernel_global_calls == 1
        local_values = estimator.local_vals()
    assert native.kernel_local_calls == 1
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)

    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        cross = im.cross_entropy(
            P_CROSS, Q_CROSS, approach="kernel", bandwidth=0.5, kernel="box"
        )
    assert cross == pytest.approx(
        _python_cross(P_CROSS, Q_CROSS, bandwidth=0.5, kernel="box")
    )
    assert native.kernel_cross_global_calls == 1


def test_native_kernel_registration_order_cross_before_entropy():
    from infomeasure.backends import registry

    registry.load_adapters()
    kernel_adapters = [
        (estimator_type, predicate)
        for estimator_type, predicate, _ in registry._ADAPTERS
        if estimator_type is KernelEntropyEstimator
    ]
    assert len(kernel_adapters) >= 2
    assert kernel_adapters[0][0] is KernelEntropyEstimator
    assert kernel_adapters[0][1] is adapter._is_cross_entropy
    assert kernel_adapters[1][1] is adapter._is_entropy


# --- Review remediation: fallback policies, precedence and attribute semantics ---


DATA_33 = default_rng(20261225).normal(size=(8, 33))
TUPLE_33 = tuple(DATA_33[:, index] for index in range(33))
P_CROSS_33 = default_rng(101).normal(size=(6, 33))
Q_CROSS_33 = default_rng(202).normal(size=(9, 33))


def _entropy_outcome(backend, data, *, base="e", local=True, **kwargs):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                data, measure="h", approach="kernel", base=base, **kwargs
            )
            global_value = estimator.global_val()
            local_values = estimator.local_vals() if local else None
            return estimator, global_value, local_values, None
        except Exception as error:
            return None, None, None, (type(error), str(error))


def _cross_outcome(backend, p, q, *, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                p,
                q,
                measure="cross_entropy",
                approach="kernel",
                base=base,
                **kwargs,
            )
            return estimator, estimator.global_val(), None, None
        except Exception as error:
            return None, None, None, (type(error), str(error))


def _assert_outcome_matches(native_outcome, python_outcome):
    native_estimator, native_global, native_local, native_error = native_outcome
    _, python_global, python_local, python_error = python_outcome
    if python_error is not None:
        assert native_error == python_error
        return
    assert native_error is None
    assert_allclose(native_global, python_global, rtol=1e-9, atol=1e-10, equal_nan=True)
    if python_local is not None:
        assert_allclose(
            native_local, python_local, rtol=1e-9, atol=1e-10, equal_nan=True
        )
    if native_estimator is not None:
        assert native_estimator.backend_used == "python"


def _assert_soft_warning(caplog, *fragments):
    messages = [record.message for record in caplog.records]
    assert any(
        all(fragment in message for fragment in fragments)
        and "using the Python backend instead" in message
        for message in messages
    ), messages


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("kind", ["2d", "tuple"])
def test_native_kernel_dimensions_above_32_soft_fallback(
    require_native, caplog, kernel, kind
):
    data = DATA_33 if kind == "2d" else TUPLE_33
    python_outcome = _entropy_outcome("python", data, bandwidth=0.8, kernel=kernel)
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _entropy_outcome("auto", data, bandwidth=0.8, kernel=kernel)
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "32 dimensions")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="32 dimensions"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(data, approach="kernel", bandwidth=0.8, kernel=kernel)


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_cross_dimensions_above_32_soft_fallback(
    require_native, caplog, kernel
):
    python_outcome = _cross_outcome(
        "python", P_CROSS_33, Q_CROSS_33, bandwidth=0.8, kernel=kernel
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _cross_outcome(
            "auto", P_CROSS_33, Q_CROSS_33, bandwidth=0.8, kernel=kernel
        )
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "32 dimensions")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="32 dimensions"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.cross_entropy(
            P_CROSS_33,
            Q_CROSS_33,
            approach="kernel",
            bandwidth=0.8,
            kernel=kernel,
        )


@pytest.mark.parametrize("order", ["soft-hard", "hard-soft"])
@pytest.mark.parametrize(
    "hard_component",
    [
        array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 3.0, 4.0, 5.0],
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 3.0, 4.0, 5.0],
            ],
            dtype=float64,
        )[:, ::2],
        array([1.0, 2.0, 1.0, 2.0], dtype=FOREIGN_FLOAT64),
    ],
    ids=["non-contiguous", "foreign-endian"],
)
def test_continuous_tuple_descriptor_prefers_hard_rejection(order, hard_component):
    soft_component = array(["a", "b", "a", "b"], dtype=object)
    value = (
        (soft_component, hard_component)
        if order == "soft-hard"
        else (hard_component, soft_component)
    )
    rejection = continuous_variable_descriptor(value)
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True
    assert rejection.warning is None
    if "byte order" in rejection.reason:
        assert "non-native byte order" in rejection.reason
    else:
        _assert_layout_message(rejection.reason)


def test_continuous_tuple_descriptor_preserves_first_soft_rejection():
    object_array = array(["a", "b"], dtype=object)
    complex_array = array([1 + 0j, 2 + 0j], dtype=complex128)
    first = continuous_variable_descriptor((object_array, complex_array))
    second = continuous_variable_descriptor((complex_array, object_array))
    assert isinstance(first, DescriptorRejection)
    assert isinstance(second, DescriptorRejection)
    assert first.hard is False and second.hard is False
    assert "object" in first.reason
    assert "complex128" in second.reason
    assert "using the Python backend instead" in first.warning
    assert "using the Python backend instead" in second.warning


def test_discrete_tuple_descriptor_prefers_hard_rejection_and_soft_order(monkeypatch):
    from infomeasure.backends import descriptors as descriptors_module

    soft_array = array([1, 2], dtype=int64)
    hard_array = array([3, 4], dtype=int64)
    soft = DescriptorRejection("soft rejection", "soft warning", hard=False)
    hard = DescriptorRejection("hard rejection", None, hard=True)

    def frontend(array_value, **kwargs):
        return hard if array_value is hard_array else soft

    monkeypatch.setattr(descriptors_module, "_describe_ndarray", frontend)
    for value in ((soft_array, hard_array), (hard_array, soft_array)):
        rejection = discrete_variable_descriptor(value)
        assert rejection is hard
    assert hard.hard is True

    monkeypatch.undo()
    first = discrete_variable_descriptor((array(["a", "b"]), array([1.0, 2.0])))
    second = discrete_variable_descriptor((array([1.0, 2.0]), array(["a", "b"])))
    assert isinstance(first, DescriptorRejection)
    assert isinstance(second, DescriptorRejection)
    assert first.hard is False and second.hard is False
    assert "label dtype" in first.reason
    assert "label dtype" in second.reason
    assert "using the Python backend instead" in first.warning
    assert "using the Python backend instead" in second.warning


@pytest.mark.parametrize(
    "kernel,data,bandwidth",
    [
        ("box", DATA, 1e-308),
        ("box", DATA, 1e308),
        ("box", MATRIX_2, 1e-200),
        ("box", MATRIX_2, 1e154),
        ("box", MATRIX_2, 1e200),
        ("gaussian", DATA, 1e-154),
        ("gaussian", DATA, 1e-200),
        ("gaussian", DATA, 1e200),
        ("gaussian", MATRIX_2, 1e-200),
        ("gaussian", MATRIX_2, 1e200),
    ],
)
def test_native_kernel_extreme_finite_bandwidth_soft_fallback(
    require_native, caplog, kernel, data, bandwidth
):
    python_outcome = _entropy_outcome(
        "python", data, bandwidth=bandwidth, kernel=kernel
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _entropy_outcome(
            "auto", data, bandwidth=bandwidth, kernel=kernel
        )
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "bandwidth")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(data, approach="kernel", bandwidth=bandwidth, kernel=kernel)


@pytest.mark.parametrize(
    "kernel,p,q,bandwidth",
    [
        ("box", P_CROSS, Q_CROSS, 1e-308),
        ("box", P_CROSS, Q_CROSS, 1e308),
        ("box", MATRIX_2_P, MATRIX_2_Q, 1e-200),
        ("box", MATRIX_2_P, MATRIX_2_Q, 1e200),
        ("gaussian", P_CROSS, Q_CROSS, 1e-200),
        ("gaussian", P_CROSS, Q_CROSS, 1e200),
        ("gaussian", MATRIX_2_P, MATRIX_2_Q, 1e-200),
        ("gaussian", MATRIX_2_P, MATRIX_2_Q, 1e200),
    ],
)
def test_native_kernel_cross_extreme_finite_bandwidth_soft_fallback(
    require_native, caplog, kernel, p, q, bandwidth
):
    python_outcome = _cross_outcome("python", p, q, bandwidth=bandwidth, kernel=kernel)
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _cross_outcome("auto", p, q, bandwidth=bandwidth, kernel=kernel)
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "bandwidth")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.cross_entropy(p, q, approach="kernel", bandwidth=bandwidth, kernel=kernel)


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("bandwidth", [nan, inf])
@pytest.mark.parametrize("kind", ["entropy", "cross"])
def test_native_kernel_nonfinite_bandwidth_soft_fallback(
    require_native, caplog, kernel, bandwidth, kind
):
    if kind == "entropy":
        python_outcome = _entropy_outcome(
            "python", DATA, bandwidth=bandwidth, kernel=kernel
        )
    else:
        python_outcome = _cross_outcome(
            "python", P_CROSS, Q_CROSS, bandwidth=bandwidth, kernel=kernel
        )
    caplog.clear()
    with caplog.at_level("WARNING"):
        if kind == "entropy":
            auto_outcome = _entropy_outcome(
                "auto", DATA, bandwidth=bandwidth, kernel=kernel
            )
        else:
            auto_outcome = _cross_outcome(
                "auto", P_CROSS, Q_CROSS, bandwidth=bandwidth, kernel=kernel
            )
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "non-finite bandwidth")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        if kind == "entropy":
            im.entropy(DATA, approach="kernel", bandwidth=bandwidth, kernel=kernel)
        else:
            im.cross_entropy(
                P_CROSS,
                Q_CROSS,
                approach="kernel",
                bandwidth=bandwidth,
                kernel=kernel,
            )


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_huge_int_bandwidth_soft_fallback(require_native, caplog, kernel):
    python_outcome = _entropy_outcome("python", DATA, bandwidth=10**400, kernel=kernel)
    assert python_outcome[3] is not None
    assert python_outcome[3][0] is OverflowError
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _entropy_outcome("auto", DATA, bandwidth=10**400, kernel=kernel)
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "bandwidth")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(DATA, approach="kernel", bandwidth=10**400, kernel=kernel)


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("workers", [0, -2, True, False, 1.5, "2"])
@pytest.mark.parametrize("kind", ["entropy", "cross"])
def test_native_kernel_unsupported_workers_soft_fallback(
    require_native, caplog, kernel, workers, kind
):
    if kind == "entropy":
        python_outcome = _entropy_outcome(
            "python", DATA, bandwidth=0.5, kernel=kernel, workers=workers
        )
    else:
        python_outcome = _cross_outcome(
            "python",
            P_CROSS,
            Q_CROSS,
            bandwidth=0.5,
            kernel=kernel,
            workers=workers,
        )
    caplog.clear()
    with caplog.at_level("WARNING"):
        if kind == "entropy":
            auto_outcome = _entropy_outcome(
                "auto", DATA, bandwidth=0.5, kernel=kernel, workers=workers
            )
        else:
            auto_outcome = _cross_outcome(
                "auto",
                P_CROSS,
                Q_CROSS,
                bandwidth=0.5,
                kernel=kernel,
                workers=workers,
            )
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "worker")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="worker"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        if kind == "entropy":
            im.entropy(
                DATA,
                approach="kernel",
                bandwidth=0.5,
                kernel=kernel,
                workers=workers,
            )
        else:
            im.cross_entropy(
                P_CROSS,
                Q_CROSS,
                approach="kernel",
                bandwidth=0.5,
                kernel=kernel,
                workers=workers,
            )


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "data",
    [array([1.0]), array([1.0, 1.0, 1.0])],
    ids=["n1", "constant"],
)
@pytest.mark.parametrize("workers", [0, -2, True, False])
def test_native_kernel_invalid_workers_preserve_python_error_precedence(
    require_native, caplog, kernel, data, workers
):
    python_outcome = _entropy_outcome(
        "python", data, bandwidth=0.5, kernel=kernel, workers=workers
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _entropy_outcome(
            "auto", data, bandwidth=0.5, kernel=kernel, workers=workers
        )
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "worker")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="worker"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(
            data,
            approach="kernel",
            bandwidth=0.5,
            kernel=kernel,
            workers=workers,
        )


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_none_workers_native_parity(require_native, prep_guard, kernel):
    expected_global, expected_local = _python_entropy(
        DATA, bandwidth=0.5, kernel=kernel, local=True
    )
    guard = prep_guard()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA,
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel=kernel,
            workers=None,
        )
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert estimator._requested_workers is None
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "value",
    [
        array(1.0),
        array(1),
        zeros((3, 0), dtype=float64),
        [[], []],
    ],
    ids=["scalar-float", "scalar-int", "n-by-0", "nested-empty"],
)
def test_native_kernel_zero_dimensional_and_zero_column_soft_fallback(
    require_native, caplog, kernel, value
):
    python_outcome = _entropy_outcome("python", value, bandwidth=1.0, kernel=kernel)
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _entropy_outcome("auto", value, bandwidth=1.0, kernel=kernel)
    _assert_outcome_matches(auto_outcome, python_outcome)
    _assert_soft_warning(caplog, "0-dimensional or zero-column")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="0-dimensional"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(value, approach="kernel", bandwidth=1.0, kernel=kernel)


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_zero_dimensional_cross_soft_fallback(
    require_native, caplog, kernel
):
    for p, q in (
        (array(1.0), Q_CROSS),
        (P_CROSS, array(1.0)),
        (zeros((3, 0), dtype=float64), zeros((4, 0), dtype=float64)),
    ):
        python_outcome = _cross_outcome("python", p, q, bandwidth=1.0, kernel=kernel)
        caplog.clear()
        with caplog.at_level("WARNING"):
            auto_outcome = _cross_outcome("auto", p, q, bandwidth=1.0, kernel=kernel)
        _assert_outcome_matches(auto_outcome, python_outcome)
        _assert_soft_warning(caplog, "0-dimensional or zero-column")
        with (
            warnings.catch_warnings(),
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError, match="0-dimensional"),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.cross_entropy(p, q, approach="kernel", bandwidth=1.0, kernel=kernel)


@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_cross_invalid_base_policy(require_native, base, kernel):
    python_outcome = _cross_outcome(
        "python", P_CROSS, Q_CROSS, bandwidth=0.5, kernel=kernel, base=base
    )
    auto_outcome = _cross_outcome(
        "auto", P_CROSS, Q_CROSS, bandwidth=0.5, kernel=kernel, base=base
    )
    _assert_outcome_matches(auto_outcome, python_outcome)
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.cross_entropy(
            P_CROSS,
            Q_CROSS,
            approach="kernel",
            bandwidth=0.5,
            kernel=kernel,
            base=base,
        )


def test_kernel_public_data_attribute_regular_semantics_and_inplace_mutation(
    require_native, prep_guard
):
    int_data = array([1, 2, 1, 3, 2, 1, 3, 2], dtype=int64)
    raw = int_data.copy()
    estimator = im.estimator(
        raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    assert "data" in estimator.__dict__
    assert estimator.__dict__["data"] is estimator.data
    assert not isinstance(KernelEntropyEstimator.__dict__.get("data"), property)
    assert len(estimator.data) == 1
    assert estimator.data[0].shape == (len(int_data), 1)
    assert estimator.data[0].dtype == int64

    updated = array([2, 1, 2, 1, 3, 1, 2, 3], dtype=int64)
    raw[:] = updated
    assert_allclose(estimator.data[0][:, 0], updated)
    expected = _python_entropy(updated, bandwidth=0.5, kernel="box")
    replacement = array([0.5, 1.5, -0.5, 0.25, 0.75, 1.25], dtype=float64)
    assigned = (replacement[:, None],)
    assigned_estimator = im.estimator(
        int_data, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    assigned_estimator.data = assigned
    assert assigned_estimator.data is assigned
    assert assigned_estimator.__dict__["data"] is assigned
    expected_assigned = _python_entropy(
        replacement[:, None], bandwidth=0.5, kernel="box"
    )
    guard = prep_guard()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = estimator.global_val()
        assigned_value = assigned_estimator.global_val()
    assert estimator.backend_used == "rust"
    assert assigned_estimator.backend_used == "rust"
    assert value == pytest.approx(expected)
    assert assigned_value == pytest.approx(expected_assigned)
    assert guard.calls == []

    deleted = im.estimator(
        int_data, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    del deleted.data
    assert "data" not in deleted.__dict__


def test_kernel_joint_data_shape_dtype_native_python_and_fallback_switching(
    require_native, caplog
):
    first = array([1, 2, 1, 3, 2, 1, 3, 2], dtype=int64)
    second = array([2, 1, 3, 1, 2, 3, 1, 2], dtype=int64)
    joint = (first, second)

    native = im.estimator(
        joint, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    native_before = native.data
    assert isinstance(native_before[0], tuple)
    assert len(native_before[0]) == 2
    assert all(part.shape == (len(first), 1) for part in native_before[0])
    assert all(part.dtype == int64 for part in native_before[0])
    expected_native = _python_entropy(joint, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert native.global_val() == pytest.approx(expected_native)
    assert native.data is native_before
    assert isinstance(native.data[0], tuple)
    assert all(part.shape == (len(first), 1) for part in native.data[0])
    assert all(part.dtype == int64 for part in native.data[0])

    python_estimator = im.estimator(
        joint, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert python_estimator.global_val() == pytest.approx(expected_native)
    assert python_estimator.data[0].shape == (len(first), 2)
    assert python_estimator.data[0].dtype == int64

    fallback = im.estimator(
        joint, measure="h", approach="kernel", bandwidth=1e-200, kernel="box"
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        fallback.global_val()
    assert fallback.backend_used == "python"
    assert fallback.data[0].shape == (len(first), 2)
    assert fallback.data[0].dtype == int64

    caplog.clear()
    fallback.bandwidth = 0.5
    fallback.res_global = None
    fallback.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        fallback.calculate()
    assert fallback.backend_used == "rust"
    assert fallback.res_global == pytest.approx(expected_native)
    assert fallback.data[0].shape == (len(first), 2)


def test_native_kernel_cross_and_2d_global_paths_avoid_prep_and_local_alloc(
    require_native, native_spy, prep_guard, monkeypatch
):
    expected_cross = _python_cross(P_CROSS, Q_CROSS, bandwidth=0.5, kernel="box")
    expected_2d = _python_entropy(MATRIX_2, bandwidth=0.6, kernel="gaussian")
    guard = prep_guard()
    native_spy.reset()
    monkeypatch.setattr(
        adapter,
        "empty",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected local allocation on global-only path")
        ),
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        cross = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )
        cross_value = cross.global_val()
        matrix = im.estimator(
            MATRIX_2,
            measure="h",
            approach="kernel",
            bandwidth=0.6,
            kernel="gaussian",
        )
        matrix_value = matrix.global_val()
    assert cross.backend_used == "rust"
    assert matrix.backend_used == "rust"
    assert cross.res_local is None
    assert matrix.res_local is None
    assert_allclose(cross_value, expected_cross, rtol=1e-9, atol=1e-10)
    assert_allclose(matrix_value, expected_2d, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 2
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


# --- Re-review: canonical 2D single-column descriptors and data invariants ---


@pytest.mark.parametrize("make_column", ["newaxis", "reshape", "contiguous"])
@pytest.mark.parametrize("dtype", [int32, int64, float32, float64])
def test_2d_single_column_descriptor_canonicalizes_col_stride(make_column, dtype):
    values = array([1, 2, 1, 3, 2, 1], dtype=dtype)
    if make_column == "newaxis":
        column = values[:, None]
    elif make_column == "reshape":
        column = values.reshape(-1, 1)
    else:
        column = ascontiguousarray(values)[:, None]
    if make_column == "newaxis" and values.dtype.itemsize:
        assert column.strides == (values.dtype.itemsize, 0)
    float_itemsize = np.dtype(float64).itemsize
    continuous = continuous_array_descriptor(column.astype(float64))
    assert isinstance(continuous, NativeArray)
    assert continuous.rows == len(values)
    assert continuous.cols == 1
    assert continuous.col_stride == float_itemsize
    continuous_group = continuous_variable_descriptor((column.astype(float64),))
    assert isinstance(continuous_group, NativeGroup)
    assert continuous_group.wire[0][5] == float_itemsize
    if values.dtype.kind not in ("i", "u"):
        rejection = discrete_array_descriptor(column)
        assert isinstance(rejection, DescriptorRejection)
        assert rejection.hard is False
        return
    discrete = discrete_array_descriptor(column)
    assert isinstance(discrete, NativeArray)
    assert discrete.rows == len(values)
    assert discrete.cols == 1
    assert discrete.col_stride == values.dtype.itemsize
    standalone = discrete_array_descriptor(values)
    assert isinstance(standalone, NativeArray)
    assert standalone.col_stride == 0
    group = discrete_variable_descriptor((column,))
    assert isinstance(group, NativeGroup)
    assert group.wire[0][5] == values.dtype.itemsize


def test_2d_single_column_descriptor_preserves_endian_and_alignment_checks():
    foreign_int = array([1, 2, 1], dtype=FOREIGN_INT32)[:, None]
    foreign_float = array([1.0, 2.0, 1.0], dtype=FOREIGN_FLOAT64)[:, None]
    continuous_rejection = continuous_array_descriptor(foreign_float)
    assert isinstance(continuous_rejection, DescriptorRejection)
    assert continuous_rejection.hard is True
    assert "non-native byte order" in continuous_rejection.reason
    discrete_rejection = discrete_array_descriptor(foreign_int)
    assert isinstance(discrete_rejection, DescriptorRejection)
    assert discrete_rejection.hard is False
    assert "non-native byte order" in discrete_rejection.warning


DISCRETE_P = array([1, 1, 2, 2, 1, 2, 1, 2, 2, 1], dtype=int64)
DISCRETE_Q = array([1, 2, 1, 2, 2, 1, 2, 1, 1, 2], dtype=int64)


def _python_discrete_call(measure, *args):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        if measure == "entropy":
            return im.entropy(args[0], approach="discrete")
        if measure == "cross_entropy":
            return im.cross_entropy(args[0], args[1], approach="discrete")
        return im.mutual_information(args[0], args[1], approach="discrete")


def _native_discrete_call(measure, *args):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        if measure == "entropy":
            return im.entropy(args[0], approach="discrete")
        if measure == "cross_entropy":
            return im.cross_entropy(args[0], args[1], approach="discrete")
        return im.mutual_information(args[0], args[1], approach="discrete")


@pytest.mark.parametrize(
    "measure,args",
    [
        ("entropy", (DISCRETE_P[:, None],)),
        ("entropy", (DISCRETE_P.reshape(-1, 1),)),
        ("entropy", (DISCRETE_P,)),
        ("cross_entropy", (DISCRETE_P[:, None], DISCRETE_Q[:, None])),
        ("cross_entropy", (DISCRETE_P[:, None], DISCRETE_Q.reshape(-1, 1))),
        ("cross_entropy", (DISCRETE_P.reshape(-1, 1), DISCRETE_Q[:, None])),
        ("cross_entropy", (DISCRETE_P[:, None], DISCRETE_Q)),
        ("cross_entropy", (DISCRETE_P, DISCRETE_Q[:, None])),
        ("cross_entropy", (DISCRETE_P, DISCRETE_Q)),
        ("mutual_information", (DISCRETE_P[:, None], DISCRETE_Q[:, None])),
        ("mutual_information", (DISCRETE_P[:, None], DISCRETE_Q.reshape(-1, 1))),
        ("mutual_information", (DISCRETE_P.reshape(-1, 1), DISCRETE_Q[:, None])),
        ("mutual_information", (DISCRETE_P, DISCRETE_Q)),
    ],
)
def test_discrete_2d_single_column_views_match_python(require_native, measure, args):
    expected = _python_discrete_call(measure, *args)
    actual = _native_discrete_call(measure, *args)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "args",
    [
        (DISCRETE_P[:, None], DISCRETE_Q),
        (DISCRETE_P, DISCRETE_Q[:, None]),
    ],
    ids=["column-then-1d", "1d-then-column"],
)
def test_discrete_mi_mixed_1d_2d_auto_matches_python_error(require_native, args):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(TypeError):
            im.mutual_information(*args, approach="discrete")
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(TypeError):
            im.mutual_information(*args, approach="discrete")
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.mutual_information(*args, approach="discrete")


def test_discrete_zero_stride_column_matches_contiguous_column(require_native):
    for make_view in (
        lambda values: values[:, None],
        lambda values: values.reshape(-1, 1),
    ):
        left = make_view(DISCRETE_P)
        right = make_view(DISCRETE_Q)
        contiguous_left = ascontiguousarray(left)
        contiguous_right = ascontiguousarray(right)
        for measure_args in (
            ("entropy", (left,), (contiguous_left,)),
            ("cross_entropy", (left, right), (contiguous_left, contiguous_right)),
            (
                "mutual_information",
                (left, right),
                (contiguous_left, contiguous_right),
            ),
        ):
            measure, args, contiguous_args = measure_args
            assert _native_discrete_call(measure, *args) == pytest.approx(
                _native_discrete_call(measure, *contiguous_args),
                rel=1e-12,
                abs=1e-12,
            )


def _assigned_estimator_outcome(assign, backend, *, measure="h", **kwargs):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            if measure == "h":
                estimator = im.estimator(
                    DATA[:8],
                    measure="h",
                    approach="kernel",
                    bandwidth=0.5,
                    kernel="box",
                    **kwargs,
                )
            else:
                estimator = im.estimator(
                    DISCRETE_P[:8].astype(float64),
                    DISCRETE_Q[:8].astype(float64),
                    measure="cross_entropy",
                    approach="kernel",
                    bandwidth=0.5,
                    kernel="box",
                    **kwargs,
                )
            assign(estimator)
            value = estimator.global_val()
            return estimator, value, None
        except Exception as error:
            return None, None, (type(error), str(error))


@pytest.mark.parametrize(
    "assign",
    [
        lambda estimator: setattr(
            estimator,
            "data",
            array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=float64),
        ),
        lambda estimator: setattr(
            estimator, "data", (array([0.1, 0.5, 0.2, 0.7], dtype=float64),)
        ),
        lambda estimator: setattr(
            estimator, "data", [array([0.1, 0.5, 0.2, 0.7], dtype=float64)]
        ),
    ],
    ids=["bare-ndarray", "tuple-1d", "list-1d"],
)
def test_kernel_invalid_data_reassignment_falls_back_and_rust_unsupported(
    require_native, assign
):
    python_estimator, python_value, python_error = _assigned_estimator_outcome(
        assign, "python"
    )
    auto_estimator, auto_value, auto_error = _assigned_estimator_outcome(assign, "auto")
    assert python_error is not None
    assert auto_error == python_error
    assert auto_estimator is None
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA[:8],
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


@pytest.mark.parametrize("variant", ["tuple-copy", "list-copy", "nested-copy"])
def test_kernel_snapshot_container_copy_preserves_strided_raw_inputs(
    require_native, variant
):
    storage = array([99.0] * 16, dtype=float64)
    storage[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    raw = storage[::2]
    assert raw.strides[0] == 16
    expected = _python_entropy(raw, bandwidth=0.5, kernel="box")
    estimator = im.estimator(
        raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    view = estimator.data[0]
    if variant == "tuple-copy":
        estimator.data = (view,)
    elif variant == "list-copy":
        estimator.data = list(estimator.data)
    else:
        estimator.data = (view,)
        estimator.data = (estimator.data[0],)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage[::2] = [0.7, 0.2, 1.1, -0.4, 0.8, 0.0, 0.3, 0.6]
    updated_expected = _python_entropy(storage[::2], bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.res_global = None
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"


def test_kernel_strided_cross_snapshot_list_copy_preserves_raw_inputs(
    require_native,
):
    storage_p = array([99.0] * 16, dtype=float64)
    storage_p[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_q = array([88.0] * 16, dtype=float64)
    storage_q[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_p = storage_p[::2]
    raw_q = storage_q[::2]
    assert raw_p.strides[0] == 16 and raw_q.strides[0] == 16
    expected = _python_cross(raw_p, raw_q, bandwidth=0.5, kernel="box")
    estimator = im.estimator(
        raw_p,
        raw_q,
        measure="cross_entropy",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    estimator.data = list(estimator.data)
    storage_p[::2][0] = 0.6
    updated_expected = _python_cross(storage_p[::2], raw_q, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"
    assert expected != updated_expected


def test_kernel_joint_strided_snapshot_container_copy_preserves_raw_inputs(
    require_native,
):
    storage_first = array([99.0] * 16, dtype=float64)
    storage_first[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_second = array([88.0] * 16, dtype=float64)
    storage_second[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_first = storage_first[::2]
    raw_second = storage_second[::2]
    expected = _python_entropy((raw_first, raw_second), bandwidth=0.5, kernel="box")
    estimator = im.estimator(
        (raw_first, raw_second),
        measure="h",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    snapshot = estimator.data
    estimator.data = (snapshot[0],)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    estimator.data = (tuple(snapshot[0]),)
    storage_first[::2] = [0.4, 0.2, 1.0, -0.1, 0.6, 0.3, 0.8, -0.5]
    updated_expected = _python_entropy(
        (storage_first[::2], raw_second), bandwidth=0.5, kernel="box"
    )
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"


def test_kernel_deleted_data_fallback_restore_and_rust_unsupported(require_native):
    def delete_data(estimator):
        del estimator.data

    python_estimator, _, python_error = _assigned_estimator_outcome(
        delete_data, "python"
    )
    auto_estimator, _, auto_error = _assigned_estimator_outcome(delete_data, "auto")
    assert isinstance(python_error[0], type)
    assert python_error[0] is AttributeError
    assert auto_error == python_error
    assert auto_estimator is None

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
        )
        del estimator.data
        estimator.global_val()

    restored = im.estimator(
        DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    saved = restored.data
    del restored.data
    assert "data" not in restored.__dict__
    restored.data = saved
    expected = _python_entropy(DATA, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


def test_kernel_valid_new_2d_assignments_match_python(require_native):
    new_single = array(
        [[0.5], [1.5], [-0.5], [0.25], [0.75], [1.25], [0.1], [0.9]],
        dtype=float64,
    )
    expected_single = _python_entropy(new_single, bandwidth=0.5, kernel="box")
    estimator = im.estimator(
        DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    estimator.data = (new_single,)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected_single)
    assert estimator.backend_used == "rust"

    new_p = array(
        [[0.1], [0.4], [0.8], [1.2], [-0.2], [0.6], [1.0], [0.2]],
        dtype=float64,
    )
    new_q = array(
        [[0.0], [0.5], [1.0], [0.3], [-0.4], [0.7], [1.4], [0.1]],
        dtype=float64,
    )
    expected_cross = _python_cross(new_p, new_q, bandwidth=0.5, kernel="box")
    cross_estimator = im.estimator(
        P_CROSS,
        Q_CROSS,
        measure="cross_entropy",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    cross_estimator.data = (new_p, new_q)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert cross_estimator.global_val() == pytest.approx(expected_cross)
    assert cross_estimator.backend_used == "rust"

    first = array([0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8], dtype=float64)
    second = array([-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9], dtype=float64)
    expected_joint = _python_entropy((first, second), bandwidth=0.5, kernel="box")
    joint_estimator = im.estimator(
        DATA, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    joint_estimator.data = ((first[:, None], second[:, None]),)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert joint_estimator.global_val() == pytest.approx(expected_joint)
    assert joint_estimator.backend_used == "rust"


# --- Re-review: context-aware data mapping and snapshot view wrappers -----


@pytest.mark.parametrize("swap", [False, True], ids=["p-tuple-q", "tuple-p-q"])
def test_kernel_cross_tuple_valued_top_level_variables_fallback(require_native, swap):
    p = array([[0.1], [0.4], [0.8], [1.2], [-0.2], [0.6], [1.0], [0.2]])
    q_a = array([[0.0], [0.5], [1.0], [0.3], [-0.4], [0.7], [1.4], [0.1]])
    q_b = array([[0.2], [0.6], [0.9], [0.1], [-0.1], [0.3], [1.1], [0.5]])

    def assign(estimator):
        if swap:
            estimator.data = ((q_a, q_b), p)
        else:
            estimator.data = (p, (q_a, q_b))

    python_estimator, _, python_error = _assigned_estimator_outcome(
        assign, "python", measure="cross_entropy"
    )
    auto_estimator, _, auto_error = _assigned_estimator_outcome(
        assign, "auto", measure="cross_entropy"
    )
    assert python_error is not None
    assert python_error[0] is AttributeError
    assert auto_error == python_error
    assert auto_estimator is None

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


@pytest.mark.parametrize("wrapper", ["slice", "view"])
def test_kernel_strided_simple_snapshot_view_wrappers_preserve_raw(
    require_native, wrapper
):
    storage = array([99.0] * 16, dtype=float64)
    storage[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    raw = storage[::2]
    estimator = im.estimator(
        raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    view = estimator.data[0][:] if wrapper == "slice" else estimator.data[0].view()
    estimator.data = (view,)
    expected = _python_entropy(raw, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage[::2] = [0.7, 0.2, 1.1, -0.4, 0.8, 0.0, 0.3, 0.6]
    updated_expected = _python_entropy(storage[::2], bandwidth=0.5, kernel="box")
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "wrapper_p,wrapper_q",
    [("slice", "view"), ("view", "slice")],
    ids=["slice-view", "view-slice"],
)
def test_kernel_strided_cross_snapshot_view_wrappers_preserve_raw(
    require_native, wrapper_p, wrapper_q
):
    storage_p = array([99.0] * 16, dtype=float64)
    storage_p[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_q = array([88.0] * 16, dtype=float64)
    storage_q[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_p = storage_p[::2]
    raw_q = storage_q[::2]
    estimator = im.estimator(
        raw_p,
        raw_q,
        measure="cross_entropy",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    view_p = estimator.data[0][:] if wrapper_p == "slice" else estimator.data[0].view()
    view_q = estimator.data[1][:] if wrapper_q == "slice" else estimator.data[1].view()
    estimator.data = (view_p, view_q)
    expected = _python_cross(raw_p, raw_q, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_q[::2] = [0.2, 0.4, 0.7, -0.1, 0.9, 0.3, 0.5, 0.0]
    updated_expected = _python_cross(raw_p, storage_q[::2], bandwidth=0.5, kernel="box")
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"


def test_kernel_strided_cross_mixed_snapshot_and_new_assignments(require_native):
    storage_p = array([99.0] * 16, dtype=float64)
    storage_p[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_q = array([88.0] * 16, dtype=float64)
    storage_q[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_p = storage_p[::2]
    raw_q = storage_q[::2]
    new_p = array([[0.1], [0.4], [0.8], [1.2], [-0.2], [0.6], [1.0], [0.2], [0.9]])
    new_q = array(
        [
            [0.2],
            [0.5],
            [0.9],
            [0.1],
            [-0.3],
            [0.7],
            [1.1],
            [0.4],
            [0.0],
            [0.8],
        ]
    )

    fresh = im.estimator(
        raw_p,
        raw_q,
        measure="cross_entropy",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    fresh.data = (fresh.data[0][:], new_q)
    expected = _python_cross(raw_p, new_q, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert fresh.global_val() == pytest.approx(expected)
    assert fresh.backend_used == "rust"

    storage_p[::2] = [0.6, 0.1, 0.3, 1.2, -0.1, 0.5, 0.8, -0.5]
    updated_expected = _python_cross(storage_p[::2], new_q, bandwidth=0.5, kernel="box")
    fresh.res_global = None
    fresh.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        fresh.calculate()
        assert fresh.global_val() == pytest.approx(updated_expected)
    assert fresh.backend_used == "rust"

    reversed_estimator = im.estimator(
        raw_p,
        raw_q,
        measure="cross_entropy",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    reversed_estimator.data = (new_p, reversed_estimator.data[1].view())
    expected_reversed = _python_cross(new_p, raw_q, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert reversed_estimator.global_val() == pytest.approx(expected_reversed)
    assert reversed_estimator.backend_used == "rust"

    storage_q[::2] = [0.2, 0.4, 0.7, -0.1, 0.9, 0.3, 0.5, 0.0]
    updated_reversed = _python_cross(new_p, storage_q[::2], bandwidth=0.5, kernel="box")
    reversed_estimator.res_global = None
    reversed_estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        reversed_estimator.calculate()
        assert reversed_estimator.global_val() == pytest.approx(updated_reversed)
    assert reversed_estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "snapshot_first",
    [True, False],
    ids=["snapshot-first-new-second", "new-first-snapshot-second"],
)
def test_kernel_strided_joint_nested_mixed_snapshot_and_new_assignments(
    require_native, snapshot_first
):
    storage_first = array([99.0] * 16, dtype=float64)
    storage_first[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_second = array([88.0] * 16, dtype=float64)
    storage_second[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_first = storage_first[::2]
    raw_second = storage_second[::2]
    new_component = array([[0.2], [0.5], [0.9], [0.1], [-0.3], [0.7], [1.1], [0.4]])
    estimator = im.estimator(
        (raw_first, raw_second),
        measure="h",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    if snapshot_first:
        estimator.data = ((estimator.data[0][0][:], new_component),)
        expected = _python_entropy(
            (raw_first, new_component), bandwidth=0.5, kernel="box"
        )
    else:
        estimator.data = ((new_component, estimator.data[0][1].view()),)
        expected = _python_entropy(
            (new_component, raw_second), bandwidth=0.5, kernel="box"
        )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    if snapshot_first:
        storage_first[::2] = [0.6, 0.1, 0.3, 1.2, -0.1, 0.5, 0.8, -0.5]
        updated_expected = _python_entropy(
            (storage_first[::2], new_component), bandwidth=0.5, kernel="box"
        )
    else:
        storage_second[::2] = [0.2, 0.4, 0.7, -0.1, 0.9, 0.3, 0.5, 0.0]
        updated_expected = _python_entropy(
            (new_component, storage_second[::2]), bandwidth=0.5, kernel="box"
        )
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("mode", ["swap", "duplicate"])
def test_kernel_strided_cross_snapshot_reorder_and_duplicate(require_native, mode):
    storage_p = array([99.0] * 16, dtype=float64)
    storage_p[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_q = array([88.0] * 16, dtype=float64)
    storage_q[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_p = storage_p[::2]
    raw_q = storage_q[::2]
    estimator = im.estimator(
        raw_p,
        raw_q,
        measure="cross_entropy",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    if mode == "swap":
        estimator.data = (estimator.data[1], estimator.data[0])
        expected = _python_cross(raw_q, raw_p, bandwidth=0.5, kernel="box")
    else:
        estimator.data = (estimator.data[0], estimator.data[0])
        expected = _python_cross(raw_p, raw_p, bandwidth=0.5, kernel="box")
    assert expected == pytest.approx(0.9023942347564042, rel=1e-10, abs=1e-12)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_p[::2] = [0.6, 0.1, 0.3, 1.2, -0.1, 0.5, 0.8, -0.5]
    storage_q[::2] = [0.2, 0.4, 0.7, -0.1, 0.9, 0.3, 0.5, 0.0]
    if mode == "swap":
        updated = _python_cross(
            storage_q[::2], storage_p[::2], bandwidth=0.5, kernel="box"
        )
    else:
        updated = _python_cross(
            storage_p[::2], storage_p[::2], bandwidth=0.5, kernel="box"
        )
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("mode", ["reorder", "duplicate-first", "duplicate-both"])
def test_kernel_strided_joint_snapshot_reorder_and_duplicate(require_native, mode):
    storage_first = array([99.0] * 16, dtype=float64)
    storage_first[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    storage_second = array([88.0] * 16, dtype=float64)
    storage_second[::2] = [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9]
    raw_first = storage_first[::2]
    raw_second = storage_second[::2]
    estimator = im.estimator(
        (raw_first, raw_second),
        measure="h",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    if mode == "reorder":
        estimator.data = ((estimator.data[0][1], estimator.data[0][0]),)
        expected = _python_entropy((raw_second, raw_first), bandwidth=0.5, kernel="box")
        assert expected == pytest.approx(0.5198603854199589, rel=1e-10, abs=1e-12)
    elif mode == "duplicate-first":
        estimator.data = ((estimator.data[0][0], estimator.data[0][0]),)
        expected = _python_entropy((raw_first, raw_first), bandwidth=0.5, kernel="box")
    else:
        estimator.data = (
            (
                estimator.data[0][0],
                estimator.data[0][1],
                estimator.data[0][0],
                estimator.data[0][1],
            ),
        )
        expected = _python_entropy(
            (raw_first, raw_second, raw_first, raw_second),
            bandwidth=0.5,
            kernel="box",
        )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_first[::2] = [0.6, 0.1, 0.3, 1.2, -0.1, 0.5, 0.8, -0.5]
    storage_second[::2] = [0.2, 0.4, 0.7, -0.1, 0.9, 0.3, 0.5, 0.0]
    if mode == "reorder":
        updated = _python_entropy(
            (storage_second[::2], storage_first[::2]),
            bandwidth=0.5,
            kernel="box",
        )
    elif mode == "duplicate-first":
        updated = _python_entropy(
            (storage_first[::2], storage_first[::2]),
            bandwidth=0.5,
            kernel="box",
        )
    else:
        updated = _python_entropy(
            (
                storage_first[::2],
                storage_second[::2],
                storage_first[::2],
                storage_second[::2],
            ),
            bandwidth=0.5,
            kernel="box",
        )
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


def test_kernel_strided_simple_to_cross_arity_change_with_snapshot_views(
    require_native,
):
    storage = array([99.0] * 16, dtype=float64)
    storage[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    raw = storage[::2]
    estimator = im.estimator(
        raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    estimator.data = (estimator.data[0][:], estimator.data[0].view())
    expected = _python_cross(raw, raw, bandwidth=0.5, kernel="box")
    assert expected == pytest.approx(0.9023942347564042, rel=1e-10, abs=1e-12)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage[::2] = [0.6, 0.1, 0.3, 1.2, -0.1, 0.5, 0.8, -0.5]
    updated = _python_cross(storage[::2], storage[::2], bandwidth=0.5, kernel="box")
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


def test_kernel_new_array_with_equal_values_is_not_snapshot_mapped(require_native):
    storage = array([99.0] * 16, dtype=float64)
    storage[::2] = [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8]
    raw = storage[::2]
    new_values = raw.copy()
    new_2d = new_values[:, None]
    estimator = im.estimator(
        raw, measure="h", approach="kernel", bandwidth=0.5, kernel="box"
    )
    estimator.data = (new_2d,)
    expected = _python_entropy(new_2d, bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage[::2] = [0.6, 0.1, 0.3, 1.2, -0.1, 0.5, 0.8, -0.5]
    assert _python_entropy(raw, bandwidth=0.5, kernel="box") != pytest.approx(expected)
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


# --- Gaussian extreme data scales with finite bandwidths ------------------


GAUSSIAN_LARGE_SCALE_CASES = (
    (
        "1d",
        array([0.0, 1e100, 2e100, 3e100], dtype=float64),
        1e100,
        461.6913699438968,
    ),
    (
        "2d-full-rank",
        array(
            [[0.0, 0.0], [1e100, 0.0], [0.0, 1e100], [1e100, 1e100]],
            dtype=float64,
        ),
        1e100,
        0.0,
    ),
    (
        "2d-full-rank-shifted",
        array(
            [[0.0, 0.0], [1e100, 0.0], [2e100, 1e100], [3e100, 1e100]],
            dtype=float64,
        ),
        1e100,
        0.0,
    ),
    (
        "2d-rank-reduced",
        array(
            [[0.0, 0.0], [1e100, 1e100], [2e100, 2e100], [3e100, 3e100]],
            dtype=float64,
        ),
        1e100,
        462.0379435341768,
    ),
    (
        "2d-mixed-scale",
        array(
            [[0.0, 0.0], [1e100, 0.0], [2e100, 1e-100], [3e100, 1.0]],
            dtype=float64,
        ),
        1e100,
        691.7175252300091,
    ),
)


@pytest.mark.parametrize(
    "data,bandwidth,expected_global",
    [case[1:] for case in GAUSSIAN_LARGE_SCALE_CASES],
    ids=[case[0] for case in GAUSSIAN_LARGE_SCALE_CASES],
)
def test_native_kernel_gaussian_extreme_large_scale_parity(
    require_native, data, bandwidth, expected_global
):
    expected_python_global, expected_python_local = _python_entropy(
        data, bandwidth=bandwidth, kernel="gaussian", local=True
    )
    assert expected_python_global == pytest.approx(expected_global, rel=1e-9, abs=1e-10)
    for backend in ("auto", "rust"):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                data,
                measure="h",
                approach="kernel",
                bandwidth=bandwidth,
                kernel="gaussian",
            )
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
        assert estimator.backend_used == "rust"
        assert_allclose(
            global_value,
            expected_python_global,
            rtol=1e-9,
            atol=1e-10,
            equal_nan=True,
        )
        assert_allclose(
            local_values,
            expected_python_local,
            rtol=1e-9,
            atol=1e-10,
            equal_nan=True,
        )


@pytest.mark.parametrize(
    "p,q,bandwidth,expected",
    [
        (
            array([0.0, 1e100, 2e100, 3e100], dtype=float64),
            array([0.5e100, 1.5e100, 2.5e100, 3.5e100, 4e100], dtype=float64),
            1e100,
            461.794877028589,
        ),
        (
            array(
                [[0.0, 0.0], [1e100, 0.0], [2e100, 1e100], [3e100, 1e100]],
                dtype=float64,
            ),
            array(
                [
                    [0.0, 0.0],
                    [1e100, 0.0],
                    [2e100, 1e100],
                    [3e100, 1e100],
                ],
                dtype=float64,
            )
            + array([0.5e100, 0.5e100], dtype=float64),
            1e100,
            0.0,
        ),
        (
            array(
                [[0.0, 0.0], [1e100, 1e100], [2e100, 2e100], [3e100, 3e100]],
                dtype=float64,
            ),
            array(
                [[0.0, 0.0], [1e100, 1e100], [2e100, 2e100], [3e100, 3e100]],
                dtype=float64,
            )
            + array([0.5e100, 0.5e100], dtype=float64),
            1e100,
            462.0379435341768,
        ),
    ],
    ids=["1d", "2d-full-rank", "2d-rank-reduced"],
)
def test_native_kernel_gaussian_extreme_large_scale_cross_parity(
    require_native, p, q, bandwidth, expected
):
    expected_python = _python_cross(p, q, bandwidth=bandwidth, kernel="gaussian")
    assert expected_python == pytest.approx(expected, rel=1e-9, abs=1e-10)
    for backend in ("auto", "rust"):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                p,
                q,
                measure="cross_entropy",
                approach="kernel",
                bandwidth=bandwidth,
                kernel="gaussian",
            )
            value = estimator.global_val()
        assert estimator.backend_used == "rust"
        assert_allclose(value, expected_python, rtol=1e-9, atol=1e-10, equal_nan=True)


# --- Patch coverage: adapter defensive branches and data context edges ----


def test_adapter_raw_data_falls_back_without_native_getter():
    estimator = SimpleNamespace(data=(DATA,))
    assert adapter._raw_data(estimator) is estimator.data
    no_getter = SimpleNamespace(_native_raw_inputs=None, data=(OTHER,))
    assert adapter._raw_data(no_getter) is no_getter.data


def test_adapter_bandwidth_and_worker_handle_issubdtype_type_error(monkeypatch):
    def raise_type_error(*args):
        raise TypeError("unsupported dtype-like value")

    monkeypatch.setattr(adapter, "issubdtype", raise_type_error)
    with pytest.raises(ValueError, match="The bandwidth must be a positive number."):
        adapter._parse_bandwidth(1.0)
    assert adapter._worker_mapping(1.0) == (None, "unsupported workers=1.0")
    with pytest.raises(
        ValueError, match="worker count must be -1 or a positive integer"
    ):
        adapter._worker_request(SimpleNamespace(_requested_workers=1.0))


def test_adapter_worker_bad_integer_conversion_branch(monkeypatch):
    class BadInteger:
        def __int__(self):
            raise ValueError("cannot convert")

    monkeypatch.setattr(adapter, "issubdtype", lambda *args: True)
    requested = BadInteger()
    value, issue = adapter._worker_mapping(requested)
    assert value is None
    assert issue.startswith("unsupported workers=")
    with pytest.raises(
        ValueError, match="worker count must be -1 or a positive integer"
    ):
        adapter._worker_request(SimpleNamespace(_requested_workers=requested))
    with pytest.raises(
        ValueError, match="worker count must be -1 or a positive integer"
    ):
        adapter._worker_request(SimpleNamespace(_requested_workers=adapter.maxsize + 1))


def test_adapter_raw_columns_and_empty_tuple_helpers():
    assert adapter._raw_columns([1.0, 2.0]) is None
    assert adapter._raw_columns(array(1.0)) is None
    assert adapter._raw_columns(DATA) == 1
    assert adapter._raw_columns(MATRIX_2) == 2
    assert adapter._raw_columns(None) is None
    with pytest.raises(ValueError, match="kernel estimator requires non-empty data"):
        adapter._raise_if_empty_entropy((array([], dtype=float64),))
    adapter._raise_if_empty_entropy((DATA,))
    adapter._raise_if_empty_entropy(DATA)


def test_adapter_extreme_bandwidth_gaussian_volume_and_normalization_branches():
    assert isinstance(
        adapter._extreme_bandwidth_rejection(1e-100, "gaussian", 4, 5),
        DescriptorRejection,
    )
    assert isinstance(
        adapter._extreme_bandwidth_rejection(1e77, "gaussian", 4, 5),
        DescriptorRejection,
    )
    assert adapter._extreme_bandwidth_rejection(0.5, "box", 2, 12) is None
    assert adapter._extreme_bandwidth_rejection(0.5, "gaussian", 2, 12) is None


def test_adapter_first_descriptor_rejection_prefers_hard_and_keeps_soft():
    soft = DescriptorRejection("soft", "soft warning")
    hard = DescriptorRejection("hard", None, hard=True)
    assert adapter._first_descriptor_rejection(()) is None
    assert adapter._first_descriptor_rejection((soft,)) is soft
    assert adapter._first_descriptor_rejection((soft, hard)) is hard
    assert adapter._first_descriptor_rejection((hard, soft)) is hard


def test_adapter_cross_prepare_rejects_descriptor_column_mismatch():
    first = array([0.1, 0.5, -0.2, 0.8, 0.3, 0.6, 0.9, 0.0], dtype=float64)
    second = array([0.2, 0.4, 0.1, 0.7, 0.5, 0.3, 0.8, 0.6], dtype=float64)
    query = array([0.0, 0.4, 0.9, 0.2, 0.7, 0.5, 0.1, 0.8], dtype=float64)
    estimator = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: ((first, second), query),
    )
    with pytest.raises(
        ValueError,
        match="The data and at must have the same number of dimensions.",
    ):
        adapter._prepare_kernel_cross_entropy(estimator)


def test_kernel_snapshot_lookup_defensive_shape_branches():
    view_first = array([[1.0], [2.0]], dtype=float64)
    view_second = array([[3.0], [4.0]], dtype=float64)
    raw_first = array([1.0, 2.0], dtype=float64)
    raw_second = array([3.0, 4.0], dtype=float64)
    assert kernel_estimator_module._snapshot_raw_lookup((view_first,), (raw_first,))
    assert kernel_estimator_module._snapshot_raw_lookup((view_first,), (None,)) == {}
    assert kernel_estimator_module._snapshot_raw_lookup((object(),), (object(),)) == {}
    lookup = kernel_estimator_module._snapshot_raw_lookup(
        ((view_first, view_second),), ((raw_first,),)
    )
    assert (
        lookup[kernel_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    )
    assert kernel_estimator_module._snapshot_raw_lookup(None, None) == {}
    lookup = kernel_estimator_module._snapshot_raw_lookup(
        (view_first, view_second), (raw_first,)
    )
    assert (
        lookup[kernel_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    )


@pytest.mark.parametrize(
    "assign",
    [
        lambda estimator: setattr(
            estimator,
            "data",
            (
                array([[0.1], [0.5], [0.2], [0.7]], dtype=float64),
                array([[0.2], [0.6], [0.1], [0.8]], dtype=float64),
                array([[0.3], [0.4], [0.5], [0.6]], dtype=float64),
            ),
        ),
        lambda estimator: setattr(estimator, "data", ((),)),
        lambda estimator: setattr(
            estimator, "data", ([array([[0.1], [0.5], [0.2], [0.7]])],)
        ),
        lambda estimator: setattr(
            estimator,
            "data",
            ((array([[0.1], [0.5], [0.2], [0.7]]), array([0.2, 0.6, 0.1])),),
        ),
        lambda estimator: setattr(
            estimator,
            "data",
            ((array([[0.1], [0.5], [0.2], [0.7]]), [0.2, 0.6, 0.1, 0.8]),),
        ),
    ],
    ids=[
        "three-variables",
        "empty-tuple-joint",
        "non-tuple-variable",
        "joint-1d-component",
        "joint-list-component",
    ],
)
def test_kernel_context_invalid_assignments_fall_back(require_native, assign):
    python_estimator, python_value, python_error = _assigned_estimator_outcome(
        assign, "python"
    )
    auto_estimator, auto_value, auto_error = _assigned_estimator_outcome(assign, "auto")
    if python_error is not None:
        assert auto_error == python_error
    else:
        assert auto_error is None
        assert auto_estimator.backend_used == "python"
        assert auto_value == pytest.approx(python_value)
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA[:8],
            measure="h",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


@pytest.mark.parametrize("swap", [False, True], ids=["p-1d", "q-1d"])
def test_kernel_cross_invalid_1d_array_assignment_falls_back(require_native, swap):
    invalid = array([0.1, 0.5, 0.2, 0.7, 0.3, 0.6, 0.9, 0.0], dtype=float64)
    existing = array(
        [[0.0], [0.5], [1.0], [0.3], [-0.4], [0.7], [1.4], [0.1]],
        dtype=float64,
    )
    if swap:
        assign = lambda estimator: setattr(estimator, "data", (existing, invalid))
    else:
        assign = lambda estimator: setattr(estimator, "data", (invalid, existing))
    python_estimator, _, python_error = _assigned_estimator_outcome(
        assign, "python", measure="cross_entropy"
    )
    auto_estimator, _, auto_error = _assigned_estimator_outcome(
        assign, "auto", measure="cross_entropy"
    )
    assert python_error is not None
    assert auto_error == python_error
    assert auto_estimator is None
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


# --- Pure Python behavior remains the reference ---------------------------


def test_python_kernel_backend_still_handles_edges_without_native():
    data = array([0.0, 1.0, nan, 2.0], dtype=float64)
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(ValueError, match="data must be finite"):
            im.entropy(data, approach="kernel", bandwidth=1.0, kernel="box")
        with pytest.raises(ValueError, match="effective rank zero"):
            im.entropy(data, approach="kernel", bandwidth=1.0, kernel="gaussian")
        assert im.entropy(
            [1.0], approach="kernel", bandwidth=1.0, kernel="box"
        ) == pytest.approx(0.0)
        with pytest.raises(
            ValueError, match=r"Gaussian kernel requires at least 2 samples, got 1"
        ):
            im.entropy([1.0], approach="kernel", bandwidth=1.0, kernel="gaussian")
