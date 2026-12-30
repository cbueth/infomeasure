"""Real-extension and protocol tests for native kernel MI/CMI operations."""

from io import UnsupportedOperation
from types import SimpleNamespace
import sys
import warnings

import numpy as np
import pytest
from numpy import (
    array,
    ascontiguousarray,
    bool_,
    complex128,
    dtype as np_dtype,
    empty,
    float32,
    float64,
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
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import kernel_mi_cmi as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import LocalResult, NOT_APPLICABLE
from infomeasure.estimators.mutual_information.kernel import (
    KernelCMIEstimator,
    KernelMIEstimator,
)
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

RNG = np.random.default_rng(20261226)
DATA_X = RNG.normal(size=24)
DATA_Y = 0.6 * DATA_X + RNG.normal(scale=0.7, size=24)
DATA_Z = -0.4 * DATA_X + RNG.normal(scale=0.8, size=24)
MATRIX_X = np.column_stack((DATA_X, DATA_Y))
MATRIX_Y = np.column_stack((DATA_Y, DATA_Z))
MATRIX_Z = np.column_stack((DATA_Z, DATA_X))
NON_CONTIGUOUS_2D = np.asarray(MATRIX_X, dtype=float64)[:, ::2]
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


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _variables_wire(values):
    return tuple(_wire(value) for value in values)


def _python_estimate(measure, data, *, cond=None, base="e", local=False, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            base=base,
            **kwargs,
        )
        if local:
            return estimator.global_val(), estimator.local_vals(), estimator
        return estimator.global_val(), estimator


def _native_estimate(
    measure,
    data,
    *,
    cond=None,
    base="e",
    local=False,
    backend="rust",
    **kwargs,
):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            base=base,
            **kwargs,
        )
        if local:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return global_value, local_values, estimator
        return estimator.global_val(), estimator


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

    def count(self, name):
        return sum(1 for call in self.calls if call == name)

    def count_suffix(self, suffix):
        return sum(1 for name in self.calls if name.endswith(suffix))


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


# --- Validation helper unit tests -----------------------------------------


def test_adapter_helper_validation_and_worker_mapping():
    estimator = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA_X, DATA_Y),
        _native_cond_input=lambda: DATA_Z,
    )
    assert adapter._validate_kernel_mi(estimator) is None
    assert adapter._validate_kernel_cmi(estimator) is None
    assert adapter._validate_kernel_mi(SimpleNamespace(base=0)) is not None
    assert adapter._validate_kernel_cmi(SimpleNamespace(base=1)) is not None
    assert adapter._worker_request(SimpleNamespace(_requested_workers=2)) == 2
    assert adapter._worker_request(SimpleNamespace(_requested_workers=-1)) is None
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        adapter._worker_request(SimpleNamespace(_requested_workers=0))
    for bad in [0, -2, True, False, 1.5, "2"]:
        with pytest.raises(ValueError, match="positive integer|Invalid number"):
            adapter._worker_request(SimpleNamespace(_requested_workers=bad))

    prepared = adapter._prepare_kernel_mi(estimator)
    assert isinstance(prepared, adapter._PreparedKernelMI)
    assert prepared.rows == len(DATA_X)
    assert prepared.bandwidth == 0.5
    assert prepared.kernel == "box"
    assert prepared.workers == 1
    assert len(prepared.series_wire) == 2

    prepared_cmi = adapter._prepare_kernel_cmi(estimator)
    assert isinstance(prepared_cmi, adapter._PreparedKernelCMI)
    assert prepared_cmi.rows == len(DATA_X)
    assert prepared_cmi.cond.rows == len(DATA_Z)
    assert prepared_cmi.cond_wire == _wire(DATA_Z)

    missing = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: None,
        _native_cond_input=lambda: None,
    )
    assert adapter._prepare_kernel_mi(missing) is NOT_APPLICABLE
    assert adapter._prepare_kernel_cmi(missing) is NOT_APPLICABLE
    one_var = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA_X,),
        _native_cond_input=lambda: DATA_Z,
    )
    assert adapter._prepare_kernel_mi(one_var) is NOT_APPLICABLE
    assert adapter._prepare_kernel_cmi(one_var) is NOT_APPLICABLE
    no_cond = SimpleNamespace(
        base="e",
        bandwidth=0.5,
        kernel="box",
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA_X, DATA_Y),
        _native_cond_input=lambda: None,
    )
    assert adapter._prepare_kernel_cmi(no_cond) is NOT_APPLICABLE


def test_adapter_prepare_rejections_and_error_precedence():
    def estimator(**overrides):
        attrs = dict(
            base="e",
            bandwidth=0.5,
            kernel="box",
            _requested_workers=1,
            _native_raw_inputs=lambda: (DATA_X, DATA_Y),
            _native_cond_input=lambda: DATA_Z,
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    issue = adapter._prepare_kernel_mi(
        estimator(
            _native_raw_inputs=lambda: (
                array(["a", "b", "a", "b"]),
                DATA_Y[:4],
            )
        )
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "does not support dtype" in issue.reason
    assert "using the Python backend instead" in issue.warning

    issue = adapter._prepare_kernel_cmi(
        estimator(
            _native_raw_inputs=lambda: (DATA_X, DATA_Y),
            _native_cond_input=lambda: NON_CONTIGUOUS_2D,
        )
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True

    with pytest.raises(ValueError, match="bandwidth must be a positive"):
        adapter._prepare_kernel_mi(estimator(bandwidth=0))
    with pytest.raises(ValueError, match="Unsupported kernel type: bad"):
        adapter._prepare_kernel_mi(estimator(kernel="bad"))
    with pytest.raises(ValueError, match="kernel estimator requires non-empty"):
        adapter._prepare_kernel_mi(
            estimator(_native_raw_inputs=lambda: (array([]), array([])))
        )
    with pytest.raises(ValueError, match="bandwidth must be a positive"):
        adapter._prepare_kernel_cmi(
            estimator(bandwidth=-1, _native_raw_inputs=lambda: (array([]), array([])))
        )

    shape = adapter._prepare_kernel_mi(
        estimator(
            _native_raw_inputs=lambda: (
                zeros((3, 0), dtype=float64),
                zeros((3, 0), dtype=float64),
            )
        )
    )
    assert isinstance(shape, DescriptorRejection)
    assert shape.hard is False
    assert "0-dimensional or zero-column" in shape.reason

    zero_dim = adapter._prepare_kernel_mi(
        estimator(
            _native_raw_inputs=lambda: (
                array(1.0),
                array(2.0),
            )
        )
    )
    assert isinstance(zero_dim, DescriptorRejection)
    assert zero_dim.hard is False
    assert "0-dimensional or zero-column" in zero_dim.reason

    row_issue = adapter._prepare_kernel_mi(
        estimator(
            _native_raw_inputs=lambda: (
                zeros((6, 1), dtype=float64),
                zeros((5, 1), dtype=float64),
            )
        )
    )
    assert isinstance(row_issue, DescriptorRejection)
    assert row_issue.hard is False
    assert "same number of rows" in row_issue.reason

    high_dim = np.zeros((4, 17), dtype=float64)
    dimension = adapter._prepare_kernel_mi(
        estimator(_native_raw_inputs=lambda: (high_dim, high_dim))
    )
    assert isinstance(dimension, DescriptorRejection)
    assert dimension.hard is False
    assert "at most 32 dimensions" in dimension.reason

    workers = adapter._prepare_kernel_mi(estimator(_requested_workers=0))
    assert isinstance(workers, DescriptorRejection)
    assert workers.hard is False
    assert "worker" in workers.reason

    bandwidth = adapter._prepare_kernel_mi(estimator(bandwidth=nan))
    assert isinstance(bandwidth, DescriptorRejection)
    assert bandwidth.hard is False
    assert "bandwidth" in bandwidth.reason

    extreme = adapter._prepare_kernel_mi(estimator(bandwidth=1e-200, kernel="box"))
    assert isinstance(extreme, DescriptorRejection)
    assert extreme.hard is False
    assert "bandwidth" in extreme.reason

    hard = array([1.0, 2.0], dtype=FOREIGN_FLOAT64)
    rejection = adapter._prepare_kernel_mi(
        estimator(_native_raw_inputs=lambda: (hard, DATA_Y[:2]))
    )
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True


def test_adapter_raw_data_and_cond_fall_back_without_native_getters():
    estimator = SimpleNamespace(data=(DATA_X, DATA_Y), cond=DATA_Z)
    assert adapter._raw_data(estimator) is estimator.data
    assert adapter._raw_cond(estimator) is estimator.cond
    no_getters = SimpleNamespace(
        _native_raw_inputs=None,
        _native_cond_input=None,
        data=(DATA_Y, DATA_X),
        cond=DATA_X,
    )
    assert adapter._raw_data(no_getters) is no_getters.data
    assert adapter._raw_cond(no_getters) is no_getters.cond
    missing = SimpleNamespace()
    assert adapter._raw_data(missing) is None
    assert adapter._raw_cond(missing) is None


# --- Real native capabilities and direct ABI ------------------------------


def test_native_kernel_mi_cmi_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "mi.kernel.global",
        "mi.kernel.local",
        "cmi.kernel.global",
        "cmi.kernel.local",
    } <= capabilities
    for name in (
        "kernel_mi_global",
        "kernel_mi_local",
        "kernel_cmi_global",
        "kernel_cmi_local",
    ):
        assert callable(getattr(require_native, name))


def test_native_kernel_mi_direct_abi_parity_and_output_scaling(require_native):
    variables_wire = _variables_wire((DATA_X, DATA_Y))
    expected_global, _ = _python_estimate(
        "mi", (DATA_X, DATA_Y), bandwidth=0.6, kernel="box"
    )
    expected_local = _python_estimate(
        "mi", (DATA_X, DATA_Y), bandwidth=0.6, kernel="box", local=True
    )[1]
    assert require_native.kernel_mi_global(variables_wire, 0.6, "box") == pytest.approx(
        expected_global
    )
    assert require_native.kernel_mi_global(
        variables_wire, 0.6, "box", 2, True
    ) == pytest.approx(expected_global)

    output = full(len(DATA_X), 424242.0, dtype=float64)
    global_value = require_native.kernel_mi_local(
        variables_wire,
        0.6,
        "box",
        int(output.ctypes.data),
        1.0,
    )
    assert_allclose(output, expected_local, rtol=1e-9, atol=1e-10)
    assert global_value == pytest.approx(expected_global)

    scaled = full(len(DATA_X), 424242.0, dtype=float64)
    scaled_global = require_native.kernel_mi_local(
        variables_wire,
        0.6,
        "box",
        int(scaled.ctypes.data),
        2.0,
        1,
    )
    assert_allclose(scaled, expected_local * 2.0, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.0)

    matrix_expected, _ = _python_estimate(
        "mi", (MATRIX_X, MATRIX_Y, DATA_Z), bandwidth=0.7, kernel="gaussian"
    )
    assert require_native.kernel_mi_global(
        _variables_wire((MATRIX_X, MATRIX_Y, DATA_Z)), 0.7, "gaussian"
    ) == pytest.approx(matrix_expected)


def test_native_kernel_cmi_direct_abi_parity_and_output_scaling(require_native):
    variables_wire = _variables_wire((DATA_X, DATA_Y))
    cond_wire = _wire(DATA_Z)
    expected_global = _python_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=DATA_Z,
        bandwidth=0.6,
        kernel="box",
    )[0]
    expected_local = _python_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=DATA_Z,
        bandwidth=0.6,
        kernel="box",
        local=True,
    )[1]
    assert require_native.kernel_cmi_global(
        variables_wire, cond_wire, 0.6, "box"
    ) == pytest.approx(expected_global)
    assert require_native.kernel_cmi_global(
        variables_wire, cond_wire, 0.6, "box", -1, False
    ) == pytest.approx(expected_global)

    output = full(len(DATA_X), 424242.0, dtype=float64)
    global_value = require_native.kernel_cmi_local(
        variables_wire,
        cond_wire,
        0.6,
        "box",
        int(output.ctypes.data),
        1.0,
    )
    assert_allclose(output, expected_local, rtol=1e-9, atol=1e-10)
    assert global_value == pytest.approx(expected_global)

    scaled = full(len(DATA_X), 424242.0, dtype=float64)
    scaled_global = require_native.kernel_cmi_local(
        variables_wire,
        cond_wire,
        0.6,
        "box",
        int(scaled.ctypes.data),
        2.5,
        1,
    )
    assert_allclose(scaled, expected_local * 2.5, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.5)

    expected_matrix = _python_estimate(
        "cmi",
        (MATRIX_X, MATRIX_Y, DATA_Z[:, None]),
        cond=MATRIX_Z,
        bandwidth=0.7,
        kernel="gaussian",
    )[0]
    assert require_native.kernel_cmi_global(
        _variables_wire((MATRIX_X, MATRIX_Y, DATA_Z[:, None])),
        _wire(MATRIX_Z),
        0.7,
        "gaussian",
    ) == pytest.approx(expected_matrix)


def test_native_kernel_mi_cmi_direct_strided_2d_and_dtype_decoding(require_native):
    storage_x = np.full(48, 99.0, dtype=float64)
    storage_x[::2] = DATA_X
    storage_y = np.full(48, 88.0, dtype=float64)
    storage_y[::2] = DATA_Y
    storage_z = np.full(48, 77.0, dtype=float64)
    storage_z[::2] = DATA_Z
    strided_x = storage_x[::2]
    strided_y = storage_y[::2]
    strided_z = storage_z[::2]
    expected = _python_estimate(
        "mi", (strided_x, strided_y), bandwidth=0.6, kernel="box"
    )[0]
    assert require_native.kernel_mi_global(
        _variables_wire((strided_x, strided_y)), 0.6, "box"
    ) == pytest.approx(expected)
    expected_cmi = _python_estimate(
        "cmi",
        (strided_x, strided_y),
        cond=strided_z,
        bandwidth=0.6,
        kernel="box",
    )[0]
    assert require_native.kernel_cmi_global(
        _variables_wire((strided_x, strided_y)),
        _wire(strided_z),
        0.6,
        "box",
    ) == pytest.approx(expected_cmi)

    expected_2d = _python_estimate(
        "cmi",
        (MATRIX_X, MATRIX_Y),
        cond=MATRIX_Z,
        bandwidth=0.7,
        kernel="box",
    )[0]
    assert require_native.kernel_cmi_global(
        _variables_wire((MATRIX_X, MATRIX_Y)),
        _wire(MATRIX_Z),
        0.7,
        "box",
    ) == pytest.approx(expected_2d)

    for dtype, values_x, values_y, values_z in [
        (
            bool_,
            [True, False, True, True, False, True],
            [False, True, True, False, True, False],
            [True, True, False, False, True, False],
        ),
        (int16, [-3, 0, 5, 5, -3, 1], [2, 2, -4, 1, 0, 3], [1, -2, 0, 3, 2, 1]),
        (
            uint64,
            [0, 2**40, 2**40 + 1, 0, 2**40, 1],
            [1, 0, 2, 2, 1, 0],
            [2, 1, 0, 1, 2, 2],
        ),
        (
            float32,
            [0.1, 0.7, -0.2, 0.7, 0.1, -0.5],
            [-0.3, 0.2, 0.6, -0.4, 0.3, 0.1],
            [0.2, -0.1, 0.4, 0.5, -0.3, 0.0],
        ),
    ]:
        x = array(values_x, dtype=dtype)
        y = array(values_y, dtype=dtype)
        z = array(values_z, dtype=dtype)
        expected = _python_estimate("cmi", (x, y), cond=z, bandwidth=0.5, kernel="box")[
            0
        ]
        assert require_native.kernel_cmi_global(
            _variables_wire((x, y)), _wire(z), 0.5, "box"
        ) == pytest.approx(expected, rel=1e-9, abs=1e-10)


def test_native_kernel_mi_cmi_direct_error_validation(require_native):
    variables_wire = _variables_wire((DATA_X, DATA_Y))
    cond_wire = _wire(DATA_Z)
    output = zeros(len(DATA_X), dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.kernel_mi_local(variables_wire, 0.5, "box", 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.kernel_mi_local(
            variables_wire, 0.5, "box", int(output.ctypes.data) + 1, 1.0
        )
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.kernel_cmi_local(
            variables_wire, cond_wire, 0.5, "box", int(output.ctypes.data) + 1, 1.0
        )
    with pytest.raises(ValueError, match="bandwidth must be a positive"):
        require_native.kernel_mi_global(variables_wire, 0.0, "box")
    with pytest.raises(ValueError, match="bandwidth must be a positive"):
        require_native.kernel_mi_global(variables_wire, nan, "box")
    with pytest.raises(ValueError, match="Unsupported kernel type: Box"):
        require_native.kernel_mi_global(variables_wire, 1.0, "Box")
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        require_native.kernel_mi_global(variables_wire, 1.0, "box", 0)
    with pytest.raises(ValueError, match="Invalid number of workers -2"):
        require_native.kernel_cmi_global(variables_wire, cond_wire, 1.0, "box", -2)
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_mi_global(
            _variables_wire((DATA_X, DATA_Y[:8])), 1.0, "box"
        )
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_cmi_global(variables_wire, _wire(DATA_Z[:8]), 1.0, "box")
    with pytest.raises(ValueError, match="At least 2 data arrays"):
        require_native.kernel_mi_global(_variables_wire((DATA_X,)), 1.0, "box")
    with pytest.raises(ValueError, match="At least 2 data arrays"):
        require_native.kernel_cmi_global(
            _variables_wire((DATA_X,)), cond_wire, 1.0, "box"
        )
    with pytest.raises(ValueError, match="data must be finite"):
        bad = DATA_X.copy()
        bad[2] = nan
        require_native.kernel_mi_global(_variables_wire((bad, DATA_Y)), 1.0, "box")
    with pytest.raises(ValueError, match="data must be finite"):
        bad_z = DATA_Z.copy()
        bad_z[1] = inf
        require_native.kernel_cmi_global(variables_wire, _wire(bad_z), 1.0, "box")
    with pytest.raises(ValueError, match="Gaussian kernel requires at least 2"):
        require_native.kernel_mi_global(
            _variables_wire((array([1.0]), array([2.0]))), 1.0, "gaussian"
        )
    with pytest.raises(ValueError, match="effective rank zero"):
        require_native.kernel_mi_global(
            _variables_wire((zeros(4), zeros(4))), 1.0, "gaussian"
        )
    high_x = np.zeros((4, 17), dtype=float64)
    high_y = np.zeros((4, 16), dtype=float64)
    with pytest.raises(ValueError, match="at most 32 dimensions"):
        require_native.kernel_mi_global(_variables_wire((high_x, high_y)), 1.0, "box")
    with pytest.raises(ValueError, match="at most 32 dimensions"):
        require_native.kernel_cmi_global(
            _variables_wire((high_x, high_y)),
            _wire(zeros((4, 1), dtype=float64)),
            1.0,
            "box",
        )
    empty_descriptor = (
        int(array([1.0]).ctypes.data),
        0,
        1,
        11,
        8,
        0,
    )
    with pytest.raises(ValueError, match="kernel estimator requires non-empty"):
        require_native.kernel_mi_global(
            ((empty_descriptor,), (empty_descriptor,)),
            1.0,
            "box",
        )


# --- Estimator parity, base/scale, workers and lazy flows ----------------


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "data,cond",
    [
        ((DATA_X, DATA_Y), None),
        ((DATA_X, DATA_Y, DATA_Z), None),
        ((MATRIX_X, MATRIX_Y), None),
        ((MATRIX_X, MATRIX_Y, DATA_Z), None),
        ((DATA_X, DATA_Y), DATA_Z),
        ((DATA_X, DATA_Y, DATA_Z), MATRIX_Z),
        ((MATRIX_X, MATRIX_Y), MATRIX_Z),
        ((MATRIX_X, MATRIX_Y, DATA_Z[:, None]), DATA_Z),
    ],
    ids=[
        "mi-1d",
        "mi-1d-three",
        "mi-2d",
        "mi-mixed",
        "cmi-1d-cond",
        "cmi-1d-three-2d-cond",
        "cmi-2d-all",
        "cmi-mixed",
    ],
)
def test_native_kernel_mi_cmi_parity_global_and_local(
    require_native, prep_guard, kernel, data, cond
):
    measure = "cmi" if cond is not None else "mi"
    kwargs = dict(bandwidth=0.6, kernel=kernel)
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, local=True, **kwargs
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, local=True, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert local_values.shape == (len(DATA_X),)
    assert guard.calls == []


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("base", ["e", 2, 10, 2.5])
def test_native_kernel_mi_cmi_base_scaling_parity(
    require_native, prep_guard, kernel, base
):
    cases = (
        ("mi", (DATA_X, DATA_Y), None),
        ("cmi", (DATA_X, DATA_Y), DATA_Z),
    )
    expected = [
        _python_estimate(
            measure,
            data,
            cond=cond,
            base=base,
            local=True,
            bandwidth=0.6,
            kernel=kernel,
        )
        for measure, data, cond in cases
    ]
    guard = prep_guard()
    for (measure, data, cond), expected_case in zip(cases, expected):
        expected_global, expected_local, _ = expected_case
        global_value, local_values, estimator = _native_estimate(
            measure,
            data,
            cond=cond,
            base=base,
            local=True,
            bandwidth=0.6,
            kernel=kernel,
        )
        assert estimator.backend_used == "rust"
        assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
        assert_allclose(
            local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True
        )
    assert guard.calls == []


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_offset_and_normalization_parity(
    require_native, prep_guard, kernel
):
    expected_global, expected_local, _ = _python_estimate(
        "mi",
        (DATA_X, DATA_Y),
        bandwidth=0.6,
        kernel=kernel,
        offset=2,
        local=True,
    )
    expected_norm, _ = _python_estimate(
        "mi", (DATA_X, DATA_Y), bandwidth=0.6, kernel=kernel, normalize=True
    )
    expected_cmi, _ = _python_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=DATA_Z,
        bandwidth=0.6,
        kernel=kernel,
        normalize=True,
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        "mi",
        (DATA_X, DATA_Y),
        bandwidth=0.6,
        kernel=kernel,
        offset=2,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)

    norm_value, norm_estimator = _native_estimate(
        "mi", (DATA_X, DATA_Y), bandwidth=0.6, kernel=kernel, normalize=True
    )
    assert norm_estimator.backend_used == "rust"
    assert_allclose(norm_value, expected_norm, rtol=1e-9, atol=1e-10)

    cmi_value, cmi_estimator = _native_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=DATA_Z,
        bandwidth=0.6,
        kernel=kernel,
        normalize=True,
    )
    assert cmi_estimator.backend_used == "rust"
    assert_allclose(cmi_value, expected_cmi, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_native_kernel_mi_cmi_supported_dtypes_parity(
    require_native, prep_guard, dtype
):
    values_x = [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0]
    values_y = [1, 2, 1, 0, 2, 2, 0, 1, 2, 0, 1, 1]
    values_z = [2, 0, 2, 1, 1, 0, 2, 2, 1, 0, 0, 1]
    x = array(values_x, dtype=dtype)
    y = array(values_y, dtype=dtype)
    z = array(values_z, dtype=dtype)
    expected_mi, expected_mi_local, _ = _python_estimate(
        "mi",
        (x, y),
        bandwidth=0.7,
        kernel="box",
        local=True,
    )
    expected_cmi, expected_cmi_local, _ = _python_estimate(
        "cmi",
        (x, y),
        cond=z,
        bandwidth=0.7,
        kernel="box",
        local=True,
    )
    guard = prep_guard()
    mi_value, mi_local, mi_estimator = _native_estimate(
        "mi", (x, y), bandwidth=0.7, kernel="box", local=True
    )
    cmi_value, cmi_local, cmi_estimator = _native_estimate(
        "cmi", (x, y), cond=z, bandwidth=0.7, kernel="box", local=True
    )
    assert mi_estimator.backend_used == "rust"
    assert cmi_estimator.backend_used == "rust"
    assert_allclose(mi_value, expected_mi, rtol=1e-9, atol=1e-10)
    assert_allclose(mi_local, expected_mi_local, rtol=1e-9, atol=1e-10)
    assert_allclose(cmi_value, expected_cmi, rtol=1e-9, atol=1e-10)
    assert_allclose(cmi_local, expected_cmi_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


def test_native_kernel_mi_strided_and_2d_views_parity(require_native, prep_guard):
    storage_x = np.full(48, 99.0, dtype=float64)
    storage_x[::2] = DATA_X
    storage_y = np.full(48, 88.0, dtype=float64)
    storage_y[::2] = DATA_Y
    storage_z = np.full(48, 77.0, dtype=float64)
    storage_z[::2] = DATA_Z
    strided_x = storage_x[::2]
    strided_y = storage_y[::2]
    strided_z = storage_z[::2]
    assert strided_x.strides[0] == 16
    cases = (
        ("mi", (strided_x, strided_y), None),
        ("mi", (MATRIX_X, ascontiguousarray(MATRIX_Y)), None),
        ("cmi", (strided_x, strided_y), strided_z),
        ("cmi", (MATRIX_X, MATRIX_Y), MATRIX_Z),
    )
    expected = [
        _python_estimate(
            measure,
            data,
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            local=True,
        )
        for measure, data, cond in cases
    ]
    guard = prep_guard()
    for (measure, data, cond), expected_case in zip(cases, expected):
        expected_global, expected_local, _ = expected_case
        global_value, local_values, estimator = _native_estimate(
            measure,
            data,
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            local=True,
        )
        assert estimator.backend_used == "rust"
        assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
        assert_allclose(
            local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True
        )
    assert guard.calls == []


@pytest.mark.parametrize(
    "workers,requested",
    [(1, 1), (2, 2), (3, 3), (-1, -1), (None, None), ("omitted", 1)],
)
def test_native_kernel_mi_cmi_worker_modes_parity(
    require_native, native_spy, prep_guard, workers, requested
):
    estimator_args = {} if workers == "omitted" else {"workers": workers}
    cases = (
        ("mi", (DATA_X, DATA_Y), None),
        ("cmi", (DATA_X, DATA_Y), DATA_Z),
    )
    expected = [
        _python_estimate(
            measure,
            data,
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            base=2,
            local=True,
        )
        for measure, data, cond in cases
    ]
    guard = prep_guard()
    for (measure, data, cond), expected_case in zip(cases, expected):
        expected_global, expected_local, _ = expected_case
        native_spy.reset()
        global_value, local_values, estimator = _native_estimate(
            measure,
            data,
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            base=2,
            local=True,
            **estimator_args,
        )
        assert estimator.backend_used == "rust"
        assert estimator._requested_workers == requested
        assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
        assert_allclose(
            local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True
        )
        expected_worker_argument = {
            "omitted": 1,
            1: 1,
            2: 2,
            3: 3,
            -1: None,
            None: None,
        }[workers]
        global_args = [
            args
            for name, args, _ in native_spy.arguments
            if name in ("kernel_mi_global", "kernel_cmi_global")
        ]
        assert global_args
        assert global_args[-1][-1] == expected_worker_argument
    assert guard.calls == []


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA_X, DATA_Y), None),
        ("cmi", (DATA_X, DATA_Y), DATA_Z),
    ],
)
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("global", 1, 0),
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_kernel_mi_cmi_lazy_flow_and_caching(
    require_native,
    native_spy,
    prep_guard,
    measure,
    data,
    cond,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        bandwidth=0.6,
        kernel="gaussian",
        base=2,
        local=True,
    )
    guard = prep_guard()
    native_spy.reset()
    global_name = "kernel_mi_global" if measure == "mi" else "kernel_cmi_global"
    local_name = "kernel_mi_local" if measure == "mi" else "kernel_cmi_local"
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            base=2,
        )
        if intent == "global":
            global_value = estimator.global_val()
            assert estimator.res_local is None
            assert native_spy.count(global_name) == 1
            assert native_spy.count(local_name) == 0
            local_values = None
        elif intent in ("local", "local_first"):
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
        else:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
        assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert native_spy.count(global_name) == expected_global_calls
    assert native_spy.count(local_name) == expected_local_calls
    if local_values is None:
        # Lazy local extraction after a global-only call invokes one local
        # native entry without recomputing the cached global value.
        local_values = estimator.local_vals()
        assert native_spy.count(local_name) == expected_local_calls + 1
        assert native_spy.count(global_name) == expected_global_calls
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert cached_global == pytest.approx(global_value)
    assert native_spy.count(global_name) == expected_global_calls
    assert guard.calls == []


# --- Validation, policy, errors and fallback ------------------------------


@pytest.mark.parametrize("bandwidth", [0, -1, -10, -inf, None, "1", True])
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_invalid_bandwidth_errors(
    require_native, measure, bandwidth
):
    data = (DATA_X, DATA_Y)
    cond = DATA_Z if measure == "cmi" else None
    for backend in ("auto", "rust"):
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="The bandwidth must be a positive number."),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=bandwidth,
                kernel="box",
            ).global_val()


@pytest.mark.parametrize("kernel", ["invalid_kernel", None, 1, "Box", "Gaussian", ""])
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_invalid_kernel_errors(require_native, measure, kernel):
    data = (DATA_X, DATA_Y)
    cond = DATA_Z if measure == "cmi" else None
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
            im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=0.5,
                kernel=kernel,
            ).global_val()


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_cmi_empty_and_one_sample_errors(require_native, kernel):
    for backend in ("auto", "rust"):
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(ValueError, match="kernel estimator requires non-empty data"),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.mutual_information(
                array([]),
                array([]),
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
            im.conditional_mutual_information(
                array([]),
                array([]),
                cond=array([]),
                approach="kernel",
                bandwidth=1.0,
                kernel=kernel,
            )
    if kernel == "box":
        with warnings.catch_warnings(), im.backend("rust"):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                array([1.0]),
                array([2.0]),
                measure="mi",
                approach="kernel",
                bandwidth=1.0,
                kernel="box",
            )
            assert estimator.global_val() == pytest.approx(0.0)
            assert_allclose(estimator.local_vals(), array([0.0]))
        with warnings.catch_warnings(), im.backend("rust"):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                array([1.0]),
                array([2.0]),
                measure="cmi",
                approach="kernel",
                cond=array([3.0]),
                bandwidth=1.0,
                kernel="box",
            )
            assert estimator.global_val() == pytest.approx(0.0)
            assert_allclose(estimator.local_vals(), array([0.0]))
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
                im.mutual_information(
                    array([1.0]),
                    array([2.0]),
                    approach="kernel",
                    bandwidth=1.0,
                    kernel="gaussian",
                )
            with (
                warnings.catch_warnings(),
                im.backend(backend),
                pytest.raises(
                    ValueError,
                    match=r"Gaussian kernel requires at least 2 samples, got 1",
                ),
            ):
                warnings.simplefilter("ignore", RuntimeWarning)
                im.conditional_mutual_information(
                    array([1.0]),
                    array([2.0]),
                    cond=array([3.0]),
                    approach="kernel",
                    bandwidth=1.0,
                    kernel="gaussian",
                )
            for data, cond in (
                ((zeros(4), zeros(4)), None),
                ((array([1.0, 2.0, 3.0, 4.0]), zeros(4)), None),
                ((DATA_X, DATA_Y), zeros(len(DATA_X))),
            ):
                measure = "cmi" if cond is not None else "mi"
                with (
                    warnings.catch_warnings(),
                    im.backend(backend),
                    pytest.raises(
                        ValueError,
                        match="Gaussian covariance has effective rank zero",
                    ),
                ):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    im.estimator(
                        *data,
                        measure=measure,
                        approach="kernel",
                        cond=cond,
                        bandwidth=1.0,
                        kernel="gaussian",
                    ).global_val()


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_nonfinite_values_rejected(
    require_native, kernel, measure
):
    for backend in ("auto", "rust"):
        for bad_value in (nan, inf, -inf):
            x = DATA_X.copy()
            x[3] = bad_value
            cond = DATA_Z if measure == "cmi" else None
            with warnings.catch_warnings(), im.backend(backend):
                warnings.simplefilter("ignore", RuntimeWarning)
                estimator = im.estimator(
                    x,
                    DATA_Y,
                    measure=measure,
                    approach="kernel",
                    cond=cond,
                    bandwidth=1.0,
                    kernel=kernel,
                )
                with pytest.raises(ValueError, match="data must be finite"):
                    estimator.global_val()
                assert estimator.backend_used is None

            if measure == "cmi":
                z = DATA_Z.copy()
                z[2] = bad_value
                with warnings.catch_warnings(), im.backend(backend):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    estimator = im.estimator(
                        DATA_X,
                        DATA_Y,
                        measure=measure,
                        approach="kernel",
                        cond=z,
                        bandwidth=1.0,
                        kernel=kernel,
                    )
                    with pytest.raises(ValueError, match="data must be finite"):
                        estimator.global_val()
                    assert estimator.backend_used is None


class _AssignedOutcome:
    def __init__(self, backend, measure, data, cond, assign, kwargs):
        self.backend = backend
        self.measure = measure
        self.data = data
        self.cond = cond
        self.assign = assign
        self.kwargs = kwargs

    def run(self):
        with warnings.catch_warnings(), im.backend(self.backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    *self.data,
                    measure=self.measure,
                    approach="kernel",
                    cond=self.cond,
                    **self.kwargs,
                )
                self.assign(estimator)
                value = estimator.global_val()
                return estimator, value, None
            except Exception as error:
                return None, None, (type(error), str(error))


def _assigned_outcome(assign, backend, *, measure="mi", data=None, cond=None, **kwargs):
    if data is None:
        data = (DATA_X, DATA_Y)
    if measure == "cmi" and cond is None:
        cond = DATA_Z
    if "bandwidth" not in kwargs:
        kwargs["bandwidth"] = 0.5
    if "kernel" not in kwargs:
        kwargs["kernel"] = "box"
    return _AssignedOutcome(backend, measure, data, cond, assign, kwargs).run()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "assign,native_supported",
    [
        (
            lambda estimator: setattr(
                estimator,
                "data",
                (DATA_X.copy()[:, None], DATA_Y.copy()[:, None]),
            ),
            True,
        ),
        (
            lambda estimator: setattr(
                estimator,
                "data",
                [DATA_X[:, None], DATA_Y[:, None]],
            ),
            True,
        ),
        (
            lambda estimator: setattr(estimator, "data", DATA_X),
            False,
        ),
        (
            lambda estimator: setattr(estimator, "data", (DATA_X,)),
            False,
        ),
        (
            lambda estimator: setattr(
                estimator,
                "data",
                (DATA_X.copy()[:, None], DATA_Y[:8].copy()[:, None]),
            ),
            False,
        ),
        (
            lambda estimator: setattr(
                estimator,
                "data",
                (DATA_X.copy()[:, None], "not an array"),
            ),
            False,
        ),
        (
            lambda estimator: setattr(
                estimator,
                "data",
                (DATA_X.copy(), DATA_Y.copy()),
            ),
            False,
        ),
    ],
    ids=[
        "new-2d-valid",
        "list-container",
        "bare-ndarray",
        "one-variable",
        "row-mismatch",
        "non-array-entry",
        "new-1d",
    ],
)
def test_kernel_mi_cmi_data_reassignment_auto_matches_python(
    require_native, measure, assign, native_supported
):
    python_outcome = _assigned_outcome(assign, "python", measure=measure)
    auto_outcome = _assigned_outcome(assign, "auto", measure=measure)
    python_estimator, python_value, python_error = python_outcome
    auto_estimator, auto_value, auto_error = auto_outcome
    if python_error is not None:
        assert auto_error == python_error
        assert auto_estimator is None
    else:
        assert auto_error is None
        assert_allclose(auto_value, python_value, rtol=1e-9, atol=1e-10)
        assert auto_estimator.backend_used in ("rust", "python")

    if native_supported:
        rust_outcome = _assigned_outcome(assign, "rust", measure=measure)
        assert rust_outcome[2] is None
        assert rust_outcome[0].backend_used == "rust"
        assert_allclose(rust_outcome[1], python_value, rtol=1e-9, atol=1e-10)
        return

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=DATA_Z if measure == "cmi" else None,
            bandwidth=0.5,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_kernel_mi_cmi_native_raw_inputs_reject_non_array_entry(measure):
    estimator = im.estimator(
        DATA_X[:8],
        DATA_Y[:8],
        measure=measure,
        approach="kernel",
        cond=DATA_Z[:8] if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    estimator.data = (estimator.data[0], "not an array")
    assert estimator._native_raw_inputs() is None


@pytest.mark.parametrize(
    "assign,native_supported",
    [
        (
            lambda estimator: setattr(
                estimator,
                "cond",
                array([[0.1], [0.5], [0.2], [0.7], [0.3], [0.6], [0.9], [0.4]]),
            ),
            True,
        ),
        (
            lambda estimator: setattr(estimator, "cond", array([[0.1], [0.2]])),
            False,
        ),
        (
            lambda estimator: setattr(estimator, "cond", (DATA_Z, DATA_Z * 2)),
            False,
        ),
        (
            lambda estimator: setattr(estimator, "cond", DATA_Z),
            False,
        ),
        (
            lambda estimator: setattr(estimator, "cond", None),
            False,
        ),
    ],
    ids=[
        "new-2d-valid",
        "row-mismatch",
        "tuple",
        "new-1d",
        "none",
    ],
)
def test_kernel_cmi_cond_reassignment_auto_matches_python(
    require_native, assign, native_supported
):
    data = (DATA_X[:8], DATA_Y[:8])
    python_outcome = _assigned_outcome(
        assign,
        "python",
        measure="cmi",
        data=data,
        cond=DATA_Z[:8],
    )
    auto_outcome = _assigned_outcome(
        assign,
        "auto",
        measure="cmi",
        data=data,
        cond=DATA_Z[:8],
    )
    python_estimator, python_value, python_error = python_outcome
    auto_estimator, auto_value, auto_error = auto_outcome
    if python_error is not None:
        assert auto_error == python_error
        assert auto_estimator is None
    else:
        assert auto_error is None
        assert_allclose(auto_value, python_value, rtol=1e-9, atol=1e-10)
        assert auto_estimator.backend_used in ("rust", "python")

    if native_supported:
        rust_outcome = _assigned_outcome(
            assign,
            "rust",
            measure="cmi",
            data=data,
            cond=DATA_Z[:8],
        )
        assert rust_outcome[2] is None
        assert rust_outcome[0].backend_used == "rust"
        assert_allclose(rust_outcome[1], python_value, rtol=1e-9, atol=1e-10)
        return

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure="cmi",
            approach="kernel",
            cond=DATA_Z[:8],
            bandwidth=0.5,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_kernel_mi_cmi_deleted_data_fallback_restore(require_native, measure):
    def delete_data(estimator):
        del estimator.data

    python_outcome = _assigned_outcome(delete_data, "python", measure=measure)
    auto_outcome = _assigned_outcome(delete_data, "auto", measure=measure)
    assert python_outcome[2] == auto_outcome[2]
    assert python_outcome[2][0] is AttributeError

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=DATA_Z if measure == "cmi" else None,
            bandwidth=0.5,
            kernel="box",
        )
        del estimator.data
        estimator.global_val()

    restored = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    saved = restored.data
    del restored.data
    restored.data = saved
    expected, _ = _python_estimate(
        measure,
        (DATA_X, DATA_Y),
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    # Use the restored estimator directly to verify snapshot restoration.
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


def test_kernel_mi_cmi_deleted_cond_fallback_and_restore(require_native):
    def delete_cond(estimator):
        del estimator.cond

    python_outcome = _assigned_outcome(delete_cond, "python", measure="cmi")
    auto_outcome = _assigned_outcome(delete_cond, "auto", measure="cmi")
    assert python_outcome[2] == auto_outcome[2]
    assert python_outcome[2][0] is AttributeError

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure="cmi",
            approach="kernel",
            cond=DATA_Z,
            bandwidth=0.5,
            kernel="box",
        )
        del estimator.cond
        estimator.global_val()

    restored = im.estimator(
        DATA_X,
        DATA_Y,
        measure="cmi",
        approach="kernel",
        cond=DATA_Z,
        bandwidth=0.5,
        kernel="box",
    )
    saved_cond = restored.cond
    del restored.cond
    restored.cond = saved_cond
    expected, _ = _python_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=DATA_Z,
        bandwidth=0.5,
        kernel="box",
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_kernel_mi_cmi_public_data_and_cond_attribute_semantics(
    require_native, measure
):
    estimator = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    assert "data" in estimator.__dict__
    assert not isinstance(KernelMIEstimator.__dict__.get("data"), property)
    assert not isinstance(KernelCMIEstimator.__dict__.get("data"), property)
    assert estimator.data is estimator.__dict__["data"]
    assert isinstance(estimator.data, tuple)
    assert all(part.ndim == 2 for part in estimator.data)
    data_before = tuple(part.copy() for part in estimator.data)
    if measure == "cmi":
        assert estimator.cond.ndim == 2
        cond_before = estimator.cond.copy()

    expected, _ = _python_estimate(
        measure,
        (DATA_X, DATA_Y),
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected)
    for before, after in zip(data_before, estimator.data):
        assert_allclose(after, before)
    if measure == "cmi":
        assert_allclose(estimator.cond, cond_before)

    # In-place mutation of the public 2D view remains visible to native code.
    source_x = DATA_X.copy()
    source_y = DATA_Y.copy()
    mutated = im.estimator(
        source_x,
        source_y,
        measure=measure,
        approach="kernel",
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    updated_x = array(
        [0.3, -0.2, 0.8, 0.1, -0.5, 0.4, 0.9, -0.1] * 3,
        dtype=float64,
    )
    source_x[:] = updated_x
    assert_allclose(mutated.data[0][:, 0], updated_x)
    expected_mutated, _ = _python_estimate(
        measure,
        (source_x, source_y),
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert mutated.global_val() == pytest.approx(expected_mutated)
    assert mutated.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("variant", ["tuple-copy", "list-copy", "slice", "view"])
def test_kernel_mi_cmi_snapshot_view_wrappers_preserve_strided_raw(
    require_native, measure, variant
):
    storage_x = np.full(48, 99.0, dtype=float64)
    storage_x[::2] = DATA_X
    storage_y = np.full(48, 88.0, dtype=float64)
    storage_y[::2] = DATA_Y
    storage_z = np.full(48, 77.0, dtype=float64)
    storage_z[::2] = DATA_Z
    raw_x = storage_x[::2]
    raw_y = storage_y[::2]
    raw_z = storage_z[::2]
    estimator = im.estimator(
        raw_x,
        raw_y,
        measure=measure,
        approach="kernel",
        cond=raw_z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    view_x = estimator.data[0][:]
    view_y = estimator.data[1].view()
    if variant == "tuple-copy":
        estimator.data = (view_x, view_y)
        if measure == "cmi":
            estimator.cond = estimator.cond[:]
    elif variant == "list-copy":
        estimator.data = list(estimator.data)
        if measure == "cmi":
            estimator.cond = estimator.cond.view()
    elif variant == "slice":
        estimator.data = (view_x, view_y)
        if measure == "cmi":
            estimator.cond = estimator.cond[:]
    else:
        estimator.data = (view_x, view_y)
        if measure == "cmi":
            estimator.cond = estimator.cond.view()

    expected, _ = _python_estimate(
        measure,
        (raw_x, raw_y),
        cond=raw_z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_x[::2] = DATA_Y
    storage_y[::2] = DATA_X
    if measure == "cmi":
        storage_z[::2] = DATA_X * 0.5 + DATA_Z * 0.5
    updated_expected, _ = _python_estimate(
        measure,
        (storage_x[::2], storage_y[::2]),
        cond=storage_z[::2] if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
    )
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("mode", ["swap", "duplicate"])
def test_kernel_mi_snapshot_reorder_duplicate_and_mixed_new_assignments(
    require_native, mode
):
    storage_x = np.full(48, 99.0, dtype=float64)
    storage_x[::2] = DATA_X
    storage_y = np.full(48, 88.0, dtype=float64)
    storage_y[::2] = DATA_Y
    raw_x = storage_x[::2]
    raw_y = storage_y[::2]
    new_first = array(
        [0.3, -0.4, 0.8, 0.1, -0.2, 0.7, 0.5, -0.6] * 3,
        dtype=float64,
    )[:, None]
    estimator = im.estimator(
        raw_x,
        raw_y,
        measure="mi",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    if mode == "swap":
        estimator.data = (estimator.data[1], estimator.data[0])
        expected, _ = _python_estimate(
            "mi", (raw_y, raw_x), bandwidth=0.5, kernel="box"
        )
    else:
        estimator.data = (estimator.data[0], estimator.data[0], new_first)
        expected, _ = _python_estimate(
            "mi", (raw_x, raw_x, new_first), bandwidth=0.5, kernel="box"
        )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_x[::2] = DATA_Y * 0.5 + DATA_X * 0.5
    if mode == "swap":
        updated, _ = _python_estimate(
            "mi", (storage_y[::2], storage_x[::2]), bandwidth=0.5, kernel="box"
        )
    else:
        updated, _ = _python_estimate(
            "mi",
            (storage_x[::2], storage_x[::2], new_first),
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


def test_kernel_mi_cmi_new_array_equal_values_not_snapshot_mapped(require_native):
    storage_x = np.full(48, 99.0, dtype=float64)
    storage_x[::2] = DATA_X
    storage_y = np.full(48, 88.0, dtype=float64)
    storage_y[::2] = DATA_Y
    raw_x = storage_x[::2]
    raw_y = storage_y[::2]
    new_x = raw_x.copy()[:, None]
    new_y = raw_y.copy()[:, None]
    estimator = im.estimator(
        raw_x,
        raw_y,
        measure="mi",
        approach="kernel",
        bandwidth=0.5,
        kernel="box",
    )
    estimator.data = (new_x, estimator.data[1])
    expected, _ = _python_estimate("mi", (new_x, raw_y), bandwidth=0.5, kernel="box")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"
    storage_x[::2] = DATA_Y
    stored_expected, _ = _python_estimate(
        "mi", (raw_y, raw_y), bandwidth=0.5, kernel="box"
    )
    assert stored_expected != pytest.approx(expected)
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_mi_cmi_hard_layout_errors(require_native, measure, backend):
    if measure == "cmi":
        data = (DATA_X, DATA_Y)
        cond = NON_CONTIGUOUS_2D
    else:
        data = (NON_CONTIGUOUS_2D, DATA_Y)
        cond = None
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(UnsupportedBackendOperationError) as error,
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.5,
            kernel="box",
        ).global_val()
    assert "materialize or reshape" in str(error.value)
    assert "tuple" in str(error.value)

    for bad in (
        zeros((2, 2, 2), dtype=float64),
        array([1.0, 2.0, 1.0], dtype=FOREIGN_FLOAT64),
        array([1, 2, 1], dtype=FOREIGN_INT32),
    ):
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(UnsupportedBackendOperationError) as error,
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.estimator(
                bad,
                DATA_Y[: len(bad)],
                measure=measure,
                approach="kernel",
                cond=DATA_Z[: len(bad)] if measure == "cmi" else None,
                bandwidth=0.5,
                kernel="box",
            ).global_val()
        if bad.ndim == 3:
            assert "materialize or reshape" in str(error.value)
        else:
            assert "non-native byte order" in str(error.value)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "bad_data",
    [
        array(["a", "b", "a", "b"], dtype="<U1"),
        array(["a", "b", "a", "b"], dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j, 2 + 0j], dtype=complex128),
    ],
)
def test_native_kernel_mi_cmi_nonnumeric_soft_fallback(
    require_native, caplog, measure, bad_data
):
    data = (bad_data, array([1.0, 2.0, 1.0, 2.0]))
    cond = array([0.0, 1.0, 0.0, 1.0]) if measure == "cmi" else None
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            expected = im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=0.5,
                kernel="box",
            ).global_val()
            python_error = None
        except Exception as error:
            expected = None
            python_error = (type(error), str(error))
    caplog.clear()
    with warnings.catch_warnings(), caplog.at_level("WARNING"), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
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
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.5,
            kernel="box",
        ).global_val()


@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_invalid_base_policy(require_native, measure, base):
    data = (DATA_X, DATA_Y)
    cond = DATA_Z if measure == "cmi" else None
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            expected = im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=0.5,
                kernel="box",
                base=base,
            ).global_val()
            python_error = None
        except Exception as error:
            expected = None
            python_error = (type(error), str(error))
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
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
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.5,
            kernel="box",
            base=base,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_cmi_dimensions_above_32_soft_fallback(
    require_native, caplog, measure, kernel
):
    rng = np.random.default_rng(20261226)
    variables = [rng.normal(size=(8, 17)), rng.normal(size=(8, 16))]
    cond = rng.normal(size=(8, 2)) if measure == "cmi" else None
    data = (variables[0], variables[1])
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        ).global_val()
    caplog.clear()
    with (
        warnings.catch_warnings(),
        caplog.at_level("WARNING"),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert any(
        "at most 32 dimensions" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_cmi_zero_column_soft_fallback(
    require_native, caplog, measure, kernel
):
    value = zeros((4, 0), dtype=float64)
    other = DATA_X[:4]
    cond = DATA_Z[:4] if measure == "cmi" else None

    def run(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    value,
                    other,
                    measure=measure,
                    approach="kernel",
                    cond=cond,
                    bandwidth=1.0,
                    kernel=kernel,
                )
                return estimator, estimator.global_val(), None
            except Exception as error:
                return None, None, (type(error), str(error))

    python_outcome = run("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = run("auto")
    if python_outcome[2] is not None:
        assert auto_outcome[2] == python_outcome[2]
    else:
        assert auto_outcome[2] is None
        assert auto_outcome[0].backend_used == "python"
        assert_allclose(auto_outcome[1], python_outcome[1], equal_nan=True)
    assert any(
        "0-dimensional or zero-column" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="0-dimensional"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            value,
            other,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=1.0,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_zero_dimensional_soft_fallback_via_reassignment(
    require_native, caplog, measure
):
    python_outcome = _assigned_outcome(
        lambda estimator: setattr(estimator, "data", (array(1.0), array(2.0))),
        "python",
        measure=measure,
        data=(DATA_X[:8], DATA_Y[:8]),
        cond=DATA_Z[:8] if measure == "cmi" else None,
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _assigned_outcome(
            lambda estimator: setattr(estimator, "data", (array(1.0), array(2.0))),
            "auto",
            measure=measure,
            data=(DATA_X[:8], DATA_Y[:8]),
            cond=DATA_Z[:8] if measure == "cmi" else None,
        )
    assert auto_outcome[2] == python_outcome[2]
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X[:8],
            DATA_Y[:8],
            measure=measure,
            approach="kernel",
            cond=DATA_Z[:8] if measure == "cmi" else None,
            bandwidth=0.5,
            kernel="box",
        )
        estimator.data = (array(1.0), array(2.0))
        estimator.global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("bandwidth", [nan, inf, 10**400])
def test_native_kernel_mi_cmi_nonfinite_bandwidth_soft_fallback(
    require_native, caplog, measure, kernel, bandwidth
):
    data = (DATA_X, DATA_Y)
    cond = DATA_Z if measure == "cmi" else None

    def run(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    *data,
                    measure=measure,
                    approach="kernel",
                    cond=cond,
                    bandwidth=bandwidth,
                    kernel=kernel,
                )
                return estimator, estimator.global_val(), None
            except Exception as error:
                return None, None, (type(error), str(error))

    python_outcome = run("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = run("auto")
    if python_outcome[2] is not None:
        assert auto_outcome[2] == python_outcome[2]
    else:
        assert auto_outcome[2] is None
        assert auto_outcome[0].backend_used == "python"
        assert_allclose(auto_outcome[1], python_outcome[1], equal_nan=True)
    assert any(
        "bandwidth" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=bandwidth,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_cmi_extreme_bandwidth_soft_fallback(
    require_native, caplog, measure, kernel
):
    data = (DATA_X, DATA_Y)
    cond = DATA_Z if measure == "cmi" else None
    bandwidth = 1e-200
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=bandwidth,
            kernel=kernel,
        ).global_val()
    caplog.clear()
    with (
        warnings.catch_warnings(),
        caplog.at_level("WARNING"),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=bandwidth,
            kernel=kernel,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected, equal_nan=True)
    assert any(
        "bandwidth" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=bandwidth,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize("workers", [0, -2, True, False, 1.5, "2"])
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_unsupported_workers_soft_fallback(
    require_native, caplog, measure, workers
):
    data = (DATA_X, DATA_Y)
    cond = DATA_Z if measure == "cmi" else None

    def run(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    *data,
                    measure=measure,
                    approach="kernel",
                    cond=cond,
                    bandwidth=0.5,
                    kernel="box",
                    workers=workers,
                )
                return estimator, estimator.global_val(), None
            except Exception as error:
                return None, None, (type(error), str(error))

    python_outcome = run("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = run("auto")
    if python_outcome[2] is not None:
        assert auto_outcome[2] == python_outcome[2]
    else:
        assert auto_outcome[2] is None
        assert auto_outcome[0].backend_used == "python"
        assert_allclose(auto_outcome[1], python_outcome[1], equal_nan=True)
    assert any(
        "worker" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="worker"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.5,
            kernel="box",
            workers=workers,
        ).global_val()


def test_native_kernel_mi_cmi_missing_extension_and_runtime_error(
    monkeypatch, require_native
):
    expected, _ = _python_estimate("mi", (DATA_X, DATA_Y), bandwidth=0.5, kernel="box")
    monkeypatch.setattr(common, "load_native", lambda: None)
    for measure in ("mi", "cmi"):
        with warnings.catch_warnings(), im.backend("auto"):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                DATA_X,
                DATA_Y,
                measure=measure,
                approach="kernel",
                cond=DATA_Z if measure == "cmi" else None,
                bandwidth=0.5,
                kernel="box",
            )
            value = estimator.global_val()
        assert estimator.backend_used == "python"
        if measure == "mi":
            assert_allclose(value, expected)
        with (
            im.backend("rust"),
            pytest.raises(BackendUnavailableError, match="not installed"),
        ):
            im.estimator(
                DATA_X,
                DATA_Y,
                measure=measure,
                approach="kernel",
                cond=DATA_Z if measure == "cmi" else None,
                bandwidth=0.5,
                kernel="box",
            ).global_val()

    class BrokenNative:
        BINDING_API_VERSION = 2
        CAPABILITIES = (
            "mi.kernel.global",
            "mi.kernel.local",
            "cmi.kernel.global",
            "cmi.kernel.local",
        )

        @staticmethod
        def kernel_mi_global(*args, **kwargs):
            raise RuntimeError("kernel mi native failure")

        @staticmethod
        def kernel_cmi_global(*args, **kwargs):
            raise RuntimeError("kernel cmi native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    for measure in ("mi", "cmi"):
        with warnings.catch_warnings(), im.backend("auto"):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                DATA_X,
                DATA_Y,
                measure=measure,
                approach="kernel",
                cond=DATA_Z if measure == "cmi" else None,
                bandwidth=0.5,
                kernel="box",
            )
            with pytest.raises(RuntimeError, match="native failure"):
                estimator.global_val()
            assert estimator.backend_used is None


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_missing_capability_falls_back_or_raises(
    monkeypatch, require_native, measure
):
    class GlobalOnlyNative(FakeLazyNative):
        CAPABILITIES = tuple(
            capability
            for capability in FakeLazyNative.CAPABILITIES
            if capability not in ("mi.kernel.local", "cmi.kernel.local")
        )

    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (DATA_X, DATA_Y),
        cond=DATA_Z if measure == "cmi" else None,
        bandwidth=0.5,
        kernel="box",
        local=True,
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=DATA_Z if measure == "cmi" else None,
            bandwidth=0.5,
            kernel="box",
        )
        local_values = estimator.local_vals()
    assert estimator.backend_used == "python"
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=DATA_Z if measure == "cmi" else None,
            bandwidth=0.5,
            kernel="box",
        )
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.backend_used == "rust"
        with pytest.raises(UnsupportedOperation, match="from the Rust backend"):
            estimator.local_vals()
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=DATA_Z if measure == "cmi" else None,
            bandwidth=0.5,
            kernel="box",
        ).local_vals()


def test_fake_native_kernel_mi_cmi_protocol_flow(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    for measure, cond in (("mi", None), ("cmi", DATA_Z)):
        expected_global, expected_local, _ = _python_estimate(
            measure,
            (DATA_X, DATA_Y),
            cond=cond,
            bandwidth=0.5,
            kernel="box",
            base=2,
            local=True,
        )
        with warnings.catch_warnings(), im.backend("rust"):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                DATA_X,
                DATA_Y,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=0.5,
                kernel="box",
                base=2,
            )
            assert estimator.global_val() == pytest.approx(expected_global)
            assert estimator.backend_used == "rust"
            local_values = estimator.local_vals()
        assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
        if measure == "mi":
            assert native.kernel_mi_global_calls == 1
            assert native.kernel_mi_local_calls == 1
        else:
            assert native.kernel_cmi_global_calls == 1
            assert native.kernel_cmi_local_calls == 1


# --- Statistical tests and resampling -------------------------------------


@pytest.mark.parametrize(
    "method,block_len",
    [
        ("permutation_test", None),
        ("bootstrap", None),
        ("block_bootstrap", 4),
    ],
)
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_statistical_test_restores_and_observes(
    require_native, measure, method, block_len
):
    cond = DATA_Z if measure == "cmi" else None
    kwargs = dict(
        bandwidth=0.5,
        kernel="box",
        base=2,
        seed=8,
    )
    # Reference Python statistical test with the same seed.
    python_est = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=cond,
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_result = python_est.statistical_test(
            n_tests=5, method=method, block_len=block_len
        )
    python_observed = python_est.global_val()

    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=cond,
            **kwargs,
        )
        # Cache a native result first to exercise cached native observed paths.
        native_global = estimator.global_val()
        original_data = estimator.data
        original_cond = estimator.cond if measure == "cmi" else None
        result = estimator.statistical_test(
            n_tests=5, method=method, block_len=block_len
        )
        assert estimator.data is original_data
        if measure == "cmi":
            assert estimator.cond is original_cond
        assert estimator.global_val() == pytest.approx(native_global)
    assert estimator.backend_used == "rust"
    assert result.n_tests == 5
    assert result.method == method
    assert result.test_values.shape == (5,)
    assert np.ptp(result.test_values) > 0
    assert result.observed_value == pytest.approx(python_observed, rel=1e-9, abs=1e-10)
    assert result.p_value == pytest.approx(python_result.p_value)
    assert_allclose(result.test_values, python_result.test_values)

    # A fresh native-capable estimator computes the Python observed value
    # without leaving stale cache or backend state.
    fresh = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=cond,
        **kwargs,
    )
    fresh_data = fresh.data
    fresh_cond = fresh.cond if measure == "cmi" else None
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        fresh_result = fresh.statistical_test(
            n_tests=5, method=method, block_len=block_len
        )
    assert fresh.data is fresh_data
    if measure == "cmi":
        assert fresh.cond is fresh_cond
    assert fresh_result.observed_value == pytest.approx(
        python_observed, rel=1e-9, abs=1e-10
    )
    assert fresh_result.p_value == pytest.approx(python_result.p_value)
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert fresh.global_val() == pytest.approx(python_observed)
    assert fresh.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_statistical_tests_after_reassignment(
    require_native, measure
):
    cond = DATA_Z if measure == "cmi" else None
    estimator = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=cond,
        bandwidth=0.5,
        kernel="box",
        seed=11,
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        result = estimator.statistical_test(n_tests=4, method="permutation_test")
    assert result.n_tests == 4
    assert np.ptp(result.test_values) > 0
    # Resampling restored the original snapshot views exactly.
    assert estimator.data is estimator._native_data_snapshot
    if measure == "cmi":
        assert estimator.cond is estimator._native_cond_snapshot
        expected, _ = _python_estimate(
            "cmi", (DATA_X, DATA_Y), cond=DATA_Z, bandwidth=0.5, kernel="box"
        )
        assert estimator.global_val() == pytest.approx(expected)


def test_python_kernel_mi_cmi_fallback_reference_still_works():
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert im.mutual_information(
            DATA_X, DATA_Y, approach="kernel", bandwidth=0.5, kernel="box"
        ) == pytest.approx(
            _python_estimate("mi", (DATA_X, DATA_Y), bandwidth=0.5, kernel="box")[0]
        )
        expected = _python_estimate(
            "cmi",
            (DATA_X, DATA_Y),
            cond=DATA_Z,
            bandwidth=0.5,
            kernel="box",
        )[0]
        assert im.conditional_mutual_information(
            DATA_X,
            DATA_Y,
            cond=DATA_Z,
            approach="kernel",
            bandwidth=0.5,
            kernel="box",
        ) == pytest.approx(expected)
        estimator = KernelCMIEstimator(
            DATA_X, DATA_Y, cond=DATA_Z, bandwidth=0.5, kernel="box"
        )
        assert estimator.global_val() == pytest.approx(expected)
        assert estimator.local_vals().shape == (len(DATA_X),)
        assert isinstance(estimator.data, tuple)
        assert isinstance(estimator.cond, ndarray)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_statistical_test_under_rust_context(
    require_native, measure
):
    cond = DATA_Z if measure == "cmi" else None
    estimator = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=cond,
        bandwidth=0.5,
        kernel="box",
        base=2,
        seed=8,
    )
    python_est = im.estimator(
        DATA_X,
        DATA_Y,
        measure=measure,
        approach="kernel",
        cond=cond,
        bandwidth=0.5,
        kernel="box",
        base=2,
        seed=8,
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_result = python_est.statistical_test(n_tests=4, method="bootstrap")
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        result = estimator.statistical_test(n_tests=4, method="bootstrap")
    assert result.p_value == pytest.approx(python_result.p_value)
    assert_allclose(result.test_values, python_result.test_values)
    assert np.ptp(result.test_values) > 0
    # Statistical tests run on Python and leave an uncached native estimator
    # without a stale backend result.
    assert estimator.backend_used is None
    expected, _ = _python_estimate(
        measure, (DATA_X, DATA_Y), cond=cond, base=2, bandwidth=0.5, kernel="box"
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


def test_kernel_cmi_cond_inplace_mutation_observed_by_native(require_native):
    cond_source = DATA_Z.copy()
    estimator = im.estimator(
        DATA_X,
        DATA_Y,
        measure="cmi",
        approach="kernel",
        cond=cond_source,
        bandwidth=0.5,
        kernel="box",
    )
    expected_initial, _ = _python_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=cond_source.copy(),
        bandwidth=0.5,
        kernel="box",
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected_initial)
    updated_cond = 0.5 * DATA_Z + 0.25 * DATA_Y - 0.1 * DATA_X
    estimator.cond[:, 0] = updated_cond
    expected_updated, _ = _python_estimate(
        "cmi",
        (DATA_X, DATA_Y),
        cond=updated_cond,
        bandwidth=0.5,
        kernel="box",
    )
    estimator.res_global = None
    estimator.res_local = None
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected_updated)
    assert estimator.backend_used == "rust"
    assert expected_updated != pytest.approx(expected_initial)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_statistical_test_preserves_global_only_lazy_loader(
    require_native, native_spy, measure
):
    cond = DATA_Z if measure == "cmi" else None
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (DATA_X, DATA_Y),
        cond=cond,
        bandwidth=0.5,
        kernel="box",
        base=2,
        local=True,
    )
    global_name = "kernel_mi_global" if measure == "mi" else "kernel_cmi_global"
    local_name = "kernel_mi_local" if measure == "mi" else "kernel_cmi_local"
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA_X,
            DATA_Y,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.5,
            kernel="box",
            base=2,
            seed=8,
        )
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.res_local is None
        assert estimator.backend_used == "rust"
        loader = estimator._local.loader
        assert loader is not None
        assert estimator._local.state == "lazy"
        assert native_spy.count(global_name) == 1
        assert native_spy.count(local_name) == 0

        result = estimator.statistical_test(n_tests=3, method="permutation_test")
        assert result.observed_value == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert result.n_tests == 3
        assert np.ptp(result.test_values) > 0
        assert estimator.res_global == pytest.approx(expected_global)
        assert estimator.res_local is None
        assert estimator.backend_used == "rust"
        assert estimator._local.loader is loader
        assert estimator._local.state == "lazy"
        assert native_spy.count(global_name) == 1
        assert native_spy.count(local_name) == 0

        local_values = estimator.local_vals()
        assert_allclose(
            local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True
        )
        assert local_values.shape == (len(DATA_X),)
        assert estimator.backend_used == "rust"
        assert estimator.res_global == pytest.approx(expected_global)
        assert native_spy.count(global_name) == 1
        assert native_spy.count(local_name) == 1
        assert estimator._local.loader is None
        assert estimator.local_vals() is local_values
        assert native_spy.count(local_name) == 1


def _unaligned_float64(values):
    raw = bytearray(values.nbytes + 1)
    array_value = np.ndarray(values.shape, dtype=float64, buffer=raw, offset=1)
    array_value[:] = values
    assert int(array_value.ctypes.data) % np.dtype(float64).itemsize == 1
    return array_value


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_mi_cmi_unaligned_input_hard_rejection(
    require_native, measure, backend
):
    unaligned_x = _unaligned_float64(DATA_X)
    unaligned_z = _unaligned_float64(DATA_Z)
    if measure == "mi":
        cases = [((unaligned_x, DATA_Y), None)]
    else:
        cases = [
            ((unaligned_x, DATA_Y), DATA_Z),
            ((DATA_X, DATA_Y), unaligned_z),
        ]
    for data, cond in cases:
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(
                UnsupportedBackendOperationError, match="not aligned to 8 bytes"
            ),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=0.5,
                kernel="box",
            ).global_val()


def test_native_kernel_mi_cmi_negative_stride_1d_parity(require_native, prep_guard):
    negative_x = DATA_X.copy()[::-1]
    negative_z = DATA_Z.copy()[::-1]
    assert negative_x.strides[0] == -np.dtype(float64).itemsize
    assert negative_z.strides[0] == -np.dtype(float64).itemsize
    cases = (
        ("mi", (negative_x, DATA_Y), None),
        ("cmi", (negative_x, DATA_Y), negative_z),
    )
    expected = [
        _python_estimate(
            measure,
            data,
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            local=True,
        )
        for measure, data, cond in cases
    ]
    guard = prep_guard()
    for (measure, data, cond), expected_case in zip(cases, expected):
        expected_global, expected_local, _ = expected_case
        global_value, local_values, estimator = _native_estimate(
            measure,
            data,
            cond=cond,
            bandwidth=0.6,
            kernel="gaussian",
            local=True,
        )
        assert estimator.backend_used == "rust"
        assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
        assert_allclose(
            local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True
        )
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_cmi_exact_32_dimensions_native(
    require_native, caplog, measure, kernel
):
    rng = np.random.default_rng(20261227)
    if measure == "mi":
        data = (rng.normal(size=(8, 16)), rng.normal(size=(8, 16)))
        cond = None
    else:
        data = (rng.normal(size=(8, 15)), rng.normal(size=(8, 15)))
        cond = rng.normal(size=(8, 2))
    expected_global, expected_local, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        bandwidth=0.8,
        kernel=kernel,
        local=True,
    )
    caplog.clear()
    with warnings.catch_warnings(), caplog.at_level("WARNING"), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        )
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(
        global_value, expected_global, rtol=1e-9, atol=1e-10, equal_nan=True
    )
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert local_values.shape == (8,)
    assert not [
        record for record in caplog.records if "at most 32 dimensions" in record.message
    ]


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_mi_cmi_33_dimensions_boundary_soft_fallback(
    require_native, caplog, measure, kernel
):
    rng = np.random.default_rng(20261228)
    if measure == "mi":
        data = (rng.normal(size=(8, 17)), rng.normal(size=(8, 16)))
        cond = None
    else:
        data = (rng.normal(size=(8, 16)), rng.normal(size=(8, 16)))
        cond = rng.normal(size=(8, 1))
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        bandwidth=0.8,
        kernel=kernel,
    )
    caplog.clear()
    with (
        warnings.catch_warnings(),
        caplog.at_level("WARNING"),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert any(
        "at most 32 dimensions" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        ).global_val()
