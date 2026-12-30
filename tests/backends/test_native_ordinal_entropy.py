"""Real-extension and protocol tests for native ordinal entropy operations."""

from io import UnsupportedOperation
from math import factorial
import sys
from types import SimpleNamespace
import warnings

import pytest
from numpy.lib.stride_tricks import as_strided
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
    int16,
    int32,
    int64,
    log2,
    mean,
    nan,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.random import default_rng
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import descriptors as descriptors_module
from infomeasure.backends import ordinal_entropy as adapter
from infomeasure.backends.models import NOT_APPLICABLE
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    NativeGroup,
    continuous_array_descriptor,
    continuous_variable_descriptor,
    dtype_code,
)
from infomeasure.backends.preparation import (
    PreparedVariable,
    prepare_continuous_variable,
)
from infomeasure.estimators.utils import ordinal as ordinal_utils
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative
from tests.estimators.entropy.test_ordinal import uniform_data

DATA = array([1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 4.0, 2.0], dtype=float64)
TIES = array([1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 3.0, 1.0, 2.0], dtype=float64)
TIE_FREE = array([3.1, 1.2, 4.4, 1.5, 9.2, 2.6, 5.3, 5.8, 9.7, 7.9, 3.3], dtype=float64)
QUANTITY_CASES = (
    ("DATA", DATA),
    ("TIES", TIES),
    ("TIE_FREE", TIE_FREE),
)
PARITY_PARAMETERS = tuple(
    (order, step_size)
    for order in (2, 3, 4, 5)
    for step_size in (1, 2, 3)
    if (order - 1) * step_size + 1 <= len(DATA)
)
CROSS_PARAMETERS = tuple(
    (order, step_size)
    for order in (1, 2, 3, 4, 5)
    for step_size in (1, 2, 3)
    if (order - 1) * step_size + 1 <= 11
)
WIDE_INTEGER_CASES = (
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
    (
        "int64-mixed",
        array(
            [-(2**62), -(2**62) + 1, 0, 2**53, 2**53 + 1, 2**53, 0, -(2**62) + 1],
            dtype=int64,
        ),
    ),
    (
        "uint64-mixed",
        array(
            [2**53, 2**53 + 1, 2**63, 2**63 + 1, 2**53 + 1, 2**63, 2**53, 2**63 + 1],
            dtype=uint64,
        ),
    ),
)
WIDE_STEP_PARAMETERS = ((2, 2), (2, 3), (3, 2))
Q_DATA = array([2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0, 3.0, 1.0], dtype=float64)
NON_CONTIGUOUS_2D = array([[0.0, 1.0, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0]], dtype=float64)[
    :, ::2
]
FOREIGN_INT32 = np_dtype(">i4" if sys.byteorder == "little" else "<i4")
FOREIGN_FLOAT64 = np_dtype(">f8" if sys.byteorder == "little" else "<f8")


class StrictOrdinalGuard:
    """Fail if Python performs O(n) ordinal preparation or symbolization."""

    def __init__(self, monkeypatch):
        self.calls = []

        def fail(name):
            def wrapped(*args, **kwargs):
                self.calls.append(name)
                raise AssertionError(f"unexpected Python preparation call: {name}")

            return wrapped

        from infomeasure.estimators.entropy import ordinal as ordinal_estimator_module
        from infomeasure.utils.data import DiscreteData, LazyDiscreteData
        import infomeasure.utils.data as data_module
        import numpy as np

        monkeypatch.setattr(np, "unique", fail("np.unique"))
        monkeypatch.setattr(np, "ascontiguousarray", fail("np.ascontiguousarray"))
        monkeypatch.setattr(np, "copy", fail("np.copy"))
        monkeypatch.setattr(np, "isnan", fail("np.isnan"))
        monkeypatch.setattr(np, "argsort", fail("np.argsort"))
        monkeypatch.setattr(
            ordinal_estimator_module,
            "symbolize_series",
            fail("symbolize_series"),
        )
        monkeypatch.setattr(
            ordinal_estimator_module,
            "reduce_joint_space",
            fail("reduce_joint_space"),
        )
        monkeypatch.setattr(ordinal_utils, "symbolize_series", fail("symbolize_series"))
        monkeypatch.setattr(
            ordinal_utils, "reduce_joint_space", fail("reduce_joint_space")
        )
        for bound_name in (
            "apply_along_axis",
            "argsort",
            "as_strided",
            "unique",
            "column_stack",
        ):
            monkeypatch.setattr(ordinal_utils, bound_name, fail(bound_name))
        monkeypatch.setattr(
            DiscreteData, "from_data", classmethod(fail("DiscreteData.from_data"))
        )
        monkeypatch.setattr(
            LazyDiscreteData, "resolve", fail("LazyDiscreteData.resolve")
        )
        monkeypatch.setattr(data_module, "unique", fail("numpy.unique"))

    def assert_clean(self):
        assert self.calls == []


@pytest.fixture
def strict_guard(monkeypatch):
    guards = []

    def install():
        guard = StrictOrdinalGuard(monkeypatch)
        guards.append(guard)
        return guard

    yield install
    for guard in guards:
        guard.assert_clean()


def _python_entropy(
    data, *, embedding_dim, step_size=1, stable=False, base="e", local=False
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data,
            measure="h",
            approach="ordinal",
            embedding_dim=embedding_dim,
            step_size=step_size,
            stable=stable,
            base=base,
        )
        if local:
            return estimator.local_vals()
        return estimator.global_val()


def _python_cross(p, q, *, embedding_dim, step_size=1, stable=False, base="e"):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.cross_entropy(
            p,
            q,
            approach="ordinal",
            embedding_dim=embedding_dim,
            step_size=step_size,
            stable=stable,
            base=base,
        )


def _native_estimator(
    data, *, embedding_dim, step_size=1, stable=False, base="e", backend="rust"
):
    im.Config.set("backend", backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.estimator(
            data,
            measure="h",
            approach="ordinal",
            embedding_dim=embedding_dim,
            step_size=step_size,
            stable=stable,
            base=base,
        )


def _native_cross_estimator(
    p, q, *, embedding_dim, step_size=1, stable=False, base="e", backend="rust"
):
    im.Config.set("backend", backend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.estimator(
            p,
            q,
            measure="cross_entropy",
            approach="ordinal",
            embedding_dim=embedding_dim,
            step_size=step_size,
            stable=stable,
            base=base,
        )


def _group_wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _assert_layout_message(message):
    assert "materialize or reshape" in message
    assert "tuple" in message


def _normalize_patterns(patterns) -> list:
    normalized = []
    for pattern in patterns:
        if isinstance(pattern, tuple):
            normalized.append(tuple(int(value) for value in pattern))
        elif hasattr(pattern, "__len__") and not isinstance(pattern, (str, bytes)):
            normalized.append(tuple(int(value) for value in pattern))
        else:
            normalized.append(int(pattern))
    return normalized


def _normalize_dist(dist: dict) -> dict:
    normalized = {}
    for key, value in dist.items():
        if isinstance(key, tuple):
            normalized_key = tuple(int(item) for item in key)
        else:
            normalized_key = int(key)
        normalized[normalized_key] = float(value)
    return normalized


def _assert_pre_global_state(estimator, expected_global, expected_backend):
    assert estimator.backend_used == expected_backend
    assert estimator.res_local is None
    if expected_backend is None:
        assert estimator.res_global is None
    else:
        assert_allclose(estimator.res_global, expected_global)


def _assert_metadata_parity(python_estimator, native_estimator):
    python_dist = _normalize_dist(python_estimator.dist_dict)
    native_dist = _normalize_dist(native_estimator.dist_dict)
    assert set(native_dist) == set(python_dist)
    for key, value in python_dist.items():
        assert native_dist[key] == pytest.approx(value)
    assert _normalize_patterns(native_estimator.patterns) == _normalize_patterns(
        python_estimator.patterns
    )


# --- Descriptor layer / policy --------------------------------------------


@pytest.mark.parametrize(
    "dtype,expected_code",
    [
        (bool_, 1),
        (int8, 2),
        (int16, 3),
        (int32, 4),
        (int64, 5),
        (uint8, 6),
        (uint16, 7),
        (uint32, 8),
        (uint64, 9),
        (float32, 10),
        (float64, 11),
    ],
)
def test_continuous_descriptor_dtype_codes_and_wires(dtype, expected_code):
    values = array([0, 1, 2, 1], dtype=dtype)
    descriptor = continuous_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.dtype_code == expected_code == int(dtype_code(values.dtype))
    assert descriptor.wire == (
        int(values.ctypes.data),
        4,
        1,
        expected_code,
        int(values.strides[0]),
        0,
    )
    group = continuous_variable_descriptor(values)
    assert isinstance(group, NativeGroup)
    assert group.rows == 4
    assert group.wire == (descriptor.wire,)
    prepared = prepare_continuous_variable(values)
    assert isinstance(prepared, PreparedVariable)
    assert prepared.wire == group.wire


@pytest.mark.parametrize("values", [DATA[::2], TIES[::-1], DATA[1:][::-2]])
def test_continuous_descriptor_compacts_strided_views_runtime(values):
    descriptor = continuous_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.address == int(values.ctypes.data)
    assert descriptor.row_stride == int(values.strides[0])
    assert descriptor.cols == 1
    assert descriptor.col_stride == 0
    assert descriptor.owner is values


def test_continuous_joint_descriptor_geometry_and_wire():
    group = continuous_variable_descriptor((DATA, Q_DATA))
    assert isinstance(group, NativeGroup)
    assert len(group.wire) == 2
    assert group.rows == len(DATA)
    assert group.column_count == 2
    single_tuple = continuous_variable_descriptor((DATA,))
    assert isinstance(single_tuple, NativeGroup)
    assert single_tuple.wire[0][5] == DATA.dtype.itemsize
    assert single_tuple.arrays[0].cols == 1
    assert single_tuple.arrays[0].col_stride == DATA.dtype.itemsize


@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b", "a"], dtype="<U1"),
        array(["a", "b", "a"], dtype=object),
        array([1 + 1j, 2 + 0j, 1 + 0j]),
    ],
)
def test_continuous_descriptor_non_numeric_dtype_fallback_warning(bad_value):
    rejection = continuous_variable_descriptor(bad_value)
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is False
    assert "does not support dtype" in rejection.reason
    assert "using the Python backend instead" in rejection.warning
    assert "numeric" in rejection.warning
    prepared = prepare_continuous_variable(bad_value)
    assert isinstance(prepared, DescriptorRejection)


@pytest.mark.parametrize(
    "bad_value",
    [
        array([1, 2], dtype=FOREIGN_INT32),
        array([1.0, 2.0], dtype=FOREIGN_FLOAT64),
        zeros((2, 2, 2), dtype=float64),
        NON_CONTIGUOUS_2D,
    ],
)
def test_continuous_descriptor_numeric_layout_compact_rejections(bad_value):
    rejection = continuous_variable_descriptor(bad_value)
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True
    assert rejection.warning is None
    _assert_layout_message(rejection.reason)


@pytest.mark.parametrize(
    "bad_value,message",
    [
        ((), "at least one array"),
        ([1.0, 2.0], "numpy ndarray"),
    ],
)
def test_continuous_variable_descriptor_edge_rejections(bad_value, message):
    issue = continuous_variable_descriptor(bad_value)
    assert isinstance(issue, DescriptorRejection)
    assert message in issue.reason


def test_continuous_variable_descriptor_rejects_row_mismatch():
    issue = continuous_variable_descriptor((DATA, Q_DATA[:4]))
    assert isinstance(issue, DescriptorRejection)
    assert "same number of rows" in issue.reason


@pytest.mark.parametrize(
    "bad_component,reason_fragment,warning_fragment",
    [
        (
            array(["a", "b", "a", "b"], dtype="<U1"),
            "does not support dtype",
            "using the Python backend instead",
        ),
        (
            array(["a", "b", "a", "b"], dtype=object),
            "does not support dtype",
            "using the Python backend instead",
        ),
        (
            array([1.0, 2.0], dtype=float64),
            "same number of rows",
            "",
        ),
    ],
    ids=["string", "object", "length-mismatch"],
)
def test_continuous_variable_descriptor_rejects_tuple_component_cases(
    bad_component, reason_fragment, warning_fragment
):
    issue = continuous_variable_descriptor((DATA, bad_component))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert reason_fragment in issue.reason
    assert warning_fragment in (issue.warning or "")


def test_continuous_descriptor_unaligned_pointer_and_stride_rejections_pure():
    raw = bytearray(64)
    base = frombuffer(raw, dtype=uint8).ctypes.data
    offset = next(index for index in (1, 2, 3) if (base + index) % 4 != 0)
    unaligned = frombuffer(raw, dtype=int32, offset=offset, count=6)
    unaligned[:] = [1, 2, 1, 2, 1, 2]
    pointer_issue = continuous_array_descriptor(unaligned)
    assert isinstance(pointer_issue, DescriptorRejection)
    assert pointer_issue.hard is True
    assert "not aligned" in pointer_issue.reason
    _assert_layout_message(pointer_issue.reason)

    base_values = array([1, 2, 3, 4, 5, 6], dtype=int16)
    strided = as_strided(base_values, shape=(4,), strides=(3,))
    stride_issue = continuous_array_descriptor(strided)
    assert isinstance(stride_issue, DescriptorRejection)
    assert stride_issue.hard is True
    assert "stride 3" in stride_issue.reason
    assert "not aligned" in stride_issue.reason
    _assert_layout_message(stride_issue.reason)


@pytest.mark.parametrize(
    "builder", [continuous_array_descriptor, continuous_variable_descriptor]
)
def test_continuous_descriptor_null_pointer_rejection_pure(monkeypatch, builder):
    class _NullPointerArray:
        ndim = 1
        flags = SimpleNamespace(c_contiguous=True)
        size = 2
        dtype = array([1.0, 2.0]).dtype
        ctypes = SimpleNamespace(data=0)
        strides = (8,)
        shape = (2,)

    monkeypatch.setattr(
        descriptors_module, "ndarray", (array([1.0]).__class__, _NullPointerArray)
    )
    issue = builder(_NullPointerArray())
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True
    assert "null data buffer pointer" in issue.reason
    _assert_layout_message(issue.reason)


def test_continuous_descriptor_supports_c_contiguous_2d_for_future_families():
    matrix = array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=float64)
    descriptor = continuous_array_descriptor(matrix)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.rows == 3
    assert descriptor.cols == 2
    assert descriptor.row_stride == 16
    assert descriptor.col_stride == 8
    group = continuous_variable_descriptor(matrix)
    assert isinstance(group, NativeGroup)
    assert group.rows == 3
    assert group.column_count == 2
    prepared = prepare_continuous_variable(matrix)
    assert isinstance(prepared, PreparedVariable)
    assert prepared.wire == group.wire


# --- Direct Rust binding API ----------------------------------------------


def test_native_ordinal_capabilities_and_direct_abi(require_native, strict_guard):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "entropy.ordinal.global",
        "entropy.ordinal.local",
        "cross_entropy.ordinal.global",
    } <= capabilities
    wire = _group_wire(DATA)
    expected = _python_entropy(DATA, embedding_dim=3)
    expected_local = _python_entropy(DATA, embedding_dim=3, local=True)
    expected_cross = _python_cross(DATA, Q_DATA, embedding_dim=3)
    guard = strict_guard()
    assert_allclose(require_native.ordinal_entropy_global(wire, 3, 1, True), expected)
    output = full(len(DATA) - 2, 424242.0, dtype=float64)
    global_scaled = require_native.ordinal_entropy_local(
        wire, 3, 1, True, int(output.ctypes.data), 1.0
    )
    assert_allclose(output, expected_local)
    assert_allclose(global_scaled, expected)
    restore = full(len(output), 424242.0, dtype=float64)
    global_scaled = require_native.ordinal_entropy_local(
        wire, 3, 1, True, int(restore.ctypes.data), 2.0
    )
    assert_allclose(restore, output * 2.0)
    assert_allclose(global_scaled, expected * 2.0)
    value, common_support = require_native.ordinal_cross_entropy_global(
        _group_wire(DATA), _group_wire(Q_DATA), 3, 1, True
    )
    assert isinstance(value, float)
    assert common_support is True
    assert_allclose(value, expected_cross)
    guard.assert_clean()


@pytest.mark.parametrize("base", ["e", 2, 10, 3, 2.5, 0.5])
def test_native_ordinal_direct_log_mode_parity(require_native, base):
    log_kind, log_base = adapter._log_semantics(base)
    wire = _group_wire(TIES)
    expected_global = _python_entropy(TIES, embedding_dim=3, base=base)
    expected_local = _python_entropy(TIES, embedding_dim=3, base=base, local=True)
    expected_cross = _python_cross(TIES, Q_DATA, embedding_dim=3, base=base)
    global_value = require_native.ordinal_entropy_global(
        wire, 3, 1, True, log_kind, log_base
    )
    output = full(len(TIES) - 2, 424242.0, dtype=float64)
    local_global = require_native.ordinal_entropy_local(
        wire,
        3,
        1,
        True,
        int(output.ctypes.data),
        common.entropy_scale(base),
        log_kind,
        log_base,
    )
    assert_allclose(global_value, expected_global, rtol=1e-10, atol=1e-12)
    assert_allclose(output, expected_local, rtol=1e-10, atol=1e-12)
    assert_allclose(local_global, expected_global, rtol=1e-10, atol=1e-12)
    cross_value, common_support = require_native.ordinal_cross_entropy_global(
        _group_wire(TIES),
        _group_wire(Q_DATA),
        3,
        1,
        True,
        log_kind,
        log_base,
    )
    assert common_support is True
    assert_allclose(cross_value, expected_cross, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "log_kind,log_base,message",
    [
        (-1, 0.0, "Unknown native ordinal logarithm mode"),
        (4, 0.0, "Unknown native ordinal logarithm mode"),
        (3, 0.0, "finite non-zero denominator"),
        (3, nan, "finite non-zero denominator"),
        (3, float("inf"), "finite non-zero denominator"),
    ],
)
def test_native_ordinal_direct_log_mode_validation(
    require_native, log_kind, log_base, message
):
    wire = _group_wire(DATA)
    with pytest.raises(ValueError, match=message):
        require_native.ordinal_entropy_global(wire, 3, 1, True, log_kind, log_base)
    with pytest.raises(ValueError, match=message):
        require_native.ordinal_cross_entropy_global(
            wire, wire, 3, 1, True, log_kind, log_base
        )


@pytest.mark.parametrize("min_length", [10, 100, 1000])
def test_native_ordinal_uniform_maximum_base_two_exact(require_native, min_length):
    data = uniform_data(
        3,
        min_length=min_length,
        rng=default_rng(42),
        max_len_abort=10_000,
    )
    estimator = _native_estimator(data, embedding_dim=3, base=2)
    assert estimator.global_val() == log2(factorial(3))
    assert estimator.backend_used == "rust"
    assert_allclose(
        estimator.local_vals(),
        _python_entropy(data, embedding_dim=3, base=2, local=True),
        rtol=1e-10,
        atol=1e-12,
    )


def test_native_ordinal_direct_binding_param_validation(require_native):
    wire = _group_wire(DATA)
    with pytest.raises(ValueError, match="embedding_dim must be a positive"):
        require_native.ordinal_entropy_global(wire, 0, 1, True)
    with pytest.raises(ValueError, match="step_size must be a positive"):
        require_native.ordinal_entropy_global(wire, 2, 0, True)
    with pytest.raises(ValueError, match="at most 20"):
        require_native.ordinal_entropy_global(wire, 21, 1, True)
    with pytest.raises(ValueError, match="too large"):
        require_native.ordinal_entropy_global(
            _group_wire(array([1.0, 2.0])), 4, 1, True
        )
    with pytest.raises(ValueError, match="too large"):
        require_native.ordinal_entropy_global(wire, 20, 2**62, True)
    output = zeros(len(DATA), dtype=float64)
    with pytest.raises(TypeError, match="'int' object is not iterable"):
        require_native.ordinal_entropy_local(
            wire, 1, 1, True, int(output.ctypes.data), 1.0
        )
    joint_wire = _group_wire((DATA, Q_DATA))
    with pytest.raises(TypeError, match="'numpy.int64' object is not iterable"):
        require_native.ordinal_entropy_local(
            joint_wire, 1, 1, True, int(output.ctypes.data), 1.0
        )


def _malformed_descriptor_cases():
    raw = array([1.0, 2.0, 3.0], dtype=float64)
    base = int(raw.ctypes.data)
    return (
        ("empty_rows", ((base, 0, 1, 11, 8, 0),), "must not be empty"),
        ("null_pointer", ((0, 3, 1, 11, 8, 0),), "must not be null"),
        (
            "misaligned_pointer",
            ((base + 1, 3, 1, 11, 8, 0),),
            "not aligned to 8 bytes",
        ),
        (
            "misaligned_stride",
            ((base, 3, 1, 11, 4, 0),),
            "stride 4 is not aligned to 8 bytes",
        ),
        (
            "foreign_endian",
            ((base, 3, 1, 11 | 0x100, 8, 0),),
            "non-native byte order",
        ),
        ("unknown_dtype", ((base, 3, 1, 99, 8, 0),), "Unsupported numeric dtype"),
        (
            "non_1d_2d",
            ((base, 2, 2, 11, 16, 8),),
            "must be 1D arrays",
        ),
        ("empty_group", (), "requires at least one array"),
        ("short_descriptor", ((base, 3, 1, 11, 8),), "must have 6 fields"),
        ("not_descriptor", 123, "descriptor tuple"),
    )


@pytest.mark.parametrize("_case,descriptor,message", _malformed_descriptor_cases())
def test_native_ordinal_rust_descriptor_validation(
    require_native, _case, descriptor, message
):
    with pytest.raises(ValueError, match=message):
        require_native.ordinal_entropy_global(descriptor, 2, 1, True)


@pytest.mark.parametrize(
    "joint,order,message",
    [
        (False, 1, "'int' object is not iterable"),
        (True, 1, "'numpy.int64' object is not iterable"),
        (True, 2, "'numpy.int64' object is not iterable"),
    ],
)
def test_native_ordinal_direct_local_type_error_precedes_non_finite(
    require_native, joint, order, message
):
    data = array([1.0, 2.0, nan, 4.0, 5.0], dtype=float64)
    wire = _group_wire((data, data)) if joint else _group_wire(data)
    output = zeros(len(data) * 2, dtype=float64)
    with pytest.raises(TypeError, match=message):
        require_native.ordinal_entropy_local(
            wire, order, 1, True, int(output.ctypes.data), 1.0
        )


def test_native_ordinal_local_output_pointer_validation(require_native):
    wire = _group_wire(DATA)
    output = zeros(len(DATA) - 1, dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.ordinal_entropy_local(wire, 2, 1, True, 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.ordinal_entropy_local(
            wire, 2, 1, True, int(output.ctypes.data) + 1, 1.0
        )


# --- Global/local parity ---------------------------------------------------


@pytest.mark.parametrize(
    "data", [DATA, TIES, TIE_FREE], ids=["DATA", "TIES", "TIE_FREE"]
)
@pytest.mark.parametrize("order,step_size", PARITY_PARAMETERS)
@pytest.mark.parametrize("stable", [False, True])
def test_native_ordinal_entropy_global_local_parity(
    require_native, strict_guard, data, order, step_size, stable
):
    expected_global = _python_entropy(
        data, embedding_dim=order, step_size=step_size, stable=stable
    )
    expected_local = _python_entropy(
        data,
        embedding_dim=order,
        step_size=step_size,
        stable=stable,
        local=True,
    )
    guard = strict_guard()
    estimator = _native_estimator(
        data, embedding_dim=order, step_size=step_size, stable=stable
    )
    value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-10, atol=1e-12)
    assert estimator.res_local is None
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert len(local_values) == len(data) - (order - 1) * step_size
    assert_allclose(
        local_values,
        expected_local,
        rtol=1e-10,
        atol=1e-12,
    )
    assert guard.calls == []


@pytest.mark.parametrize(
    "backend,expected_backend",
    [("python", "python"), ("auto", "rust"), ("rust", "rust")],
)
@pytest.mark.parametrize(
    "data,local_message",
    [
        (TIES, "'int' object is not iterable"),
        ((TIES, Q_DATA), "'numpy.int64' object is not iterable"),
    ],
    ids=["simple", "joint"],
)
def test_native_ordinal_order_one_global_zero_and_local_type_error(
    require_native, caplog, backend, expected_backend, data, local_message
):
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend(backend):
        estimator = im.estimator(data, measure="h", approach="ordinal", embedding_dim=1)
        global_value = estimator.global_val()
        assert global_value == 0.0
        with pytest.raises(TypeError, match=local_message):
            estimator.local_vals()
    assert estimator.backend_used == expected_backend
    assert estimator.res_local is None
    assert any(
        "Ordinal entropy is always 0 for embedding_dim=1" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "data",
    [data for _, data in WIDE_INTEGER_CASES],
    ids=[name for name, _ in WIDE_INTEGER_CASES],
)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_native_ordinal_wide_integer_exact_ordering(
    require_native, strict_guard, data, order
):
    expected_global = _python_entropy(data, embedding_dim=order, stable=True)
    expected_local = _python_entropy(data, embedding_dim=order, stable=True, local=True)
    reversed_data = data[::-1]
    expected_cross = _python_cross(
        data, reversed_data, embedding_dim=order, stable=True
    )
    assert expected_global > 0.0
    guard = strict_guard()
    estimator = _native_estimator(data, embedding_dim=order, stable=True)
    assert_allclose(estimator.global_val(), expected_global, rtol=1e-10, atol=1e-12)
    assert_allclose(estimator.local_vals(), expected_local, rtol=1e-10, atol=1e-12)
    assert estimator.backend_used == "rust"
    cross_estimator = _native_cross_estimator(
        data, reversed_data, embedding_dim=order, stable=True
    )
    assert_allclose(
        cross_estimator.global_val(),
        expected_cross,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )
    assert cross_estimator.backend_used == "rust"
    assert guard.calls == []


@pytest.mark.parametrize(
    "data",
    [data for _, data in WIDE_INTEGER_CASES],
    ids=[name for name, _ in WIDE_INTEGER_CASES],
)
@pytest.mark.parametrize("order,step_size", WIDE_STEP_PARAMETERS)
def test_native_ordinal_wide_integer_step_size_above_one_simple(
    require_native, strict_guard, data, order, step_size
):
    expected_global = _python_entropy(
        data, embedding_dim=order, step_size=step_size, stable=True
    )
    expected_local = _python_entropy(
        data, embedding_dim=order, step_size=step_size, stable=True, local=True
    )
    assert expected_global > 0.0
    guard = strict_guard()
    estimator = _native_estimator(
        data, embedding_dim=order, step_size=step_size, stable=True
    )
    assert_allclose(estimator.global_val(), expected_global, rtol=1e-10, atol=1e-12)
    assert_allclose(estimator.local_vals(), expected_local, rtol=1e-10, atol=1e-12)
    assert estimator.backend_used == "rust"
    assert guard.calls == []


@pytest.mark.parametrize(
    "data",
    [data for _, data in WIDE_INTEGER_CASES],
    ids=[name for name, _ in WIDE_INTEGER_CASES],
)
@pytest.mark.parametrize("order,step_size", WIDE_STEP_PARAMETERS)
def test_native_ordinal_wide_integer_joint_global(
    require_native, strict_guard, data, order, step_size
):
    other = data[::-1]
    expected = _python_entropy(
        (data, other),
        embedding_dim=order,
        step_size=step_size,
        stable=True,
    )
    guard = strict_guard()
    estimator = _native_estimator(
        (data, other), embedding_dim=order, step_size=step_size, stable=True
    )
    assert_allclose(estimator.global_val(), expected, rtol=1e-10, atol=1e-12)
    assert estimator.backend_used == "rust"
    assert guard.calls == []


def _lazy_flow_global_first(estimator, expected_global, expected_local):
    assert_allclose(estimator.global_val(), expected_global)
    assert estimator.res_local is None
    assert_allclose(estimator.local_vals(), expected_local)


def _lazy_flow_local_first(estimator, expected_global, expected_local):
    assert_allclose(estimator.local_vals(), expected_local)
    assert_allclose(estimator.global_val(), expected_global)


def _lazy_flow_global_then_local(estimator, expected_global, expected_local):
    assert_allclose(estimator.global_val(), expected_global)
    assert_allclose(estimator.local_vals(), expected_local)


@pytest.mark.parametrize(
    "flow_runner",
    [
        _lazy_flow_global_first,
        _lazy_flow_local_first,
        _lazy_flow_global_then_local,
    ],
    ids=["global_first", "local_first", "global_then_local"],
)
def test_native_ordinal_lazy_flow_and_cache(require_native, strict_guard, flow_runner):
    expected_global = _python_entropy(TIES, embedding_dim=3)
    expected_local = _python_entropy(TIES, embedding_dim=3, local=True)
    guard = strict_guard()
    estimator = _native_estimator(TIES, embedding_dim=3)
    flow_runner(estimator, expected_global, expected_local)
    assert estimator.backend_used == "rust"
    assert estimator.local_vals() is estimator.res_local
    assert guard.calls == []


@pytest.mark.parametrize(
    "data,order",
    [
        (TIES, 2),
        (TIES, 3),
        (TIES, 4),
        ((TIES, Q_DATA), 3),
    ],
    ids=["simple-order2", "simple-order3", "simple-order4", "joint-order3"],
)
def test_native_ordinal_lazy_metadata_attributes_parity(require_native, data, order):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_estimator = im.estimator(
            data, measure="h", approach="ordinal", embedding_dim=order, stable=True
        )
        python_global = python_estimator.global_val()
    native_estimator = _native_estimator(data, embedding_dim=order, stable=True)
    assert native_estimator._metadata_computed is False
    assert_allclose(native_estimator.global_val(), python_global)
    assert native_estimator._metadata_computed is False
    assert native_estimator.patterns is not None
    assert native_estimator._metadata_computed is True
    assert_allclose(native_estimator.res_global, python_global)
    _assert_metadata_parity(python_estimator, native_estimator)
    assert native_estimator.backend_used == "rust"


def test_native_ordinal_lazy_dist_dict_first_on_native_result(require_native):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_estimator = im.estimator(
            TIES, measure="h", approach="ordinal", embedding_dim=3, stable=True
        )
        python_global = python_estimator.global_val()
    estimator = _native_estimator(TIES, embedding_dim=3, stable=True)
    assert estimator._metadata_computed is False
    assert_allclose(estimator.global_val(), python_global)
    assert estimator._metadata_computed is False
    native_dist = estimator.dist_dict
    assert estimator._metadata_computed is True
    assert _normalize_dist(native_dist) == pytest.approx(
        _normalize_dist(python_estimator.dist_dict)
    )
    _assert_metadata_parity(python_estimator, estimator)
    assert estimator.backend_used == "rust"


def test_native_ordinal_cross_metadata_attributes_match_python(require_native):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_estimator = im.estimator(
            TIES,
            Q_DATA,
            measure="cross_entropy",
            approach="ordinal",
            embedding_dim=3,
        )
        python_estimator.global_val()
        with pytest.raises(AttributeError):
            _ = python_estimator.dist_dict
        assert python_estimator.patterns is None
    native_estimator = _native_cross_estimator(TIES, Q_DATA, embedding_dim=3)
    native_estimator.global_val()
    with pytest.raises(AttributeError):
        _ = native_estimator.dist_dict
    assert native_estimator.patterns is None
    assert native_estimator.backend_used == "rust"


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "bad_value",
    [nan, float("inf"), float("-inf")],
    ids=["nan", "pos-inf", "neg-inf"],
)
def test_native_ordinal_non_finite_simple_rejected(require_native, backend, bad_value):
    data = array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=float64)
    data[3] = bad_value
    with im.backend(backend):
        estimator = im.estimator(data, measure="h", approach="ordinal", embedding_dim=3)
        with pytest.raises(ValueError, match="non-finite"):
            estimator.global_val()


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "bad_value",
    [nan, float("inf"), float("-inf")],
    ids=["nan", "pos-inf", "neg-inf"],
)
def test_native_ordinal_non_finite_joint_rejected(require_native, backend, bad_value):
    data = array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=float64)
    data[3] = bad_value
    other = array([2.0, 1.0, 3.0, 2.0, 4.0, 5.0, 6.0, 7.0], dtype=float64)
    with im.backend(backend):
        estimator = im.estimator(
            (data, other), measure="h", approach="ordinal", embedding_dim=3
        )
        with pytest.raises(ValueError, match="non-finite"):
            estimator.global_val()


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "bad_value",
    [nan, float("inf"), float("-inf")],
    ids=["nan", "pos-inf", "neg-inf"],
)
def test_native_ordinal_non_finite_cross_rejected(require_native, backend, bad_value):
    data = array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=float64)
    data[3] = bad_value
    other = array([2.0, 1.0, 3.0, 2.0, 4.0, 5.0, 6.0, 7.0], dtype=float64)
    with im.backend(backend):
        estimator = im.estimator(
            data,
            other,
            measure="cross_entropy",
            approach="ordinal",
            embedding_dim=3,
        )
        with pytest.raises(ValueError, match="non-finite"):
            estimator.global_val()


def test_python_backend_still_handles_non_finite_ordinal_order_two():
    data = array([1.0, 2.0, nan, 4.0, 5.0, 6.0], dtype=float64)
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.entropy(data, approach="ordinal", embedding_dim=2)
    assert isinstance(value, float)


@pytest.mark.parametrize("base", ["e", 2, 10, 3])
def test_native_ordinal_base_scaling_parity(require_native, base):
    expected_global = _python_entropy(TIES, embedding_dim=3, base=base)
    expected_local = _python_entropy(TIES, embedding_dim=3, base=base, local=True)
    estimator = _native_estimator(TIES, embedding_dim=3, base=base)
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(estimator.global_val(), expected_global, rtol=1e-10, atol=1e-12)
    assert_allclose(local_values, expected_local, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("base", ["e", 2, 10, 3])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_native_ordinal_joint_base_scaling_parity(require_native, base, order):
    data = (TIES, Q_DATA)
    expected = _python_entropy(data, embedding_dim=order, base=base)
    estimator = _native_estimator(data, embedding_dim=order, base=base)
    assert estimator.global_val() == pytest.approx(expected, rel=1e-10, abs=1e-12)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("base", [2, 10, 3])
def test_native_ordinal_cross_entropy_base_scaling_parity(require_native, base):
    expected = _python_cross(TIES, Q_DATA, embedding_dim=3, base=base)
    estimator = _native_cross_estimator(TIES, Q_DATA, embedding_dim=3, base=base)
    assert estimator.global_val() == pytest.approx(expected, rel=1e-10, abs=1e-12)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("base", [0, 1, -2, True, nan, "10"])
def test_native_ordinal_invalid_bases_fall_back_or_raise(require_native, base):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            expected = im.entropy(TIES, approach="ordinal", embedding_dim=3, base=base)
            python_error = None
        except Exception as error:
            expected = None
            python_error = (type(error), str(error))
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                TIES, measure="h", approach="ordinal", embedding_dim=3, base=base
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
            TIES, measure="h", approach="ordinal", embedding_dim=3, base=base
        ).global_val()


@pytest.mark.parametrize(
    "dtype,values",
    [
        (float64, [1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0]),
        (float32, [1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0]),
        (int8, [-2, -2, 0, -2, 0, 0, -2, 0]),
        (int16, [-100, -100, 50, -100, 50, 50, -100, 50]),
        (int32, [-100000, -100000, 5, -100000, 5, 5, -100000, 5]),
        (int64, [-(2**40), -(2**40), 5, -(2**40), 5, 5, -(2**40), 5]),
        (uint8, [0, 0, 255, 0, 255, 255, 0, 255]),
        (uint16, [0, 0, 65535, 0, 65535, 65535, 0, 65535]),
        (uint32, [0, 0, 2**31, 0, 2**31, 2**31, 0, 2**31]),
        (uint64, [0, 0, 2**63, 0, 2**63, 2**63, 0, 2**63]),
        (bool_, [True, True, False, True, False, False, True, False]),
    ],
)
def test_native_ordinal_numeric_dtypes_and_strides(
    require_native, strict_guard, dtype, values
):
    data = array(values, dtype=dtype)
    expected_global = _python_entropy(data, embedding_dim=3, stable=True)
    expected_local = _python_entropy(data, embedding_dim=3, stable=True, local=True)
    guard = strict_guard()
    estimator = _native_estimator(data, embedding_dim=3, stable=True)
    value = estimator.global_val()
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-10, atol=1e-12)
    assert_allclose(local_values, expected_local, rtol=1e-10, atol=1e-12)
    assert guard.calls == []


@pytest.mark.parametrize(
    "data",
    [
        array([1.0, 9.0, 2.0, 9.0, 1.0, 9.0, 3.0, 9.0, 2.0, 9.0, 1.0])[::2],
        array([1, 9, 2, 9, 1, 9, 3, 9, 2, 9, 1], dtype=int32)[::2],
        array([True, False, True, False, False, True, True, False, True, False])[::2],
        DATA[::-1],
    ],
)
def test_native_ordinal_strided_views_parity(require_native, strict_guard, data):
    expected_global = _python_entropy(data, embedding_dim=3, stable=True)
    expected_local = _python_entropy(data, embedding_dim=3, stable=True, local=True)
    guard = strict_guard()
    estimator = _native_estimator(data, embedding_dim=3, stable=True)
    global_value = estimator.global_val()
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-10, atol=1e-12)
    assert_allclose(local_values, expected_local, rtol=1e-10, atol=1e-12)
    assert guard.calls == []


# --- Joint and cross entropy ----------------------------------------------


@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("step_size", [1, 2])
@pytest.mark.parametrize("stable", [False, True])
def test_native_ordinal_joint_tuple_entropy_global(
    require_native, strict_guard, order, step_size, stable
):
    data = (TIES, Q_DATA)
    expected = _python_entropy(
        data, embedding_dim=order, step_size=step_size, stable=stable
    )
    guard = strict_guard()
    estimator = _native_estimator(
        data, embedding_dim=order, step_size=step_size, stable=stable
    )
    value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-10, atol=1e-12)
    assert estimator.res_local is None
    assert guard.calls == []


@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_native_ordinal_joint_tuple_local_raises_type_error(
    require_native, backend, order
):
    data = (TIES, Q_DATA)
    expected_global = _python_entropy(data, embedding_dim=order, stable=True)
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="ordinal", embedding_dim=order, stable=True
        )
        global_value = estimator.global_val()
        with pytest.raises(TypeError, match="'numpy.int64' object is not iterable"):
            estimator.local_vals()
    assert estimator.res_local is None
    assert estimator.backend_used == ("python" if backend == "python" else "rust")
    assert_allclose(global_value, expected_global, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "backend,expected_pre_backend",
    [("python", "python"), ("auto", None), ("rust", None)],
)
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_native_ordinal_joint_tuple_local_first_type_error_state(
    require_native, backend, expected_pre_backend, order
):
    data = (TIES, Q_DATA)
    expected_global = _python_entropy(data, embedding_dim=order, stable=True)
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="ordinal", embedding_dim=order, stable=True
        )
        with pytest.raises(TypeError, match="'numpy.int64' object is not iterable"):
            estimator.local_vals()
        _assert_pre_global_state(estimator, expected_global, expected_pre_backend)
        global_value = estimator.global_val()
    assert estimator.res_local is None
    assert estimator.backend_used == ("python" if backend == "python" else "rust")
    assert_allclose(global_value, expected_global, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("order,step_size", CROSS_PARAMETERS)
@pytest.mark.parametrize("stable", [False, True])
def test_native_ordinal_cross_entropy_parity(
    require_native, strict_guard, order, step_size, stable
):
    expected = _python_cross(
        TIES,
        Q_DATA,
        embedding_dim=order,
        step_size=step_size,
        stable=stable,
    )
    guard = strict_guard()
    estimator = _native_cross_estimator(
        TIES,
        Q_DATA,
        embedding_dim=order,
        step_size=step_size,
        stable=stable,
    )
    value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert guard.calls == []


def test_native_ordinal_cross_disjoint_support_warning(
    require_native, strict_guard, caplog
):
    p = array([0.0, 1.0, 2.0, 3.0], dtype=float64)
    q = array([3.0, 2.0, 1.0, 0.0], dtype=float64)
    guard = strict_guard()
    caplog.clear()
    with caplog.at_level("WARNING"):
        estimator = _native_cross_estimator(
            p, q, embedding_dim=3, stable=True, backend="rust"
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == 0.0
    assert any(
        "No common support between the two distributions." in record.message
        for record in caplog.records
    )
    assert guard.calls == []


def test_native_ordinal_cross_local_unavailable(require_native):
    expected = _python_cross(DATA, Q_DATA, embedding_dim=2)
    estimator = _native_cross_estimator(DATA, Q_DATA, embedding_dim=2)
    assert estimator.global_val() == pytest.approx(expected)
    with pytest.raises(Exception) as error:
        estimator.local_vals()
    assert error.type.__name__ == "UnsupportedOperation"
    assert "cross-entropy" in str(error.value)


# --- Policy: nonnumeric, layout, order limits, errors/warnings ------------


@pytest.mark.parametrize(
    "bad_data",
    [
        array(["a", "b", "a", "b", "a", "b"], dtype="<U1"),
        array(["a", "b", "a", "b", "a", "b"], dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j], dtype=complex128),
    ],
)
def test_native_ordinal_nonnumeric_fallback_and_rust_error(
    require_native, strict_guard, caplog, bad_data
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.entropy(bad_data, approach="ordinal", embedding_dim=2)
    guard = strict_guard()
    caplog.clear()
    with caplog.at_level("WARNING"):
        estimator = _native_estimator(bad_data, embedding_dim=2, backend="auto")
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected)
    assert any(
        "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        im.entropy(bad_data, approach="ordinal", embedding_dim=2)
    assert guard.calls == []


def test_native_ordinal_cross_nonnumeric_fallback_and_rust_error(
    require_native, caplog
):
    p = array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    q = array(["a", "b", "a", "b", "a", "b"], dtype=object)
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.cross_entropy(p, q, approach="ordinal", embedding_dim=2)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        estimator = im.estimator(
            p, q, measure="cross_entropy", approach="ordinal", embedding_dim=2
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected)
    assert any(
        "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        im.entropy(p, q, approach="ordinal", embedding_dim=2)


def test_native_ordinal_metadata_pre_calculation_access_semantics():
    estimator = im.estimator(TIES, measure="h", approach="ordinal", embedding_dim=3)
    assert estimator.patterns is None
    estimator.patterns = None
    estimator.dist_dict = None
    assert estimator._metadata_computed is False
    with pytest.raises(AttributeError):
        _ = estimator.dist_dict

    cross_estimator = im.estimator(
        TIES,
        Q_DATA,
        measure="cross_entropy",
        approach="ordinal",
        embedding_dim=2,
    )
    cross_estimator._ensure_metadata()
    assert cross_estimator._metadata_computed is False
    assert cross_estimator.patterns is None

    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        computed = im.estimator(TIES, measure="h", approach="ordinal", embedding_dim=2)
        computed.global_val()
    assert computed._metadata_computed is True
    computed._ensure_metadata()
    assert computed._metadata_computed is True


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize("bad_data", [FOREIGN_INT32, FOREIGN_FLOAT64])
def test_native_ordinal_non_native_byte_order_hard_error(
    require_native, backend, bad_data
):
    data = array([1, 2, 1, 2, 1, 2], dtype=bad_data)
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(UnsupportedBackendOperationError) as error,
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(data, approach="ordinal", embedding_dim=2)
    _assert_layout_message(str(error.value))


@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "bad_data",
    [zeros((2, 2), dtype=float64), zeros((2, 2, 2), dtype=float64)],
)
def test_native_ordinal_2d_3d_constructor_type_error(require_native, backend, bad_data):
    with im.backend(backend), pytest.raises(TypeError, match="must be a 1D array"):
        im.estimator(bad_data, measure="h", approach="ordinal", embedding_dim=2)


@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_ordinal_unaligned_numeric_layout_hard_error(require_native, backend):
    raw = bytearray(64)
    base = frombuffer(raw, dtype=uint8).ctypes.data
    offset = next(index for index in (1, 2, 3) if (base + index) % 4 != 0)
    data = frombuffer(raw, dtype=int32, offset=offset, count=6)
    data[:] = [1, 2, 1, 2, 1, 2]
    assert not data.flags.aligned
    with (
        im.backend(backend),
        pytest.raises(UnsupportedBackendOperationError) as error,
    ):
        im.entropy(data, approach="ordinal", embedding_dim=2)
    _assert_layout_message(str(error.value))


def test_native_ordinal_order_above_20_policy(require_native, caplog):
    data = array(range(30), dtype=float64)
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.entropy(data, approach="ordinal", embedding_dim=21)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        estimator = im.estimator(
            data, measure="h", approach="ordinal", embedding_dim=21, stable=True
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected)
    assert any("embedding_dim <= 20" in record.message for record in caplog.records)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="embedding_dim <= 20"),
    ):
        im.entropy(data, approach="ordinal", embedding_dim=21, stable=True)
    with im.backend("auto"), pytest.raises(ValueError, match="uint64"):
        im.entropy((data, data), approach="ordinal", embedding_dim=21)
    with im.backend("auto"), pytest.raises(ValueError, match="uint64"):
        im.entropy(data, data, approach="ordinal", embedding_dim=21)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="embedding_dim <= 20"),
    ):
        im.entropy(data, data, approach="ordinal", embedding_dim=21)


@pytest.mark.parametrize("order", [17, 20])
@pytest.mark.parametrize("stable", [False, True])
def test_native_ordinal_large_order_routes_natively_without_fallback(
    require_native, order, stable
):
    data = array(range(30), dtype=float64)
    expected = _python_entropy(data, embedding_dim=order, stable=stable)
    estimator = _native_estimator(data, embedding_dim=order, stable=stable)
    assert_allclose(estimator.global_val(), expected)
    assert estimator.backend_used == "rust"
    with im.backend("rust"):
        direct = im.estimator(
            data, measure="h", approach="ordinal", embedding_dim=order, stable=stable
        )
        assert direct.global_val() == pytest.approx(expected)


@pytest.mark.parametrize(
    "kwargs,error_type,message",
    [
        (
            {"embedding_dim": -1},
            ValueError,
            "embedding_dim must be a non-negative integer",
        ),
        (
            {"embedding_dim": 1.0},
            ValueError,
            "embedding_dim must be a non-negative integer",
        ),
        (
            {"embedding_dim": "a"},
            ValueError,
            "embedding_dim must be a non-negative integer",
        ),
        (
            {"embedding_dim": 2, "step_size": 0},
            ValueError,
            "step_size must be a positive integer",
        ),
        (
            {"embedding_dim": 2, "step_size": 1.0},
            ValueError,
            "step_size must be a positive integer",
        ),
        ({"embedding_dim": 5}, ValueError, "embedding_dim and step_size are too large"),
        ({"embedding_dim": 0}, ValueError, "embedding_dim must be a positive integer"),
        (
            {"embedding_dim": 2, "step_size": "1"},
            ValueError,
            "step_size must be a positive integer",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_ordinal_python_error_semantics(
    require_native, backend, kwargs, error_type, message
):
    data = array([1.0, 2.0, 3.0], dtype=float64)
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(error_type, match=message):
            estimator = im.estimator(data, measure="h", approach="ordinal", **kwargs)
            estimator.global_val()


@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_ordinal_cross_entropy_tuple_constructor_error(require_native, backend):
    with im.backend(backend):
        with pytest.raises(ValueError, match="Tuples for joint variables"):
            im.estimator(
                (DATA,),
                (Q_DATA,),
                measure="cross_entropy",
                approach="ordinal",
                embedding_dim=2,
            )


# --- Lazy protocol with fake native and error propagation ------------------


@pytest.mark.parametrize(
    "joint,order,message",
    [
        (False, 1, "'int' object is not iterable"),
        (False, 2, None),
        (True, 1, "'numpy.int64' object is not iterable"),
        (True, 2, "'numpy.int64' object is not iterable"),
        (True, 3, "'numpy.int64' object is not iterable"),
    ],
)
def test_fake_native_ordinal_local_contract(joint, order, message):
    native = FakeLazyNative()
    data = (TIES, Q_DATA) if joint else TIES
    wire = _group_wire(data)
    output = full(len(TIES), 424242.0, dtype=float64)
    address = int(output.ctypes.data)
    if message is None:
        native.ordinal_entropy_local(wire, order, 1, True, address, 1.0)
        assert native.ordinal_local_calls == 1
        assert_allclose(
            output[: len(TIES) - 1],
            _python_entropy(TIES, embedding_dim=order, local=True),
        )
    else:
        with pytest.raises(TypeError, match=message):
            native.ordinal_entropy_local(wire, order, 1, True, address, 1.0)
        assert native.ordinal_local_calls == 1
        assert_allclose(output, full(len(TIES), 424242.0, dtype=float64))


def test_fake_native_ordinal_protocol_flows(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global = _python_entropy(TIES, embedding_dim=3)
    expected_local = _python_entropy(TIES, embedding_dim=3, local=True)
    with im.backend("auto"):
        estimator = im.estimator(TIES, measure="h", approach="ordinal", embedding_dim=3)
        assert_allclose(estimator.global_val(), expected_global)
        assert estimator.backend_used == "rust"
        assert native.ordinal_global_calls == 1
        assert native.ordinal_local_calls == 0
        assert estimator.res_local is None
        assert_allclose(estimator.local_vals(), expected_local)
    assert native.ordinal_global_calls == 1
    assert native.ordinal_local_calls == 1

    native.reset_calls()
    with im.backend("rust"):
        local_first = im.estimator(
            TIES, measure="h", approach="ordinal", embedding_dim=3, base=2
        )
        local_values = local_first.local_vals()
        global_value = local_first.global_val()
    assert native.ordinal_global_calls == 0
    assert native.ordinal_local_calls == 1
    assert_allclose(
        local_values, _python_entropy(TIES, embedding_dim=3, base=2, local=True)
    )
    assert_allclose(global_value, mean(local_values))

    native.reset_calls()
    with im.backend("rust"):
        cross = im.estimator(
            TIES,
            Q_DATA,
            measure="cross_entropy",
            approach="ordinal",
            embedding_dim=3,
        )
        value = cross.global_val()
    assert cross.backend_used == "rust"
    assert native.ordinal_cross_global_calls == 1
    assert_allclose(value, _python_cross(TIES, Q_DATA, embedding_dim=3))


def test_native_ordinal_runtime_error_does_not_fallback(monkeypatch):
    class BrokenNative(FakeLazyNative):
        def ordinal_entropy_global(
            self, data, order, step_size, stable, log_kind=0, log_base=0.0
        ):
            raise RuntimeError("ordinal native failure")

    native = BrokenNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("auto"):
        estimator = im.estimator(TIES, measure="h", approach="ordinal", embedding_dim=3)
        with pytest.raises(RuntimeError, match="ordinal native failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


def test_missing_native_extension_fallback_and_explicit_error(monkeypatch):
    monkeypatch.setattr(common, "load_native", lambda: None)
    expected = _python_entropy(TIES, embedding_dim=3)
    with im.backend("auto"):
        estimator = im.estimator(TIES, measure="h", approach="ordinal", embedding_dim=3)
        assert_allclose(estimator.global_val(), expected)
    assert estimator.backend_used == "python"
    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.entropy(TIES, approach="ordinal", embedding_dim=3)


# --- JSD ordinal compatibility --------------------------------------------


def test_ordinal_jsd_matches_python_under_native_backend(require_native):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.jsd(TIES, Q_DATA, approach="ordinal", embedding_dim=3)
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        actual = im.jsd(TIES, Q_DATA, approach="ordinal", embedding_dim=3)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        rust_value = im.jsd(TIES, Q_DATA, approach="ordinal", embedding_dim=3)
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
    assert_allclose(rust_value, expected, rtol=1e-9, atol=1e-12)


def test_adapter_helpers_cover_edge_predicates_and_policy():
    class Dummy:
        base = "e"
        embedding_dim = 2
        step_size = 1
        stable = False
        data = (DATA,)

    dummy = Dummy()
    assert adapter._is_entropy(dummy)
    assert not adapter._is_cross_entropy(dummy)
    assert adapter._validate_ordinal_entropy(dummy) is None
    assert adapter._validate_ordinal_cross_entropy(dummy) is None
    assert adapter._policy_rejection(21).hard is False
    assert adapter._policy_rejection(20) is None
    assert adapter._policy_rejection(17) is None
    prepared = adapter._prepare_ordinal_entropy(dummy)
    assert isinstance(prepared, adapter._PreparedOrdinalEntropy)
    assert prepared.n == len(DATA)
    assert prepared.local_length == len(DATA) - 1
    assert prepared.rows == len(DATA)
    assert prepared.joint is False

    cross_dummy = Dummy()
    cross_dummy.data = (DATA, Q_DATA)
    assert adapter._is_cross_entropy(cross_dummy)
    assert not adapter._is_entropy(cross_dummy)
    cross_prepared = adapter._prepare_ordinal_cross_entropy(cross_dummy)
    assert isinstance(cross_prepared, adapter._PreparedOrdinalCross)
    assert cross_prepared.p_wire == _group_wire(DATA)
    assert cross_prepared.q_wire == _group_wire(Q_DATA)

    cross_dummy.data = ((DATA,), (Q_DATA,))
    with pytest.raises(ValueError, match="Cross-entropy only accepts 1D data"):
        adapter._prepare_ordinal_cross_entropy(cross_dummy)

    bad_dummy = Dummy()
    bad_dummy.data = (array([1.0]),)
    with pytest.raises(ValueError, match="too large"):
        adapter._prepare_ordinal_entropy(bad_dummy)
    bad_cross = Dummy()
    bad_cross.data = (DATA, array([], dtype=float64))
    with pytest.raises(ValueError, match="negative dimensions"):
        adapter._prepare_ordinal_cross_entropy(bad_cross)
    bad_cross.data = (DATA, array([1.0]))
    with pytest.raises(ValueError, match="apply_along_axis"):
        adapter._prepare_ordinal_cross_entropy(bad_cross)


@pytest.mark.parametrize(
    "attrs,message",
    [
        ({"embedding_dim": -1, "step_size": 1}, "non-negative integer"),
        ({"embedding_dim": "x", "step_size": 1}, "non-negative integer"),
        ({"embedding_dim": 0, "step_size": 1}, "positive integer"),
        ({"embedding_dim": 2, "step_size": 0}, "step_size must be a positive"),
        ({"embedding_dim": 2, "step_size": 1.0}, "step_size must be a positive"),
    ],
)
def test_adapter_ordinal_parameters_defensive_validation(attrs, message):
    estimator = SimpleNamespace(stable=False, **attrs)
    with pytest.raises(ValueError, match=message):
        adapter._ordinal_parameters(estimator)


def test_adapter_data_validation_defensive_edges():
    with pytest.raises(TypeError):
        adapter._validate_entropy_data((DATA, array([[1.0, 2.0]])))
    with pytest.raises(TypeError):
        adapter._validate_entropy_data(array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="same length"):
        adapter._validate_entropy_data((DATA, DATA[:3]))
    with pytest.raises(ValueError, match="Cross-entropy only accepts 1D"):
        adapter._validate_cross_data((DATA,), DATA)
    with pytest.raises(TypeError):
        adapter._validate_cross_data(array([[1.0, 2.0]]), DATA)
    valid_joint, length = adapter._validate_entropy_data((DATA, Q_DATA))
    assert valid_joint is True
    assert length == len(DATA)


def test_adapter_prepare_not_applicable_and_cross_policy_paths():
    class Dummy:
        base = "e"
        embedding_dim = 2
        step_size = 1
        stable = False
        data = (DATA,)
        _native_raw_inputs = lambda self: self.data

    no_raw = Dummy()
    no_raw._native_raw_inputs = lambda: None
    assert adapter._prepare_ordinal_entropy(no_raw) is NOT_APPLICABLE
    assert adapter._prepare_ordinal_cross_entropy(no_raw) is NOT_APPLICABLE

    wrong_entropy = Dummy()
    wrong_entropy.data = (DATA, Q_DATA)
    assert adapter._prepare_ordinal_entropy(wrong_entropy) is NOT_APPLICABLE

    wrong_cross = Dummy()
    wrong_cross.data = (DATA,)
    assert adapter._prepare_ordinal_cross_entropy(wrong_cross) is NOT_APPLICABLE

    short_p = Dummy()
    short_p.data = (array([1.0]), DATA)
    with pytest.raises(ValueError, match="too large"):
        adapter._prepare_ordinal_cross_entropy(short_p)

    hard_cross = Dummy()
    hard_cross.data = (DATA, array([1, 2, 1, 2], dtype=FOREIGN_INT32))
    issue = adapter._prepare_ordinal_cross_entropy(hard_cross)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True
    _assert_layout_message(issue.reason)

    large_cross = Dummy()
    large_cross.embedding_dim = 21
    large_cross.data = (
        array(range(30), dtype=float64),
        array(range(30), dtype=float64),
    )
    issue = adapter._prepare_ordinal_cross_entropy(large_cross)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "embedding_dim <= 20" in issue.reason

    error = adapter._cross_local_error()
    assert isinstance(error, UnsupportedOperation)
    assert "cross-entropy" in str(error)


def test_functional_estimator_forwards_ordinal_step_size_and_errors(require_native):
    data = TIES
    with im.backend("python"):
        expected = im.entropy(
            data, approach="ordinal", embedding_dim=2, step_size=2, stable=True
        )
    with im.backend("rust"):
        estimator = im.estimator(
            data,
            measure="h",
            approach="ordinal",
            embedding_dim=2,
            step_size=2,
            stable=True,
        )
        assert estimator.step_size == 2
        assert_allclose(estimator.global_val(), expected)
        assert estimator.backend_used == "rust"
    with pytest.raises(ValueError, match="step_size must be a positive integer"):
        im.estimator(
            data,
            measure="h",
            approach="ordinal",
            embedding_dim=2,
            step_size=1.0,
        )
    np_default = im.estimator(
        data,
        measure="h",
        approach="ordinal",
        embedding_dim=2,
        step_size=int64(1),
    )
    assert np_default.step_size == 1
    non_ordinal = im.estimator(
        data.astype(int64),
        measure="h",
        approach="discrete",
        step_size=2,
    )
    expected = im.entropy(data.astype(int64), approach="discrete")
    assert_allclose(non_ordinal.global_val(), expected)


def test_strict_ordinal_guard_detects_python_symbolization_reintroduction(monkeypatch):
    from infomeasure.estimators.entropy import ordinal as ordinal_estimator_module

    guard = StrictOrdinalGuard(monkeypatch)
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: symbolize_series"
    ):
        ordinal_estimator_module.symbolize_series(TIES[:4], 2)
    assert "symbolize_series" in guard.calls

    guard = StrictOrdinalGuard(monkeypatch)
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: apply_along_axis"
    ):
        ordinal_utils.apply_along_axis(lambda row: row, 1, zeros((2, 2)))
    assert "apply_along_axis" in guard.calls
