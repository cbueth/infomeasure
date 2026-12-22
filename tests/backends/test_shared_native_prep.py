"""Real-native and unit tests for the shared native preparation foundation."""

from types import ModuleType, SimpleNamespace
import gc
import math
import sys
import warnings

import numpy as np
import pytest
from numpy import (
    array,
    bool_,
    complex128,
    dtype as np_dtype,
    float32,
    float64,
    full,
    int8,
    int16,
    int32,
    int64,
    mean,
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
from infomeasure.backends import descriptors as descriptor_module
from infomeasure.backends import native as native_module
from infomeasure.backends import protocol as protocol_module
from infomeasure.backends.descriptors import (
    DTypeCode,
    FOREIGN_ENDIAN_FLAG,
    NativeArray,
    NativeGroup,
    discrete_array_descriptor,
    discrete_variable_descriptor,
    dtype_code,
    typed_array_descriptor,
)
from infomeasure.backends.native import (
    load_native,
    method_resolver,
    native_capabilities,
)
from infomeasure.backends.preparation import (
    DescriptorRejection,
    PreparedVariable,
    prepare_variable,
    prepare_variables,
)
from infomeasure.backends.validation import (
    validate_ansb_parameters,
    validate_bayes_parameters,
    validate_observations,
    validate_supported_base,
)
from infomeasure.estimators.utils.ordinal import reduce_joint_space
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

DATA = array([1, 1, 2, 3, 3, 4, 5], dtype=int64)
LOCAL_APPROACHES = ("discrete", "miller_madow", "shrink", "grassberger", "zhang")
FOREIGN_INT32 = np_dtype(">i4" if sys.byteorder == "little" else "<i4")
NON_CONTIGUOUS_2D = array(
    [[0, 1, 2, 3], [3, 4, 5, 6], [3, 4, 5, 6], [0, 1, 2, 3]], dtype=int64
)[:, ::2]
STRIDED_INT32 = array([1, 9, 2, 9, 1, 9, 3, 9], dtype=int32)[::2]
STRIDED_REVERSED = array([1, 2, 3, 2, 1, 4], dtype=int64)[::-2]
STRIDED_BOOL = array([True, False, True, False, True, False], dtype=bool)[::2]
STRIDED_FLOAT = array([1.0, 9.0, 2.0, 9.0, 1.0], dtype=float64)[::2]


def _wire(array_value):
    descriptor = discrete_array_descriptor(array_value)
    assert isinstance(descriptor, NativeArray), descriptor
    return descriptor.wire


def _group_wire(value):
    group = discrete_variable_descriptor(value)
    assert isinstance(group, NativeGroup), group
    return group.wire


def _python_entropy(data, approach="discrete", base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach=approach, base=base, **kwargs
        )
        return estimator.global_val(), estimator.local_vals()


def _python_entropy_global(data, approach="discrete", base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach=approach, base=base, **kwargs
        )
        return estimator.global_val()


def _python_cross(p, q, approach="discrete", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.cross_entropy(p, q, approach=approach, **kwargs)


def _messages(caplog, needle):
    return [record.message for record in caplog.records if needle in record.message]


def _assert_layout_message(message):
    assert "materialize or reshape" in message
    assert "tuple" in message


def _joint_cross_parity_cases():
    rng = np.random.default_rng(20261222)
    cases = []
    for index in range(12):
        n = 8
        dtype = (int32, int64, uint64)[index % 3]
        p_cols = (0, 1, 2)[index % 3]
        q_cols = (1, 2, 0)[(index + 1) % 3]
        if dtype is uint64:
            values = [0, 1, 2, 7, 2**63, 2**64 - 1]
        elif dtype is int64:
            values = [-(2**63), -(2**40), -5, 0, 1, 7]
        else:
            values = [-(2**31), -5, 0, 1, 2, 7]
        n_values = len(values)
        p_values = rng.integers(0, n_values, size=n * max(1, p_cols))
        q_values = rng.integers(0, n_values, size=n * max(1, q_cols))

        def make_array(raw_values, columns):
            labels = [values[int(item)] for item in raw_values]
            if columns == 0:
                return array(labels, dtype=dtype)
            return array(labels, dtype=dtype).reshape(n, columns)

        cases.append((make_array(p_values, p_cols), make_array(q_values, q_cols)))
    return tuple(cases)


class _NoDtypeStringArray(np.ndarray):
    @property
    def dtype(self):
        return SimpleNamespace(kind="i", itemsize=8, isnative=True, alignment=8)


def _array_without_dtype_string():
    return array([1, 2, 1], dtype=int64).view(_NoDtypeStringArray)


# --- Typed descriptor foundation -------------------------------------------


@pytest.mark.parametrize(
    "dtype,expected_code",
    [
        (bool_, DTypeCode.BOOL),
        (int8, DTypeCode.INT8),
        (int16, DTypeCode.INT16),
        (int32, DTypeCode.INT32),
        (int64, DTypeCode.INT64),
        (uint8, DTypeCode.UINT8),
        (uint16, DTypeCode.UINT16),
        (uint32, DTypeCode.UINT32),
        (uint64, DTypeCode.UINT64),
        (float32, DTypeCode.FLOAT32),
        (float64, DTypeCode.FLOAT64),
    ],
)
def test_dtype_codes_are_compact_and_shared(dtype, expected_code):
    values = array([0, 1], dtype=dtype)
    descriptor = typed_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.dtype_code == int(expected_code)
    assert dtype_code(values.dtype) == int(expected_code)
    assert len(descriptor.wire) == 6
    assert all(isinstance(field, int) for field in descriptor.wire)
    assert descriptor.wire == (
        int(values.ctypes.data),
        2,
        1,
        int(expected_code),
        int(values.strides[0]),
        0,
    )


@pytest.mark.parametrize("dtype", [float32, float64])
def test_typed_float_descriptors_are_classified_as_float(dtype):
    values = array([1.0, 2.0], dtype=dtype)
    descriptor = typed_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.is_float is True
    assert descriptor.is_discrete_label is False
    assert descriptor.dtype_code == int(dtype_code(values.dtype))


@pytest.mark.parametrize(
    "values",
    [
        STRIDED_INT32,
        STRIDED_REVERSED,
        STRIDED_BOOL,
        STRIDED_FLOAT,
        DATA[::-1],
    ],
)
def test_typed_descriptor_supports_strided_1d_views(values):
    descriptor = typed_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.rows == len(values)
    assert descriptor.cols == 1
    assert descriptor.row_stride == values.strides[0]
    assert descriptor.col_stride == 0
    assert descriptor.dtype_code == int(dtype_code(values.dtype))


def test_descriptor_uses_numeric_metadata_without_dtype_string():
    values = _array_without_dtype_string()
    descriptor = typed_array_descriptor(values)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.dtype_code == int(DTypeCode.INT64)
    discrete = discrete_array_descriptor(values)
    assert isinstance(discrete, NativeArray)
    assert discrete.dtype_code == int(DTypeCode.INT64)


def test_descriptor_wire_is_cached_at_construction():
    descriptor = discrete_array_descriptor(DATA)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.wire is descriptor.wire
    group = discrete_variable_descriptor(DATA)
    assert isinstance(group, NativeGroup)
    assert group.wire is group.wire
    assert group.wire == (descriptor.wire,)


def test_descriptor_rejects_non_native_endianness_and_3d_layouts():
    endian_values = array([1, 2, 1], dtype=FOREIGN_INT32)
    endian = typed_array_descriptor(endian_values)
    assert isinstance(endian, DescriptorRejection)
    assert "non-native byte order" in endian.reason
    assert endian.warning is None

    discrete_endian = discrete_array_descriptor(endian_values)
    assert isinstance(discrete_endian, DescriptorRejection)
    assert "non-native byte order" in discrete_endian.reason
    assert "Convert the labels to native byte order" in discrete_endian.reason
    assert "using the Python backend instead" in discrete_endian.warning
    assert "native byte order" in discrete_endian.warning

    three_d = zeros((2, 2, 2), dtype=int64)
    layout = typed_array_descriptor(three_d)
    assert isinstance(layout, DescriptorRejection)
    assert "materialize" in layout.reason
    assert "reshape" in layout.reason
    assert "tuple" in layout.reason


@pytest.mark.parametrize(
    "bad_input",
    [
        array(["a", "b", "a"], dtype=object),
        array(["a", "b", "a"]),
        array([1.0, 2.0, 1.0]),
        array([1.0, nan, 2.0]),
        array([1 + 1j, 2 + 0j], dtype=complex128),
    ],
)
def test_discrete_variable_descriptor_flags_unsupported_label_dtypes(bad_input):
    issue = discrete_variable_descriptor(bad_input)
    assert isinstance(issue, DescriptorRejection)
    assert "does not support label dtype" in issue.reason
    assert "Encode categorical labels as integers" in issue.reason
    assert "using the Python backend instead" in issue.warning
    assert "does not support label dtype" in issue.warning
    assert "Encode categorical labels as integers" in issue.warning
    assert "NaN" not in issue.warning


@pytest.mark.parametrize(
    "values,expected_length,expected_array_count,expected_columns",
    [
        (DATA, len(DATA), 1, 1),
        (array([[1, 2], [2, 1], [1, 2]], dtype=int32), 3, 1, 2),
        (
            (array([1, 2, 1], dtype=int32), array([3, 3, 4], dtype=int64)),
            3,
            2,
            2,
        ),
        (
            (
                array([[1, 2], [2, 1]], dtype=uint8),
                array([[3, 4, 5], [4, 3, 5]], dtype=int16),
            ),
            2,
            2,
            5,
        ),
    ],
)
def test_discrete_variable_descriptor_builds_canonical_groups(
    values,
    expected_length,
    expected_array_count,
    expected_columns,
):
    group = discrete_variable_descriptor(values)
    assert isinstance(group, NativeGroup)
    assert group.rows == expected_length
    assert len(group.arrays) == expected_array_count
    assert group.column_count == expected_columns
    assert isinstance(group.wire, tuple)
    assert len(group.wire) == expected_array_count
    assert all(len(component) == 6 for component in group.wire)
    assert all(
        all(isinstance(field, int) for field in component) for component in group.wire
    )
    prepared = prepare_variable(values)
    assert isinstance(prepared, PreparedVariable)
    assert prepared.wire == group.wire
    assert prepared.rows == expected_length


@pytest.mark.parametrize(
    "bad_value,reason_tokens,warning_fragment",
    [
        (
            NON_CONTIGUOUS_2D,
            ("materialize or reshape", "tuple"),
            "materialize or reshape",
        ),
        (
            (
                array([1, 2, 1], dtype=int64),
                NON_CONTIGUOUS_2D,
            ),
            ("materialize or reshape", "tuple"),
            "materialize or reshape",
        ),
        ((), ("at least one array",), None),
        ([1, 2, 3], ("numpy ndarray",), None),
        (
            (array([1, 2, 1]), array([1, 2])),
            ("same number of rows",),
            None,
        ),
    ],
)
def test_discrete_variable_descriptor_rejects_bad_inputs(
    bad_value, reason_tokens, warning_fragment
):
    issue = discrete_variable_descriptor(bad_value)
    assert isinstance(issue, DescriptorRejection)
    assert all(token in issue.reason for token in reason_tokens)
    assert (warning_fragment is None) == (issue.warning is None)
    assert warning_fragment is None or warning_fragment in issue.warning


def test_prepare_variable_rejection_and_variables_helper():
    rejection = prepare_variable(array(["a", "b"]))
    assert isinstance(rejection, DescriptorRejection)
    assert "does not support label dtype" in rejection.warning
    prepared, rejection = prepare_variables([array([1, 2, 1]), array([1.0, 2.0])])
    assert prepared is None
    assert isinstance(rejection, DescriptorRejection)
    assert "does not support label dtype" in rejection.warning
    prepared, rejection = prepare_variables([array([1, 2, 1]), DATA])
    assert rejection is None
    assert len(prepared) == 2
    assert prepared[1].wire == _group_wire(DATA)


@pytest.mark.parametrize("bad_stats", [(1, 2, 3), [1, 2, 3, 4]])
def test_validate_space_stats_rejects_bad_shape(bad_stats):
    with pytest.raises(
        RuntimeError, match=r"compact space statistics \(n, k, f1, f2\)"
    ):
        common.validate_space_stats(bad_stats, "ANSB entropy")


class _RawDescriptorArray:
    def __init__(self, **attrs):
        metadata = {
            "ndim": 1,
            "flags": SimpleNamespace(c_contiguous=True),
            "size": 2,
            "dtype": np.dtype(np.int32),
            "ctypes": SimpleNamespace(data=8),
            "strides": (4,),
            "shape": (2,),
        }
        metadata.update(attrs)
        self.__dict__.update(metadata)


@pytest.mark.parametrize(
    ("attrs", "builder", "message"),
    [
        (
            {"dtype": np.dtype("datetime64[ns]")},
            typed_array_descriptor,
            "Unsupported native descriptor dtype",
        ),
        (
            {"ctypes": SimpleNamespace(data=0)},
            discrete_array_descriptor,
            "pointer must not be null",
        ),
        (
            {"strides": (3,)},
            discrete_array_descriptor,
            "not aligned",
        ),
        (
            {"ndim": 2, "shape": (2, 2), "strides": (16, 4), "size": 4},
            discrete_array_descriptor,
            "not C-contiguous",
        ),
    ],
    ids=[
        "unsupported-typed-dtype",
        "null-pointer",
        "misaligned-stride",
        "bad-2d-strides",
    ],
)
def test_descriptor_rejects_invalid_raw_buffers(monkeypatch, attrs, builder, message):
    monkeypatch.setattr(descriptor_module, "ndarray", (np.ndarray, _RawDescriptorArray))
    descriptor = builder(_RawDescriptorArray(**attrs))
    assert isinstance(descriptor, DescriptorRejection)
    assert message in descriptor.reason


def test_descriptor_distinguishes_standalone_1d_and_joint_single_column():
    values = array([10, 20, 10, 20], dtype=int32)
    standalone = discrete_array_descriptor(values)
    matrix = discrete_array_descriptor(values.reshape(4, 1))
    grouped = discrete_variable_descriptor((values,))
    assert isinstance(standalone, NativeArray)
    assert isinstance(matrix, NativeArray)
    assert isinstance(grouped, NativeGroup)
    assert (standalone.cols, standalone.col_stride) == (1, 0)
    assert (matrix.cols, matrix.col_stride) == (1, 4)
    assert (grouped.arrays[0].cols, grouped.arrays[0].col_stride) == (1, 4)
    assert grouped.wire[0][5] == 4


def test_canonical_descriptor_helpers_cover_strided_and_groups():
    assert isinstance(discrete_array_descriptor(DATA[::2]), NativeArray)
    assert isinstance(discrete_array_descriptor(array([1.0, 2.0])), DescriptorRejection)
    assert isinstance(
        discrete_variable_descriptor(array([[1, 2], [3, 4]])), NativeGroup
    )
    group = discrete_variable_descriptor((DATA, DATA[::-1]))
    assert isinstance(group, NativeGroup)
    assert len(group.wire) == 2


@pytest.mark.parametrize(
    "kind,itemsize",
    [("b", 2), ("i", 3), ("i", 16), ("u", 6), ("f", 2)],
)
def test_descriptor_rejects_unsupported_dtype_widths(kind, itemsize):
    class FakeDtypeArray(np.ndarray):
        @property
        def dtype(self):
            return SimpleNamespace(
                kind=kind,
                itemsize=itemsize,
                isnative=True,
                alignment=1,
                str=f"|{kind}{itemsize}",
            )

    values = array([1, 2], dtype=int64).view(FakeDtypeArray)
    issue = discrete_array_descriptor(values)
    assert isinstance(issue, DescriptorRejection)


# --- Shared validation policy ---------------------------------------------


def test_shared_validation_helpers_cover_all_families():
    assert validate_supported_base("e", measure="discrete entropy") is None
    assert (
        validate_supported_base(0, measure="discrete cross-entropy")
        == "Native discrete cross-entropy requires a positive base other than 1."
    )
    estimator = SimpleNamespace(_native_raw_inputs=lambda: None)
    assert validate_observations(estimator) == (
        "Native discrete estimator requires observations, not counts or probabilities."
    )
    params, reason = validate_bayes_parameters(0.5, None, measure="entropy", n_bound=4)
    assert params == ("value", 0.5, None)
    assert reason is None
    params, reason = validate_ansb_parameters(2, 10, measure="entropy")
    assert params == (2, 10)
    assert reason is None


# --- Real native strided, mixed and group encoding -------------------------


@pytest.mark.parametrize("approach", ("discrete", "shrink"))
@pytest.mark.parametrize(
    "values",
    [
        STRIDED_INT32,
        STRIDED_REVERSED,
        STRIDED_BOOL,
    ],
)
def test_native_strided_entropy_matches_python(
    require_native, prep_guard, approach, values
):
    expected_global, expected_local = _python_entropy(values, approach=approach)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(values, measure="h", approach=approach)
        value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global)
    assert_allclose(local_values, expected_local)


@pytest.mark.parametrize(
    "p,q",
    [
        (STRIDED_INT32, STRIDED_REVERSED),
        (STRIDED_BOOL, STRIDED_INT32),
        (DATA[::-1], STRIDED_BOOL[: len(DATA)]),
    ],
)
def test_native_strided_cross_entropy_matches_python(require_native, prep_guard, p, q):
    expected = _python_cross(p, q)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


WIDE_LABEL_CASES = (
    array([-128, -1, 0, 127, -1, 127], dtype=int8),
    array([-32768, -1, 0, 32767, 0, -1], dtype=int16),
    array([-(2**31), -1, 0, 2**31 - 1, -1, 0], dtype=int32),
    array([-(2**63), -1, 0, 2**63 - 1, -1, 0], dtype=int64),
    array([0, 1, 255, 0, 255, 1], dtype=uint8),
    array([0, 1, 65535, 0, 65535, 1], dtype=uint16),
    array([0, 2**31, 2**32 - 1, 0, 2**31, 1], dtype=uint32),
    array([0, 2**63, 2**64 - 1, 0, 2**63, 1], dtype=uint64),
    array([-3, 0, 7, -3, 7, 0], dtype=int64),
    array([0, 1, 2**31 - 1, 0, 1, 2**31 - 1], dtype=uint32),
)


@pytest.mark.parametrize(
    "p,q",
    [
        (
            array([[1, 2], [2, 1], [1, 2], [2, 1]], dtype=int32),
            array([1, 2, 1, 2], dtype=int64),
        ),
        (
            array([1, 2, 1, 2], dtype=int64),
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
        ),
        (
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
            array([[2, 1], [1, 2], [2, 1], [4, 3]], dtype=int64),
        ),
        (
            array([[10], [20], [10], [20]], dtype=int32),
            array([0, 1, 0, 1], dtype=int64),
        ),
        (
            array([10, 20, 10, 20], dtype=int64),
            array([[0], [1], [0], [1]], dtype=int32),
        ),
        (
            array([[10], [20], [10], [20]], dtype=int32),
            array([[0], [1], [0], [1]], dtype=int64),
        ),
        (
            array([[10, 20], [20, 10], [10, 20], [30, 40]], dtype=int32),
            array([2, 0, 2, 0], dtype=int64),
        ),
    ],
)
def test_native_joint_group_cross_entropy_matches_python(
    require_native, prep_guard, p, q
):
    expected = _python_cross(p, q)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize(
    "p,q",
    [
        (
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
            array([0, 2**63, 0, 2], dtype=uint64),
        ),
        (
            array([0, 2**63, 0, 2], dtype=uint64),
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
        ),
        (
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
            array([-(2**40), 0, 2, -(2**40)], dtype=int64),
        ),
        (
            array([-(2**40), 0, 2, -(2**40)], dtype=int64),
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
        ),
        (
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
            array([[0], [2**63], [0], [2]], dtype=uint64),
        ),
        (
            array([[0], [2**63], [0], [2]], dtype=uint64),
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
        ),
    ],
)
def test_native_joint_group_with_wide_single_side_matches_python(
    require_native, prep_guard, p, q
):
    expected = _python_cross(p, q)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize("p,q", _joint_cross_parity_cases())
def test_native_randomized_joint_cross_parity(require_native, prep_guard, p, q):
    expected = _python_cross(p, q)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, equal_nan=True)


@pytest.mark.parametrize("tuple_side", ["p", "q"])
def test_native_tuple_of_one_group_cross_reduction(
    require_native, prep_guard, tuple_side
):
    values = array([10, 20, 10, 20], dtype=int32)
    other = array([0, 1, 0, 1], dtype=int64)
    group = discrete_variable_descriptor((values,))
    assert isinstance(group, NativeGroup)
    assert group.wire[0][5] == values.dtype.itemsize
    if tuple_side == "p":
        p_wire, q_wire = group.wire, _group_wire(other)
        expected = _python_cross(reduce_joint_space((values,)), other)
    else:
        p_wire, q_wire = _group_wire(other), group.wire
        expected = _python_cross(other, reduce_joint_space((values,)))
    prep_guard()
    value, common_support = require_native.discrete_cross_entropy_mle_global(
        p_wire, q_wire
    )
    assert common_support is True
    assert_allclose(value, expected)


@pytest.mark.parametrize("approach", ("discrete", "miller_madow"))
@pytest.mark.parametrize("values", WIDE_LABEL_CASES)
def test_native_wide_negative_and_exact_fit_labels_match_python(
    require_native, prep_guard, approach, values
):
    expected_global, expected_local = _python_entropy(values, approach=approach)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(values, measure="h", approach=approach)
        value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global)
    assert_allclose(local_values, expected_local)


@pytest.mark.parametrize(
    "p,q",
    [
        (
            array([-128, -1, 0, 1], dtype=int8),
            array([0, 2**64 - 1, 2**63, 1], dtype=uint64),
        ),
        (
            array([-(2**63), -1, 0, 2**63 - 1], dtype=int64),
            array([0, 2**32 - 1, 2**31, 1], dtype=uint32),
        ),
        (
            array([0, 1, 2, 3], dtype=uint8),
            array([3, 2, 1, 0], dtype=uint16),
        ),
        (
            array([-2, 5, -2, 7], dtype=int64),
            array([5, 5, 3, 3], dtype=uint16),
        ),
    ],
)
def test_native_mixed_width_cross_entropy_matches_python(
    require_native, prep_guard, p, q
):
    expected = _python_cross(p, q)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


JOINT_GROUP_CASES = (
    array([[1, 2], [2, 1], [1, 2], [2, 3], [3, 4], [1, 2]], dtype=int32),
    array([[0, 255], [255, 0], [0, 255], [1, 2], [1, 2], [0, 255]], dtype=uint8),
    (
        array([-5, 1, -5, 7, 1, 7], dtype=int16),
        array([2**63, 3, 2**63, 4, 3, 4], dtype=uint64),
    ),
    (
        array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
        array([[2**40, 1], [2, 1], [2**40, 1], [5, 6]], dtype=int64),
    ),
    (
        array([-3, 9, -3, 5], dtype=int64),
        array([0, 1, 0, 3], dtype=uint32),
    ),
)


@pytest.mark.parametrize("approach", ("discrete", "grassberger"))
@pytest.mark.parametrize("joint_values", JOINT_GROUP_CASES)
def test_native_joint_groups_match_python(
    require_native, prep_guard, approach, joint_values
):
    expected_global, expected_local = _python_entropy(joint_values, approach=approach)
    prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(joint_values, measure="h", approach=approach)
        value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global)
    assert_allclose(local_values, expected_local)


@pytest.mark.parametrize(
    "bad_input",
    [
        NON_CONTIGUOUS_2D,
        (
            array([1, 2, 1, 2], dtype=int64),
            NON_CONTIGUOUS_2D,
        ),
    ],
)
def test_native_noncontiguous_multidim_rejected_pre_call(
    require_native, caplog, bad_input
):
    expected = _python_entropy_global(bad_input)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        auto = im.estimator(bad_input, measure="h", approach="discrete")
        value = auto.global_val()
    assert_allclose(value, expected)
    assert auto.backend_used == "python"
    layout_messages = _messages(caplog, "multi-dimensional")
    assert len(layout_messages) == 1
    _assert_layout_message(layout_messages[0])

    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("python"):
        python_est = im.estimator(bad_input, measure="h", approach="discrete")
        assert_allclose(python_est.global_val(), expected)
    assert _messages(caplog, "multi-dimensional") == []

    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError) as exc:
        im.estimator(bad_input, measure="h", approach="discrete").global_val()
    _assert_layout_message(str(exc.value))


@pytest.mark.parametrize(
    "bad_labels",
    [
        array(["a", "b", "a"], dtype=object),
        array(["a", "b", "a"]),
        array([1.0, 2.0, 1.0]),
        array([1.0, nan, 2.0]),
        array([1 + 1j, 2 + 0j, 1 + 1j], dtype=complex128),
    ],
)
def test_native_unsupported_dtype_policy(require_native, caplog, bad_labels):
    expected = _python_entropy_global(bad_labels)

    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        auto = im.estimator(bad_labels, measure="h", approach="discrete")
        value = auto.global_val()
    assert_allclose(value, expected)
    assert auto.backend_used == "python"
    fallback_messages = _messages(caplog, "does not support label dtype")
    assert len(fallback_messages) == 1
    assert "using the Python backend instead" in fallback_messages[0]
    assert "Encode categorical labels as integers" in fallback_messages[0]
    assert "NaN" not in fallback_messages[0]

    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("python"):
        python_est = im.estimator(bad_labels, measure="h", approach="discrete")
        assert_allclose(python_est.global_val(), expected)
    assert python_est.backend_used == "python"
    assert _messages(caplog, "does not support label dtype") == []

    with im.backend("rust"):
        rust_est = im.estimator(bad_labels, measure="h", approach="discrete")
        with pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ):
            rust_est.global_val()
    assert rust_est.backend_used is None


def test_native_non_native_endianness_policy(require_native, caplog):
    values = array([1, 2, 1, 2, 1], dtype=FOREIGN_INT32)
    expected = _python_entropy_global(values)

    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        auto = im.estimator(values, measure="h", approach="discrete")
        value = auto.global_val()
    assert_allclose(value, expected)
    assert auto.backend_used == "python"
    warnings_found = _messages(caplog, "non-native byte order")
    assert len(warnings_found) == 1
    assert "using the Python backend instead" in warnings_found[0]
    assert "native byte order" in warnings_found[0]

    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("python"):
        python_est = im.estimator(values, measure="h", approach="discrete")
        assert_allclose(python_est.global_val(), expected)
    assert _messages(caplog, "non-native byte order") == []

    with im.backend("rust"):
        rust_est = im.estimator(values, measure="h", approach="discrete")
        with pytest.raises(
            UnsupportedBackendOperationError, match="non-native byte order"
        ):
            rust_est.global_val()
    assert rust_est.backend_used is None


def test_native_cross_entropy_warning_and_error_policy(require_native, caplog):
    p_bad = array([1.0, 2.0, 1.0])
    q_bad = array([1, 2, 2], dtype=int64)
    expected = _python_cross(p_bad, q_bad)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        auto = im.cross_entropy(p_bad, q_bad, approach="discrete")
    assert_allclose(auto, expected)
    dtype_warnings = _messages(caplog, "does not support label dtype")
    assert len(dtype_warnings) == 1
    assert "Encode categorical labels as integers" in dtype_warnings[0]

    caplog.clear()
    with im.backend("python"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert_allclose(_python_cross(p_bad, q_bad), expected)
    assert _messages(caplog, "does not support label dtype") == []
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.cross_entropy(p_bad, q_bad, approach="discrete")

    p_endian = array([1, 2, 1], dtype=FOREIGN_INT32)
    q_int = array([1, 2, 2], dtype=int64)
    expected_endian = _python_cross(p_endian, q_int)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        auto_endian = im.cross_entropy(p_endian, q_int, approach="discrete")
    assert_allclose(auto_endian, expected_endian)
    endian_warnings = _messages(caplog, "non-native byte order")
    assert len(endian_warnings) == 1
    assert "using the Python backend instead" in endian_warnings[0]
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-native byte order"),
    ):
        im.cross_entropy(p_endian, q_int, approach="discrete")

    p_layout = NON_CONTIGUOUS_2D
    q_layout = array([1, 2, 1, 2], dtype=int64)
    expected_layout = _python_cross(p_layout, q_layout)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        auto_layout = im.cross_entropy(p_layout, q_layout, approach="discrete")
    assert_allclose(auto_layout, expected_layout)
    layout_warnings = _messages(caplog, "multi-dimensional")
    assert len(layout_warnings) == 1
    _assert_layout_message(layout_warnings[0])
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="multi-dimensional"),
    ):
        im.cross_entropy(p_layout, q_layout, approach="discrete")


def test_single_element_strided_i32_is_borrowed_by_native(require_native):
    storage = array([7, 9, 11], dtype=int32)
    single = storage[::2][:1]
    assert single.strides[0] == 8
    descriptor = discrete_array_descriptor(single)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.row_stride == 8
    assert require_native.discrete_entropy_mle_global((descriptor.wire,)) == 0.0
    assert require_native.discrete_space_stats((descriptor.wire,)) == (1, 1, 1, 0)


# --- Local scaling ---------------------------------------------------------


@pytest.mark.parametrize("base", ["e", 2, 10, 0, nan, float("inf")])
@pytest.mark.parametrize("approach", LOCAL_APPROACHES)
def test_native_local_scale_base_edges(require_native, prep_guard, approach, base):
    expected_global, expected_local = _python_entropy(
        DATA, approach=approach, base=base
    )
    prep_guard()
    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach=approach, base=base)
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, equal_nan=True)
    assert_allclose(global_value, expected_global, equal_nan=True)


@pytest.mark.parametrize("base", ["e", 2, 10, 0, nan, float("inf")])
@pytest.mark.parametrize("approach", LOCAL_APPROACHES)
def test_native_local_entry_writes_scaled_locals_and_returns_global(
    require_native, approach, base
):
    expected_global, expected_local = _python_entropy(
        DATA, approach=approach, base=base
    )
    scale = common.entropy_scale(base)
    wire = _group_wire(DATA)
    output = full(len(DATA), 424242.0, dtype=float64)
    method_approach = {"discrete": "mle"}.get(approach, approach)
    function = getattr(require_native, f"discrete_entropy_{method_approach}_local")
    global_scaled = function(wire, int(output.ctypes.data), scale)
    assert isinstance(global_scaled, float)
    assert_allclose(output, expected_local, equal_nan=True)
    assert_allclose(global_scaled, expected_global, equal_nan=True)


@pytest.mark.parametrize("base", [2, 10])
def test_local_first_global_matches_natural_mean_order_for_large_arrays(
    require_native, prep_guard, base
):
    values = array(
        [(index * 37) % 13 for index in range(65_536)],
        dtype=int64,
    )
    scale = common.entropy_scale(base)
    _, py_local_natural = _python_entropy(values, base="e")
    expected_global = float(mean(py_local_natural)) * scale
    _, expected_local = _python_entropy(values, base=base)
    prep_guard()
    with im.backend("rust"):
        estimator = im.estimator(values, measure="h", approach="discrete", base=base)
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local)
    # Compensated summation preserves the natural-mean-then-scale operation
    # order but may differ from NumPy pairwise mean by a few ulp.
    assert abs(global_value - expected_global) <= max(
        4 * math.ulp(expected_global), 1e-12
    )


@pytest.mark.parametrize("base", [2, 10, 0, nan, float("inf")])
def test_local_first_global_order_and_ulp_tolerance(require_native, prep_guard, base):
    values = array([(index * 19) % 11 for index in range(256)], dtype=int64)
    _, natural_locals = _python_entropy(values, base="e")
    natural_mean = float(mean(natural_locals))
    expected_global, expected_local = _python_entropy(values, base=base)
    prep_guard()
    with im.backend("rust"):
        estimator = im.estimator(values, measure="h", approach="discrete", base=base)
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, equal_nan=True)
    assert_allclose(global_value, expected_global, equal_nan=True)
    if base in (2, 10):
        ordered = natural_mean * common.entropy_scale(base)
        assert abs(global_value - ordered) <= max(4 * math.ulp(ordered), 1e-12)
    elif base == 0:
        assert global_value == 0.0
    else:
        assert not math.isfinite(global_value) or base == float("inf")
        if base == float("inf"):
            assert global_value == 0.0
        else:
            assert math.isnan(global_value)


@pytest.mark.parametrize("base", [2, 10, 0])
def test_scaled_local_protocol_skips_python_scaling_and_mean(
    require_native, monkeypatch, prep_guard, base
):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)

    def fail(*args, **kwargs):
        pytest.fail("Python local scaling/mean was used on native scaled locals")

    expected_global, expected_local = _python_entropy(DATA, base=base)
    monkeypatch.setattr(protocol_module, "_scale_local", fail)
    monkeypatch.setattr(protocol_module, "mean", fail)
    monkeypatch.setattr(np, "mean", fail)
    prep_guard()
    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach="discrete", base=base)
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, equal_nan=True)
    assert_allclose(global_value, expected_global, equal_nan=True)
    assert native.local_scales == [common.entropy_scale(base)]


def test_scaled_local_protocol_requires_native_global_value(monkeypatch):
    class MissingGlobalNative(FakeLazyNative):
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

        def discrete_entropy_mle_local(self, data, local_address, scale):
            from tests.backends.fake_native import _local_entropy_nats, _scaled_values

            values = self._group_rows(data)
            scaled = _scaled_values(_local_entropy_nats(values), scale)
            self._write_local(local_address, len(scaled), scaled)
            return None

    native = MissingGlobalNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach="discrete")
        with pytest.raises(RuntimeError, match="must return the scaled global"):
            estimator.local_vals()


def test_native_local_output_pointer_validation(require_native):
    wire = _group_wire(DATA)
    output = zeros(len(DATA), dtype=float64)
    function = require_native.discrete_entropy_mle_local
    with pytest.raises(ValueError, match="must not be null"):
        function(wire, 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        function(wire, int(output.ctypes.data) + 1, 1.0)


# --- Rust descriptor validation and warning stats --------------------------


def _malformed_descriptor_cases():
    raw_int32 = array([1, 2], dtype=int32)
    raw_float = array([1.0, 2.0], dtype=float64)
    base_addr = int(raw_int32.ctypes.data)
    int64_short = _group_wire(array([1, 2], dtype=int64))
    int64_long = _group_wire(array([1, 2, 3], dtype=int64))
    float_wire = (typed_array_descriptor(raw_float).wire,)
    return (
        ("empty_rows", ((base_addr, 0, 1, 4, 4, 0),), "must not be empty"),
        ("null_pointer", ((0, 2, 1, 4, 4, 0),), "must not be null"),
        (
            "misaligned_pointer",
            ((base_addr + 1, 2, 1, 4, 4, 0),),
            "is not aligned to 4 bytes",
        ),
        (
            "misaligned_stride",
            ((base_addr, 2, 1, 4, 2, 0),),
            "stride 2 is not aligned to 4 bytes",
        ),
        (
            "foreign_endian",
            ((base_addr, 2, 1, 4 | FOREIGN_ENDIAN_FLAG, 4, 0),),
            "Unsupported non-native byte order",
        ),
        (
            "unknown_code",
            ((base_addr, 2, 1, 99, 4, 0),),
            "Unsupported numeric dtype code 99",
        ),
        (
            "float_discrete",
            float_wire,
            "Unsupported discrete label dtype float64",
        ),
        (
            "non_contiguous_2d",
            ((int(raw_int32.ctypes.data), 2, 2, 4, 16, 4),),
            "2D descriptors must be C-contiguous",
        ),
        (
            "row_count_mismatch",
            (int64_short[0], int64_long[0]),
            "same number of rows",
        ),
        (
            "empty_group",
            (),
            "variable group requires at least one array",
        ),
        (
            "short_descriptor",
            ((int(raw_int32.ctypes.data), 2, 1, 4, 4),),
            "must have 6 fields",
        ),
        (
            "invalid_single_col_stride",
            ((base_addr, 2, 1, 4, 4, 8),),
            "Single-column descriptors must use col_stride",
        ),
        (
            "overflow_rows_zero_stride",
            ((base_addr, 2**62, 1, 4, 0, 0),),
            "overflows the supported slice range",
        ),
        (
            "not_a_descriptor",
            123,
            "descriptor tuple",
        ),
    )


@pytest.mark.parametrize(
    "_case_name,descriptor,expected_message", _malformed_descriptor_cases()
)
def test_rust_validates_descriptor_fields_and_layout(
    require_native, _case_name, descriptor, expected_message
):
    with pytest.raises(ValueError, match=expected_message):
        require_native.discrete_entropy_mle_global(descriptor)


@pytest.mark.parametrize(
    "values,expected_stats",
    [
        (array([0, 1, 1, 2, 2, 2, 0, 3], dtype=int64), (8, 4, 1, 2)),
        (STRIDED_INT32, (4, 3, 2, 1)),
        (
            array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=int32),
            (4, 3, 2, 1),
        ),
        (
            (
                array([1, 2, 1], dtype=int8),
                array([10, 10, 10], dtype=uint64),
            ),
            (3, 2, 1, 1),
        ),
    ],
)
def test_native_space_stats_helper(require_native, values, expected_stats):
    group = discrete_variable_descriptor(values)
    assert isinstance(group, NativeGroup)
    assert require_native.discrete_space_stats(group.wire) == expected_stats


# --- Pointer lifetime ------------------------------------------------------


def test_descriptor_owner_keeps_buffer_alive_after_dropping_reference(
    require_native, prep_guard
):
    values = array([1, 2, 1, 1, 3, 2, 3, 1], dtype=int64)
    expected = _python_entropy_global(values)
    holder = discrete_variable_descriptor(values)
    assert isinstance(holder, NativeGroup)
    wire = holder.wire
    del values
    gc.collect()
    prep_guard()
    assert require_native.discrete_entropy_mle_global(wire) == pytest.approx(expected)
    assert holder.arrays[0].owner is not None


# --- Native handle/capability caching --------------------------------------


def test_native_capability_lookup_is_cached_per_handle():
    class FirstNative:
        CAPABILITIES = ("a.global",)

    class SecondNative:
        CAPABILITIES = ("b.global", "b.local")

    first = FirstNative()
    second = SecondNative()
    assert native_capabilities(first) is native_capabilities(first)
    assert native_capabilities(first) == frozenset({"a.global"})
    assert native_capabilities(second) == frozenset({"b.global", "b.local"})
    assert native_capabilities(first) is not native_capabilities(second)
    assert load_native() is load_native()


def test_native_capability_lookup_handles_unhashable_handles():
    class UnhashableNative:
        __hash__ = None
        CAPABILITIES = ("u.global",)

    assert native_capabilities(UnhashableNative()) == frozenset({"u.global"})


def test_native_capability_lookup_falls_back_when_cache_assignment_fails(monkeypatch):
    class OddCache:
        def get(self, key):
            return None

        def __setitem__(self, key, value):
            raise TypeError("cannot cache capability")

    class Native:
        CAPABILITIES = ("c.global",)

    monkeypatch.setattr(native_module, "_CAPABILITY_CACHE", OddCache())
    assert native_capabilities(Native()) == frozenset({"c.global"})


def test_load_native_tracks_sys_modules_absent_installed_and_alternating(
    monkeypatch,
):
    def module(name, capabilities, version=2):
        native = ModuleType(f"fake_native_{name}")
        native.BINDING_API_VERSION = version
        native.CAPABILITIES = capabilities
        return native

    first = module("first", ("a.global",))
    second = module("second", ("b.global",))
    monkeypatch.setitem(sys.modules, "infomeasure._native", None)
    assert load_native() is None
    monkeypatch.setitem(sys.modules, "infomeasure._native", first)
    assert load_native() is first
    assert native_capabilities(first) == frozenset({"a.global"})
    monkeypatch.setitem(sys.modules, "infomeasure._native", second)
    assert load_native() is second
    assert native_capabilities(second) == frozenset({"b.global"})
    assert native_capabilities(first) == frozenset({"a.global"})
    monkeypatch.setitem(sys.modules, "infomeasure._native", first)
    assert load_native() is first


def test_load_native_reraises_unrelated_missing_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "infomeasure._native", None)

    def fake_import(name):
        assert name == "infomeasure._native"
        raise ModuleNotFoundError("boom", name="other.module")

    monkeypatch.setattr(native_module, "import_module", fake_import)
    with pytest.raises(ModuleNotFoundError) as error:
        load_native()
    assert error.value.name == "other.module"


def test_load_native_rejects_version_mismatch_without_stale_cache(monkeypatch):
    bad = ModuleType("bad_native")
    bad.BINDING_API_VERSION = 1
    bad.CAPABILITIES = ()
    monkeypatch.setitem(sys.modules, "infomeasure._native", bad)
    with pytest.raises(BackendUnavailableError) as error:
        load_native()
    assert "requires 2" in str(error.value)

    good = ModuleType("good_native")
    good.BINDING_API_VERSION = 2
    good.CAPABILITIES = ()
    monkeypatch.setitem(sys.modules, "infomeasure._native", good)
    assert load_native() is good


def test_method_resolver_caches_per_native_identity():
    class Native:
        def __init__(self, label):
            self.label = label

        def target(self):
            return self.label

    resolve = method_resolver("target")
    first = Native("first")
    second = Native("second")
    assert resolve(first) is resolve(first)
    assert resolve(first)() == "first"
    assert resolve(second)() == "second"
    assert resolve(first)() == "first"


def test_native_module_api_version_matches_rust_binding():
    assert native_module.NATIVE_API_VERSION == 2
