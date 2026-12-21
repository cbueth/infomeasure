"""Tests for the O(1) Python metadata half of raw integer buffer normalization."""

import sys
from types import SimpleNamespace

import pytest
from numpy import (
    arange,
    array,
    complex128,
    dtype,
    float64,
    frombuffer,
    int8,
    int16,
    int32,
    int64,
    ndarray,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)

from infomeasure.backends.raw_buffers import (
    RawIntBufferSpec,
    UnsupportedRawBuffer,
    raw_buffer_dtypes,
    raw_int_buffer_metadata,
    raw_int_buffer_spec,
)

EXPECTED_DTYPES = {
    ("i", 1): (1, 1),
    ("i", 2): (2, 2),
    ("i", 4): (3, 4),
    ("i", 8): (4, 8),
    ("u", 1): (5, 1),
    ("u", 2): (6, 2),
    ("u", 4): (7, 4),
    ("u", 8): (8, 8),
}

FAKE_NATIVE = SimpleNamespace(
    RAW_BUFFER_DTYPES=tuple(
        (kind, itemsize, code, align)
        for (kind, itemsize), (code, align) in EXPECTED_DTYPES.items()
    )
)


def test_dtype_table_parses_native_metadata():
    assert raw_buffer_dtypes(FAKE_NATIVE) == EXPECTED_DTYPES


def test_dtype_table_rejects_missing_or_malformed_metadata():
    for native in (
        SimpleNamespace(),
        SimpleNamespace(RAW_BUFFER_DTYPES=()),
        SimpleNamespace(RAW_BUFFER_DTYPES=None),
        None,
    ):
        with pytest.raises(UnsupportedRawBuffer, match="does not advertise"):
            raw_buffer_dtypes(native)

    with pytest.raises(UnsupportedRawBuffer, match="invalid RAW_BUFFER_DTYPES"):
        raw_buffer_dtypes(SimpleNamespace(RAW_BUFFER_DTYPES=((("i", 4),),)))

    with pytest.raises(UnsupportedRawBuffer, match="invalid RAW_BUFFER_DTYPES"):
        raw_buffer_dtypes(SimpleNamespace(RAW_BUFFER_DTYPES=(("i", 4, 3, 0),)))


def test_dtype_table_rejects_empty_iterator_metadata():
    with pytest.raises(
        UnsupportedRawBuffer, match="advertises no raw integer buffer dtypes"
    ):
        raw_buffer_dtypes(SimpleNamespace(RAW_BUFFER_DTYPES=iter(())))


def test_native_metadata_matches_protocol_when_available(require_native):
    if not hasattr(require_native, "RAW_BUFFER_DTYPES"):
        pytest.skip("installed native extension does not export RAW_BUFFER_DTYPES")
    assert raw_buffer_dtypes(require_native) == EXPECTED_DTYPES


@pytest.mark.parametrize(
    "values, expected_code",
    [
        (array([-1, 0, 1], dtype=int8), 1),
        (array([-1, 0, 1], dtype=int16), 2),
        (array([-1, 0, 1], dtype=int32), 3),
        (array([-1, 2**62], dtype=int64), 4),
        (array([0, 1, 255], dtype=uint8), 5),
        (array([0, 1, 65535], dtype=uint16), 6),
        (array([0, 2**31, 2**32 - 1], dtype=uint32), 7),
        (array([0, 2**63, 2**64 - 1], dtype=uint64), 8),
    ],
)
def test_supported_integer_dtypes_return_pointer_metadata(values, expected_code):
    spec = raw_int_buffer_spec(values, FAKE_NATIVE)
    assert spec == RawIntBufferSpec(
        ptr=values.ctypes.data, length=len(values), dtype_code=expected_code
    )
    ptrs, lengths, codes = raw_int_buffer_metadata([spec])
    assert ptrs == [values.ctypes.data]
    assert lengths == [len(values)]
    assert codes == [expected_code]


def test_contiguous_offset_view_uses_view_data_pointer():
    base = arange(20, dtype=int64)
    view = base[5:12]
    assert view.flags.c_contiguous
    spec = raw_int_buffer_spec(view, FAKE_NATIVE)
    assert spec.ptr == view.ctypes.data
    assert spec.ptr != base.ctypes.data
    assert spec.length == 7
    assert spec.dtype_code == 4


def test_metadata_conversion_preserves_order():
    first = array([1, 2], dtype=int32)
    second = array([3], dtype=uint64)
    specs = [
        raw_int_buffer_spec(first, FAKE_NATIVE),
        raw_int_buffer_spec(second, FAKE_NATIVE),
    ]
    ptrs, lengths, codes = raw_int_buffer_metadata(specs)
    assert ptrs == [first.ctypes.data, second.ctypes.data]
    assert lengths == [2, 1]
    assert codes == [3, 8]


def test_fake_native_can_advertise_a_subset_of_dtypes():
    narrow = SimpleNamespace(RAW_BUFFER_DTYPES=(("i", 4, 3, 4),))
    assert raw_int_buffer_spec(array([1], dtype=int32), narrow).dtype_code == 3
    with pytest.raises(UnsupportedRawBuffer, match="Unsupported integer label dtype"):
        raw_int_buffer_spec(array([1], dtype=int64), narrow)


def _unaligned_int32_array():
    raw = bytearray(64)
    base = frombuffer(raw, dtype=uint8).ctypes.data
    offset = next(i for i in (1, 2, 3) if (base + i) % 4 != 0)
    return frombuffer(raw, dtype=int32, offset=offset, count=4)


@pytest.mark.parametrize(
    "values, message",
    [
        ([1, 2, 3], "NumPy ndarray"),
        (None, "NumPy ndarray"),
        (array(5, dtype=int64), "one-dimensional"),
        (zeros((2, 2), dtype=int32), "one-dimensional"),
        (array([], dtype=int64), "must not be empty"),
        (array([True, False]), "only signed/unsigned integers"),
        (array([1.0, 2.0], dtype=float64), "only signed/unsigned integers"),
        (array([1 + 2j], dtype=complex128), "only signed/unsigned integers"),
        (array(["a", "b"], dtype=object), "only signed/unsigned integers"),
        (array(["a", "b"]), "only signed/unsigned integers"),
        (arange(10, dtype=int64)[::2], "C-contiguous"),
        (arange(10, dtype=int64)[::-1], "C-contiguous"),
        (_unaligned_int32_array(), "not aligned"),
    ],
)
def test_unsupported_array_layouts_are_rejected_with_reason(values, message):
    with pytest.raises(UnsupportedRawBuffer, match=message):
        raw_int_buffer_spec(values, FAKE_NATIVE)


def test_non_native_byte_order_is_rejected():
    non_native = dtype(">i4" if sys.byteorder == "little" else "<i4")
    values = array([1, 2], dtype=non_native)
    assert not values.dtype.isnative
    with pytest.raises(UnsupportedRawBuffer, match="non-native byte order"):
        raw_int_buffer_spec(values, FAKE_NATIVE)


class _NullDataArray(ndarray):
    @property
    def ctypes(self):
        return SimpleNamespace(data=0)


def test_null_data_pointer_is_rejected():
    values = array([1, 2], dtype=int32).view(_NullDataArray)
    with pytest.raises(UnsupportedRawBuffer, match="non-null data pointer"):
        raw_int_buffer_spec(values, FAKE_NATIVE)


def test_spec_is_immutable():
    spec = RawIntBufferSpec(ptr=1, length=2, dtype_code=3)
    with pytest.raises(AttributeError):
        spec.ptr = 4


def test_metadata_accepts_ndarray_subclass():
    class SubArray(ndarray):
        pass

    values = array([1, 2], dtype=int32).view(SubArray)
    spec = raw_int_buffer_spec(values, FAKE_NATIVE)
    assert spec.ptr == values.ctypes.data
    assert spec.length == 2
