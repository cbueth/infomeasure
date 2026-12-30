"""Compact typed descriptors for native array inputs.

Python preparation for native calls constructs descriptors from O(1) NumPy
metadata only: pointer, shape, numeric dtype code and byte strides. No dtype
string is built or parsed on the native hot path, and no array values are
scanned, cast or copied.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from numpy import ndarray

FOREIGN_ENDIAN_FLAG = 0x100


class DTypeCode(IntEnum):
    """Stable numeric dtype codes shared with the Rust descriptor parser."""

    BOOL = 1
    INT8 = 2
    INT16 = 3
    INT32 = 4
    INT64 = 5
    UINT8 = 6
    UINT16 = 7
    UINT32 = 8
    UINT64 = 9
    FLOAT32 = 10
    FLOAT64 = 11


_DTYPE_CODES = {
    ("b", 1): DTypeCode.BOOL,
    ("i", 1): DTypeCode.INT8,
    ("i", 2): DTypeCode.INT16,
    ("i", 4): DTypeCode.INT32,
    ("i", 8): DTypeCode.INT64,
    ("u", 1): DTypeCode.UINT8,
    ("u", 2): DTypeCode.UINT16,
    ("u", 4): DTypeCode.UINT32,
    ("u", 8): DTypeCode.UINT64,
    ("f", 4): DTypeCode.FLOAT32,
    ("f", 8): DTypeCode.FLOAT64,
}
_DISCRETE_CODES = frozenset(
    {
        int(DTypeCode.BOOL),
        int(DTypeCode.INT8),
        int(DTypeCode.INT16),
        int(DTypeCode.INT32),
        int(DTypeCode.INT64),
        int(DTypeCode.UINT8),
        int(DTypeCode.UINT16),
        int(DTypeCode.UINT32),
        int(DTypeCode.UINT64),
    }
)
_FLOAT_CODES = frozenset({int(DTypeCode.FLOAT32), int(DTypeCode.FLOAT64)})

_LAYOUT_GUIDANCE = (
    "materialize or reshape the input to a C-contiguous array, or pass a tuple "
    "of C-contiguous 1D/2D arrays"
)


@dataclass(frozen=True, slots=True)
class DescriptorRejection:
    """Pre-call unsupported descriptor with an optional Python-owned warning.

    ``hard`` marks a rejection that must surface as an error under both auto
    and explicit Rust selection instead of falling back to Python (for example
    an unsupported numeric layout for a continuous estimator).
    """

    reason: str
    warning: str | None = None
    hard: bool = False


@dataclass(frozen=True, slots=True)
class NativeArray:
    """Borrowed typed native array descriptor (O(1) to construct).

    The canonical wire tuple is
    ``(address, rows, cols, dtype_code, row_stride, col_stride)``. A standalone
    1D array has ``cols == 1`` and ``col_stride == 0``; a 2D ``(N, 1)`` array or
    a joint-group single-column component uses ``col_stride == itemsize`` so the
    two geometries stay unambiguous. ``owner`` keeps the source array alive for
    the call and any lazy loader; it is never sent to native code.
    """

    address: int
    rows: int
    cols: int
    dtype_code: int
    row_stride: int
    col_stride: int
    owner: Any = field(default=None, repr=False, compare=False)
    _wire: tuple[int, int, int, int, int, int] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_wire",
            (
                self.address,
                self.rows,
                self.cols,
                self.dtype_code,
                self.row_stride,
                self.col_stride,
            ),
        )

    @property
    def wire(self) -> tuple[int, int, int, int, int, int]:
        return self._wire

    @property
    def is_float(self) -> bool:
        return (self.dtype_code & ~FOREIGN_ENDIAN_FLAG) in _FLOAT_CODES

    @property
    def is_discrete_label(self) -> bool:
        return (self.dtype_code & ~FOREIGN_ENDIAN_FLAG) in _DISCRETE_CODES


@dataclass(frozen=True, slots=True)
class NativeGroup:
    """One variable group: a single array or a tuple of arrays.

    ``wire`` is always a tuple of component 6-tuples, so a single array is a
    one-component group and multi-variable groups remain unambiguous.
    """

    arrays: tuple[NativeArray, ...]
    rows: int
    _wire: tuple[tuple[int, int, int, int, int, int], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_wire", tuple(array.wire for array in self.arrays))

    @property
    def wire(self) -> tuple[tuple[int, int, int, int, int, int], ...]:
        return self._wire

    @property
    def column_count(self) -> int:
        return sum(array.cols for array in self.arrays)


def dtype_code(dtype) -> int | None:
    """Return the numeric dtype code (with foreign-endian flag) or ``None``."""
    base = _DTYPE_CODES.get((dtype.kind, int(dtype.itemsize)))
    if base is None:
        return None
    code = int(base)
    if not getattr(dtype, "isnative", True):
        code |= FOREIGN_ENDIAN_FLAG
    return code


def _unsupported_discrete_dtype(dtype) -> DescriptorRejection:
    reason = (
        f"The Rust discrete descriptor does not support label dtype {dtype}. "
        "Encode categorical labels as integers to use the Rust backend."
    )
    warning = (
        f"The Rust discrete descriptor does not support label dtype {dtype}; "
        "using the Python backend instead. Encode categorical labels as "
        "integers to use the Rust backend."
    )
    return DescriptorRejection(reason, warning)


def _unsupported_continuous_dtype(dtype) -> DescriptorRejection:
    reason = (
        f"The native continuous descriptor does not support dtype {dtype}. "
        "Convert the data to a supported numeric dtype to use the Rust backend."
    )
    warning = (
        f"The native continuous descriptor does not support dtype {dtype}; "
        "using the Python backend instead. Convert the data to a supported "
        "numeric dtype to use the Rust backend."
    )
    return DescriptorRejection(reason, warning)


def _non_native_byte_order(
    dtype, *, discrete: bool, hard: bool = False
) -> DescriptorRejection:
    if discrete:
        reason = (
            "The Rust discrete descriptor does not support non-native byte "
            f"order for label dtype {dtype}. Convert the labels to native byte "
            "order to use the Rust backend."
        )
        warning = (
            "The Rust discrete descriptor does not support non-native byte "
            f"order for label dtype {dtype}; using the Python backend instead. "
            "Convert the labels to native byte order to use the Rust backend."
        )
        return DescriptorRejection(reason, warning)
    if hard:
        return DescriptorRejection(
            "The native continuous descriptor does not support non-native byte "
            f"order for dtype {dtype}; {_LAYOUT_GUIDANCE}.",
            hard=True,
        )
    return DescriptorRejection(
        f"Unsupported non-native byte order for native descriptor dtype {dtype}."
    )


def _layout_rejection(
    detail: str, *, discrete: bool, hard: bool = False, continuous: bool = False
) -> DescriptorRejection:
    if discrete:
        subject = "Rust discrete descriptor"
    elif continuous:
        subject = "native continuous descriptor"
    else:
        subject = "native descriptor"
    reason = f"The {subject} does not support {detail}; {_LAYOUT_GUIDANCE}."
    if discrete:
        warning = (
            f"The {subject} does not support {detail}; using the Python "
            f"backend instead; {_LAYOUT_GUIDANCE}."
        )
        return DescriptorRejection(reason, warning)
    return DescriptorRejection(reason, hard=hard)


def _continuous_buffer_rejection(detail: str) -> DescriptorRejection:
    return DescriptorRejection(
        f"The native continuous descriptor cannot use {detail}; {_LAYOUT_GUIDANCE}.",
        hard=True,
    )


def _describe_ndarray(
    array,
    *,
    discrete: bool,
    joint_component: bool = False,
    continuous: bool = False,
) -> NativeArray | DescriptorRejection:
    if not isinstance(array, ndarray):
        return DescriptorRejection("Native descriptors require a numpy ndarray input.")
    ndim = array.ndim
    if ndim > 2:
        return _layout_rejection(
            f"{ndim}D arrays (only 1D and C-contiguous 2D arrays are supported)",
            discrete=discrete,
            hard=continuous,
            continuous=continuous,
        )
    if ndim == 2 and not array.flags.c_contiguous:
        return _layout_rejection(
            "non-contiguous multi-dimensional input",
            discrete=discrete,
            hard=continuous,
            continuous=continuous,
        )
    if ndim == 0 or array.size == 0:
        return DescriptorRejection("The data array must not be empty.", hard=continuous)

    dtype = array.dtype
    code = dtype_code(dtype)
    if code is None:
        if discrete:
            return _unsupported_discrete_dtype(dtype)
        if continuous:
            return _unsupported_continuous_dtype(dtype)
        return DescriptorRejection(f"Unsupported native descriptor dtype {dtype}.")
    if code & FOREIGN_ENDIAN_FLAG:
        return _non_native_byte_order(dtype, discrete=discrete, hard=continuous)
    if discrete and (code & ~FOREIGN_ENDIAN_FLAG) not in _DISCRETE_CODES:
        return _unsupported_discrete_dtype(dtype)

    address = int(array.ctypes.data)
    alignment = int(getattr(dtype, "alignment", dtype.itemsize))
    if address == 0:
        if continuous:
            return _continuous_buffer_rejection("a null data buffer pointer")
        return DescriptorRejection("The data buffer pointer must not be null.")
    if address % alignment:
        detail = (
            f"the {dtype} data buffer at address {address:#x} because it is not "
            f"aligned to {alignment} bytes"
        )
        if continuous:
            return _continuous_buffer_rejection(detail)
        return DescriptorRejection(
            f"The {dtype} data buffer at address {address:#x} is not aligned "
            f"to {alignment} bytes."
        )

    if ndim == 1:
        length = int(array.shape[0])
        row_stride = int(array.strides[0])
        if length > 1 and row_stride % alignment:
            detail = (
                f"the {dtype} data buffer stride {row_stride} because it is not "
                f"aligned to {alignment} bytes"
            )
            if continuous:
                return _continuous_buffer_rejection(detail)
            return DescriptorRejection(
                f"The {dtype} data buffer stride {row_stride} is not aligned "
                f"to {alignment} bytes."
            )
        return NativeArray(
            address=address,
            rows=length,
            cols=1,
            dtype_code=code,
            row_stride=row_stride,
            col_stride=int(dtype.itemsize) if joint_component else 0,
            owner=array,
        )

    rows, cols = int(array.shape[0]), int(array.shape[1])
    itemsize = int(dtype.itemsize)
    row_stride = int(array.strides[0])
    col_stride = int(array.strides[1])
    if cols == 1:
        # NumPy may use a zero column stride for a reshape/newaxis (N, 1)
        # view. Canonicalize the wire to col_stride == itemsize so Rust keeps
        # the 2D identity instead of misclassifying it as standalone 1D.
        valid_layout = (
            array.flags.c_contiguous
            and row_stride == itemsize
            and col_stride in (0, itemsize)
        )
        wire_col_stride = itemsize
    else:
        valid_layout = col_stride == itemsize and row_stride == cols * itemsize
        wire_col_stride = col_stride
    if not valid_layout:
        return _layout_rejection(
            "2D input that is not C-contiguous",
            discrete=discrete,
            hard=continuous,
            continuous=continuous,
        )
    return NativeArray(
        address=address,
        rows=rows,
        cols=cols,
        dtype_code=code,
        row_stride=row_stride,
        col_stride=wire_col_stride,
        owner=array,
    )


def typed_array_descriptor(array) -> NativeArray | DescriptorRejection:
    """Build a generic typed descriptor for a 1D strided or C-contiguous 2D array."""
    return _describe_ndarray(array, discrete=False)


def continuous_array_descriptor(array) -> NativeArray | DescriptorRejection:
    """Build a continuous numeric descriptor with shared fallback/error policy.

    Numeric inputs of every supported width (bool/integers/float32/float64) are
    accepted. Strided 1D views use stride metadata and C-contiguous 2D numeric
    arrays describe multi-dimensional continuous spaces. Kernel adapters accept
    1D and 2D inputs, while the ordinal adapter supports 1D inputs only.
    Non-numeric dtypes return a fallback rejection with a Python-owned warning.
    Unsupported numeric layouts and foreign byte order return hard rejections
    that surface under both auto and explicit Rust selection.
    """
    return _describe_ndarray(array, discrete=False, continuous=True)


def discrete_array_descriptor(array) -> NativeArray | DescriptorRejection:
    """Build a descriptor for a discrete categorical label array."""
    return _describe_ndarray(array, discrete=True)


def discrete_variable_descriptor(value) -> NativeGroup | DescriptorRejection:
    """Describe one discrete variable (single array or joint tuple group).

    Float, complex, string and object labels return a dtype rejection with a
    Python-owned fallback warning. Non-contiguous multi-dimensional arrays
    return a layout rejection with materialize/reshape/tuple guidance. No
    values are scanned.
    """
    if isinstance(value, tuple):
        if not value:
            return DescriptorRejection("A variable group requires at least one array.")
        arrays: list[NativeArray] = []
        rejections: list[DescriptorRejection] = []
        single_component_group = len(value) == 1
        for marginal in value:
            descriptor = _describe_ndarray(
                marginal,
                discrete=True,
                joint_component=single_component_group,
            )
            if isinstance(descriptor, DescriptorRejection):
                rejections.append(descriptor)
            else:
                arrays.append(descriptor)
        for rejection in rejections:
            if rejection.hard:
                return rejection
        if rejections:
            return rejections[0]
        rows = arrays[0].rows
        if any(array.rows != rows for array in arrays[1:]):
            return DescriptorRejection(
                "All arrays in a joint variable must have the same number of rows."
            )
        return NativeGroup(tuple(arrays), rows)
    descriptor = _describe_ndarray(value, discrete=True)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    return NativeGroup((descriptor,), descriptor.rows)


def continuous_variable_descriptor(value) -> NativeGroup | DescriptorRejection:
    """Describe one continuous numeric variable (single array or joint tuple).

    Float and integer/bool dtypes are accepted and converted in Rust. Non-numeric
    dtypes return a fallback rejection with a Python-owned warning; unsupported
    numeric layouts/byte order return hard rejections.
    """
    if isinstance(value, tuple):
        if not value:
            return DescriptorRejection("A variable group requires at least one array.")
        arrays: list[NativeArray] = []
        rejections: list[DescriptorRejection] = []
        single_component_group = len(value) == 1
        for marginal in value:
            descriptor = _describe_ndarray(
                marginal,
                discrete=False,
                joint_component=single_component_group,
                continuous=True,
            )
            if isinstance(descriptor, DescriptorRejection):
                rejections.append(descriptor)
            else:
                arrays.append(descriptor)
        for rejection in rejections:
            if rejection.hard:
                return rejection
        if rejections:
            return rejections[0]
        rows = arrays[0].rows
        if any(array.rows != rows for array in arrays[1:]):
            return DescriptorRejection(
                "All arrays in a joint variable must have the same number of rows."
            )
        return NativeGroup(tuple(arrays), rows)
    descriptor = _describe_ndarray(value, discrete=False, continuous=True)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    return NativeGroup((descriptor,), descriptor.rows)
