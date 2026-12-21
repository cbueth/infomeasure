"""O(1) metadata boundary for native raw integer observation buffers.

The Rust binding accepts caller-owned integer arrays as raw ``(pointer, length,
dtype_code)`` metadata and performs validation, normalization and any copying
inside Rust. This module is the reusable Python half of that boundary: it only
inspects O(1) NumPy metadata, never scans values, never calls ``np.unique`` and
never copies or casts arrays.

Adapter integration is intentionally left to callers: convert
:class:`UnsupportedRawBuffer` into the existing pre-call ``auto`` fallback or
explicit ``rust`` error policy (for example through
``infomeasure.backends.common.unsupported``). Once a Rust call starts, its
validation errors are surfaced rather than used for fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from numpy import ndarray


class UnsupportedRawBuffer(ValueError):
    """An array lies outside the native raw integer buffer subset.

    This is a pre-call decision: callers should fall back to Python under the
    ``auto`` backend or raise an unsupported-operation error under explicit
    ``rust``. It is never raised after a Rust call has started.
    """


@dataclass(frozen=True, slots=True)
class RawIntBufferSpec:
    """Raw pointer, element count and dtype code for one integer array.

    The Python caller must keep the array alive, unchanged and non-resizable
    for the duration of the synchronous Rust call that consumes this metadata.
    """

    ptr: int
    length: int
    dtype_code: int


def raw_buffer_dtypes(native) -> dict[tuple[str, int], tuple[int, int]]:
    """Return ``{(dtype.kind, itemsize): (code, align)}`` from native metadata."""
    entries = getattr(native, "RAW_BUFFER_DTYPES", None)
    if not entries:
        raise UnsupportedRawBuffer(
            "The installed native backend does not advertise raw integer buffer dtypes."
        )
    table: dict[tuple[str, int], tuple[int, int]] = {}
    for entry in entries:
        try:
            kind, itemsize, code, align = entry
            key = (str(kind), int(itemsize))
            value = (int(code), int(align))
        except (TypeError, ValueError) as exc:
            raise UnsupportedRawBuffer(
                "The installed native backend advertises invalid RAW_BUFFER_DTYPES metadata."
            ) from exc
        if key[1] <= 0 or value[1] <= 0:
            raise UnsupportedRawBuffer(
                "The installed native backend advertises invalid RAW_BUFFER_DTYPES metadata."
            )
        table[key] = value
    if not table:
        raise UnsupportedRawBuffer(
            "The installed native backend advertises no raw integer buffer dtypes."
        )
    return table


def raw_int_buffer_spec(values, native) -> RawIntBufferSpec:
    """Return O(1) raw-buffer metadata for a supported integer ndarray.

    Supported inputs are non-empty, one-dimensional, C-contiguous,
    native-endian signed/unsigned integer NumPy arrays of a dtype advertised by
    ``native.RAW_BUFFER_DTYPES``, with a non-null data pointer aligned to that
    dtype's natural alignment. Contiguous offset views are accepted because
    their data pointer refers to the view's first element.

    Raises :class:`UnsupportedRawBuffer` with a specific reason otherwise.
    """
    if not isinstance(values, ndarray):
        raise UnsupportedRawBuffer("Native raw buffers require a NumPy ndarray.")
    if values.ndim != 1:
        raise UnsupportedRawBuffer(
            "Native raw buffers require a one-dimensional array."
        )
    if values.size == 0:
        raise UnsupportedRawBuffer("Native raw buffers must not be empty.")

    dtype = values.dtype
    if dtype.kind not in ("i", "u"):
        raise UnsupportedRawBuffer(
            f"Unsupported label dtype {dtype}; only signed/unsigned integers are supported."
        )
    if not dtype.isnative:
        raise UnsupportedRawBuffer(
            f"Unsupported non-native byte order for label dtype {dtype}."
        )

    entry = raw_buffer_dtypes(native).get((dtype.kind, dtype.itemsize))
    if entry is None:
        raise UnsupportedRawBuffer(f"Unsupported integer label dtype {dtype}.")
    dtype_code, alignment = entry

    if not values.flags.c_contiguous:
        raise UnsupportedRawBuffer("Native raw buffers require C-contiguous layout.")
    ptr = int(values.ctypes.data)
    if ptr == 0:
        raise UnsupportedRawBuffer(
            "Native raw buffers require a non-null data pointer."
        )
    if ptr % alignment:
        raise UnsupportedRawBuffer(
            f"Data pointer {ptr:#x} is not aligned to {alignment} bytes for dtype {dtype}."
        )

    return RawIntBufferSpec(ptr=ptr, length=int(values.size), dtype_code=dtype_code)


def raw_int_buffer_metadata(
    specs: Iterable[RawIntBufferSpec],
) -> tuple[list[int], list[int], list[int]]:
    """Split buffer specs into parallel pointer, length and dtype-code lists."""
    specs = list(specs)
    return (
        [spec.ptr for spec in specs],
        [spec.length for spec in specs],
        [spec.dtype_code for spec in specs],
    )
