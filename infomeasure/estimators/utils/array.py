"""Array helpers for the base estimator."""

from typing import Generator

from numpy import ndarray, newaxis, asarray

_MISSING = object()


def native_mi_inputs(estimator):
    """Return raw post-offset/post-normalization MI variable arrays if valid."""
    current = getattr(estimator, "data", _MISSING)
    if current is _MISSING or current is None:
        return None
    if not isinstance(current, (tuple, list)) or len(current) < 2:
        return None
    if not all(isinstance(value, ndarray) for value in current):
        return None
    return tuple(current)


def native_mi_cond_input(estimator):
    """Return the raw conditional array for native CMI adapters if valid."""
    current = getattr(estimator, "cond", _MISSING)
    if current is _MISSING or current is None:
        return None
    if not isinstance(current, ndarray):
        return None
    return current


def ndarray_metadata_key(value):
    """Return the O(1) identity metadata key for a NumPy array."""
    return (
        int(value.ctypes.data),
        value.shape,
        value.strides,
        value.dtype,
    )


def current_native_input(
    estimator, attribute: str, snapshot_attribute: str, raw_attribute: str
):
    """Map the current public input to its raw pre-slicing/pre-view array.

    Construction snapshots the public ndarray and keeps the raw input before
    eager view conversion. A current ndarray whose O(1) metadata matches the
    snapshot maps back to that raw input. Other ndarray assignments are passed
    through as new raw inputs, while missing, ``None`` or non-array assignments
    return ``None`` so the shared protocol falls back under ``auto`` and raises
    an unsupported error under explicit ``rust``.
    """
    current = getattr(estimator, attribute, _MISSING)
    if current is _MISSING or current is None:
        return None
    if not isinstance(current, ndarray):
        return None
    snapshot = getattr(estimator, snapshot_attribute, None)
    raw = getattr(estimator, raw_attribute, None)
    if isinstance(snapshot, ndarray) and isinstance(raw, ndarray):
        if ndarray_metadata_key(current) == ndarray_metadata_key(snapshot):
            return raw
    return current


def capture_transfer_inputs(estimator, *, include_cond: bool = False) -> None:
    """Capture raw transfer inputs and public snapshots without copying values."""
    estimator._native_raw_source = estimator.source
    estimator._native_raw_dest = estimator.dest
    estimator._native_source_snapshot = estimator.source
    estimator._native_dest_snapshot = estimator.dest
    if include_cond:
        estimator._native_raw_cond = estimator.cond
        estimator._native_cond_snapshot = estimator.cond


def assure_2d_data(data) -> ndarray | tuple[ndarray, ...]:
    """Assure the data is 2D.

    This function checks adds a new axis to the data if it is 1D.
    For tuples and generators, each element is checked and reshaped if necessary.

    Parameters
    ----------
    data : array-like or tuple/Generator of array-like
        The data to check.

    Returns
    -------
    array-like or tuple of array-like
        The reshaped data.

    Raises
    ------
    ValueError
        If the data is not supported for 2D conversion.
    """
    if isinstance(data, list):
        data = asarray(data)
    if isinstance(data, ndarray):
        if data.ndim == 1:
            return data[:, newaxis]
        return data
    if isinstance(data, Generator):
        data = tuple(data)
    if isinstance(data, tuple):
        data = (asarray(val) for val in data)
        return tuple(val[:, newaxis] if val.ndim == 1 else val for val in data)
    raise ValueError(f"Data type {type(data)} is not supported for 2D conversion.")
