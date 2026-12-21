"""Shared helpers for native estimator adapters."""

from numpy import ascontiguousarray, int32, log, unique, zeros
from numpy import float64, isfinite, where

from ..utils.exceptions import BackendUnavailableError
from .models import BackendResult
from .native import load_native, native_capabilities


def unsupported(selected_backend: str, reason: str):
    """Return for automatic fallback, or raise if Rust was explicitly requested."""
    from ..utils.exceptions import UnsupportedBackendOperationError

    if selected_backend == "rust":
        raise UnsupportedBackendOperationError(reason)
    return None


def entropy_scale(base):
    """Return the natural-log to requested-base scale, matching Python semantics."""
    if base == 2:
        return 1.0 / log(2.0)
    if base == "e":
        return 1.0
    if base == 10:
        return 1.0 / log(10.0)
    if base == 0:
        return 0.0
    if base < 0:
        raise ValueError(f"Logarithm base must be positive, not {base}.")
    return 1.0 / log(base)


def convert_result(native_global, local_nats, base):
    """Scale a native natural-log result into the Python estimator's base."""
    scale = entropy_scale(base)
    if scale == 0.0:
        # Base 0 maps defined finite values to 0, while non-finite native
        # results (e.g. undefined estimators) must be preserved.
        native_value = float(native_global)
        global_value = 0.0 if isfinite(native_value) else native_value
        if local_nats is None:
            local_values = None
        elif isfinite(local_nats).all():
            local_values = zeros(len(local_nats), dtype=float64)
        else:
            local_values = where(isfinite(local_nats), 0.0, local_nats).astype(
                float64, copy=False
            )
        return BackendResult(global_value, local_values, "rust")

    local_values = None if local_nats is None else local_nats * scale
    return BackendResult(float(native_global) * scale, local_values, "rust")


def native_unavailable_error() -> BackendUnavailableError:
    """Return the standard missing-native-extension error."""
    return BackendUnavailableError(
        "The Rust backend is not installed. Install a native infomeasure "
        "wheel for this platform or select the Python backend."
    )


def native_for(selected_backend: str, capability: str):
    """Return the native extension if available and capable, else fall back or raise."""
    native = load_native()
    if native is None:
        if selected_backend == "rust":
            raise native_unavailable_error()
        return None
    if capability not in native_capabilities(native):
        return unsupported(
            selected_backend,
            f"The installed native backend does not provide {capability}.",
        )
    return native


def factorize_discrete(values, selected_backend: str):
    """Return contiguous int32 observation codes, or ``None`` for fallback."""
    if values is None:
        return unsupported(
            selected_backend,
            "Native discrete estimator requires observations, not counts or probabilities.",
        )
    if values.ndim != 1 or len(values) == 0:
        return unsupported(
            selected_backend,
            "Native discrete estimators require a non-empty one-dimensional array.",
        )
    _, inverse = unique(values, return_inverse=True)
    if len(inverse) and int(inverse.max()) >= 2**31 - 1:
        return unsupported(
            selected_backend,
            "Native discrete estimators require codes fitting in int32.",
        )
    return ascontiguousarray(inverse, dtype=int32)
