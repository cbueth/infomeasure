"""Shared helpers for native estimator adapters."""

from numpy import ascontiguousarray, int32, log, unique, zeros
from numpy import float64, isfinite, where

from ..utils.config import logger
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


def scale_zero_base_scalar(value) -> float:
    """Map finite values to 0 for base 0 while preserving NaN/infinity."""
    value = float(value)
    return 0.0 if isfinite(value) else value


def scale_zero_base_values(values):
    """Map finite local values to 0 for base 0 while preserving NaN/infinity."""
    if isfinite(values).all():
        return zeros(len(values), dtype=float64)
    return where(isfinite(values), 0.0, values).astype(float64, copy=False)


def convert_result(native_global, local_nats, base):
    """Scale a native natural-log result into the Python estimator's base."""
    scale = entropy_scale(base)
    if scale == 0.0:
        # Base 0 maps defined finite values to 0, while non-finite native
        # results (e.g. undefined estimators) must be preserved.
        local_values = (
            None if local_nats is None else scale_zero_base_values(local_nats)
        )
        return BackendResult(
            scale_zero_base_scalar(native_global), local_values, "rust"
        )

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


def raw_discrete_inputs(estimator):
    """Return lazy discrete raw observation arrays without materializing data."""
    return estimator._native_raw_inputs()


def raw_input_count(estimator):
    """Return the raw observation-array count, or ``None`` if unavailable."""
    raw = raw_discrete_inputs(estimator)
    return None if raw is None else len(raw)


def validate_space_stats(stats, entry_point: str):
    """Validate compact Rust warning statistics ``(n, k, f1, f2)``."""
    if not isinstance(stats, tuple) or len(stats) != 4:
        raise RuntimeError(
            f"Native {entry_point} entry point must return compact space "
            "statistics (n, k, f1, f2)."
        )
    return stats


def warn_ansb_space(n: int, k: int, threshold) -> bool:
    """Emit ANSB undersampling/undefined warnings for one space.

    Returns ``True`` when the space has no coincidences (``N == K``).
    """
    ratio = n / k if k > 0 else float("inf")
    if ratio > threshold:
        logger.warning(
            f"Data is not sufficiently undersampled (N/K = {ratio:.3f} > {threshold}), "
            "so calculation may diverge..."
        )
    if n - k == 0:
        logger.warning("No coincidences in data - ANSB estimator is undefined")
        return True
    return False


def warn_cwj_group(f1, f2) -> None:
    """Emit the Chao-Wang-Jost warning when a space has no singletons/doubletons."""
    if f1 == 0 and f2 == 0:
        logger.warning(
            "There are no singletons and doubletons in the data, "
            "the corrections becomes negible."
        )


def warn_cwj_stats(stats) -> None:
    """Emit CWJ warnings from compact Rust ``(n, k, f1, f2)`` metadata."""
    _, _, f1, f2 = validate_space_stats(stats, "Chao-Wang-Jost")
    warn_cwj_group(f1, f2)


def warn_no_common_support() -> None:
    """Emit the cross-entropy warning for disjoint supports."""
    logger.warning("No common support between the two distributions.")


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
