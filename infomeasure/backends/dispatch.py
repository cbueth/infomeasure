"""Select a calculation backend and adapt prepared estimator state."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from numpy import ascontiguousarray, empty, log, unique, zeros
from numpy import int32, float64, ndarray

from ..utils.config import Config
from ..utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from .native import load_native, native_capabilities

_VALID_BACKENDS = ("python", "rust", "auto")
_DISCRETE_MLE = "entropy.discrete.mle"
_backend_override: ContextVar[str | None] = ContextVar(
    "infomeasure_backend", default=None
)


@dataclass(frozen=True)
class BackendResult:
    """A calculation result together with the backend that produced it."""

    global_value: float
    local_values: ndarray | None
    backend: str


def _validate_backend(value: str) -> str:
    if not isinstance(value, str) or value not in _VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend {value!r}; expected one of {_VALID_BACKENDS}."
        )
    return value


def resolve_backend() -> str:
    """Resolve the current backend policy, including a scoped override."""
    return _validate_backend(_backend_override.get() or Config.get("backend"))


@contextmanager
def backend(backend: str):
    """Temporarily override the calculation backend for the current context."""
    token = _backend_override.set(_validate_backend(backend))
    try:
        yield
    finally:
        _backend_override.reset(token)


def _unsupported(backend: str, reason: str) -> None:
    """Return for auto fallback, or raise if Rust was explicitly requested."""
    if backend == "rust":
        raise UnsupportedBackendOperationError(reason)
    return None


def _entropy_scale(base):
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


def _discrete_entropy_mle(estimator, selected_backend: str):
    """Adapt discrete MLE entropy to the native operation."""
    if len(estimator.data) != 1:
        return _unsupported(
            selected_backend,
            "Native discrete entropy currently supports single-variable entropy, "
            "not cross-entropy.",
        )

    discrete = estimator.data[0]
    if discrete.data is None:
        return _unsupported(
            selected_backend,
            "Native discrete entropy requires observations, not counts or probabilities.",
        )

    values = discrete.data
    if values.ndim != 1 or len(values) == 0:
        return _unsupported(
            selected_backend,
            "Native discrete entropy requires a non-empty one-dimensional array.",
        )

    n = len(values)
    _, inverse = unique(values, return_inverse=True)
    if len(inverse) and int(inverse.max()) >= 2**31 - 1:
        return _unsupported(
            selected_backend, "Native discrete entropy requires codes fitting in int32."
        )
    codes = ascontiguousarray(inverse, dtype=int32)
    local_nats = empty(n, dtype=float64)

    native = load_native()
    if native is None:
        if selected_backend == "rust":
            raise BackendUnavailableError(
                "The Rust backend is not installed. Install a native infomeasure "
                "wheel for this platform or select the Python backend."
            )
        return None
    if _DISCRETE_MLE not in native_capabilities(native):
        return _unsupported(
            selected_backend,
            "The installed native backend does not provide discrete entropy.",
        )

    global_nats = native.discrete_entropy_mle(
        codes.ctypes.data, local_nats.ctypes.data, n
    )

    # Validate/convert only after preparation; conversion errors match Python's
    # own logarithm-base errors.
    scale = _entropy_scale(estimator.base)
    if scale == 0.0:
        global_value = 0.0
        local_values = zeros(n, dtype=float64)
    else:
        global_value = float(global_nats) * scale
        local_values = local_nats * scale

    return BackendResult(global_value, local_values, "rust")


def calculate_with_backend(estimator):
    """Return a native result, or ``None`` when Python should calculate."""
    selected_backend = resolve_backend()
    if selected_backend == "python":
        return None

    # Imports are local to keep the dependency direction out of estimator modules.
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator

    if type(estimator) is DiscreteEntropyEstimator:
        return _discrete_entropy_mle(estimator, selected_backend)

    if selected_backend == "rust":
        raise UnsupportedBackendOperationError(
            f"The Rust backend does not support {type(estimator).__name__}."
        )
    return None
