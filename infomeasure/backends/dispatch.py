"""Select a calculation backend and dispatch to estimator adapters."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from numpy import ndarray

from ..utils.config import Config
from ..utils.exceptions import UnsupportedBackendOperationError

_VALID_BACKENDS = ("python", "rust", "auto")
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


def calculate_with_backend(estimator):
    """Return a native result, or ``None`` when Python should calculate."""
    selected_backend = resolve_backend()
    if selected_backend == "python":
        return None

    # Imported lazily to keep estimator modules out of the backend import cycle.
    from .discrete import adapter_for

    adapter = adapter_for(estimator)
    if adapter is not None:
        return adapter(estimator, selected_backend)

    if selected_backend == "rust":
        raise UnsupportedBackendOperationError(
            f"The Rust backend does not support {type(estimator).__name__}."
        )
    return None
