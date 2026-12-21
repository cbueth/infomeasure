"""Select a calculation backend and dispatch to estimator adapters."""

from contextlib import contextmanager
from contextvars import ContextVar

from ..utils.config import Config
from ..utils.exceptions import UnsupportedBackendOperationError
from .models import BackendResult
from .registry import adapter_for, load_adapters

_VALID_BACKENDS = ("python", "rust", "auto")
_backend_override: ContextVar[str | None] = ContextVar(
    "infomeasure_backend", default=None
)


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


def calculate_with_backend(estimator):
    """Return a native result, or ``None`` when Python should calculate."""
    selected_backend = resolve_backend()
    if selected_backend == "python":
        return None

    load_adapters()
    adapter = adapter_for(estimator)
    if adapter is not None:
        return adapter(estimator, selected_backend)

    if selected_backend == "rust":
        raise UnsupportedBackendOperationError(
            f"The Rust backend does not support {type(estimator).__name__}."
        )
    return None
