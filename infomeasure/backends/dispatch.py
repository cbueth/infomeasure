"""Select a calculation backend and dispatch to estimator adapters."""

from contextlib import contextmanager
from contextvars import ContextVar

from ..utils.config import Config
from ..utils.exceptions import UnsupportedBackendOperationError
from .common import native_unavailable_error
from .models import NATIVE_UNAVAILABLE, NOT_APPLICABLE, ResultRequest
from .registry import adapters_for, load_adapters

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


def calculate_with_backend(estimator, request: ResultRequest = ResultRequest.GLOBAL):
    """Return a native result, or ``None`` when Python should calculate.

    ``request`` is the internal caller intent.  Legacy adapters accept only
    ``(estimator, selected_backend)`` and are called exactly as before; adapters
    created through the lazy-result protocol accept the extra intent argument.
    """
    selected_backend = resolve_backend()
    if selected_backend == "python":
        return None

    load_adapters()
    native_unavailable = False
    for adapter in adapters_for(estimator):
        if getattr(adapter, "accepts_request", False):
            result = adapter(estimator, selected_backend, request)
        else:
            result = adapter(estimator, selected_backend)
        if result is NATIVE_UNAVAILABLE:
            native_unavailable = True
            continue
        if result is NOT_APPLICABLE:
            # A protocol-v2 adapter can defer to a legacy adapter registered
            # for the same estimator when the installed binding only exposes
            # the older API, lacks the requested mode, or cannot descriptorize
            # this input.
            continue
        return result

    if selected_backend == "rust":
        if native_unavailable:
            raise native_unavailable_error()
        raise UnsupportedBackendOperationError(
            f"The Rust backend does not support {type(estimator).__name__}."
        )
    return None
