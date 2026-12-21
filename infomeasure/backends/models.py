"""Backend result types and internal request/handle protocol.

The public :class:`BackendResult` keeps its original three fields so existing
adapters and callers continue to work unchanged.  The optional fields are used
by the lazy result protocol: an adapter can return a global-only result with a
``local_loader`` and a ``local_state`` describing how later local-value
requests must be handled.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Literal

from numpy import ndarray


class ResultRequest(Enum):
    """Internal calculation intent passed from the estimator to dispatch."""

    GLOBAL = "global"
    LOCAL = "local"


@dataclass(frozen=True)
class LocalResult:
    """Result returned by a lazy local-value loader or native local operation."""

    local_values: ndarray
    global_value: float | None = None


# Internal adapter outcomes.  ``NOT_APPLICABLE`` lets a request-aware adapter
# defer to the next adapter (typically the legacy implementation) before any
# native call starts.  ``NATIVE_UNAVAILABLE`` lets legacy adapters still run
# their own validation/fallback path while preserving the historical
# BackendUnavailableError if no legacy adapter can handle the request.
NOT_APPLICABLE = object()
NATIVE_UNAVAILABLE = object()

LocalState = Literal[
    "legacy",
    "loaded",
    "lazy",
    "unavailable_estimator",
    "unavailable_backend",
]


@dataclass(frozen=True)
class BackendResult:
    """A calculation result together with the backend that produced it."""

    global_value: float | None
    local_values: ndarray | None
    backend: str
    # The fields below are optional protocol metadata.  Their defaults keep
    # legacy adapters (which only supply the first three fields) untouched.
    local_loader: Callable[[], LocalResult] | None = None
    local_state: LocalState = "legacy"
    local_unavailable_error: Callable[[], BaseException] | None = None
