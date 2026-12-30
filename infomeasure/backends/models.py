"""Backend result types and internal request/handle protocol.

The public :class:`BackendResult` keeps its original three fields and carries
optional lazy-result metadata used by the shared native protocol: adapters can
return a global-only result with a ``local_loader`` and a ``local_state``
describing how later local-value requests must be handled.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Literal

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


# Internal adapter outcome. ``NOT_APPLICABLE`` means the registered native
# operation does not apply to this request (missing capability, unsupported
# parameters or descriptor), so the dispatcher may try another operation or let
# Python calculate the result. No native call has started when it is returned.
NOT_APPLICABLE = object()

LocalState = Literal[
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
    # Optional protocol metadata for lazy/unavailable local-value handling.
    local_loader: Callable[[], LocalResult] | None = None
    local_state: LocalState = "lazy"
    local_unavailable_error: Callable[[], BaseException] | None = None
