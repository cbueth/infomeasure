"""Backend result types."""

from dataclasses import dataclass

from numpy import ndarray


@dataclass(frozen=True)
class BackendResult:
    """A calculation result together with the backend that produced it."""

    global_value: float
    local_values: ndarray | None
    backend: str
