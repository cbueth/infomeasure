"""Backend selection and dispatch for estimators."""

from .dispatch import backend, calculate_with_backend, resolve_backend
from .models import BackendResult, LocalResult, ResultRequest

__all__ = [
    "BackendResult",
    "LocalResult",
    "ResultRequest",
    "backend",
    "calculate_with_backend",
    "resolve_backend",
]
