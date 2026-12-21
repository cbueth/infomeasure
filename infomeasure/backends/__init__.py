"""Backend selection and adapter boundaries for estimators."""

from .dispatch import backend, calculate_with_backend, resolve_backend
from .models import BackendResult

__all__ = ["BackendResult", "backend", "calculate_with_backend", "resolve_backend"]
