"""Backend selection and adapter boundaries for estimators."""

from .dispatch import BackendResult, backend, calculate_with_backend, resolve_backend

__all__ = ["BackendResult", "backend", "calculate_with_backend", "resolve_backend"]
