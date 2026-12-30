"""Two-phase native preparation/execution for all-or-nothing composites.

Composite free functions (KLD/JSD) are Python orchestrations over component
entropy/cross-entry estimators. They must decide backend eligibility before any
component calls native code: preparing every component first prevents mixed
native/Python partial execution and avoids hidden fallback once native work has
started.

Phase 1 resolves the backend policy and prepared operation for each requested
component estimator using the same validation/descriptor precedence as
:func:`infomeasure.backends.dispatch.calculate_with_backend`. Any unavailable,
unsupported or fallback component makes the whole composite ineligible under
``auto`` (returning ``None`` so the caller runs its Python reference path) and
raises the existing appropriate error under explicit ``rust``. Phase 2 executes
only the already-prepared native operations and never falls back; native runtime
errors propagate unchanged.
"""

from dataclasses import dataclass
from itertools import chain
from typing import Any, Iterable

from ..utils.exceptions import UnsupportedBackendOperationError
from .descriptors import DescriptorRejection
from .dispatch import _validate_backend, resolve_backend
from .models import BackendResult, NOT_APPLICABLE, ResultRequest
from .protocol import (
    PreparedOperation,
    execute_prepared_operation,
    handle_descriptor_rejection,
    prepare_native_operation,
)
from .registry import load_adapters, operations_for

__all__ = [
    "NativeComponent",
    "PreparedNativeComposite",
    "execute_native_composite",
    "prepare_native_composite",
    "run_native_composite",
]


@dataclass(frozen=True)
class NativeComponent:
    """One estimator request participating in a native composite."""

    estimator: Any
    request: ResultRequest = ResultRequest.GLOBAL


@dataclass(frozen=True)
class PreparedNativeComposite:
    """Phase-1 result for an all-or-nothing native composite."""

    components: tuple[PreparedOperation, ...]

    def __len__(self) -> int:
        return len(self.components)

    def execute(self) -> tuple[BackendResult, ...]:
        """Execute every prepared component in order."""
        return execute_native_composite(self)


def _prepare_component(
    component: NativeComponent,
    selected_backend: str,
    *,
    defer_rejection: bool = False,
) -> PreparedOperation | DescriptorRejection | None:
    estimator = component.estimator
    for operation in operations_for(estimator):
        if operation is None:
            break
        outcome = prepare_native_operation(
            operation,
            estimator,
            selected_backend,
            component.request,
            defer_rejection=defer_rejection,
        )
        if outcome is NOT_APPLICABLE:
            continue
        if defer_rejection and isinstance(outcome, DescriptorRejection):
            return outcome
        if outcome is None:
            return None
        return outcome

    if selected_backend == "rust":
        raise UnsupportedBackendOperationError(
            f"The Rust backend does not support {type(estimator).__name__}."
        )
    return None


def _resolve_deferred_rejections(selected_backend: str, rejections) -> None:
    if not rejections:
        return
    hard = next((rejection for rejection in rejections if rejection.hard), None)
    handle_descriptor_rejection(selected_backend, hard or rejections[0])


def prepare_native_composite(
    components: Iterable[NativeComponent],
    *,
    selected_backend: str | None = None,
    defer_descriptor_rejections: bool = False,
) -> PreparedNativeComposite | None:
    """Prepare all components without invoking any native calculation.

    Returns ``None`` when the whole composite must use the Python path under
    ``auto``/``python``; raises for explicit ``rust`` failures with the protocol
    error precedence. When ``defer_descriptor_rejections`` is true every
    component is inspected before policy handling so a hard descriptor
    rejection cannot be masked by an earlier soft rejection, while soft
    fallbacks still emit at most one Python-owned warning.
    """
    selected = (
        resolve_backend()
        if selected_backend is None
        else _validate_backend(selected_backend)
    )
    if selected == "python":
        return None
    iterator = iter(components)
    try:
        first = next(iterator)
    except StopIteration:
        return None
    _validate_component(first)

    load_adapters()
    prepared = []
    rejections = []
    for component in chain((first,), iterator):
        _validate_component(component)
        try:
            outcome = _prepare_component(
                component,
                selected,
                defer_rejection=defer_descriptor_rejections,
            )
        except Exception:
            if defer_descriptor_rejections and rejections:
                _resolve_deferred_rejections(selected, rejections)
                return None
            raise
        if defer_descriptor_rejections and isinstance(outcome, DescriptorRejection):
            rejections.append(outcome)
            continue
        if outcome is None:
            _resolve_deferred_rejections(selected, rejections)
            return None
        prepared.append(outcome)
    if rejections:
        _resolve_deferred_rejections(selected, rejections)
        return None
    return PreparedNativeComposite(tuple(prepared))


def _validate_component(component) -> None:
    if not isinstance(component, NativeComponent):
        raise TypeError(
            "Composite components must be NativeComponent instances, got "
            f"{type(component).__name__}."
        )


def execute_native_composite(
    prepared: PreparedNativeComposite,
) -> tuple[BackendResult, ...]:
    """Execute all phase-1 prepared components in order, without fallback."""
    if not isinstance(prepared, PreparedNativeComposite):
        raise TypeError(
            f"Expected a PreparedNativeComposite, got {type(prepared).__name__}."
        )
    return tuple(execute_prepared_operation(item) for item in prepared.components)


def run_native_composite(
    components: Iterable[NativeComponent],
    *,
    selected_backend: str | None = None,
) -> tuple[BackendResult, ...] | None:
    """Prepare all components, then execute only if every component is eligible."""
    prepared = prepare_native_composite(components, selected_backend=selected_backend)
    if prepared is None:
        return None
    return execute_native_composite(prepared)
