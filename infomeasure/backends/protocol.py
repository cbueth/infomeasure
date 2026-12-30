"""Shared Python-side lazy result / native preparation protocol.

This module is deliberately a thin reconciliation layer between Python's
stateful estimator API and direct, stateless native calculation entry points.
Python owns validation, warnings, base conversion, caching and fallback;
native code receives compact typed array/group descriptors and scalar
parameters and returns scalar/array results. No Rust-side mirror of Python
objects or state is required.

An adapter declares an operation with:

* a prepare callback: O(1) validation plus compact typed descriptors,
* a global-only invocation callback (required),
* an optional local invocation callback receiving the Python-decided scale and
  returning already-scaled locals plus the scaled global value,
* an optional ``scale`` override callback resolving the estimator's natural-log
  output scale for branches that ignore or change base semantics, such as
  Tsallis ``q != 1``.

``prepare`` returns ``NOT_APPLICABLE`` when the request is not applicable to
this operation (so another operation or Python may handle it) or a
``DescriptorRejection`` for an unsupported descriptor input. Descriptor
rejections are handled pre-call: explicit ``rust`` raises the clear unsupported
reason and ``auto`` emits any Python-owned fallback warning before using
Python. Hard rejections (unsupported numeric layouts for continuous inputs)
raise under both ``auto`` and explicit ``rust``.

The shared runner chooses the requested entry point, converts natural-log
results using Python's log-base convention, and wraps local computation in a
lazy loader so a later ``local_vals()`` call does not re-prepare inputs or
switch backends. Local entry points receive the Python-decided scale, write
already-scaled locals, and return the scaled global in one pass; protocol
never rescales or averages those locals in Python. Operations whose binding
computes directly in the requested logarithm base declare
``native_scales_global=True`` so the protocol leaves their global value
unscaled. The native natural-log global preserves Python's
``mean(natural locals) * scale`` operation order, with compensated summation
allowed to differ from NumPy's pairwise mean by a few ulp.
"""

from dataclasses import dataclass
from typing import Any, Callable, Literal

from numpy import ndarray

from ..utils.config import logger
from ..utils.exceptions import UnsupportedBackendOperationError
from . import common
from .common import (
    entropy_scale,
    scale_zero_base_scalar,
    unsupported,
)
from .descriptors import DescriptorRejection
from .models import (
    NOT_APPLICABLE,
    BackendResult,
    LocalResult,
    ResultRequest,
)
from .registry import register_adapter

__all__ = [
    "NativeNames",
    "NativeOperation",
    "PreparedOperation",
    "execute_prepared_operation",
    "handle_descriptor_rejection",
    "native_names",
    "prepare_native_operation",
    "register_operation",
    "validate_native_tuple",
]

OperationMode = Literal["global", "local", "global_then_unavailable"]


@dataclass(frozen=True)
class NativeNames:
    """Conventional capability and method names for one adapter family."""

    root: str
    method_prefix: str

    @property
    def global_capability(self) -> str:
        return f"{self.root}.global"

    @property
    def local_capability(self) -> str:
        return f"{self.root}.local"

    def method(self, suffix: str) -> str:
        return f"{self.method_prefix}_{suffix}"


def native_names(family: str, approach: str, *, method_family=None) -> NativeNames:
    method_family = method_family or family.replace(".", "_")
    return NativeNames(
        root=f"{family}.{approach}",
        method_prefix=f"{method_family}_{approach}",
    )


@dataclass(frozen=True)
class NativeOperation:
    """Declarative native adapter operation shared across estimator families."""

    estimator_type: type
    capability: str
    prepare: Callable[[Any], Any]
    invoke_global: Callable[[Any, Any, Any], float] | None
    invoke_local: Callable[[Any, Any, Any, float], LocalResult] | None = None
    global_capability: str | None = None
    local_capability: str | None = None
    predicate: Callable[[Any], bool] | None = None
    validate: Callable[[Any], str | None] | None = None
    local_unavailable_error: Callable[[], BaseException] | None = None
    native_scales_global: bool = False
    scale: Callable[[Any], float] | None = None

    @property
    def required_global_capability(self) -> str:
        return self.global_capability or self.capability

    @property
    def required_local_capability(self) -> str | None:
        if self.invoke_local is None:
            return None
        return self.local_capability or self.capability


@dataclass(frozen=True)
class PreparedOperation:
    """O(1) prepared operation ready for phase-2 native invocation."""

    operation: NativeOperation
    estimator: Any
    selected_backend: str
    request: ResultRequest
    native: Any
    prepared: Any
    scale: float
    mode: OperationMode
    local_capability_present: bool


def register_operation(operation: NativeOperation):
    """Register a request-aware operation; returns the adapter."""

    def adapter(estimator, selected_backend, request):
        return _run_operation(operation, estimator, selected_backend, request)

    adapter._native_operation = operation
    register_adapter(operation.estimator_type, adapter, operation.predicate)
    return adapter


def _scale_global(native_global, scale: float) -> float:
    value = float(native_global)
    if scale == 0.0:
        return scale_zero_base_scalar(value)
    return value * scale


def _validate_local_array(local_values):
    if not isinstance(local_values, ndarray) or local_values.ndim != 1:
        raise RuntimeError(
            "Native local values must be a one-dimensional array, got "
            f"{type(local_values)} with shape "
            f"{getattr(local_values, 'shape', None)}."
        )


def validate_native_tuple(result, size: int, entry_point: str, fields):
    """Validate a documented native diagnostic tuple return contract."""
    if not isinstance(result, tuple) or len(result) != size:
        raise RuntimeError(
            f"Native {entry_point} entry point must return ({', '.join(fields)})."
        )
    return result


def handle_descriptor_rejection(selected_backend: str, rejection: DescriptorRejection):
    """Apply the shared pre-call descriptor rejection policy.

    Hard rejections and explicit ``rust`` raise the unsupported reason; ``auto``
    emits the Python-owned fallback warning when present and returns ``None`` so
    the caller falls back to Python.
    """
    if rejection.hard or selected_backend == "rust":
        raise UnsupportedBackendOperationError(rejection.reason)
    if selected_backend == "auto" and rejection.warning:
        logger.warning(rejection.warning)
    return None


def _descriptor_rejection(selected_backend: str, rejection: DescriptorRejection):
    return handle_descriptor_rejection(selected_backend, rejection)


def _invoke_local(operation: NativeOperation, native, prepared, estimator, scale):
    local_result = operation.invoke_local(native, prepared, estimator, scale)
    if not isinstance(local_result, LocalResult):
        raise RuntimeError("Native local entry point must return a LocalResult object.")
    return local_result


def _finish_local_result(local_result: LocalResult, *, derive_global: bool):
    local_values = local_result.local_values
    _validate_local_array(local_values)
    if not derive_global:
        return None, local_values
    if local_result.global_value is None:
        raise RuntimeError(
            "Native local entry point must return the scaled global value."
        )
    return float(local_result.global_value), local_values


def _unavailable_result(operation: NativeOperation, global_value: float):
    return BackendResult(
        global_value,
        None,
        "rust",
        local_state="unavailable_estimator",
        local_unavailable_error=operation.local_unavailable_error,
    )


def prepare_native_operation(
    operation: NativeOperation,
    estimator,
    selected_backend: str,
    request: ResultRequest,
    *,
    defer_rejection: bool = False,
) -> PreparedOperation | DescriptorRejection | object | None:
    """Phase-1 validation, descriptor preparation and capability decision.

    Returns a :class:`PreparedOperation` ready for invocation, ``None`` for an
    automatic Python fallback, or ``NOT_APPLICABLE`` so the dispatcher may try
    another operation. No native calculation entry point is called here; hard
    errors and explicit-``rust`` rejections raise with the existing protocol
    precedence. When ``defer_rejection`` is true a descriptor rejection is
    returned to the caller instead of being handled immediately, allowing
    composite preparation to inspect every component for a hard rejection.
    """
    if operation.validate is not None:
        reason = operation.validate(estimator)
        if reason is not None:
            return unsupported(selected_backend, reason)

    native = common.load_native()
    if native is None:
        # Do not prepare here: validation above owns unsupported-input errors,
        # and the extension check happens before any descriptor preparation.
        if selected_backend == "rust":
            raise common.native_unavailable_error()
        return None
    capabilities = common.native_capabilities(native)

    has_local_entry = operation.required_local_capability is not None
    if request is ResultRequest.LOCAL:
        if has_local_entry:
            if operation.required_local_capability not in capabilities:
                # Missing local entry: not applicable before any native call starts.
                return NOT_APPLICABLE
            mode: OperationMode = "local"
        else:
            if operation.required_global_capability not in capabilities:
                return NOT_APPLICABLE
            # For estimators whose local values are mathematically undefined,
            # calculate the global value and then raise the declared
            # estimator-level error in Python.
            mode = "global_then_unavailable"
    else:
        if operation.required_global_capability not in capabilities:
            return NOT_APPLICABLE
        mode = "global"

    prepared = operation.prepare(estimator)
    if isinstance(prepared, DescriptorRejection):
        if defer_rejection:
            return prepared
        return _descriptor_rejection(selected_backend, prepared)
    if prepared is None or prepared is NOT_APPLICABLE:
        # Unsupported descriptor inputs are not applicable to this operation.
        return NOT_APPLICABLE

    # Python owns log-base validation and conversion. Operations may override
    # the estimator-level scaling rule when the branch ignores or changes base
    # semantics (for example Tsallis q != 1 always uses natural values). The
    # scale is resolved before the native call starts so invalid bases never
    # trigger a core call or fallback.
    if operation.scale is not None:
        scale = operation.scale(estimator)
    else:
        scale = entropy_scale(estimator.base)

    if mode != "local" and operation.invoke_global is None:
        return unsupported(
            selected_backend,
            f"Native operation {operation.capability!r} has no global entry point.",
        )

    return PreparedOperation(
        operation=operation,
        estimator=estimator,
        selected_backend=selected_backend,
        request=request,
        native=native,
        prepared=prepared,
        scale=scale,
        mode=mode,
        local_capability_present=(
            operation.required_local_capability is not None
            and operation.required_local_capability in capabilities
        ),
    )


def execute_prepared_operation(prepared: PreparedOperation) -> BackendResult:
    """Phase-2 invocation of a :class:`PreparedOperation` without fallback."""
    operation = prepared.operation
    native = prepared.native
    descriptor = prepared.prepared
    estimator = prepared.estimator
    scale = prepared.scale

    if prepared.mode == "local":
        local_result = _invoke_local(operation, native, descriptor, estimator, scale)
        global_value, local_values = _finish_local_result(
            local_result, derive_global=True
        )
        return BackendResult(
            global_value,
            local_values,
            "rust",
            local_state="lazy",
        )

    native_global = operation.invoke_global(native, descriptor, estimator)
    global_value = (
        float(native_global)
        if operation.native_scales_global
        else _scale_global(native_global, scale)
    )

    if prepared.mode == "global_then_unavailable" or operation.invoke_local is None:
        return _unavailable_result(operation, global_value)

    if not prepared.local_capability_present:
        return BackendResult(
            global_value,
            None,
            "rust",
            local_state="unavailable_backend",
        )

    def local_loader():
        local_result = _invoke_local(operation, native, descriptor, estimator, scale)
        local_global, local_values = _finish_local_result(
            local_result, derive_global=False
        )
        return LocalResult(local_values, local_global)

    return BackendResult(
        global_value,
        None,
        "rust",
        local_loader=local_loader,
        local_state="lazy",
    )


def _run_operation(
    operation: NativeOperation,
    estimator,
    selected_backend: str,
    request: ResultRequest,
):
    prepared = prepare_native_operation(operation, estimator, selected_backend, request)
    if prepared is NOT_APPLICABLE or prepared is None:
        return prepared
    return execute_prepared_operation(prepared)
