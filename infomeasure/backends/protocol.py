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
* an optional local invocation callback receiving the Python-decided scale.

``prepare`` returns ``NOT_APPLICABLE`` when the request is not applicable to
this adapter (so another adapter / Python fallback may handle it) or a
``DescriptorRejection`` for an unsupported descriptor input. Descriptor
rejections are handled pre-call: explicit ``rust`` raises the clear unsupported
reason and ``auto`` emits any Python-owned fallback warning before using
Python.

The shared runner chooses the requested entry point, converts natural-log
results using Python's log-base convention, and wraps local computation in a
lazy loader so a later ``local_vals()`` call does not re-prepare inputs or
switch backends. Operations opting into native local scaling pass the
Python-decided scale to the binding, which writes already-scaled locals and
returns the scaled global in one pass; protocol never rescales or averages
those locals in Python. The native global preserves Python's
``mean(natural locals) * scale`` operation order, with compensated summation
allowed to differ from NumPy's pairwise mean by a few ulp.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

from numpy import mean, ndarray

from ..utils.config import logger
from ..utils.exceptions import UnsupportedBackendOperationError
from . import common
from .common import (
    entropy_scale,
    scale_zero_base_scalar,
    scale_zero_base_values,
    unsupported,
)
from .descriptors import DescriptorRejection
from .models import (
    NATIVE_UNAVAILABLE,
    NOT_APPLICABLE,
    BackendResult,
    LocalResult,
    ResultRequest,
)
from .registry import register_adapter

__all__ = [
    "NativeNames",
    "NativeOperation",
    "native_names",
    "register_operation",
    "validate_native_tuple",
]


@dataclass(frozen=True)
class NativeArray:
    """Flat pointer/length/dtype descriptor used by the MI/CMI adapter.

    The shared discrete foundation uses the typed descriptors in
    :mod:`infomeasure.backends.descriptors`.
    """

    address: int
    length: int
    dtype: str
    itemsize: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    owner: Any = field(default=None, repr=False, compare=False)


def _legacy_native_array(array):
    if not isinstance(array, ndarray):
        return None
    if array.ndim != 1 or len(array) == 0:
        return None
    if not array.flags.c_contiguous:
        return None
    dtype = array.dtype
    if dtype.kind not in "biu" or not dtype.isnative:
        return None
    if dtype.kind == "b":
        if dtype.itemsize != 1:
            return None
    elif dtype.itemsize not in (1, 2, 4, 8):
        return None
    address = int(array.ctypes.data)
    if address == 0 or address % dtype.alignment:
        return None
    return NativeArray(
        address=address,
        length=int(array.shape[0]),
        dtype=array.dtype.str,
        itemsize=int(array.dtype.itemsize),
        shape=tuple(array.shape),
        strides=tuple(array.strides),
        owner=array,
    )


def native_arrays(arrays):
    """Flat descriptors for MI/CMI adapter arrays."""
    descriptors = []
    for array in arrays:
        descriptor = _legacy_native_array(array)
        if descriptor is None:
            return None
        descriptors.append(descriptor)
    return tuple(descriptors)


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
    # True when invoke_local passes ``scale`` to the binding and receives
    # already-scaled locals plus the scaled global. False applies Python
    # scaling. With derive_global=False a local loader returns ``None`` as its
    # global value.
    scaled_locals: bool = False

    @property
    def required_global_capability(self) -> str:
        return self.global_capability or self.capability

    @property
    def required_local_capability(self) -> str | None:
        if self.invoke_local is None:
            return None
        return self.local_capability or self.capability


def register_operation(operation: NativeOperation):
    """Register a protocol-v2 operation; returns the request-aware adapter."""

    def adapter(estimator, selected_backend, request):
        return _run_operation(operation, estimator, selected_backend, request)

    adapter.accepts_request = True
    adapter.operation = operation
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


def _scale_local(
    local_nats: ndarray,
    native_global,
    scale: float,
    *,
    derive_global: bool = True,
):
    _validate_local_array(local_nats)
    if scale == 0.0:
        local_values = scale_zero_base_values(local_nats)
        if native_global is not None:
            global_value = scale_zero_base_scalar(native_global)
        elif derive_global:
            global_value = float(mean(local_values))
        else:
            global_value = None
        return global_value, local_values
    local_values = local_nats * scale
    if native_global is not None:
        global_value = float(native_global) * scale
    elif derive_global:
        # Local-first requests derive the global value from the same locals
        # instead of invoking the global entry point again.
        global_value = float(mean(local_nats)) * scale
    else:
        global_value = None
    return global_value, local_values


def validate_native_tuple(result, size: int, entry_point: str, fields):
    """Validate a documented native diagnostic tuple return contract."""
    if not isinstance(result, tuple) or len(result) != size:
        raise RuntimeError(
            f"Native {entry_point} entry point must return ({', '.join(fields)})."
        )
    return result


def _descriptor_rejection(selected_backend: str, rejection: DescriptorRejection):
    if selected_backend == "rust":
        raise UnsupportedBackendOperationError(rejection.reason)
    if selected_backend == "auto" and rejection.warning:
        logger.warning(rejection.warning)
    return None


def _invoke_local(operation: NativeOperation, native, prepared, estimator, scale=1.0):
    if operation.scaled_locals:
        local_result = operation.invoke_local(native, prepared, estimator, scale)
    else:
        local_result = operation.invoke_local(native, prepared, estimator)
    if not isinstance(local_result, LocalResult):
        raise RuntimeError("Native local entry point must return a LocalResult object.")
    return local_result


def _finish_local_result(
    operation: NativeOperation,
    local_result: LocalResult,
    scale: float,
    *,
    derive_global: bool,
):
    local_values = local_result.local_values
    if operation.scaled_locals:
        _validate_local_array(local_values)
        if not derive_global:
            return None, local_values
        if local_result.global_value is None:
            raise RuntimeError(
                "Native scaled-local entry point must return the scaled global value."
            )
        return float(local_result.global_value), local_values
    return _scale_local(
        local_values,
        local_result.global_value,
        scale,
        derive_global=derive_global,
    )


def _unavailable_result(operation: NativeOperation, global_value: float):
    return BackendResult(
        global_value,
        None,
        "rust",
        local_state="unavailable_estimator",
        local_unavailable_error=operation.local_unavailable_error,
    )


def _run_operation(
    operation: NativeOperation,
    estimator,
    selected_backend: str,
    request: ResultRequest,
):
    if operation.validate is not None:
        reason = operation.validate(estimator)
        if reason is not None:
            return unsupported(selected_backend, reason)

    native = common.load_native()
    if native is None:
        # Do not prepare here: let registered adapters preserve their exact
        # missing-extension / unsupported-input ordering.
        return NATIVE_UNAVAILABLE
    capabilities = common.native_capabilities(native)

    has_local_entry = operation.required_local_capability is not None
    if request is ResultRequest.LOCAL:
        if has_local_entry:
            if operation.required_local_capability not in capabilities:
                # Missing local entry: defer before any native call starts.
                return NOT_APPLICABLE
            mode = "local"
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
        return _descriptor_rejection(selected_backend, prepared)
    if prepared is None or prepared is NOT_APPLICABLE:
        # Unsupported descriptor inputs defer to remaining registered adapters.
        return NOT_APPLICABLE

    # Python owns log-base validation and conversion; validate before the
    # native call starts so invalid bases never trigger a core call/fallback.
    scale = entropy_scale(estimator.base)

    if mode == "local":
        local_result = _invoke_local(operation, native, prepared, estimator, scale)
        global_value, local_values = _finish_local_result(
            operation, local_result, scale, derive_global=True
        )
        return BackendResult(global_value, local_values, "rust")

    if operation.invoke_global is None:
        return unsupported(
            selected_backend,
            f"Native operation {operation.capability!r} has no global entry point.",
        )
    native_global = operation.invoke_global(native, prepared, estimator)
    global_value = _scale_global(native_global, scale)

    if mode == "global_then_unavailable" or operation.invoke_local is None:
        return _unavailable_result(operation, global_value)

    if operation.required_local_capability not in capabilities:
        return BackendResult(
            global_value,
            None,
            "rust",
            local_state="unavailable_backend",
        )

    def local_loader():
        local_result = _invoke_local(operation, native, prepared, estimator, scale)
        local_global, local_values = _finish_local_result(
            operation, local_result, scale, derive_global=False
        )
        return LocalResult(local_values, local_global)

    return BackendResult(
        global_value,
        None,
        "rust",
        local_loader=local_loader,
        local_state="lazy",
    )
