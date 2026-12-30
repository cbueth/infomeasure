"""Adapters for native ordinal entropy and cross-entropy operations.

Ordinal patterns are computed by the Rust binding from typed continuous
descriptors. Python keeps O(1) validation, base/scale policy, warning ownership,
lazy local orchestration and pre-call fallback decisions for inputs the core
cannot represent safely (non-numeric labels and embedding dimensions above the
u64 Lehmer limit). Non-finite float inputs are rejected by the Rust binding with
a clear error; use the Python backend for those inputs.
"""

from dataclasses import dataclass
from io import UnsupportedOperation

from numpy import empty, float64, integer, issubdtype, log, ndarray

from ..utils.exceptions import CROSS_ENTROPY_LOCAL_VALUES_ERROR
from .common import warn_no_common_support
from .descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .protocol import (
    NativeNames,
    NativeOperation,
    register_operation,
    validate_native_tuple,
)
from .validation import validate_supported_base

_DATA_TYPE_MESSAGE = (
    "The data must be a 1D array or tuple of 1D arrays. "
    "Ordinal patterns can only be computed from 1D arrays."
)
_CROSS_TUPLE_MESSAGE = (
    "Cross-entropy only accepts 1D data, no joint data. "
    "This is to have a clear definition for the support set."
)
_TOO_LARGE_MESSAGE = "The embedding_dim and step_size are too large for the given data."
_NEGATIVE_DIMENSIONS_MESSAGE = "negative dimensions are not allowed"
_ZERO_ITERATION_MESSAGE = "Cannot apply_along_axis when any iteration dimensions are 0"
_ORDER_LIMIT_REASON = (
    "Native ordinal entropy supports embedding_dim <= 20 because permutation "
    "Lehmer codes must fit in uint64."
)
_ORDER_LIMIT_WARNING = (
    "Native ordinal entropy supports embedding_dim <= 20; using the Python "
    "backend instead."
)
_ORDER_ONE_SIMPLE_LOCAL_ERROR = "'int' object is not iterable"
_JOINT_LOCAL_ERROR = "'numpy.int64' object is not iterable"
_LOG_NATURAL = 0
_LOG2 = 1
_LOG10 = 2
_LOG_GENERAL = 3
_ENTROPY_NAMES = NativeNames("entropy.ordinal", "ordinal_entropy")
_CROSS_NAMES = NativeNames("cross_entropy.ordinal", "ordinal_cross_entropy")


@dataclass(frozen=True, slots=True)
class _PreparedOrdinalEntropy:
    group: NativeGroup
    n: int
    order: int
    step_size: int
    stable: bool
    local_length: int
    joint: bool = False

    @property
    def wire(self):
        return self.group.wire

    @property
    def rows(self) -> int:
        return self.group.rows


@dataclass(frozen=True, slots=True)
class _PreparedOrdinalCross:
    p: NativeGroup
    q: NativeGroup
    order: int
    step_size: int
    stable: bool

    @property
    def p_wire(self):
        return self.p.wire

    @property
    def q_wire(self):
        return self.q.wire


def _raw_data(estimator):
    getter = getattr(estimator, "_native_raw_inputs", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "data", None)


def _input_count(estimator):
    raw = _raw_data(estimator)
    return None if raw is None else len(raw)


def _is_entropy(estimator):
    return _input_count(estimator) == 1


def _is_cross_entropy(estimator):
    return _input_count(estimator) == 2


def _validate_ordinal_entropy(estimator):
    return validate_supported_base(estimator.base, measure="ordinal entropy")


def _validate_ordinal_cross_entropy(estimator):
    return validate_supported_base(estimator.base, measure="ordinal cross-entropy")


def _ordinal_parameters(estimator):
    order = estimator.embedding_dim
    if not issubdtype(type(order), integer) or order < 0:
        raise ValueError("The embedding_dim must be a non-negative integer.")
    step_size = estimator.step_size
    if not issubdtype(type(step_size), integer) or step_size < 1:
        raise ValueError("The step_size must be a positive integer.")
    if order == 0:
        raise ValueError("The embedding_dim must be a positive integer.")
    return int(order), int(step_size), bool(estimator.stable)


def _validate_entropy_data(value) -> tuple[bool, int]:
    """Validate 1D structure and return ``(is_joint, length)``."""
    if isinstance(value, tuple):
        if not value or any(
            not isinstance(marginal, ndarray) or marginal.ndim != 1
            for marginal in value
        ):
            raise TypeError(_DATA_TYPE_MESSAGE)
        lengths = [int(marginal.shape[0]) for marginal in value]
        if any(length != lengths[0] for length in lengths[1:]):
            raise ValueError(
                "All elements of a joint random variable must have the same length."
            )
        return True, lengths[0]
    if not isinstance(value, ndarray) or value.ndim != 1:
        raise TypeError(_DATA_TYPE_MESSAGE)
    return False, int(value.shape[0])


def _validate_cross_data(p, q) -> tuple[int, int]:
    for value in (p, q):
        if isinstance(value, tuple):
            raise ValueError(_CROSS_TUPLE_MESSAGE)
        if not isinstance(value, ndarray) or value.ndim != 1:
            raise TypeError(_DATA_TYPE_MESSAGE)
    return int(p.shape[0]), int(q.shape[0])


def _policy_rejection(order: int) -> DescriptorRejection | None:
    if order > 20:
        return DescriptorRejection(_ORDER_LIMIT_REASON, _ORDER_LIMIT_WARNING)
    return None


def _prepare_ordinal_entropy(estimator):
    """O(1) descriptor preparation for ordinal entropy and joint entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    order, step_size, stable = _ordinal_parameters(estimator)
    value = raw[0]
    is_joint, n = _validate_entropy_data(value)
    span = (order - 1) * step_size
    if n <= span:
        raise ValueError(_TOO_LARGE_MESSAGE)
    descriptor = continuous_variable_descriptor(value)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    rejection = _policy_rejection(order)
    if rejection is not None:
        return rejection
    return _PreparedOrdinalEntropy(
        descriptor,
        n,
        order,
        step_size,
        stable,
        n - span,
        is_joint,
    )


def _prepare_ordinal_cross_entropy(estimator):
    """O(1) descriptor preparation for ordinal cross-entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    p, q = raw
    p_length, q_length = _validate_cross_data(p, q)
    order, step_size, stable = _ordinal_parameters(estimator)
    span = (order - 1) * step_size
    if p_length <= span:
        raise ValueError(_TOO_LARGE_MESSAGE)
    if q_length <= span:
        message = (
            _NEGATIVE_DIMENSIONS_MESSAGE if q_length < span else _ZERO_ITERATION_MESSAGE
        )
        raise ValueError(message)
    p_descriptor = continuous_variable_descriptor(p)
    q_descriptor = continuous_variable_descriptor(q)
    descriptors = (p_descriptor, q_descriptor)
    for descriptor in descriptors:
        if isinstance(descriptor, DescriptorRejection) and descriptor.hard:
            return descriptor
    for descriptor in descriptors:
        if isinstance(descriptor, DescriptorRejection):
            return descriptor
    rejection = _policy_rejection(order)
    if rejection is not None:
        return rejection
    return _PreparedOrdinalCross(p_descriptor, q_descriptor, order, step_size, stable)


def _log_semantics(base) -> tuple[int, float]:
    """Map Python's ordinal ``_log_base`` convention to native log arguments."""
    if base == 2:
        return _LOG2, 0.0
    if base == "e":
        return _LOG_NATURAL, 0.0
    if base == 10:
        return _LOG10, 0.0
    return _LOG_GENERAL, float(log(base))


def _optional_log_arguments(estimator) -> tuple:
    log_kind, log_base = _log_semantics(estimator.base)
    if log_kind == _LOG_NATURAL:
        return ()
    return (log_kind, log_base)


def _entropy_global_invoker():
    resolve = method_resolver(_ENTROPY_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.wire,
            prepared.order,
            prepared.step_size,
            prepared.stable,
            *_optional_log_arguments(estimator),
        )

    return invoke


def _entropy_local_invoker():
    resolve = method_resolver(_ENTROPY_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        if prepared.joint:
            raise TypeError(_JOINT_LOCAL_ERROR)
        if prepared.order == 1:
            raise TypeError(_ORDER_ONE_SIMPLE_LOCAL_ERROR)
        local_scaled = empty(prepared.local_length, dtype=float64)
        global_scaled = resolve(native)(
            prepared.wire,
            prepared.order,
            prepared.step_size,
            prepared.stable,
            int(local_scaled.ctypes.data),
            scale,
            *_optional_log_arguments(estimator),
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _cross_global_invoker():
    resolve = method_resolver(_CROSS_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        result = resolve(native)(
            prepared.p_wire,
            prepared.q_wire,
            prepared.order,
            prepared.step_size,
            prepared.stable,
            *_optional_log_arguments(estimator),
        )
        global_value, common_support = validate_native_tuple(
            result,
            2,
            "ordinal cross-entropy",
            ("global_value", "common_support"),
        )
        if not common_support:
            warn_no_common_support()
            return 0.0
        return global_value

    return invoke


def _cross_local_error():
    return UnsupportedOperation(CROSS_ENTROPY_LOCAL_VALUES_ERROR)


def register():
    """Register ordinal entropy and cross-entropy native operations."""
    from ..estimators.entropy.ordinal import OrdinalEntropyEstimator

    register_operation(
        NativeOperation(
            estimator_type=OrdinalEntropyEstimator,
            capability=_CROSS_NAMES.root,
            prepare=_prepare_ordinal_cross_entropy,
            invoke_global=_cross_global_invoker(),
            global_capability=_CROSS_NAMES.global_capability,
            predicate=_is_cross_entropy,
            validate=_validate_ordinal_cross_entropy,
            local_unavailable_error=_cross_local_error,
            native_scales_global=True,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=OrdinalEntropyEstimator,
            capability=_ENTROPY_NAMES.root,
            prepare=_prepare_ordinal_entropy,
            invoke_global=_entropy_global_invoker(),
            invoke_local=_entropy_local_invoker(),
            global_capability=_ENTROPY_NAMES.global_capability,
            local_capability=_ENTROPY_NAMES.local_capability,
            predicate=_is_entropy,
            validate=_validate_ordinal_entropy,
            native_scales_global=True,
        )
    )
