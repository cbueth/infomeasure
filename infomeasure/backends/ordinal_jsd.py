"""Native preparation and execution for ordinal Jensen-Shannon divergence.

Ordinal JSD is a single native operation per composite call. Python prepares
one continuous descriptor per estimator from O(1) metadata, validates shared
ordinal parameters and base support, and invokes one operation that symbolizes
all series with canonical pattern keys and passes the resulting probability
maps to the core JSD implementation. Descriptor inspection is metadata-only
and all-or-nothing so a later rejection falls back the whole composite to
Python before any native call starts.

Parameter decisions are O(1) metadata gates. Native symbolization supports
orders up to 16 with either ``stable`` value because NumPy's default argsort
tie order matches stable ordering for windows up to 16 elements. Orders 17
through 20 are native only with ``stable=True`` and no single-window series.
Longer orders and tie-sensitive single-window cases with at least 17 elements
soft fall back under ``auto`` and raise under explicit ``rust``. Python owns
all warnings, scaling from nats and runtime error propagation.
"""

from dataclasses import dataclass
from typing import Any

from . import common
from .common import entropy_scale, scale_zero_base_scalar, unsupported
from .descriptors import DescriptorRejection
from .dispatch import _validate_backend, resolve_backend
from .native import method_resolver, native_capabilities
from .ordinal_entropy import (
    _TOO_LARGE_MESSAGE,
    _ordinal_parameters,
    _raw_data,
    _validate_entropy_data,
)
from .preparation import PreparedVariable, prepare_continuous_variable
from .protocol import handle_descriptor_rejection
from .validation import validate_supported_base

_METHOD = "ordinal_jsd_global"
_CAPABILITY = "jsd.ordinal.global"
_MEASURE = "ordinal Jensen-Shannon divergence"
_SINGLE_INPUT_REASON = (
    "Native ordinal Jensen-Shannon divergence requires single-input 1D "
    "ordinal entropy estimators."
)
_ORDER_LIMIT_REASON = (
    "Native ordinal Jensen-Shannon divergence supports embedding_dim <= 20 "
    "because permutation Lehmer codes must fit in uint64."
)
_ORDER_LIMIT_WARNING = (
    "Native ordinal Jensen-Shannon divergence supports embedding_dim <= 20, "
    "using the Python backend instead."
)
_STABILITY_LIMIT_REASON = (
    "Native ordinal Jensen-Shannon divergence supports embedding_dim 17..20 "
    "only with stable=True because NumPy's default argsort tie order is not "
    "reproduced."
)
_STABILITY_LIMIT_WARNING = (
    "Native ordinal Jensen-Shannon divergence supports embedding_dim 17..20 "
    "only with stable=True, using the Python backend instead."
)
_SINGLE_WINDOW_LIMIT_REASON = (
    "Native ordinal Jensen-Shannon divergence does not support single-window "
    "symbolization with 17 or more elements because NumPy's default argsort "
    "tie order is not reproduced."
)
_SINGLE_WINDOW_LIMIT_WARNING = (
    "Native ordinal Jensen-Shannon divergence does not support single-window "
    "symbolization with 17 or more elements, using the Python backend instead."
)


@dataclass(frozen=True, slots=True)
class PreparedOrdinalJSD:
    """O(1) prepared ordinal JSD ready for one native invocation."""

    method: str
    variables: tuple[PreparedVariable, ...]
    native: Any
    scale: float
    order: int
    step_size: int
    stable: bool

    @property
    def wires(self) -> tuple[Any, ...]:
        """Return descriptor wires while retaining their owner arrays."""
        return tuple(variable.wire for variable in self.variables)

    def execute(self) -> float:
        """Invoke the prepared native entry point once and scale from nats."""
        value = float(
            method_resolver(self.method)(self.native)(
                self.wires,
                self.order,
                self.step_size,
                self.stable,
            )
        )
        if self.scale == 0.0:
            return scale_zero_base_scalar(value)
        return value * self.scale


def _policy_rejection(
    order: int,
    step_size: int,
    stable: bool,
    length: int,
) -> DescriptorRejection | None:
    if order > 20:
        return DescriptorRejection(_ORDER_LIMIT_REASON, _ORDER_LIMIT_WARNING)
    if order > 16 and not stable:
        return DescriptorRejection(_STABILITY_LIMIT_REASON, _STABILITY_LIMIT_WARNING)
    if order > 1:
        span = (order - 1) * step_size
        if length == span + 1 and length >= 17:
            return DescriptorRejection(
                _SINGLE_WINDOW_LIMIT_REASON,
                _SINGLE_WINDOW_LIMIT_WARNING,
            )
    return None


def prepare_ordinal_jsd(
    estimators,
    *,
    selected_backend: str | None = None,
) -> PreparedOrdinalJSD | None:
    """Validate and prepare one native ordinal JSD call without invoking it.

    Returns ``None`` when Python must run the whole composite (explicit
    ``python``, auto fallback, or a soft policy or descriptor rejection).
    Explicit ``rust`` unsupported errors raise before any native call starts.
    """
    selected = (
        resolve_backend()
        if selected_backend is None
        else _validate_backend(selected_backend)
    )
    if selected == "python":
        return None

    estimators = tuple(estimators)
    if not estimators:
        raise ValueError("Jensen-Shannon divergence requires at least one dataset.")
    from ..estimators.entropy.ordinal import OrdinalEntropyEstimator

    if any(type(estimator) is not OrdinalEntropyEstimator for estimator in estimators):
        raise TypeError(
            "Native ordinal Jensen-Shannon divergence requires "
            "OrdinalEntropyEstimator instances."
        )

    parameters = None
    raw_values = []
    lengths = []
    for estimator in estimators:
        current = _ordinal_parameters(estimator)
        if parameters is None:
            parameters = current
        elif current != parameters:
            raise TypeError(
                "Native ordinal Jensen-Shannon divergence requires homogeneous "
                "ordinal estimator parameters."
            )
        raw = _raw_data(estimator)
        if raw is None or len(raw) != 1:
            return unsupported(selected, _SINGLE_INPUT_REASON)
        value = raw[0]
        is_joint, length = _validate_entropy_data(value)
        if is_joint:
            return unsupported(selected, _SINGLE_INPUT_REASON)
        order, step_size, _ = parameters
        if length <= (order - 1) * step_size:
            raise ValueError(_TOO_LARGE_MESSAGE)
        raw_values.append(value)
        lengths.append(length)

    order, step_size, stable = parameters
    base_reason = validate_supported_base(estimators[0].base, measure=_MEASURE)
    if base_reason is not None:
        return unsupported(selected, base_reason)

    native = common.load_native()
    if native is None:
        if selected == "rust":
            raise common.native_unavailable_error()
        return None
    if _CAPABILITY not in native_capabilities(native):
        if selected == "rust":
            from ..utils.exceptions import UnsupportedBackendOperationError

            raise UnsupportedBackendOperationError(
                "The Rust backend does not support ordinal Jensen-Shannon "
                f"divergence ({_CAPABILITY})."
            )
        return None

    prepared = []
    issues = []
    for value, length in zip(raw_values, lengths):
        descriptor = prepare_continuous_variable(value)
        if isinstance(descriptor, DescriptorRejection):
            issues.append(descriptor)
        else:
            prepared.append(descriptor)
        policy = _policy_rejection(order, step_size, stable, length)
        if policy is not None:
            issues.append(policy)
    if issues:
        hard = next((issue for issue in issues if issue.hard), None)
        handle_descriptor_rejection(selected, hard or issues[0])
        return None

    return PreparedOrdinalJSD(
        method=_METHOD,
        variables=tuple(prepared),
        native=native,
        scale=entropy_scale(estimators[0].base),
        order=order,
        step_size=step_size,
        stable=stable,
    )
