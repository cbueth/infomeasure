"""Native preparation and execution for discrete Jensen-Shannon divergence.

JSD over discrete distributions is a single native operation per composite
measure call: Python prepares one descriptor per distribution, validates the
shared base and any Bayes parameters, checks one capability and invokes one
operation that computes every distribution's support and the mixture in Rust.
Preparation is metadata-only and all-or-nothing so a later descriptor rejection
falls back the whole composite to Python before any native call starts.
"""

from dataclasses import dataclass
from typing import Any

from . import common
from .common import (
    entropy_scale,
    raw_discrete_inputs,
    scale_zero_base_scalar,
    unsupported,
)
from .descriptors import DescriptorRejection
from .dispatch import _validate_backend, resolve_backend
from .native import method_resolver, native_capabilities
from .preparation import PreparedVariable, prepare_variable
from .protocol import handle_descriptor_rejection
from .validation import validate_bayes_parameters, validate_supported_base

_MEASURE = "discrete Jensen-Shannon divergence"
_BAYES_MEASURE = "Jensen-Shannon divergence"
_BAYES_NUMERIC_REASON = (
    "Native Bayes Jensen-Shannon divergence requires a finite non-negative "
    "numeric alpha."
)
_BAYES_OVERFLOW_REASON = (
    "Native Bayes Jensen-Shannon divergence alpha would overflow in f64."
)
_OBSERVATIONS_REASON = (
    "Native discrete Jensen-Shannon divergence requires observations, not "
    "counts or probabilities."
)


@dataclass(frozen=True, slots=True)
class _OperationSpec:
    estimator_type: type
    capability: str
    method: str
    bayes: bool = False


@dataclass(frozen=True, slots=True)
class PreparedDiscreteJSD:
    """O(1) prepared discrete JSD ready for one native invocation."""

    method: str
    variables: tuple[PreparedVariable, ...]
    native: Any
    scale: float
    alpha_kind: str | None = None
    alpha_value: float = 0.0
    k_override: int | None = None

    @property
    def wires(self) -> tuple[Any, ...]:
        """Return descriptor wires while retaining their owner arrays."""
        return tuple(variable.wire for variable in self.variables)

    def execute(self) -> float:
        """Invoke the prepared native entry point once and scale from nats."""
        wires = self.wires
        args = (wires,)
        if self.alpha_kind is not None:
            args = (
                wires,
                self.alpha_kind,
                self.alpha_value,
                self.k_override,
            )
        value = float(method_resolver(self.method)(self.native)(*args))
        if self.scale == 0.0:
            return scale_zero_base_scalar(value)
        return value * self.scale


def _operation_specs():
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.shrink import ShrinkEntropyEstimator

    return (
        _OperationSpec(
            DiscreteEntropyEstimator,
            "jsd.discrete.mle.global",
            "discrete_jsd_mle_global",
        ),
        _OperationSpec(
            BayesEntropyEstimator,
            "jsd.discrete.bayes.global",
            "discrete_jsd_bayes_global",
            bayes=True,
        ),
        _OperationSpec(
            ShrinkEntropyEstimator,
            "jsd.discrete.shrink.global",
            "discrete_jsd_shrink_global",
        ),
    )


def _operation_spec(estimator) -> _OperationSpec | None:
    estimator_type = type(estimator)
    for spec in _operation_specs():
        if spec.estimator_type is estimator_type:
            return spec
    return None


def _raw_value(estimator):
    raw = raw_discrete_inputs(estimator)
    if raw is None or len(raw) != 1:
        return None
    return raw[0]


def _value_rows(value) -> int:
    if isinstance(value, tuple):
        return len(value[0]) if value else 0
    try:
        return len(value)
    except TypeError:
        return 0


def _observation_n_bound(estimators) -> int:
    lengths = []
    for estimator in estimators:
        value = _raw_value(estimator)
        if value is not None:
            lengths.append(_value_rows(value))
    return max(lengths) if lengths else 0


def _bayes_parameters(estimators):
    estimator = estimators[0]
    try:
        return validate_bayes_parameters(
            estimator.alpha,
            getattr(estimator, "K_param", None),
            measure=_BAYES_MEASURE,
            n_bound=_observation_n_bound(estimators),
            numeric_as_float=True,
            numeric_reason=_BAYES_NUMERIC_REASON,
            overflow_reason=_BAYES_OVERFLOW_REASON,
        )
    except OverflowError:
        return None, (
            "Native Bayes Jensen-Shannon divergence cannot represent this alpha in f64."
        )


def _prepare_descriptors(values):
    prepared = []
    rejections = []
    for value in values:
        outcome = prepare_variable(value)
        if isinstance(outcome, DescriptorRejection):
            rejections.append(outcome)
        else:
            prepared.append(outcome)
    if rejections:
        hard = [rejection for rejection in rejections if rejection.hard]
        return None, hard[0] if hard else rejections[0]
    return tuple(prepared), None


def prepare_discrete_jsd(
    estimators,
    *,
    selected_backend: str | None = None,
) -> PreparedDiscreteJSD | None:
    """Validate and prepare one native discrete JSD call without invoking it.

    Returns ``None`` when Python must run the whole composite (explicit
    ``python``, auto fallback, or a soft descriptor rejection). Explicit
    ``rust`` unsupported errors raise before any native call starts.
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
    spec = _operation_spec(estimators[0])
    if spec is None or any(
        type(estimator) is not spec.estimator_type for estimator in estimators
    ):
        raise TypeError(
            "Native discrete Jensen-Shannon divergence requires homogeneous "
            "MLE, Bayes or shrinkage entropy estimators."
        )

    base_reason = validate_supported_base(estimators[0].base, measure=_MEASURE)
    if base_reason is not None:
        return unsupported(selected, base_reason)

    alpha_kind = None
    alpha_value = 0.0
    k_override = None
    if spec.bayes:
        params, reason = _bayes_parameters(estimators)
        if params is None:
            return unsupported(selected, reason)
        alpha_kind, alpha_value, k_override = params

    raw_values = [_raw_value(estimator) for estimator in estimators]
    if any(value is None for value in raw_values):
        return unsupported(selected, _OBSERVATIONS_REASON)

    native = common.load_native()
    if native is None:
        if selected == "rust":
            raise common.native_unavailable_error()
        return None
    if spec.capability not in native_capabilities(native):
        if selected == "rust":
            from ..utils.exceptions import UnsupportedBackendOperationError

            raise UnsupportedBackendOperationError(
                "The Rust backend does not support discrete Jensen-Shannon "
                f"divergence ({spec.capability})."
            )
        return None

    prepared_variables, rejection = _prepare_descriptors(raw_values)
    if rejection is not None:
        handle_descriptor_rejection(selected, rejection)
        return None

    return PreparedDiscreteJSD(
        method=spec.method,
        variables=prepared_variables,
        native=native,
        scale=entropy_scale(estimators[0].base),
        alpha_kind=alpha_kind,
        alpha_value=alpha_value,
        k_override=k_override,
    )
