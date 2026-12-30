"""Adapters for native discrete cross-entropy operations."""

from dataclasses import dataclass
from io import UnsupportedOperation
from typing import Callable

from ..utils.exceptions import CROSS_ENTROPY_LOCAL_VALUES_ERROR
from .common import (
    raw_discrete_inputs,
    raw_input_count,
    warn_no_common_support,
)
from .models import NOT_APPLICABLE
from .native import method_resolver
from .preparation import PreparedVariable, prepare_variable
from .protocol import (
    NativeNames,
    NativeOperation,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .validation import (
    is_supported_base,
    observation_n_k_pairs,
    validate_bayes_parameters,
    validate_observations,
    validate_supported_base,
)

_BAYES_NUMERIC_REASON = (
    "Native Bayes cross-entropy requires a finite non-negative numeric alpha "
    "representable by the core."
)


def _cross_local_error():
    return UnsupportedOperation(CROSS_ENTROPY_LOCAL_VALUES_ERROR)


def _is_cross_entropy(estimator):
    """Whether the estimator request is cross-entropy, without materializing data."""
    count = raw_input_count(estimator)
    if count is not None:
        return count == 2
    return len(estimator.data) == 2


def _bayes_parameters(estimator):
    pairs = observation_n_k_pairs(estimator, 2) or [(0, 0), (0, 0)]
    return validate_bayes_parameters(
        estimator.alpha,
        estimator.K_param,
        measure="cross-entropy",
        k_pairs=pairs,
        numeric_as_float=False,
        numeric_reason=_BAYES_NUMERIC_REASON,
        count_first=False,
    )


def _validate_cross_entropy(estimator):
    """Return explicit unsupported reasons for cross-entropy inputs."""
    reason = validate_supported_base(estimator.base, measure="discrete cross-entropy")
    if reason is not None:
        return reason
    return validate_observations(
        estimator,
        expected_count=2,
        length_reason="Native discrete cross-entropy requires two data arrays.",
    )


def _validate_bayes_cross_entropy(estimator):
    params, reason = _bayes_parameters(estimator)
    if params is None:
        return reason
    return _validate_cross_entropy(estimator)


@dataclass(frozen=True)
class _PreparedCrossEntropy:
    p: PreparedVariable
    q: PreparedVariable


@dataclass(frozen=True)
class _PreparedBayesCrossEntropy(_PreparedCrossEntropy):
    alpha_kind: str
    alpha_value: float
    k_override: int | None


def _prepare_cross_descriptors(estimator):
    raw = raw_discrete_inputs(estimator)
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    if not is_supported_base(estimator.base):
        return NOT_APPLICABLE
    prepared_p = prepare_variable(raw[0])
    if not isinstance(prepared_p, PreparedVariable):
        return prepared_p
    prepared_q = prepare_variable(raw[1])
    if not isinstance(prepared_q, PreparedVariable):
        return prepared_q
    return _PreparedCrossEntropy(prepared_p, prepared_q)


def _prepare_bayes_cross_entropy(estimator):
    params, _ = _bayes_parameters(estimator)
    if params is None:
        return NOT_APPLICABLE
    prepared = _prepare_cross_descriptors(estimator)
    if not isinstance(prepared, _PreparedCrossEntropy):
        return prepared
    alpha_kind, alpha_value, k_override = params
    return _PreparedBayesCrossEntropy(
        prepared.p,
        prepared.q,
        alpha_kind,
        alpha_value,
        k_override,
    )


def _cross_entropy_global_invoker(method, *, with_bayes_args=False):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        args = (prepared.p.wire, prepared.q.wire)
        if with_bayes_args:
            args += (
                prepared.alpha_kind,
                prepared.alpha_value,
                prepared.k_override,
            )
        result = resolve(native)(*args)
        global_nats, common_support = validate_native_tuple(
            result, 2, method, ("global_nats", "common_support")
        )
        if not common_support:
            warn_no_common_support()
            return 0.0
        return global_nats

    return invoke


@dataclass(frozen=True)
class _CrossEntropySpec:
    estimator_type: type
    names: NativeNames
    prepare: Callable
    invoke_global: Callable
    validate: Callable | None = None


def register():
    """Register cross-entropy adapters for supported discrete estimators."""
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.miller_madow import MillerMadowEntropyEstimator

    def names(approach):
        return native_names(
            "cross_entropy.discrete",
            approach,
            method_family="discrete_cross_entropy",
        )

    mle_names = names("mle")
    mm_names = names("miller_madow")
    bayes_names = names("bayes")
    specs = (
        _CrossEntropySpec(
            DiscreteEntropyEstimator,
            mle_names,
            _prepare_cross_descriptors,
            _cross_entropy_global_invoker(mle_names.method("global")),
            validate=_validate_cross_entropy,
        ),
        _CrossEntropySpec(
            MillerMadowEntropyEstimator,
            mm_names,
            _prepare_cross_descriptors,
            _cross_entropy_global_invoker(mm_names.method("global")),
            validate=_validate_cross_entropy,
        ),
        _CrossEntropySpec(
            BayesEntropyEstimator,
            bayes_names,
            _prepare_bayes_cross_entropy,
            _cross_entropy_global_invoker(
                bayes_names.method("global"), with_bayes_args=True
            ),
            validate=_validate_bayes_cross_entropy,
        ),
    )
    for spec in specs:
        register_operation(
            NativeOperation(
                estimator_type=spec.estimator_type,
                capability=spec.names.root,
                prepare=spec.prepare,
                invoke_global=spec.invoke_global,
                global_capability=spec.names.global_capability,
                predicate=_is_cross_entropy,
                validate=spec.validate,
                local_unavailable_error=_cross_local_error,
            )
        )
