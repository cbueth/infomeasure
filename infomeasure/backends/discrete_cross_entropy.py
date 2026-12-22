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
from .protocol import (
    NativeArray,
    NativeNames,
    NativeOperation,
    native_arrays,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .validation import (
    USIZE_MAX,
    bayes_alpha_kind,
    count_override,
    is_supported_base,
    numeric_alpha_value,
)


def _cross_local_error():
    return UnsupportedOperation(CROSS_ENTROPY_LOCAL_VALUES_ERROR)


def _is_cross_entropy(estimator):
    """Whether the estimator request is cross-entropy, without materializing data."""
    count = raw_input_count(estimator)
    if count is not None:
        return count == 2
    return len(estimator.data) == 2


def _bayes_cross_parameters(alpha, k_param, n_k_pairs):
    """Validate shared Bayes cross-entropy args; return (params, reason)."""
    alpha_kind, alpha_raw = bayes_alpha_kind(
        alpha, numeric_as_float=False, case_mismatch_error=True
    )
    k_override = count_override(k_param, max_value=USIZE_MAX)
    if k_override is NotImplemented:
        return None, "Native Bayes cross-entropy requires a non-negative integer K."
    if alpha_kind == "value":
        effective_pairs = [
            (n, k_override if k_override is not None else k) for n, k in n_k_pairs
        ]
        alpha_value = numeric_alpha_value(alpha_raw, effective_pairs)
        if alpha_value is NotImplemented:
            return (
                None,
                "Native Bayes cross-entropy requires a finite non-negative numeric "
                "alpha representable by the core.",
            )
    else:
        alpha_value = alpha_raw
    if k_override == 0 and alpha_kind in ("sch-grass", "min-max"):
        return (
            None,
            "Native Bayes cross-entropy requires a positive K for adaptive alpha.",
        )
    return (alpha_kind, alpha_value, k_override), None


def _cross_n_k_pairs(estimator):
    """Return ``(n, k)`` bounds without materializing raw observations."""
    raw = raw_discrete_inputs(estimator)
    if raw is None:
        discrete = getattr(estimator, "_discrete_data", None)
        if discrete and len(discrete) == 2:
            return [(int(item.N), int(item.K)) for item in discrete]
        return None
    if len(raw) != 2:
        return None
    try:
        p_n, q_n = (len(values) for values in raw)
    except TypeError:
        return None
    max_n = max(p_n, q_n)
    return [(p_n, max_n), (q_n, max_n)]


def _validate_cross_entropy(estimator):
    """Return explicit unsupported reasons for cross-entropy inputs."""
    if not is_supported_base(estimator.base):
        return "Native discrete cross-entropy requires a positive base other than 1."
    raw = raw_discrete_inputs(estimator)
    if raw is None:
        return (
            "Native discrete estimator requires observations, not counts or "
            "probabilities."
        )
    if len(raw) != 2:
        return "Native discrete cross-entropy requires two data arrays."
    return None


def _validate_bayes_cross_entropy(estimator):
    pairs = _cross_n_k_pairs(estimator) or [(0, 0), (0, 0)]
    params, reason = _bayes_cross_parameters(estimator.alpha, estimator.K_param, pairs)
    if params is None:
        return reason
    return _validate_cross_entropy(estimator)


@dataclass(frozen=True)
class _PreparedCrossEntropy:
    p: NativeArray
    q: NativeArray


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
    descriptors = native_arrays(raw)
    if descriptors is None:
        return NOT_APPLICABLE
    return _PreparedCrossEntropy(*descriptors)


def _prepare_bayes_cross_entropy(estimator):
    pairs = _cross_n_k_pairs(estimator) or [(0, 0), (0, 0)]
    params, _ = _bayes_cross_parameters(estimator.alpha, estimator.K_param, pairs)
    if params is None:
        return NOT_APPLICABLE
    prepared = _prepare_cross_descriptors(estimator)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
    alpha_kind, alpha_value, k_override = params
    return _PreparedBayesCrossEntropy(
        prepared.p, prepared.q, alpha_kind, alpha_value, k_override
    )


def _cross_entropy_global_invoker(method, *, with_bayes_args=False):
    def invoke(native, prepared, estimator):
        args = (
            prepared.p.address,
            prepared.p.length,
            prepared.p.dtype,
            prepared.q.address,
            prepared.q.length,
            prepared.q.dtype,
        )
        if with_bayes_args:
            args += (
                prepared.alpha_kind,
                prepared.alpha_value,
                prepared.k_override,
            )
        result = getattr(native, method)(*args)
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
