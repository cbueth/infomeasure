"""Adapters for native discrete entropy estimators."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

from numpy import empty, float64

from ..utils.exceptions import TheoreticalInconsistencyError
from .common import (
    raw_discrete_inputs,
    raw_input_count,
    validate_space_stats,
    warn_ansb_space,
    warn_cwj_stats,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .preparation import PreparedVariable, prepare_variable
from .protocol import (
    NativeOperation,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .validation import (
    observation_n_bound,
    validate_ansb_parameters,
    validate_bayes_parameters,
    validate_observations,
)

_BAYES_NUMERIC_REASON = (
    "Native Bayes entropy requires a finite non-negative numeric alpha."
)
_BAYES_OVERFLOW_REASON = "Native Bayes entropy alpha would overflow in f64."


def _is_single_entropy(estimator):
    """Whether the estimator is a single-array (non-cross) entropy request."""
    count = raw_input_count(estimator)
    if count is not None:
        return count == 1
    return len(estimator.data) == 1


def _bayes_parameters(estimator):
    n_bound = observation_n_bound(estimator, 1)
    return validate_bayes_parameters(
        estimator.alpha,
        estimator.K_param,
        measure="entropy",
        n_bound=n_bound,
        numeric_as_float=True,
        numeric_reason=_BAYES_NUMERIC_REASON,
        overflow_reason=_BAYES_OVERFLOW_REASON,
    )


def _ansb_parameters(estimator):
    return validate_ansb_parameters(
        estimator.k_given, estimator.undersampled, measure="entropy"
    )


def _validate_entropy(estimator):
    return validate_observations(estimator)


def _validate_bayes_entropy(estimator):
    _, reason = _bayes_parameters(estimator)
    if reason is not None:
        return reason
    return validate_observations(estimator)


def _validate_ansb_entropy(estimator):
    _, reason = _ansb_parameters(estimator)
    if reason is not None:
        return reason
    return validate_observations(estimator)


@dataclass(frozen=True)
class _PreparedEntropy:
    variable: PreparedVariable

    @property
    def wire(self):
        return self.variable.wire

    @property
    def length(self) -> int:
        return self.variable.length


@dataclass(frozen=True)
class _PreparedBayesEntropy(_PreparedEntropy):
    alpha_kind: str
    alpha_value: float
    k_override: int | None


@dataclass(frozen=True)
class _PreparedAnsbEntropy(_PreparedEntropy):
    k_override: int | None
    threshold: float


def _prepare_entropy_buffer(estimator):
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` means Python handles it."""
    raw = raw_discrete_inputs(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    prepared = prepare_variable(raw[0])
    if not isinstance(prepared, PreparedVariable):
        return prepared
    return _PreparedEntropy(prepared)


def _prepare_bayes_entropy(estimator):
    params, _ = _bayes_parameters(estimator)
    if params is None:
        return NOT_APPLICABLE
    prepared = _prepare_entropy_buffer(estimator)
    if not isinstance(prepared, _PreparedEntropy):
        return prepared
    alpha_kind, alpha_value, k_override = params
    return _PreparedBayesEntropy(prepared.variable, alpha_kind, alpha_value, k_override)


def _prepare_ansb_entropy(estimator):
    params, _ = _ansb_parameters(estimator)
    if params is None:
        return NOT_APPLICABLE
    prepared = _prepare_entropy_buffer(estimator)
    if not isinstance(prepared, _PreparedEntropy):
        return prepared
    k_override, threshold = params
    return _PreparedAnsbEntropy(prepared.variable, k_override, threshold)


def _global_invoker(method):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        return resolve(native)(prepared.wire)

    return invoke


def _local_invoker(method):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.length, dtype=float64)
        global_scaled = resolve(native)(
            prepared.wire,
            int(local_scaled.ctypes.data),
            scale,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


_BAYES_GLOBAL = method_resolver("discrete_entropy_bayes_global")
_ANSB_GLOBAL = method_resolver("discrete_entropy_ansb_global")
_CWJ_GLOBAL = method_resolver("discrete_entropy_chao_wang_jost_global")


def _bayes_entropy_global(native, prepared, estimator):
    return _BAYES_GLOBAL(native)(
        prepared.wire,
        prepared.alpha_kind,
        prepared.alpha_value,
        prepared.k_override,
    )


def _ansb_entropy_global(native, prepared, estimator):
    """Run ANSB with Python-owned k_override/undefined guards.

    Native contract: ``discrete_entropy_ansb_global(wire, k_override)`` returns
    ``(global_nats, (n, k, f1, f2))`` and is safe for ``N == K`` (no
    coincidences), returning a non-finite value. Python applies the k_override,
    warns and returns NaN for undefined cases without silently changing
    results. When the override is known, undefined cases are rejected before
    invoking native.
    """

    def invoke(k_override):
        result = _ANSB_GLOBAL(native)(prepared.wire, k_override)
        global_nats, stats = validate_native_tuple(
            result, 2, "ANSB entropy", ("global_nats", "stats")
        )
        validate_space_stats(stats, "ANSB entropy")
        return global_nats, stats

    if prepared.k_override is None:
        global_nats, stats = invoke(None)
        n = stats[0]
        k_effective = stats[1]
        if warn_ansb_space(n, k_effective, prepared.threshold):
            return float("nan")
        if n - k_effective < 0:
            return float("nan")
        return global_nats

    n = prepared.length
    if warn_ansb_space(n, prepared.k_override, prepared.threshold):
        return float("nan")
    if n - prepared.k_override < 0:
        return float("nan")
    global_nats, _ = invoke(prepared.k_override)
    return global_nats


def _chao_wang_jost_entropy_global(native, prepared, estimator):
    """Run CWJ with Rust warning-metadata contract.

    Native contract returns ``(global_nats, (n, k, f1, f2))``; Python owns the
    warning text.
    """
    result = _CWJ_GLOBAL(native)(prepared.wire)
    global_nats, stats = validate_native_tuple(
        result, 2, "Chao-Wang-Jost entropy", ("global_nats", "stats")
    )
    warn_cwj_stats(stats)
    return global_nats


@dataclass(frozen=True)
class _EntropySpec:
    estimator_type: type
    approach: str
    with_local: bool = False
    prepare: Callable = _prepare_entropy_buffer
    invoke_global: Callable | None = None
    local_unavailable_error: Callable[[], BaseException] | None = None
    validate: Callable | None = _validate_entropy


def _build_entropy_specs():
    from ..estimators.entropy.ansb import (
        AnsbEntropyEstimator,
        LOCAL_VALUES_ERROR as ANSB_LOCAL_VALUES_ERROR,
    )
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.bonachela import (
        BonachelaEntropyEstimator,
        LOCAL_VALUES_ERROR as BONACHELA_LOCAL_VALUES_ERROR,
    )
    from ..estimators.entropy.chao_shen import ChaoShenEntropyEstimator
    from ..estimators.entropy.chao_wang_jost import (
        ChaoWangJostEntropyEstimator,
        LOCAL_VALUES_ERROR as CHAO_WANG_JOST_LOCAL_VALUES_ERROR,
    )
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.grassberger import GrassbergerEntropyEstimator
    from ..estimators.entropy.miller_madow import MillerMadowEntropyEstimator
    from ..estimators.entropy.shrink import ShrinkEntropyEstimator
    from ..estimators.entropy.zhang import ZhangEntropyEstimator

    def local_error(message):
        return partial(TheoreticalInconsistencyError, message)

    return (
        _EntropySpec(DiscreteEntropyEstimator, "mle", with_local=True),
        _EntropySpec(MillerMadowEntropyEstimator, "miller_madow", with_local=True),
        _EntropySpec(ShrinkEntropyEstimator, "shrink", with_local=True),
        _EntropySpec(GrassbergerEntropyEstimator, "grassberger", with_local=True),
        _EntropySpec(ZhangEntropyEstimator, "zhang", with_local=True),
        _EntropySpec(
            BonachelaEntropyEstimator,
            "bonachela",
            local_unavailable_error=local_error(BONACHELA_LOCAL_VALUES_ERROR),
        ),
        _EntropySpec(ChaoShenEntropyEstimator, "chao_shen"),
        _EntropySpec(
            ChaoWangJostEntropyEstimator,
            "chao_wang_jost",
            invoke_global=_chao_wang_jost_entropy_global,
            local_unavailable_error=local_error(CHAO_WANG_JOST_LOCAL_VALUES_ERROR),
        ),
        _EntropySpec(
            BayesEntropyEstimator,
            "bayes",
            prepare=_prepare_bayes_entropy,
            invoke_global=_bayes_entropy_global,
            validate=_validate_bayes_entropy,
        ),
        _EntropySpec(
            AnsbEntropyEstimator,
            "ansb",
            prepare=_prepare_ansb_entropy,
            invoke_global=_ansb_entropy_global,
            local_unavailable_error=local_error(ANSB_LOCAL_VALUES_ERROR),
            validate=_validate_ansb_entropy,
        ),
    )


def _entropy_names(approach: str):
    return native_names("entropy.discrete", approach, method_family="discrete_entropy")


def register():
    """Register adapters for discrete entropy estimator classes."""
    for spec in _build_entropy_specs():
        names = _entropy_names(spec.approach)
        invoke_global = spec.invoke_global or _global_invoker(names.method("global"))
        invoke_local = (
            _local_invoker(names.method("local")) if spec.with_local else None
        )
        register_operation(
            NativeOperation(
                estimator_type=spec.estimator_type,
                capability=names.root,
                prepare=spec.prepare,
                invoke_global=invoke_global,
                invoke_local=invoke_local,
                global_capability=names.global_capability,
                local_capability=names.local_capability if spec.with_local else None,
                predicate=_is_single_entropy,
                validate=spec.validate,
                local_unavailable_error=spec.local_unavailable_error,
                scaled_locals=True,
            )
        )
