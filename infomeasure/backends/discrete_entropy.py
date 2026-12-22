"""Adapters for native discrete entropy estimators."""

from dataclasses import dataclass
from functools import partial
from math import isfinite, isinf
from typing import Callable

from numpy import empty, float64

from ..utils.exceptions import TheoreticalInconsistencyError
from .common import (
    raw_discrete_inputs,
    raw_input_count,
    warn_ansb_space,
    warn_cwj_group,
)
from .models import NOT_APPLICABLE, LocalResult
from .protocol import (
    NativeArray,
    NativeOperation,
    native_array,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .validation import (
    INT64_MAX,
    USIZE_MAX,
    bayes_alpha_kind,
    count_override,
)


def _is_single_entropy(estimator):
    """Whether the estimator is a single-array (non-cross) entropy request."""
    count = raw_input_count(estimator)
    if count is not None:
        return count == 1
    return len(estimator.data) == 1


def _validate_entropy_observations(estimator):
    """Return an explicit unsupported reason for counts-only inputs."""
    if raw_discrete_inputs(estimator) is None:
        return (
            "Native discrete estimator requires observations, not counts or "
            "probabilities."
        )
    return None


def _bayes_entropy_parameters(alpha, k_param, n_bound):
    """Validate entropy Bayes parameters; return ``((params), reason)``."""
    k_override = count_override(k_param, max_value=USIZE_MAX)
    if k_override is NotImplemented:
        return None, "Native Bayes entropy requires a non-negative integer K."
    alpha_kind, alpha_value = bayes_alpha_kind(alpha, case_mismatch_error=True)
    if alpha_kind == "value":
        if isinstance(alpha, int) and (alpha < 0 or alpha > INT64_MAX - n_bound):
            return (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            )
        if not isfinite(alpha_value) or alpha_value < 0:
            return (
                None,
                "Native Bayes entropy requires a finite non-negative numeric alpha.",
            )
        k_bound = max(n_bound, k_override or 0, 1)
        if isinf(alpha_value * k_bound) or isinf(alpha_value + n_bound):
            return None, "Native Bayes entropy alpha would overflow in f64."
    if k_override == 0 and alpha_kind in ("sch-grass", "min-max"):
        return None, "Native Bayes entropy requires a positive K for adaptive alpha."
    return (alpha_kind, alpha_value, k_override), None


def _ansb_entropy_parameters(estimator):
    """Validate ANSB entropy parameters; return ``((params), reason)``."""
    k_override = count_override(estimator.k_given, max_value=USIZE_MAX)
    threshold = estimator.undersampled
    if (
        k_override is NotImplemented
        or k_override == 0
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
    ):
        return (
            None,
            "Native ANSB entropy requires a positive integer K and numeric "
            "undersampled threshold.",
        )
    return (k_override, threshold), None


def _entropy_n_bound(estimator):
    """Return the observation length bound without materializing raw inputs."""
    raw = raw_discrete_inputs(estimator)
    if raw is None:
        discrete = getattr(estimator, "_discrete_data", None)
        if discrete and len(discrete) == 1:
            return int(discrete[0].N)
        return 0
    if len(raw) != 1:
        return 0
    try:
        return len(raw[0])
    except TypeError:
        return 0


def _validate_bayes_entropy(estimator):
    _, reason = _bayes_entropy_parameters(
        estimator.alpha, estimator.K_param, _entropy_n_bound(estimator)
    )
    if reason is not None:
        return reason
    return _validate_entropy_observations(estimator)


def _validate_ansb_entropy(estimator):
    _, reason = _ansb_entropy_parameters(estimator)
    if reason is not None:
        return reason
    return _validate_entropy_observations(estimator)


@dataclass(frozen=True)
class _PreparedEntropy:
    buffer: NativeArray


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
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` defers to Python."""
    raw = raw_discrete_inputs(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    values = raw[0]
    if isinstance(values, tuple) or getattr(values, "ndim", None) != 1:
        return NOT_APPLICABLE
    descriptor = native_array(values)
    if descriptor is None:
        return NOT_APPLICABLE
    return _PreparedEntropy(descriptor)


def _prepare_bayes_entropy(estimator):
    params, _ = _bayes_entropy_parameters(
        estimator.alpha, estimator.K_param, _entropy_n_bound(estimator)
    )
    if params is None:
        return NOT_APPLICABLE
    prepared = _prepare_entropy_buffer(estimator)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
    alpha_kind, alpha_value, k_override = params
    return _PreparedBayesEntropy(prepared.buffer, alpha_kind, alpha_value, k_override)


def _prepare_ansb_entropy(estimator):
    params, _ = _ansb_entropy_parameters(estimator)
    if params is None:
        return NOT_APPLICABLE
    prepared = _prepare_entropy_buffer(estimator)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
    k_override, threshold = params
    return _PreparedAnsbEntropy(prepared.buffer, k_override, threshold)


def _global_invoker(method):
    def invoke(native, prepared, estimator):
        buffer = prepared.buffer
        return getattr(native, method)(buffer.address, buffer.length, buffer.dtype)

    return invoke


def _local_invoker(method):
    def invoke(native, prepared, estimator):
        buffer = prepared.buffer
        local_nats = empty(buffer.length, dtype=float64)
        global_nats = getattr(native, method)(
            buffer.address,
            int(local_nats.ctypes.data),
            buffer.length,
            buffer.dtype,
        )
        return LocalResult(local_nats, global_nats)

    return invoke


def _bayes_entropy_global(native, prepared, estimator):
    buffer = prepared.buffer
    return native.discrete_entropy_bayes_global(
        buffer.address,
        buffer.length,
        buffer.dtype,
        prepared.alpha_kind,
        prepared.alpha_value,
        prepared.k_override,
    )


def _ansb_entropy_global(native, prepared, estimator):
    """Run ANSB with Python-owned k_override/undefined guards.

    Native descriptor contract: ``discrete_entropy_ansb_global(address, n,
    dtype, k_override)`` returns ``(global_nats, n_unique)`` and is safe for
    ``N == K`` (no coincidences), returning a non-finite value. Python applies
    the k_override, warns and returns NaN for undefined cases without silently
    changing results. When the override is known, undefined cases are rejected
    before invoking native.
    """
    buffer = prepared.buffer

    def invoke(k_override):
        result = native.discrete_entropy_ansb_global(
            buffer.address, buffer.length, buffer.dtype, k_override
        )
        return validate_native_tuple(
            result, 2, "ANSB entropy", ("global_nats", "n_unique")
        )

    k_effective = prepared.k_override
    global_nats = None
    if k_effective is None:
        global_nats, k_effective = invoke(None)
    if warn_ansb_space(buffer.length, k_effective, prepared.threshold):
        return float("nan")
    if buffer.length - k_effective < 0:
        return float("nan")
    if global_nats is None:
        global_nats, _ = invoke(k_effective)
    return global_nats


def _chao_wang_jost_entropy_global(native, prepared, estimator):
    """Run CWJ with native warning metadata contract.

    Native descriptor contract: returns a 3-tuple
    ``(global_nats, n_singletons, n_doubletons)``; Python owns warning text.
    """
    buffer = prepared.buffer
    result = native.discrete_entropy_chao_wang_jost_global(
        buffer.address, buffer.length, buffer.dtype
    )
    global_nats, f1, f2 = validate_native_tuple(
        result,
        3,
        "Chao-Wang-Jost entropy",
        ("global_nats", "n_singletons", "n_doubletons"),
    )
    warn_cwj_group(f1, f2)
    return global_nats


@dataclass(frozen=True)
class _EntropySpec:
    estimator_type: type
    approach: str
    with_local: bool = False
    prepare: Callable = _prepare_entropy_buffer
    invoke_global: Callable | None = None
    local_unavailable_error: Callable[[], BaseException] | None = None
    validate: Callable | None = _validate_entropy_observations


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
            )
        )
