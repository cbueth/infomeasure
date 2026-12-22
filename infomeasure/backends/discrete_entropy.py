"""Adapters for native discrete entropy estimators."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

from numpy import empty, float64
from numpy import sum as np_sum

from ..utils.exceptions import TheoreticalInconsistencyError
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    raw_discrete_inputs,
    raw_input_count,
    unsupported,
    warn_ansb_space,
    warn_cwj_group,
)
from .models import NOT_APPLICABLE, BackendResult, LocalResult
from .protocol import (
    NativeArray,
    NativeOperation,
    native_array,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .registry import register_adapter
from .validation import bayes_alpha_kind, count_override


def _prepare_entropy(estimator, selected_backend: str):
    if len(estimator.data) != 1:
        return unsupported(
            selected_backend,
            "Native discrete entropy does not support cross-entropy.",
        )

    codes = factorize_discrete(estimator.data[0].data, selected_backend)
    if codes is None:
        return None
    return codes, len(codes)


def _with_locals(estimator, selected_backend, capability, method):
    prepared = _prepare_entropy(estimator, selected_backend)
    if prepared is None:
        return None
    codes, n = prepared
    native = native_for(selected_backend, capability)
    if native is None:
        return None

    local_nats = empty(n, dtype=float64)
    global_nats = getattr(native, method)(codes.ctypes.data, local_nats.ctypes.data, n)
    return convert_result(global_nats, local_nats, estimator.base)


def _global_only(estimator, selected_backend, capability, invoke):
    prepared = _prepare_entropy(estimator, selected_backend)
    if prepared is None:
        return None
    codes, n = prepared
    native = native_for(selected_backend, capability)
    if native is None:
        return None

    global_nats = invoke(native, codes.ctypes.data, n)
    return convert_result(global_nats, None, estimator.base)


def _bayes(estimator, selected_backend):
    k_override = count_override(estimator.K_param)
    if k_override is NotImplemented:
        return unsupported(
            selected_backend, "Native Bayes entropy requires a non-negative integer K."
        )
    alpha_kind, alpha_value = bayes_alpha_kind(estimator.alpha)
    return _global_only(
        estimator,
        selected_backend,
        "entropy.discrete.bayes",
        lambda native, data_ptr, n: native.discrete_entropy_bayes(
            data_ptr, n, alpha_kind, alpha_value, k_override
        ),
    )


def _ansb(estimator, selected_backend):
    k_override = count_override(estimator.k_given)
    threshold = estimator.undersampled
    if (
        k_override is NotImplemented
        or k_override == 0
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
    ):
        return unsupported(
            selected_backend,
            "Native ANSB entropy requires a positive integer K and numeric undersampled threshold.",
        )
    prepared = _prepare_entropy(estimator, selected_backend)
    if prepared is None:
        return None
    codes, n = prepared
    native = native_for(selected_backend, "entropy.discrete.ansb")
    if native is None:
        return None

    discrete = estimator.data[0]
    k_effective = discrete.K if k_override is None else k_override
    undefined = warn_ansb_space(discrete.N, k_effective, threshold)
    if undefined or discrete.N - k_effective < 0:
        return BackendResult(float("nan"), None, "rust")

    global_nats = native.discrete_entropy_ansb(
        codes.ctypes.data, n, k_override, float("inf")
    )
    return convert_result(global_nats, None, estimator.base)


def _chao_wang_jost(estimator, selected_backend):
    prepared = _prepare_entropy(estimator, selected_backend)
    if prepared is None:
        return None
    codes, n = prepared
    native = native_for(selected_backend, "entropy.discrete.chao_wang_jost")
    if native is None:
        return None

    counts = estimator.data[0].counts
    warn_cwj_group(np_sum(counts == 1), np_sum(counts == 2))
    global_nats = native.discrete_entropy_chao_wang_jost(codes.ctypes.data, n)
    return convert_result(global_nats, None, estimator.base)


def _local_adapter(capability, method):
    def run(estimator, selected_backend):
        return _with_locals(estimator, selected_backend, capability, method)

    return run


def _global_adapter(capability, method):
    def run(estimator, selected_backend):
        return _global_only(
            estimator,
            selected_backend,
            capability,
            lambda native, data_ptr, n: getattr(native, method)(data_ptr, n),
        )

    return run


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


def _is_single_entropy(estimator):
    """Whether the estimator is a single-array (non-cross) entropy request."""
    count = raw_input_count(estimator)
    if count is not None:
        return count == 1
    return len(estimator.data) == 1


def _validate_mle_entropy(estimator):
    """Return an explicit unsupported reason for counts-only MLE inputs."""
    if raw_discrete_inputs(estimator) is None:
        return (
            "Native discrete estimator requires observations, not counts or "
            "probabilities."
        )
    return None


def _prepare_entropy_buffer(estimator):
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` defers to legacy."""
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
    k_override = count_override(estimator.K_param)
    if k_override is NotImplemented:
        return NOT_APPLICABLE
    alpha_kind, alpha_value = bayes_alpha_kind(estimator.alpha)
    prepared = _prepare_entropy_buffer(estimator)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
    return _PreparedBayesEntropy(prepared.buffer, alpha_kind, alpha_value, k_override)


def _prepare_ansb_entropy(estimator):
    k_override = count_override(estimator.k_given)
    threshold = estimator.undersampled
    if (
        k_override is NotImplemented
        or k_override == 0
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
    ):
        return NOT_APPLICABLE
    prepared = _prepare_entropy_buffer(estimator)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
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
    dtype, k_override)`` returns a 2-tuple ``(global_nats, n_unique)`` and must
    be safe for ``N == K`` (no coincidences), returning a non-finite value
    rather than dividing by zero.  Python applies the k_override, warns and
    returns NaN for undefined cases without silently changing results.  When
    the override is known, undefined cases are rejected before invoking native.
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
    legacy_adapter: Callable | None = None
    validate: Callable | None = None
    # Whether this approach also registers a legacy native adapter.
    legacy: bool = True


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
        _EntropySpec(
            DiscreteEntropyEstimator,
            "mle",
            with_local=True,
            validate=_validate_mle_entropy,
            legacy=False,
        ),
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
            legacy_adapter=_chao_wang_jost,
        ),
        _EntropySpec(
            BayesEntropyEstimator,
            "bayes",
            prepare=_prepare_bayes_entropy,
            invoke_global=_bayes_entropy_global,
            legacy_adapter=_bayes,
        ),
        _EntropySpec(
            AnsbEntropyEstimator,
            "ansb",
            prepare=_prepare_ansb_entropy,
            invoke_global=_ansb_entropy_global,
            local_unavailable_error=local_error(ANSB_LOCAL_VALUES_ERROR),
            legacy_adapter=_ansb,
        ),
    )


def _entropy_names(approach: str):
    return native_names("entropy.discrete", approach, method_family="discrete_entropy")


def register():
    """Register adapters for discrete entropy estimator classes."""
    specs = _build_entropy_specs()
    # Protocol-v2 adapters are tried first. MLE has no fallback native
    # adapter below, so unsupported inputs fall back directly to Python under
    # `auto`.
    for spec in specs:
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
    for spec in specs:
        if not spec.legacy:
            continue
        names = _entropy_names(spec.approach)
        legacy_adapter = spec.legacy_adapter
        if legacy_adapter is None:
            factory = _local_adapter if spec.with_local else _global_adapter
            legacy_adapter = factory(names.root, names.method_prefix)
        register_adapter(spec.estimator_type, legacy_adapter)
