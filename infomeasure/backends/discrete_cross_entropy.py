"""Adapters for native discrete cross-entropy operations."""

from dataclasses import dataclass
from io import UnsupportedOperation
from math import isfinite

from numpy import (
    ascontiguousarray,
    empty,
    iinfo,
    int32,
    int64,
    ndarray,
    unique,
    uintp,
)

from ..utils.config import logger
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    unsupported,
)
from .models import NOT_APPLICABLE, BackendResult
from .protocol import (
    NativeArray,
    NativeOperation,
    native_arrays,
    register_operation,
)
from .registry import register_adapter

_USIZE_MAX = int(iinfo(uintp).max)
_INT64_MAX = int(iinfo(int64).max)


def _cross_local_error():
    return UnsupportedOperation(
        "Local values can only be calculated for (joint) entropy, not cross-entropy."
    )


def _base_is_supported(base) -> bool:
    if base == "e":
        return True
    if isinstance(base, bool):
        return False
    try:
        if isinstance(base, int):
            return base > 0 and base != 1
        return bool(isfinite(base) and base > 0 and base != 1)
    except (TypeError, ValueError, OverflowError):
        return False


def _prepare_cross_entropy(estimator, selected_backend: str):
    if len(estimator.data) != 2:
        return unsupported(
            selected_backend,
            "Native discrete cross-entropy requires two data arrays.",
        )

    p_values = estimator.data[0].data
    q_values = estimator.data[1].data
    p_codes = factorize_discrete(p_values, selected_backend)
    if p_codes is None:
        return None
    q_codes = factorize_discrete(q_values, selected_backend)
    if q_codes is None:
        return None

    # Each array is factorized independently. Map Q's codes onto P's code
    # space so equal original labels share one code across both arrays.
    p_labels = unique(p_values)
    q_labels = unique(q_values)
    codes_by_label = {label: index for index, label in enumerate(p_labels)}
    remap = empty(len(q_labels), dtype=int32)
    next_code = len(p_labels)
    for index, label in enumerate(q_labels):
        code = codes_by_label.get(label)
        if code is None:
            if next_code >= 2**31 - 1:
                return unsupported(
                    selected_backend,
                    "Native discrete estimators require codes fitting in int32.",
                )
            code = next_code
            next_code += 1
            codes_by_label[label] = code
        remap[index] = code
    q_codes = ascontiguousarray(remap[q_codes], dtype=int32)

    common_support = bool(
        set(estimator.data[0].uniq).intersection(set(estimator.data[1].uniq))
    )
    return p_codes, len(p_codes), q_codes, len(q_codes), common_support


def _run_cross_entropy(estimator, selected_backend: str, capability: str, invoke):
    if not _base_is_supported(estimator.base):
        return unsupported(
            selected_backend,
            "Native discrete cross-entropy requires a positive base other than 1.",
        )
    prepared = _prepare_cross_entropy(estimator, selected_backend)
    if prepared is None:
        return None
    p_codes, p_n, q_codes, q_n, common_support = prepared
    native = native_for(selected_backend, capability)
    if native is None:
        return None

    global_nats = invoke(
        native,
        p_codes.ctypes.data,
        p_n,
        q_codes.ctypes.data,
        q_n,
    )
    if not common_support:
        logger.warning("No common support between the two distributions.")
        return BackendResult(0.0, None, "rust")
    return convert_result(global_nats, None, estimator.base)


def _count_override(value):
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > _USIZE_MAX
    ):
        return NotImplemented
    return value


def _numeric_alpha(alpha, estimator, k_override):
    if isinstance(alpha, int):
        max_n = max(discrete.N for discrete in estimator.data)
        if alpha < 0 or alpha > _INT64_MAX - max_n:
            return NotImplemented
    value = float(alpha)
    if not isfinite(value) or value < 0:
        return NotImplemented
    for discrete in estimator.data:
        k = k_override if k_override is not None else discrete.K
        if not isfinite(discrete.N + k * value):
            return NotImplemented
    return value


def _bayes_alpha_kind(alpha):
    if isinstance(alpha, (int, float)):
        return "value", alpha
    if isinstance(alpha, str):
        lowered = alpha.lower()
        if lowered in ("jeffrey", "laplace", "sch-grass"):
            return lowered, 0.0
        if alpha == "min-max":
            return "min-max", 0.0
        if lowered == "min-max":
            # Reproduce Python's validation message for case-mismatched min-max.
            raise ValueError(
                f"Concentration parameter '{alpha}' not recognized. "
                f"Must be a float or one of the following strings: \n"
                f"'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
                f"Received: {alpha}"
            )
    # Reproduce Python's validation message for invalid concentration values.
    raise ValueError(
        "Concentration parameter must be a float or one of the following"
        "strings: \n'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
        f"Received: {alpha}"
    )


def _mle(estimator, selected_backend):
    return _run_cross_entropy(
        estimator,
        selected_backend,
        "cross_entropy.discrete.mle",
        lambda native, p_ptr, p_n, q_ptr, q_n: native.discrete_cross_entropy_mle(
            p_ptr, p_n, q_ptr, q_n
        ),
    )


def _miller_madow(estimator, selected_backend):
    return _run_cross_entropy(
        estimator,
        selected_backend,
        "cross_entropy.discrete.miller_madow",
        lambda native, p_ptr, p_n, q_ptr, q_n: (
            native.discrete_cross_entropy_miller_madow(p_ptr, p_n, q_ptr, q_n)
        ),
    )


def _bayes(estimator, selected_backend):
    alpha_kind, alpha_raw = _bayes_alpha_kind(estimator.alpha)
    k_override = _count_override(estimator.K_param)
    if k_override is NotImplemented:
        return unsupported(
            selected_backend,
            "Native Bayes cross-entropy requires a non-negative integer K.",
        )
    if alpha_kind == "value":
        alpha_value = _numeric_alpha(alpha_raw, estimator, k_override)
        if alpha_value is NotImplemented:
            return unsupported(
                selected_backend,
                "Native Bayes cross-entropy requires a finite non-negative numeric "
                "alpha representable by the core.",
            )
    else:
        alpha_value = alpha_raw
    if k_override == 0 and alpha_kind in ("sch-grass", "min-max"):
        return unsupported(
            selected_backend,
            "Native Bayes cross-entropy requires a positive K for adaptive alpha.",
        )
    return _run_cross_entropy(
        estimator,
        selected_backend,
        "cross_entropy.discrete.bayes",
        lambda native, p_ptr, p_n, q_ptr, q_n: native.discrete_cross_entropy_bayes(
            p_ptr, p_n, q_ptr, q_n, alpha_kind, alpha_value, k_override
        ),
    )


@dataclass(frozen=True)
class _PreparedCrossEntropy:
    p: NativeArray
    q: NativeArray


@dataclass(frozen=True)
class _PreparedBayesCrossEntropy:
    p: NativeArray
    q: NativeArray
    alpha_kind: str
    alpha_value: float
    k_override: int | None


def _is_cross_entropy(estimator):
    """Whether the estimator request is cross-entropy, without materializing data."""
    raw = (
        estimator._native_raw_inputs()
        if hasattr(estimator, "_native_raw_inputs")
        else None
    )
    if raw is not None:
        return len(raw) == 2
    return len(estimator.data) == 2


def _prepare_cross_descriptors(estimator):
    raw = estimator._native_raw_inputs()
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    if not _base_is_supported(estimator.base):
        return NOT_APPLICABLE
    descriptors = native_arrays(raw)
    if descriptors is None:
        return NOT_APPLICABLE
    return _PreparedCrossEntropy(*descriptors)


def _numeric_alpha_descriptors(alpha, p_n, q_n, k_override):
    max_n = max(p_n, q_n)
    if isinstance(alpha, int) and not isinstance(alpha, bool):
        if alpha < 0 or alpha > _INT64_MAX - max_n:
            return NotImplemented
    value = float(alpha)
    if not isfinite(value) or value < 0:
        return NotImplemented
    k_bound = k_override if k_override is not None else max_n
    for n in (p_n, q_n):
        if not isfinite(n + k_bound * value):
            return NotImplemented
    return value


def _prepare_bayes_cross_entropy(estimator):
    alpha_kind, alpha_raw = _bayes_alpha_kind(estimator.alpha)
    k_override = _count_override(estimator.K_param)
    if k_override is NotImplemented:
        return NOT_APPLICABLE
    raw = estimator._native_raw_inputs()
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    if alpha_kind == "value":
        p_n = len(raw[0]) if isinstance(raw[0], ndarray) else 0
        q_n = len(raw[1]) if isinstance(raw[1], ndarray) else 0
        if not p_n or not q_n:
            return NOT_APPLICABLE
        alpha_value = _numeric_alpha_descriptors(alpha_raw, p_n, q_n, k_override)
        if alpha_value is NotImplemented:
            return NOT_APPLICABLE
    else:
        alpha_value = alpha_raw
    if k_override == 0 and alpha_kind in ("sch-grass", "min-max"):
        return NOT_APPLICABLE
    if not _base_is_supported(estimator.base):
        return NOT_APPLICABLE
    descriptors = native_arrays(raw)
    if descriptors is None:
        return NOT_APPLICABLE
    return _PreparedBayesCrossEntropy(
        descriptors[0], descriptors[1], alpha_kind, alpha_value, k_override
    )


def _cross_entropy_global_invoker(method):
    def invoke(native, prepared, estimator):
        global_nats, common_support = getattr(native, method)(
            prepared.p.address,
            prepared.p.length,
            prepared.p.dtype,
            prepared.q.address,
            prepared.q.length,
            prepared.q.dtype,
        )
        if not common_support:
            logger.warning("No common support between the two distributions.")
            return 0.0
        return global_nats

    return invoke


def _cross_entropy_bayes_global(native, prepared, estimator):
    global_nats, common_support = native.discrete_cross_entropy_bayes_global(
        prepared.p.address,
        prepared.p.length,
        prepared.p.dtype,
        prepared.q.address,
        prepared.q.length,
        prepared.q.dtype,
        prepared.alpha_kind,
        prepared.alpha_value,
        prepared.k_override,
    )
    if not common_support:
        logger.warning("No common support between the two distributions.")
        return 0.0
    return global_nats


def _register_lazy_cross_entropy():
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.miller_madow import MillerMadowEntropyEstimator

    operations = {
        DiscreteEntropyEstimator: (
            "mle",
            _prepare_cross_descriptors,
            _cross_entropy_global_invoker("discrete_cross_entropy_mle_global"),
        ),
        MillerMadowEntropyEstimator: (
            "miller_madow",
            _prepare_cross_descriptors,
            _cross_entropy_global_invoker("discrete_cross_entropy_miller_madow_global"),
        ),
        BayesEntropyEstimator: (
            "bayes",
            _prepare_bayes_cross_entropy,
            _cross_entropy_bayes_global,
        ),
    }
    for estimator_type, (approach, prepare, invoke_global) in operations.items():
        root = f"cross_entropy.discrete.{approach}"
        register_operation(
            NativeOperation(
                estimator_type=estimator_type,
                capability=root,
                prepare=prepare,
                invoke_global=invoke_global,
                global_capability=f"{root}.global",
                predicate=_is_cross_entropy,
                local_unavailable_error=_cross_local_error,
            )
        )


def register():
    """Register cross-entropy adapters for supported discrete estimators."""
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.miller_madow import MillerMadowEntropyEstimator

    _register_lazy_cross_entropy()

    operations = {
        DiscreteEntropyEstimator: _mle,
        MillerMadowEntropyEstimator: _miller_madow,
        BayesEntropyEstimator: _bayes,
    }
    for estimator_type, adapter in operations.items():
        register_adapter(estimator_type, adapter, predicate=_is_cross_entropy)
