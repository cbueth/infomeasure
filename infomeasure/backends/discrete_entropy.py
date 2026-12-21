"""Adapters for native discrete entropy estimators."""

from dataclasses import dataclass
from io import UnsupportedOperation

from numpy import empty, float64
from numpy import sum as np_sum

from ..utils.config import logger
from ..utils.exceptions import TheoreticalInconsistencyError
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    unsupported,
)
from .models import NOT_APPLICABLE, BackendResult
from .protocol import (
    LocalNats,
    NativeArray,
    NativeOperation,
    native_array,
    register_operation,
)
from .registry import register_adapter


def _local_error_factory(exception_type, message):
    return lambda: exception_type(message)


_BONACHELA_LOCAL_ERROR = _local_error_factory(
    TheoreticalInconsistencyError,
    "Local values are not implemented for Bonachela estimator due to "
    "theoretical inconsistencies in the mathematical foundation.",
)
_CHAO_WANG_JOST_LOCAL_ERROR = _local_error_factory(
    TheoreticalInconsistencyError,
    "Local values are not implemented for Chao Wang Jost estimator. "
    "The Chao Wang Jost correction involves global sample statistics (singletons, "
    "doubletons) and complex bias corrections that cannot be meaningfully "
    "decomposed into local contributions. The correction term depends on the "
    "entire sample structure and cannot be attributed to individual observations "
    "in a theoretically consistent manner.",
)
_ANSB_LOCAL_ERROR = _local_error_factory(
    TheoreticalInconsistencyError,
    "Local values extraction is not implemented for ANSB estimator. "
    "The ANSB estimator is based on global statistics (coincidences) "
    "and does not provide meaningful local entropy values for individual data points.",
)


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


def _count_override(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return NotImplemented
    return value


def _bayes_alpha_kind(alpha):
    if isinstance(alpha, (int, float)):
        return "value", float(alpha)
    if isinstance(alpha, str):
        lowered = alpha.lower()
        if lowered in ("jeffrey", "laplace", "sch-grass"):
            return lowered, 0.0
        if alpha == "min-max":
            return "min-max", 0.0
    # Reproduce Python's validation message for invalid concentration values.
    raise ValueError(
        "Concentration parameter must be a float or one of the following"
        "strings: \n'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
        f"Received: {alpha}"
    )


def _bayes(estimator, selected_backend):
    k_override = _count_override(estimator.K_param)
    if k_override is NotImplemented:
        return unsupported(
            selected_backend, "Native Bayes entropy requires a non-negative integer K."
        )
    alpha_kind, alpha_value = _bayes_alpha_kind(estimator.alpha)
    return _global_only(
        estimator,
        selected_backend,
        "entropy.discrete.bayes",
        lambda native, data_ptr, n: native.discrete_entropy_bayes(
            data_ptr, n, alpha_kind, alpha_value, k_override
        ),
    )


def _ansb(estimator, selected_backend):
    k_override = _count_override(estimator.k_given)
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
    ratio = discrete.N / k_effective if k_effective > 0 else float("inf")
    if ratio > threshold:
        logger.warning(
            f"Data is not sufficiently undersampled (N/K = {ratio:.3f} > {threshold}), "
            "so calculation may diverge..."
        )

    coincidences = discrete.N - k_effective
    if coincidences == 0:
        logger.warning("No coincidences in data - ANSB estimator is undefined")
        return BackendResult(float("nan"), None, "rust")
    if coincidences < 0:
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
    if np_sum(counts == 1) == 0 and np_sum(counts == 2) == 0:
        logger.warning(
            "There are no singletons and doubletons in the data, "
            "the corrections becomes negible."
        )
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
class _PreparedBayesEntropy:
    buffer: NativeArray
    alpha_kind: str
    alpha_value: float
    k_override: int | None


@dataclass(frozen=True)
class _PreparedAnsbEntropy:
    buffer: NativeArray
    k_override: int | None
    threshold: float


def _is_single_entropy(estimator):
    """Whether the estimator is a single-array (non-cross) entropy request."""
    raw = (
        estimator._native_raw_inputs()
        if hasattr(estimator, "_native_raw_inputs")
        else None
    )
    return raw is not None and len(raw) == 1


def _prepare_entropy_buffer(estimator):
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` defers to legacy."""
    raw = estimator._native_raw_inputs()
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
    k_override = _count_override(estimator.K_param)
    if k_override is NotImplemented:
        return NOT_APPLICABLE
    alpha_kind, alpha_value = _bayes_alpha_kind(estimator.alpha)
    prepared = _prepare_entropy_buffer(estimator)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
    return _PreparedBayesEntropy(prepared.buffer, alpha_kind, alpha_value, k_override)


def _prepare_ansb_entropy(estimator):
    k_override = _count_override(estimator.k_given)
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
        return LocalNats(local_nats, global_nats)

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
    k_effective = prepared.k_override
    global_nats = None
    if k_effective is None:
        result = native.discrete_entropy_ansb_global(
            buffer.address,
            buffer.length,
            buffer.dtype,
            None,
        )
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError(
                "Native ANSB entropy entry point must return (global_nats, n_unique)."
            )
        global_nats, k_effective = result
    ratio = buffer.length / k_effective if k_effective > 0 else float("inf")
    if ratio > prepared.threshold:
        logger.warning(
            f"Data is not sufficiently undersampled (N/K = {ratio:.3f} > "
            f"{prepared.threshold}), so calculation may diverge..."
        )
    coincidences = buffer.length - k_effective
    if coincidences == 0:
        logger.warning("No coincidences in data - ANSB estimator is undefined")
        return float("nan")
    if coincidences < 0:
        return float("nan")
    if global_nats is None:
        result = native.discrete_entropy_ansb_global(
            buffer.address,
            buffer.length,
            buffer.dtype,
            k_effective,
        )
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError(
                "Native ANSB entropy entry point must return (global_nats, n_unique)."
            )
        global_nats, _ = result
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
    if not isinstance(result, tuple) or len(result) != 3:
        raise RuntimeError(
            "Native Chao-Wang-Jost entropy entry point must return "
            "(global_nats, n_singletons, n_doubletons)."
        )
    global_nats, f1, f2 = result
    if f1 == 0 and f2 == 0:
        logger.warning(
            "There are no singletons and doubletons in the data, "
            "the corrections becomes negible."
        )
    return global_nats


def _register_lazy_entropy():
    from ..estimators.entropy.ansb import AnsbEntropyEstimator
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.bonachela import BonachelaEntropyEstimator
    from ..estimators.entropy.chao_shen import ChaoShenEntropyEstimator
    from ..estimators.entropy.chao_wang_jost import ChaoWangJostEntropyEstimator
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.grassberger import GrassbergerEntropyEstimator
    from ..estimators.entropy.miller_madow import MillerMadowEntropyEstimator
    from ..estimators.entropy.shrink import ShrinkEntropyEstimator
    from ..estimators.entropy.zhang import ZhangEntropyEstimator

    local_estimators = {
        DiscreteEntropyEstimator: "mle",
        MillerMadowEntropyEstimator: "miller_madow",
        ShrinkEntropyEstimator: "shrink",
        GrassbergerEntropyEstimator: "grassberger",
        ZhangEntropyEstimator: "zhang",
    }
    for estimator_type, approach in local_estimators.items():
        root = f"entropy.discrete.{approach}"
        register_operation(
            NativeOperation(
                estimator_type=estimator_type,
                capability=root,
                prepare=_prepare_entropy_buffer,
                invoke_global=_global_invoker(f"discrete_entropy_{approach}_global"),
                invoke_local=_local_invoker(f"discrete_entropy_{approach}_local"),
                global_capability=f"{root}.global",
                local_capability=f"{root}.local",
                predicate=_is_single_entropy,
            )
        )

    global_estimators = {
        BonachelaEntropyEstimator: ("bonachela", _BONACHELA_LOCAL_ERROR),
        ChaoShenEntropyEstimator: ("chao_shen", None),
    }
    for estimator_type, (approach, local_error) in global_estimators.items():
        root = f"entropy.discrete.{approach}"
        register_operation(
            NativeOperation(
                estimator_type=estimator_type,
                capability=root,
                prepare=_prepare_entropy_buffer,
                invoke_global=_global_invoker(f"discrete_entropy_{approach}_global"),
                global_capability=f"{root}.global",
                predicate=_is_single_entropy,
                local_unavailable_error=local_error,
            )
        )

    cwj_root = "entropy.discrete.chao_wang_jost"
    register_operation(
        NativeOperation(
            estimator_type=ChaoWangJostEntropyEstimator,
            capability=cwj_root,
            prepare=_prepare_entropy_buffer,
            invoke_global=_chao_wang_jost_entropy_global,
            global_capability=f"{cwj_root}.global",
            predicate=_is_single_entropy,
            local_unavailable_error=_CHAO_WANG_JOST_LOCAL_ERROR,
        )
    )

    register_operation(
        NativeOperation(
            estimator_type=BayesEntropyEstimator,
            capability="entropy.discrete.bayes",
            prepare=_prepare_bayes_entropy,
            invoke_global=_bayes_entropy_global,
            global_capability="entropy.discrete.bayes.global",
            predicate=_is_single_entropy,
        )
    )

    register_operation(
        NativeOperation(
            estimator_type=AnsbEntropyEstimator,
            capability="entropy.discrete.ansb",
            prepare=_prepare_ansb_entropy,
            invoke_global=_ansb_entropy_global,
            global_capability="entropy.discrete.ansb.global",
            predicate=_is_single_entropy,
            local_unavailable_error=_ANSB_LOCAL_ERROR,
        )
    )


def register():
    """Register adapters for discrete entropy estimator classes."""
    from ..estimators.entropy.ansb import AnsbEntropyEstimator
    from ..estimators.entropy.bayes import BayesEntropyEstimator
    from ..estimators.entropy.bonachela import BonachelaEntropyEstimator
    from ..estimators.entropy.chao_shen import ChaoShenEntropyEstimator
    from ..estimators.entropy.chao_wang_jost import ChaoWangJostEntropyEstimator
    from ..estimators.entropy.discrete import DiscreteEntropyEstimator
    from ..estimators.entropy.grassberger import GrassbergerEntropyEstimator
    from ..estimators.entropy.miller_madow import MillerMadowEntropyEstimator
    from ..estimators.entropy.shrink import ShrinkEntropyEstimator
    from ..estimators.entropy.zhang import ZhangEntropyEstimator

    # Protocol-v2 adapters are tried first.  If the installed binding only
    # advertises the older capabilities they defer to the legacy adapters
    # registered below, preserving existing behavior exactly.
    _register_lazy_entropy()

    operations = {
        DiscreteEntropyEstimator: _local_adapter(
            "entropy.discrete.mle", "discrete_entropy_mle"
        ),
        MillerMadowEntropyEstimator: _local_adapter(
            "entropy.discrete.miller_madow", "discrete_entropy_miller_madow"
        ),
        ShrinkEntropyEstimator: _local_adapter(
            "entropy.discrete.shrink", "discrete_entropy_shrink"
        ),
        GrassbergerEntropyEstimator: _local_adapter(
            "entropy.discrete.grassberger", "discrete_entropy_grassberger"
        ),
        ZhangEntropyEstimator: _local_adapter(
            "entropy.discrete.zhang", "discrete_entropy_zhang"
        ),
        BonachelaEntropyEstimator: _global_adapter(
            "entropy.discrete.bonachela", "discrete_entropy_bonachela"
        ),
        ChaoShenEntropyEstimator: _global_adapter(
            "entropy.discrete.chao_shen", "discrete_entropy_chao_shen"
        ),
        ChaoWangJostEntropyEstimator: _chao_wang_jost,
        BayesEntropyEstimator: _bayes,
        AnsbEntropyEstimator: _ansb,
    }
    for estimator_type, adapter in operations.items():
        register_adapter(estimator_type, adapter)
