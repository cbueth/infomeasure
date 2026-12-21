"""Adapters for native discrete entropy estimators."""

from numpy import empty, float64
from numpy import sum as np_sum

from ..utils.config import logger
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    unsupported,
)
from .models import BackendResult
from .registry import register_adapter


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
