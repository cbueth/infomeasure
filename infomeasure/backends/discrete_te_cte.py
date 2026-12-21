"""Adapters for native discrete transfer and conditional transfer entropy."""

from math import isfinite
from numbers import Real

from numpy import empty, float64, integer, isnan, issubdtype

from ..estimators.utils.ordinal import reduce_joint_space
from ..utils.config import logger
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    unsupported,
)
from .registry import register_adapter

_TE_POSITIVE = "src_hist_len, dest_hist_len, and step_size must be positive integers."
_CTE_POSITIVE = (
    "src_hist_len, dest_hist_len, cond_hist_len, and step_size "
    "must be positive integers."
)
_TE_HISTORY = (
    "The history demanded by the source and destination data "
    "is greater than the length of the data and results in empty arrays."
)
_CTE_HISTORY = (
    "The history demanded by the source, destination, and condition data "
    "is greater than the length of the data and results in empty arrays."
)
_TE_STEP_WARNING = (
    "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
    "having ``step_size`` > 1 does not impact the TE calculation."
)
_CTE_STEP_WARNING = (
    "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` are 1, "
    "having ``step_size`` > 1 does not impact the TE calculation."
)
_ANSB_NO_COINCIDENCES = "No coincidences in data - ANSB estimator is undefined"
_CWJ_WARNING = (
    "There are no singletons and doubletons in the data, "
    "the corrections becomes negible."
)
_I64_MAX = (1 << 63) - 1
_INTEGER_RANGE = (
    "History lengths and step size must fit in a signed 64-bit integer for "
    "the native backend."
)
_BASE_UNSUPPORTED = (
    "Native discrete transfer entropy supports only positive logarithmic bases "
    "other than 1."
)


def _positive_integers(values, message):
    if not all(issubdtype(type(value), integer) and value > 0 for value in values):
        raise ValueError(message)
    return tuple(int(value) for value in values)


def _base_supported(base):
    if isinstance(base, str):
        return base == "e"
    if isinstance(base, bool) or not isinstance(base, Real):
        return False
    try:
        numeric = float(base)
    except (OverflowError, TypeError, ValueError):
        return False
    if not isfinite(numeric):
        return False
    return base > 0 and base != 1


def _contains_nan(values):
    try:
        return bool(isnan(values).any())
    except TypeError:
        try:
            return any(item != item for item in values.ravel())
        except (AttributeError, TypeError):
            return False


def _bayes_alpha_kind(alpha):
    if isinstance(alpha, (int, float)):
        return "value", float(alpha)
    if not isinstance(alpha, str) or alpha.lower() not in (
        "jeffrey",
        "laplace",
        "sch-grass",
        "min-max",
    ):
        raise ValueError(
            "Concentration parameter must be a float or one of the following"
            "strings: \n'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
            f"Received: {alpha}"
        )
    if alpha.lower() in ("jeffrey", "laplace", "sch-grass"):
        return alpha.lower(), 0.0
    if alpha == "min-max":
        return "min-max", 0.0
    raise ValueError(
        f"Concentration parameter '{alpha}' not recognized. "
        "Must be a float or one of the following strings: \n"
        "'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
        f"Received: {alpha}"
    )


def _prepare(estimator, selected_backend, kind):
    if kind == "te":
        params = _positive_integers(
            (estimator.src_hist_len, estimator.dest_hist_len, estimator.step_size),
            _TE_POSITIVE,
        )
    else:
        params = _positive_integers(
            (
                estimator.src_hist_len,
                estimator.dest_hist_len,
                estimator.cond_hist_len,
                estimator.step_size,
            ),
            _CTE_POSITIVE,
        )
    if any(value > _I64_MAX for value in params):
        return unsupported(selected_backend, _INTEGER_RANGE)

    if len(estimator.source) == 0:
        raise ValueError(_TE_HISTORY if kind == "te" else _CTE_HISTORY)

    labelled = [("source", estimator.source), ("destination", estimator.dest)]
    if kind == "cte":
        labelled.append(("condition", estimator.cond))
    nan_fields = [name for name, values in labelled if _contains_nan(values)]
    if nan_fields:
        fields = ", ".join(nan_fields)
        if selected_backend == "rust":
            logger.warning(
                f"NaN labels in {fields} are unsupported natively for discrete "
                "transfer entropy; the explicit Rust backend cannot calculate them. "
                "Remove or encode NaN labels to enable the Rust backend."
            )
        else:
            logger.warning(
                f"NaN labels in {fields} are unsupported natively for discrete "
                "transfer entropy; using the Python fallback instead. "
                "Remove or encode NaN labels to enable the Rust backend."
            )
        return unsupported(
            selected_backend,
            f"Native discrete transfer entropy does not support NaN labels in {fields}.",
        )

    if getattr(estimator, "permute_src", False) or getattr(
        estimator, "resample_src", False
    ):
        return unsupported(
            selected_backend,
            "Native discrete transfer entropy cannot orchestrate "
            "source permutation or resampling.",
        )

    source = factorize_discrete(estimator.source, selected_backend)
    if source is None:
        return None
    destination = factorize_discrete(estimator.dest, selected_backend)
    if destination is None:
        return None
    if kind == "te":
        src_hist, dest_hist, step = params
        return source, destination, len(source), (src_hist, dest_hist, step)

    src_hist, dest_hist, cond_hist, step = params
    condition = estimator.cond
    if condition.ndim > 1:
        condition = reduce_joint_space(condition)
    condition = factorize_discrete(condition, selected_backend)
    if condition is None:
        return None
    return (
        source,
        destination,
        condition,
        len(source),
        (src_hist, dest_hist, cond_hist, step),
    )


def _extra_arguments(estimator, suffix):
    if suffix == "bayes":
        alpha_kind, alpha_value = _bayes_alpha_kind(estimator.alpha)
        k_override = None if estimator.K is None else int(estimator.K)
        return (alpha_kind, alpha_value, k_override)
    return ()


def _log_ansb_warnings(stats, threshold):
    for index in range(0, len(stats), 2):
        n, k = stats[index], stats[index + 1]
        ratio = n / k if k > 0 else float("inf")
        if ratio > threshold:
            logger.warning(
                f"Data is not sufficiently undersampled (N/K = {ratio:.3f} > "
                f"{threshold}), so calculation may diverge..."
            )
        if n - k == 0:
            logger.warning(_ANSB_NO_COINCIDENCES)


def _unpack_native_result(suffix, result, estimator):
    if suffix == "ansb":
        global_nats, stats = result
        _log_ansb_warnings(stats, estimator.undersampled)
        return global_nats
    if suffix == "chao_wang_jost":
        global_nats, warnings = result
        for warn in warnings:
            if warn:
                logger.warning(_CWJ_WARNING)
        return global_nats
    return result


def _run(estimator, selected_backend, kind, suffix, has_local):
    if not _base_supported(estimator.base):
        return unsupported(selected_backend, _BASE_UNSUPPORTED)
    prepared = _prepare(estimator, selected_backend, kind)
    if prepared is None:
        return None
    native = native_for(selected_backend, f"{kind}.discrete.{suffix}")
    if native is None:
        return None
    extra = _extra_arguments(estimator, suffix)

    if kind == "te":
        source, destination, n, (src_hist, dest_hist, step) = prepared
        if step > 1 and src_hist == 1 and dest_hist == 1:
            logger.warning(_TE_STEP_WARNING)
        method = getattr(native, f"discrete_te_{suffix}")
        if has_local:
            local_buffer = empty(n, dtype=float64)
            global_nats, local_len = method(
                source.ctypes.data,
                destination.ctypes.data,
                local_buffer.ctypes.data,
                n,
                src_hist,
                dest_hist,
                step,
                *extra,
            )
            return convert_result(global_nats, local_buffer[:local_len], estimator.base)
        result = method(
            source.ctypes.data,
            destination.ctypes.data,
            n,
            src_hist,
            dest_hist,
            step,
            *extra,
        )
        global_nats = _unpack_native_result(suffix, result, estimator)
        return convert_result(global_nats, None, estimator.base)

    (
        source,
        destination,
        condition,
        n,
        (src_hist, dest_hist, cond_hist, step),
    ) = prepared
    if step > 1 and src_hist == 1 and dest_hist == 1 and cond_hist == 1:
        logger.warning(_CTE_STEP_WARNING)
    method = getattr(native, f"discrete_cte_{suffix}")
    if has_local:
        local_buffer = empty(n, dtype=float64)
        global_nats, local_len = method(
            source.ctypes.data,
            destination.ctypes.data,
            condition.ctypes.data,
            local_buffer.ctypes.data,
            n,
            src_hist,
            dest_hist,
            cond_hist,
            step,
            *extra,
        )
        return convert_result(global_nats, local_buffer[:local_len], estimator.base)
    result = method(
        source.ctypes.data,
        destination.ctypes.data,
        condition.ctypes.data,
        n,
        src_hist,
        dest_hist,
        cond_hist,
        step,
        *extra,
    )
    global_nats = _unpack_native_result(suffix, result, estimator)
    return convert_result(global_nats, None, estimator.base)


def _adapter(kind, suffix, has_local):
    def run(estimator, selected_backend):
        return _run(estimator, selected_backend, kind, suffix, has_local)

    return run


def register():
    """Register adapters for discrete TE and CTE estimator classes."""
    from ..estimators.transfer_entropy import (
        AnsbCTEEstimator,
        AnsbTEEstimator,
        BayesCTEEstimator,
        BayesTEEstimator,
        BonachelaCTEEstimator,
        BonachelaTEEstimator,
        ChaoShenCTEEstimator,
        ChaoShenTEEstimator,
        ChaoWangJostCTEEstimator,
        ChaoWangJostTEEstimator,
        DiscreteCTEEstimator,
        DiscreteTEEstimator,
        GrassbergerCTEEstimator,
        GrassbergerTEEstimator,
        MillerMadowCTEEstimator,
        MillerMadowTEEstimator,
        ShrinkCTEEstimator,
        ShrinkTEEstimator,
        ZhangCTEEstimator,
        ZhangTEEstimator,
    )

    te_operations = {
        DiscreteTEEstimator: ("mle", True),
        MillerMadowTEEstimator: ("miller_madow", True),
        ShrinkTEEstimator: ("shrink", True),
        GrassbergerTEEstimator: ("grassberger", True),
        ZhangTEEstimator: ("zhang", True),
        ChaoShenTEEstimator: ("chao_shen", False),
        BonachelaTEEstimator: ("bonachela", False),
        ChaoWangJostTEEstimator: ("chao_wang_jost", False),
        AnsbTEEstimator: ("ansb", False),
        BayesTEEstimator: ("bayes", False),
    }
    cte_operations = {
        DiscreteCTEEstimator: ("mle", True),
        MillerMadowCTEEstimator: ("miller_madow", True),
        ShrinkCTEEstimator: ("shrink", True),
        GrassbergerCTEEstimator: ("grassberger", True),
        ZhangCTEEstimator: ("zhang", True),
        ChaoShenCTEEstimator: ("chao_shen", False),
        BonachelaCTEEstimator: ("bonachela", False),
        ChaoWangJostCTEEstimator: ("chao_wang_jost", False),
        AnsbCTEEstimator: ("ansb", False),
        BayesCTEEstimator: ("bayes", False),
    }
    for estimator_type, (suffix, has_local) in te_operations.items():
        register_adapter(estimator_type, _adapter("te", suffix, has_local))
    for estimator_type, (suffix, has_local) in cte_operations.items():
        register_adapter(estimator_type, _adapter("cte", suffix, has_local))
