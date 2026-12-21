"""Adapters for native discrete mutual and conditional mutual information."""

import sys
from math import isfinite, isinf
from numbers import Real

from numpy import empty, float64, isnan, mean, ndarray, stack, unique

from ..utils.config import logger
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    unsupported,
)
from .models import BackendResult
from .registry import register_adapter

_FALLBACK = object()


def _contains_nan(values):
    if values is None:
        return False
    if values.dtype.kind in "fc":
        return bool(isnan(values).any())
    if values.dtype.kind == "O":
        for value in values.ravel():
            try:
                if bool(value != value):
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _supported_base(base):
    if isinstance(base, str):
        return base == "e"
    if isinstance(base, bool):
        return False
    if isinstance(base, Real):
        return isfinite(base) and base > 0 and base != 1
    return False


def _calculate_python(estimator):
    """Run the estimator's Python calculation with nested backends on Python.

    Parameter fallback must reproduce Python's own entropy-estimator internals
    rather than letting those nested estimators select Rust again.
    """
    from .dispatch import backend

    with backend("python"):
        results = estimator._calculate()
    if isinstance(results, ndarray):
        if results.ndim != 1:
            raise RuntimeError(
                "Local values must be a 1D array. "
                f"Received {results.ndim}D array with shape {results.shape}."
            )
        return BackendResult(mean(results), results, "python")
    if isinstance(results, (int, float)):
        return BackendResult(results, None, "python")
    raise RuntimeError(
        f"Invalid result type {type(results)} for {estimator.__class__.__name__}."
    )


def _fallback_to_python(estimator, selected_backend, reason):
    unsupported(selected_backend, reason)
    return _calculate_python(estimator)


def _preflight_fallback(estimator, selected_backend, cmi):
    arrays = list(estimator.data)
    if cmi:
        arrays.append(estimator.cond)
    if any(_contains_nan(values) for values in arrays):
        logger.warning(
            "NaN labels are not supported by the native discrete MI/CMI backend; "
            "remove or encode NaN labels to enable the Rust backend."
        )
        return _fallback_to_python(
            estimator,
            selected_backend,
            "Native discrete MI/CMI does not support NaN labels; remove or encode "
            "them to enable the Rust backend.",
        )
    if cmi and len(estimator.data) != 2:
        return _fallback_to_python(
            estimator,
            selected_backend,
            "Native discrete conditional mutual information requires exactly "
            "two data arrays plus the conditioning data.",
        )
    if not _supported_base(estimator.base):
        return _fallback_to_python(
            estimator,
            selected_backend,
            "Native discrete MI/CMI requires a finite positive logarithmic base "
            "other than 1.",
        )
    return None


def _factorize_series(arrays, selected_backend):
    codes = []
    for values in arrays:
        factorized = factorize_discrete(values, selected_backend)
        if factorized is None:
            return _FALLBACK
        codes.append(factorized)
    if not codes:
        unsupported(
            selected_backend,
            "Native discrete mutual information requires at least one data array.",
        )
        return _FALLBACK
    n = len(codes[0])
    if any(len(var) != n for var in codes[1:]):
        unsupported(
            selected_backend,
            "Native discrete mutual information requires equally sized arrays.",
        )
        return _FALLBACK
    return codes, n


def _prepare_mi(estimator, selected_backend):
    return _factorize_series(estimator.data, selected_backend)


def _prepare_cmi(estimator, selected_backend):
    # The core generalized CMI uses a different conditioning term than the
    # Python estimator for more than two data arrays, so only the documented
    # two-array conditional case routes natively.
    if len(estimator.data) != 2:
        unsupported(
            selected_backend,
            "Native discrete conditional mutual information requires exactly "
            "two data arrays plus the conditioning data.",
        )
        return _FALLBACK
    prepared = _factorize_series(estimator.data, selected_backend)
    if prepared is _FALLBACK:
        return _FALLBACK
    series, n = prepared
    cond = factorize_discrete(estimator.cond, selected_backend)
    if cond is None:
        return _FALLBACK
    if len(cond) != n:
        unsupported(
            selected_backend,
            "Native discrete conditional mutual information requires equally "
            "sized arrays.",
        )
        return _FALLBACK
    return series, cond, n


def _prepared_or_fallback(estimator, selected_backend, prepared, capability):
    if prepared is _FALLBACK:
        return _fallback_to_python(
            estimator,
            selected_backend,
            "Native discrete MI/CMI could not prepare the input arrays.",
        )
    native = native_for(selected_backend, capability)
    if native is None:
        return _fallback_to_python(
            estimator,
            selected_backend,
            f"The installed native backend does not provide {capability}.",
        )
    return native


def _invoke_with_locals(estimator, selected_backend, capability, method, cmi):
    fallback = _preflight_fallback(estimator, selected_backend, cmi)
    if fallback is not None:
        return fallback
    if cmi:
        prepared = _prepare_cmi(estimator, selected_backend)
    else:
        prepared = _prepare_mi(estimator, selected_backend)
    native = _prepared_or_fallback(estimator, selected_backend, prepared, capability)
    if isinstance(native, BackendResult):
        return native

    if cmi:
        series, cond, n = prepared
    else:
        series, n = prepared
    local_nats = empty(n, dtype=float64)
    data_ptrs = [int(codes.ctypes.data) for codes in series]
    if cmi:
        global_nats = getattr(native, method)(
            data_ptrs,
            int(cond.ctypes.data),
            n,
            int(local_nats.ctypes.data),
        )
    else:
        global_nats = getattr(native, method)(data_ptrs, n, int(local_nats.ctypes.data))
    return convert_result(global_nats, local_nats, estimator.base)


def _invoke_global(estimator, selected_backend, capability, method, cmi):
    fallback = _preflight_fallback(estimator, selected_backend, cmi)
    if fallback is not None:
        return fallback
    if cmi:
        prepared = _prepare_cmi(estimator, selected_backend)
    else:
        prepared = _prepare_mi(estimator, selected_backend)
    native = _prepared_or_fallback(estimator, selected_backend, prepared, capability)
    if isinstance(native, BackendResult):
        return native

    if cmi:
        series, cond, n = prepared
        data_ptrs = [int(codes.ctypes.data) for codes in series]
        global_nats = getattr(native, method)(data_ptrs, int(cond.ctypes.data), n)
    else:
        series, n = prepared
        data_ptrs = [int(codes.ctypes.data) for codes in series]
        global_nats = getattr(native, method)(data_ptrs, n)
    return convert_result(global_nats, None, estimator.base)


def _local_adapter(capability, method, cmi=False):
    def run(estimator, selected_backend):
        return _invoke_with_locals(estimator, selected_backend, capability, method, cmi)

    return run


def _global_adapter(capability, method, cmi=False):
    def run(estimator, selected_backend):
        return _invoke_global(estimator, selected_backend, capability, method, cmi)

    return run


def _group_counts(group):
    if len(group) == 1:
        return unique(group[0], return_counts=True)[1]
    return unique(stack(group, axis=1), axis=0, return_counts=True)[1]


def _entropy_spaces(series, cond, cmi):
    if cmi:
        spaces = [(codes, cond) for codes in series]
        spaces.append((*series, cond))
        spaces.append((cond,))
    else:
        spaces = [(codes,) for codes in series]
        spaces.append(tuple(series))
    return spaces


def _prepare_spaces(estimator, selected_backend, cmi, measure):
    if cmi:
        prepared = _prepare_cmi(estimator, selected_backend)
        capability = f"cmi.discrete.{measure}"
    else:
        prepared = _prepare_mi(estimator, selected_backend)
        capability = f"mi.discrete.{measure}"
    native = _prepared_or_fallback(estimator, selected_backend, prepared, capability)
    if isinstance(native, BackendResult):
        return native
    if cmi:
        series, cond, n = prepared
        spaces = _entropy_spaces(series, cond, True)
    else:
        series, n = prepared
        cond = None
        spaces = _entropy_spaces(series, None, False)
    return native, (series, cond, n), spaces


# The core MI/CMI entry points do not expose a configurable ANSB threshold;
# the Rust binding always uses an infinite threshold to suppress core warnings
# while the adapter owns the exact Python warning text and count.
def _ansb(estimator, selected_backend, cmi):
    fallback = _preflight_fallback(estimator, selected_backend, cmi)
    if fallback is not None:
        return fallback
    prepared_spaces = _prepare_spaces(estimator, selected_backend, cmi, "ansb")
    if isinstance(prepared_spaces, BackendResult):
        return prepared_spaces
    native, prepared, spaces = prepared_spaces
    series, cond, n = prepared

    threshold = estimator.undersampled
    undefined = False
    for group in spaces:
        k = len(_group_counts(group))
        ratio = n / k if k > 0 else float("inf")
        if ratio > threshold:
            logger.warning(
                "Data is not sufficiently undersampled "
                f"(N/K = {ratio:.3f} > {threshold}), "
                "so calculation may diverge..."
            )
        if n - k == 0:
            logger.warning("No coincidences in data - ANSB estimator is undefined")
            undefined = True
    if undefined:
        return BackendResult(float("nan"), None, "rust")

    data_ptrs = [int(codes.ctypes.data) for codes in series]
    if cmi:
        global_nats = native.cmi_discrete_ansb(data_ptrs, int(cond.ctypes.data), n)
    else:
        global_nats = native.mi_discrete_ansb(data_ptrs, n)
    return convert_result(global_nats, None, estimator.base)


def _ansb_adapter(cmi):
    def run(estimator, selected_backend):
        return _ansb(estimator, selected_backend, cmi)

    return run


def _chao_wang_jost(estimator, selected_backend, cmi):
    fallback = _preflight_fallback(estimator, selected_backend, cmi)
    if fallback is not None:
        return fallback
    prepared_spaces = _prepare_spaces(
        estimator, selected_backend, cmi, "chao_wang_jost"
    )
    if isinstance(prepared_spaces, BackendResult):
        return prepared_spaces
    native, prepared, spaces = prepared_spaces
    series, cond, n = prepared

    for group in spaces:
        counts = _group_counts(group)
        if int((counts == 1).sum()) == 0 and int((counts == 2).sum()) == 0:
            logger.warning(
                "There are no singletons and doubletons in the data, "
                "the corrections becomes negible."
            )

    data_ptrs = [int(codes.ctypes.data) for codes in series]
    if cmi:
        global_nats = native.cmi_discrete_chao_wang_jost(
            data_ptrs, int(cond.ctypes.data), n
        )
    else:
        global_nats = native.mi_discrete_chao_wang_jost(data_ptrs, n)
    return convert_result(global_nats, None, estimator.base)


def _chao_wang_jost_adapter(cmi):
    def run(estimator, selected_backend):
        return _chao_wang_jost(estimator, selected_backend, cmi)

    return run


def _bayes_alpha_kind(alpha):
    if isinstance(alpha, (int, float)):
        try:
            return "value", float(alpha)
        except OverflowError:
            return None
    if isinstance(alpha, str):
        lowered = alpha.lower()
        if lowered not in ("jeffrey", "laplace", "sch-grass", "min-max"):
            raise ValueError(
                "Concentration parameter must be a float or one of the following"
                "strings: \n'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
                f"Received: {alpha}"
            )
        if lowered == "jeffrey":
            return "jeffrey", 0.0
        if lowered == "laplace":
            return "laplace", 0.0
        if lowered == "sch-grass":
            return "sch-grass", 0.0
        if alpha == "min-max":
            return "min-max", 0.0
        raise ValueError(
            f"Concentration parameter '{alpha}' not recognized. "
            "Must be a float or one of the following strings: \n"
            "'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
            f"Received: {alpha}"
        )
    raise ValueError(
        "Concentration parameter must be a float or one of the following"
        "strings: \n'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
        f"Received: {alpha}"
    )


# Largest values representable by Rust's usize and NumPy's signed int64.
_MAX_USIZE = (1 << (sys.maxsize.bit_length() + 1)) - 1
_INT64_MAX = 2**63 - 1


def _bayes(estimator, selected_backend, cmi):
    fallback = _preflight_fallback(estimator, selected_backend, cmi)
    if fallback is not None:
        return fallback
    measure = "conditional mutual information" if cmi else "mutual information"
    raw_alpha = estimator.alpha
    alpha_spec = _bayes_alpha_kind(raw_alpha)
    if alpha_spec is None:
        return _fallback_to_python(
            estimator,
            selected_backend,
            f"Native Bayes {measure} cannot represent this alpha in f64.",
        )
    alpha_kind, alpha_value = alpha_spec

    k_override = estimator.K
    if k_override is not None:
        if k_override > _MAX_USIZE:
            return _fallback_to_python(
                estimator,
                selected_backend,
                f"Native Bayes {measure} cannot represent K outside usize.",
            )
        k_override = int(k_override)

    lengths = [len(var) for var in estimator.data]
    cond = getattr(estimator, "cond", None)
    if cond is not None:
        lengths.append(len(cond))
    n_bound = max(lengths) if lengths else 0
    k_bound = max(n_bound, k_override or 0, 1)

    if isinstance(raw_alpha, int) and not isinstance(raw_alpha, bool):
        # Python/NumPy adds this int to int64 counts. Values beyond the safe
        # int64 range overflow in NumPy (NaN near the boundary, OverflowError
        # above int64), so fall back to Python for exact behavior.
        if raw_alpha > _INT64_MAX - n_bound:
            return _fallback_to_python(
                estimator,
                selected_backend,
                f"Native Bayes {measure} cannot safely represent this Python int alpha.",
            )

    if alpha_kind == "value":
        # Core Bayes skips non-positive probabilities while Python yields NaN
        # for non-finite or negative numeric alpha; keep those on Python.
        if not isfinite(alpha_value) or alpha_value < 0:
            return _fallback_to_python(
                estimator,
                selected_backend,
                f"Native Bayes {measure} requires finite non-negative numeric alpha.",
            )
        if isinf(alpha_value * k_bound) or isinf(alpha_value + k_bound):
            return _fallback_to_python(
                estimator,
                selected_backend,
                f"Native Bayes {measure} alpha would overflow in f64.",
            )

    if cmi:
        prepared = _prepare_cmi(estimator, selected_backend)
        capability = "cmi.discrete.bayes"
        method = "cmi_discrete_bayes"
    else:
        prepared = _prepare_mi(estimator, selected_backend)
        capability = "mi.discrete.bayes"
        method = "mi_discrete_bayes"
    native = _prepared_or_fallback(estimator, selected_backend, prepared, capability)
    if isinstance(native, BackendResult):
        return native

    if cmi:
        series, cond, n = prepared
        data_ptrs = [int(codes.ctypes.data) for codes in series]
        global_nats = getattr(native, method)(
            data_ptrs,
            int(cond.ctypes.data),
            n,
            alpha_kind,
            alpha_value,
            k_override,
        )
    else:
        series, n = prepared
        data_ptrs = [int(codes.ctypes.data) for codes in series]
        global_nats = getattr(native, method)(
            data_ptrs, n, alpha_kind, alpha_value, k_override
        )
    return convert_result(global_nats, None, estimator.base)


def _bayes_mi_adapter(estimator, selected_backend):
    return _bayes(estimator, selected_backend, False)


def _bayes_cmi_adapter(estimator, selected_backend):
    return _bayes(estimator, selected_backend, True)


def register():
    """Register adapters for discrete mutual and conditional mutual information."""
    from ..estimators.mutual_information.ansb import (
        AnsbCMIEstimator,
        AnsbMIEstimator,
    )
    from ..estimators.mutual_information.bayes import (
        BayesCMIEstimator,
        BayesMIEstimator,
    )
    from ..estimators.mutual_information.bonachela import (
        BonachelaCMIEstimator,
        BonachelaMIEstimator,
    )
    from ..estimators.mutual_information.chao_shen import (
        ChaoShenCMIEstimator,
        ChaoShenMIEstimator,
    )
    from ..estimators.mutual_information.chao_wang_jost import (
        ChaoWangJostCMIEstimator,
        ChaoWangJostMIEstimator,
    )
    from ..estimators.mutual_information.discrete import (
        DiscreteCMIEstimator,
        DiscreteMIEstimator,
    )
    from ..estimators.mutual_information.grassberger import (
        GrassbergerCMIEstimator,
        GrassbergerMIEstimator,
    )
    from ..estimators.mutual_information.miller_madow import (
        MillerMadowCMIEstimator,
        MillerMadowMIEstimator,
    )
    from ..estimators.mutual_information.shrink import (
        ShrinkCMIEstimator,
        ShrinkMIEstimator,
    )
    from ..estimators.mutual_information.zhang import (
        ZhangCMIEstimator,
        ZhangMIEstimator,
    )

    operations = {
        DiscreteMIEstimator: _local_adapter("mi.discrete.mle", "mi_discrete_mle"),
        MillerMadowMIEstimator: _local_adapter(
            "mi.discrete.miller_madow", "mi_discrete_miller_madow"
        ),
        ShrinkMIEstimator: _local_adapter("mi.discrete.shrink", "mi_discrete_shrink"),
        GrassbergerMIEstimator: _local_adapter(
            "mi.discrete.grassberger", "mi_discrete_grassberger"
        ),
        ZhangMIEstimator: _local_adapter("mi.discrete.zhang", "mi_discrete_zhang"),
        AnsbMIEstimator: _ansb_adapter(False),
        BonachelaMIEstimator: _global_adapter(
            "mi.discrete.bonachela", "mi_discrete_bonachela"
        ),
        ChaoShenMIEstimator: _global_adapter(
            "mi.discrete.chao_shen", "mi_discrete_chao_shen"
        ),
        ChaoWangJostMIEstimator: _chao_wang_jost_adapter(False),
        BayesMIEstimator: _bayes_mi_adapter,
        DiscreteCMIEstimator: _local_adapter(
            "cmi.discrete.mle", "cmi_discrete_mle", True
        ),
        MillerMadowCMIEstimator: _local_adapter(
            "cmi.discrete.miller_madow", "cmi_discrete_miller_madow", True
        ),
        ShrinkCMIEstimator: _local_adapter(
            "cmi.discrete.shrink", "cmi_discrete_shrink", True
        ),
        GrassbergerCMIEstimator: _local_adapter(
            "cmi.discrete.grassberger", "cmi_discrete_grassberger", True
        ),
        ZhangCMIEstimator: _local_adapter(
            "cmi.discrete.zhang", "cmi_discrete_zhang", True
        ),
        AnsbCMIEstimator: _ansb_adapter(True),
        BonachelaCMIEstimator: _global_adapter(
            "cmi.discrete.bonachela", "cmi_discrete_bonachela", True
        ),
        ChaoShenCMIEstimator: _global_adapter(
            "cmi.discrete.chao_shen", "cmi_discrete_chao_shen", True
        ),
        ChaoWangJostCMIEstimator: _chao_wang_jost_adapter(True),
        BayesCMIEstimator: _bayes_cmi_adapter,
    }
    for estimator_type, adapter in operations.items():
        register_adapter(estimator_type, adapter)
