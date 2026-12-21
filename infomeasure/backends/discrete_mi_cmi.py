"""Adapters for native discrete mutual and conditional mutual information."""

from dataclasses import dataclass
from functools import partial
from math import isfinite, isinf

from numpy import empty, float64, isnan, mean, ndarray, stack, unique

from ..utils.config import logger
from .common import (
    convert_result,
    factorize_discrete,
    native_for,
    unsupported,
    warn_ansb_space,
    warn_cwj_group,
)
from .models import NOT_APPLICABLE, BackendResult, LocalResult
from .protocol import (
    NativeArray,
    NativeOperation,
    native_arrays,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .registry import register_adapter
from .validation import (
    INT64_MAX,
    USIZE_MAX,
    bayes_alpha_kind,
    is_supported_base,
)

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
    if not is_supported_base(estimator.base):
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
        if warn_ansb_space(n, k, threshold):
            undefined = True
    if undefined:
        return BackendResult(float("nan"), None, "rust")

    data_ptrs = [int(codes.ctypes.data) for codes in series]
    if cmi:
        global_nats = native.cmi_discrete_ansb(data_ptrs, int(cond.ctypes.data), n)
    else:
        global_nats = native.mi_discrete_ansb(data_ptrs, n)
    return convert_result(global_nats, None, estimator.base)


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
        warn_cwj_group(int((counts == 1).sum()), int((counts == 2).sum()))

    data_ptrs = [int(codes.ctypes.data) for codes in series]
    if cmi:
        global_nats = native.cmi_discrete_chao_wang_jost(
            data_ptrs, int(cond.ctypes.data), n
        )
    else:
        global_nats = native.mi_discrete_chao_wang_jost(data_ptrs, n)
    return convert_result(global_nats, None, estimator.base)


def _bayes_alpha_kind(alpha):
    return bayes_alpha_kind(alpha, case_mismatch_error=True, overflow_to_none=True)


def _validate_bayes_mi_parameters(raw_alpha, k_value, n_bound, measure):
    """Validate shared Bayes MI/CMI args; return ((params), reason)."""
    alpha_spec = _bayes_alpha_kind(raw_alpha)
    if alpha_spec is None:
        return None, f"Native Bayes {measure} cannot represent this alpha in f64."
    alpha_kind, alpha_value = alpha_spec

    k_override = k_value
    if k_override is not None:
        if k_override > USIZE_MAX:
            return None, f"Native Bayes {measure} cannot represent K outside usize."
        k_override = int(k_override)
    k_bound = max(n_bound, k_override or 0, 1)

    if isinstance(raw_alpha, int) and not isinstance(raw_alpha, bool):
        # Python/NumPy adds this int to int64 counts. Values beyond the safe
        # int64 range overflow in NumPy (NaN near the boundary, OverflowError
        # above int64), so fall back to Python for exact behavior.
        if raw_alpha > INT64_MAX - n_bound:
            return (
                None,
                f"Native Bayes {measure} cannot safely represent this Python int alpha.",
            )

    if alpha_kind == "value":
        # Core Bayes skips non-positive probabilities while Python yields NaN
        # for non-finite or negative numeric alpha; keep those on Python.
        if not isfinite(alpha_value) or alpha_value < 0:
            return (
                None,
                f"Native Bayes {measure} requires finite non-negative numeric alpha.",
            )
        if isinf(alpha_value * k_bound) or isinf(alpha_value + k_bound):
            return None, f"Native Bayes {measure} alpha would overflow in f64."

    return (alpha_kind, alpha_value, k_override), None


def _bayes(estimator, selected_backend, cmi):
    fallback = _preflight_fallback(estimator, selected_backend, cmi)
    if fallback is not None:
        return fallback
    measure = "conditional mutual information" if cmi else "mutual information"
    lengths = [len(var) for var in estimator.data]
    cond = getattr(estimator, "cond", None)
    if cond is not None:
        lengths.append(len(cond))
    n_bound = max(lengths) if lengths else 0
    params, reason = _validate_bayes_mi_parameters(
        estimator.alpha, estimator.K, n_bound, measure
    )
    if params is None:
        return _fallback_to_python(estimator, selected_backend, reason)
    alpha_kind, alpha_value, k_override = params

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


@dataclass(frozen=True)
class _PreparedMI:
    series: tuple[NativeArray, ...]
    cond: NativeArray | None
    n: int


@dataclass(frozen=True)
class _PreparedBayesMI(_PreparedMI):
    alpha_kind: str
    alpha_value: float
    k_override: int | None


def _descriptor_args(descriptors):
    return tuple(
        (buffer.address, buffer.length, buffer.dtype) for buffer in descriptors
    )


def _cond_args(cond):
    return (cond.address, cond.length, cond.dtype)


def _raw_mi_arrays(estimator, cmi):
    data = estimator.data
    if cmi:
        if len(data) != 2:
            return None
        arrays = (data[0], data[1], estimator.cond)
    else:
        arrays = tuple(data)
    if not arrays or any(not isinstance(array, ndarray) for array in arrays):
        return None
    return arrays


def _prepare_mi_series(estimator, cmi):
    arrays = _raw_mi_arrays(estimator, cmi)
    if arrays is None:
        return NOT_APPLICABLE
    if not is_supported_base(estimator.base):
        return NOT_APPLICABLE
    descriptors = native_arrays(arrays)
    if descriptors is None:
        return NOT_APPLICABLE
    n = descriptors[0].length
    if any(buffer.length != n for buffer in descriptors):
        return NOT_APPLICABLE
    if cmi:
        return _PreparedMI(descriptors[:2], descriptors[2], n)
    return _PreparedMI(descriptors, None, n)


def _prepare_bayes_mi(estimator, cmi):
    prepared = _prepare_mi_series(estimator, cmi)
    if prepared is NOT_APPLICABLE:
        return NOT_APPLICABLE
    measure = "conditional mutual information" if cmi else "mutual information"
    params, _ = _validate_bayes_mi_parameters(
        estimator.alpha, estimator.K, prepared.n, measure
    )
    if params is None:
        return NOT_APPLICABLE
    alpha_kind, alpha_value, k_override = params
    return _PreparedBayesMI(
        prepared.series,
        prepared.cond,
        prepared.n,
        alpha_kind,
        alpha_value,
        k_override,
    )


def _mi_call_args(prepared, cmi):
    series_args = _descriptor_args(prepared.series)
    if cmi:
        return (series_args, _cond_args(prepared.cond), prepared.n)
    return (series_args, prepared.n)


def _mi_global_invoker(method, cmi):
    def invoke(native, prepared, estimator):
        return getattr(native, method)(*_mi_call_args(prepared, cmi))

    return invoke


def _mi_local_invoker(method, cmi):
    def invoke(native, prepared, estimator):
        local_nats = empty(prepared.n, dtype=float64)
        global_nats = getattr(native, method)(
            *_mi_call_args(prepared, cmi), int(local_nats.ctypes.data)
        )
        return LocalResult(local_nats, global_nats)

    return invoke


def _mi_bayes_global(native, prepared, estimator, cmi):
    method = "cmi_discrete_bayes_global" if cmi else "mi_discrete_bayes_global"
    return getattr(native, method)(
        *_mi_call_args(prepared, cmi),
        prepared.alpha_kind,
        prepared.alpha_value,
        prepared.k_override,
    )


def _mi_ansb_global(native, prepared, estimator, cmi):
    """Run MI/CMI ANSB with Python-owned warning/undefined handling.

    Native descriptor contract: returns ``(global_nats, k_values)`` where
    ``k_values`` has one unique-count entry per legacy space (marginal series
    and joint for MI; ``(X,Z)``, ``(Y,Z)``, ``(X,Y,Z)`` and ``Z`` for CMI).
    The native call must be safe when any space has no coincidences (N == K),
    e.g. return a non-finite scalar; Python discards it and returns NaN after
    emitting the existing warnings.
    """
    method = "cmi_discrete_ansb_global" if cmi else "mi_discrete_ansb_global"
    result = getattr(native, method)(*_mi_call_args(prepared, cmi))
    global_nats, k_values = validate_native_tuple(
        result, 2, "ANSB MI/CMI", ("global_nats", "k_values")
    )
    threshold = estimator.undersampled
    undefined = False
    for k in k_values:
        if warn_ansb_space(prepared.n, k, threshold):
            undefined = True
    if undefined:
        return float("nan")
    return global_nats


def _mi_chao_wang_jost_global(native, prepared, estimator, cmi):
    """Run MI/CMI CWJ with native diagnostic tuple contract.

    Native descriptor contract: returns ``(global_nats, group_stats)`` with
    one ``(f1, f2)`` singleton/doubleton pair per legacy space; Python owns
    the warning text.
    """
    method = (
        "cmi_discrete_chao_wang_jost_global"
        if cmi
        else "mi_discrete_chao_wang_jost_global"
    )
    result = getattr(native, method)(*_mi_call_args(prepared, cmi))
    global_nats, group_stats = validate_native_tuple(
        result, 2, "Chao-Wang-Jost MI/CMI", ("global_nats", "group_stats")
    )
    for f1, f2 in group_stats:
        warn_cwj_group(f1, f2)
    return global_nats


_LOCAL_MI_APPROACHES = frozenset(
    {"mle", "miller_madow", "shrink", "grassberger", "zhang"}
)


def _mi_cmi_names(approach, cmi):
    family = "cmi.discrete" if cmi else "mi.discrete"
    return native_names(family, approach)


def _register_mi_cmi_operation(approach, estimator_type, cmi):
    names = _mi_cmi_names(approach, cmi)
    prepare = (
        partial(_prepare_bayes_mi, cmi=cmi)
        if approach == "bayes"
        else partial(_prepare_mi_series, cmi=cmi)
    )
    local_capability = None
    if approach in _LOCAL_MI_APPROACHES:
        invoke_global = _mi_global_invoker(names.method("global"), cmi)
        invoke_local = _mi_local_invoker(names.method("local"), cmi)
        local_capability = names.local_capability
    else:
        invoke_local = None
        if approach == "bayes":
            invoke_global = partial(_mi_bayes_global, cmi=cmi)
        elif approach == "ansb":
            invoke_global = partial(_mi_ansb_global, cmi=cmi)
        elif approach == "chao_wang_jost":
            invoke_global = partial(_mi_chao_wang_jost_global, cmi=cmi)
        else:
            invoke_global = _mi_global_invoker(names.method("global"), cmi)
    register_operation(
        NativeOperation(
            estimator_type=estimator_type,
            capability=names.root,
            prepare=prepare,
            invoke_global=invoke_global,
            invoke_local=invoke_local,
            global_capability=names.global_capability,
            local_capability=local_capability,
        )
    )


def _legacy_mi_cmi_adapter(approach, cmi):
    names = _mi_cmi_names(approach, cmi)
    if approach in _LOCAL_MI_APPROACHES:
        return _local_adapter(names.root, names.method_prefix, cmi)
    if approach in ("bonachela", "chao_shen"):
        return _global_adapter(names.root, names.method_prefix, cmi)
    if approach in ("ansb", "chao_wang_jost", "bayes"):
        legacy_fn = {
            "ansb": _ansb,
            "chao_wang_jost": _chao_wang_jost,
            "bayes": _bayes,
        }[approach]
        return partial(legacy_fn, cmi=cmi)
    raise ValueError(f"Unknown discrete MI/CMI approach: {approach!r}")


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

    approach_classes = {
        "mle": (DiscreteMIEstimator, DiscreteCMIEstimator),
        "miller_madow": (MillerMadowMIEstimator, MillerMadowCMIEstimator),
        "shrink": (ShrinkMIEstimator, ShrinkCMIEstimator),
        "grassberger": (GrassbergerMIEstimator, GrassbergerCMIEstimator),
        "zhang": (ZhangMIEstimator, ZhangCMIEstimator),
        "ansb": (AnsbMIEstimator, AnsbCMIEstimator),
        "bonachela": (BonachelaMIEstimator, BonachelaCMIEstimator),
        "chao_shen": (ChaoShenMIEstimator, ChaoShenCMIEstimator),
        "chao_wang_jost": (ChaoWangJostMIEstimator, ChaoWangJostCMIEstimator),
        "bayes": (BayesMIEstimator, BayesCMIEstimator),
    }

    # Protocol operations first; legacy fallbacks below retain their previous
    # (all MI, then all CMI) registration ordering.
    for approach, (mi_class, cmi_class) in approach_classes.items():
        _register_mi_cmi_operation(approach, mi_class, False)
        _register_mi_cmi_operation(approach, cmi_class, True)
    for cmi, class_index in ((False, 0), (True, 1)):
        for approach, classes in approach_classes.items():
            register_adapter(
                classes[class_index], _legacy_mi_cmi_adapter(approach, cmi)
            )
