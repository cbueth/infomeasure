"""Adapters for native discrete mutual and conditional mutual information."""

from dataclasses import dataclass
from functools import partial

from numpy import empty, float64

from .common import (
    raw_discrete_inputs,
    warn_ansb_space,
    warn_cwj_group,
)
from .descriptors import DescriptorRejection
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .preparation import (
    PreparedVariable,
    prepare_variable,
    prepare_variables,
)
from .protocol import (
    NativeOperation,
    native_names,
    register_operation,
    validate_native_tuple,
)
from .validation import (
    is_supported_base,
    validate_bayes_parameters,
    validate_observations,
    validate_supported_base,
)

_LOCAL_APPROACHES = frozenset({"mle", "miller_madow", "shrink", "grassberger", "zhang"})
_DEDICATED_MI_APPROACHES = frozenset({"mle", "miller_madow"})


@dataclass(frozen=True)
class _PreparedMI:
    series: tuple[PreparedVariable, ...]
    cond: PreparedVariable | None
    n: int

    @property
    def series_wire(self):
        return tuple(variable.wire for variable in self.series)


@dataclass(frozen=True)
class _PreparedBayesMI(_PreparedMI):
    alpha_kind: str
    alpha_value: float
    k_override: int | None


def _raw_data_arrays(estimator):
    try:
        raw = raw_discrete_inputs(estimator)
    except AttributeError:
        raw = None
    if raw is None:
        raw = getattr(estimator, "data", None)
    if raw is None:
        return None
    return raw if isinstance(raw, tuple) else tuple(raw)


def _missing_observations_reason(estimator):
    if hasattr(estimator, "_native_raw_inputs"):
        return validate_observations(estimator)
    return (
        "Native discrete estimator requires observations, not counts or probabilities."
    )


def _raw_cond(estimator):
    getter = getattr(estimator, "_native_cond_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "cond", None)


def _array_rows(values):
    if isinstance(values, tuple):
        return _array_rows(values[0]) if values else 0
    return len(values)


def _condition_ndim(cond):
    if isinstance(cond, tuple):
        return None
    return getattr(cond, "ndim", None)


def _validate_mi_base(estimator):
    reason = validate_supported_base(
        estimator.base, measure="discrete mutual information"
    )
    if reason is not None:
        return reason
    raw = _raw_data_arrays(estimator)
    if raw is None:
        return _missing_observations_reason(estimator)
    if len(raw) < 2:
        return "Native discrete mutual information requires at least two data arrays."
    return None


def _validate_cmi_base(estimator):
    reason = validate_supported_base(
        estimator.base, measure="discrete conditional mutual information"
    )
    if reason is not None:
        return reason
    raw = _raw_data_arrays(estimator)
    if raw is None:
        return _missing_observations_reason(estimator)
    if len(raw) != 2:
        return (
            "Native discrete conditional mutual information requires exactly "
            "two data arrays plus the conditioning data."
        )
    cond = _raw_cond(estimator)
    if cond is None:
        return (
            "Native discrete conditional mutual information requires conditioning data."
        )
    if (
        not getattr(estimator, "_cond_joint_supported", True)
        and getattr(cond, "ndim", 1) != 1
    ):
        return (
            "Native discrete conditional mutual information requires a "
            "one-dimensional conditioning variable."
        )
    return None


def _validate_mi(estimator):
    return _validate_mi_base(estimator)


def _validate_dedicated_mi(estimator):
    reason = _validate_mi_base(estimator)
    if reason is not None:
        return reason
    raw = _raw_data_arrays(estimator)
    ndims = {
        getattr(values, "ndim", None)
        for values in raw
        if getattr(values, "ndim", None) is not None
    }
    if 1 in ndims and len(ndims) > 1:
        return (
            "Native discrete mutual information does not support mixed "
            "one-dimensional and multi-dimensional variables for this approach."
        )
    return None


def _validate_cmi(estimator):
    return _validate_cmi_base(estimator)


def _validate_miller_madow_cmi(estimator):
    reason = _validate_cmi_base(estimator)
    if reason is not None:
        return reason
    if _condition_ndim(_raw_cond(estimator)) != 1:
        return (
            "Native discrete Miller-Madow conditional mutual information "
            "requires a one-dimensional conditioning variable."
        )
    return None


def _bayes_parameters(estimator, cmi):
    measure = "conditional mutual information" if cmi else "mutual information"
    raw = _raw_data_arrays(estimator) or ()
    lengths = [_array_rows(values) for values in raw]
    if cmi:
        cond = _raw_cond(estimator)
        if cond is not None:
            lengths.append(_array_rows(cond))
    n_bound = max(lengths) if lengths else 0
    numeric_reason = (
        f"Native Bayes {measure} requires finite non-negative numeric alpha."
    )
    overflow_reason = f"Native Bayes {measure} alpha would overflow in f64."
    try:
        return validate_bayes_parameters(
            estimator.alpha,
            getattr(estimator, "K", None),
            measure=measure,
            n_bound=n_bound,
            numeric_as_float=True,
            numeric_reason=numeric_reason,
            overflow_reason=overflow_reason,
            count_first=False,
        )
    except OverflowError:
        return None, f"Native Bayes {measure} cannot represent this alpha in f64."


def _validate_bayes_mi(estimator):
    reason = _validate_mi(estimator)
    if reason is not None:
        return reason
    params, reason = _bayes_parameters(estimator, False)
    if params is None:
        return reason
    return None


def _validate_bayes_cmi(estimator):
    reason = _validate_cmi(estimator)
    if reason is not None:
        return reason
    params, reason = _bayes_parameters(estimator, True)
    if params is None:
        return reason
    return None


def _prepare_mi_series(estimator, cmi):
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` defers to Python."""
    if not is_supported_base(estimator.base):
        return NOT_APPLICABLE
    raw = _raw_data_arrays(estimator)
    if raw is None:
        return NOT_APPLICABLE

    if cmi:
        if len(raw) != 2:
            return NOT_APPLICABLE
        cond = _raw_cond(estimator)
        if cond is None:
            return NOT_APPLICABLE
        prepared_series, rejection = prepare_variables(raw)
        if rejection is not None:
            return rejection
        prepared_cond = prepare_variable(cond)
        if isinstance(prepared_cond, DescriptorRejection):
            return prepared_cond
        n = prepared_series[0].rows
        if prepared_cond.rows != n or any(
            item.rows != n for item in prepared_series[1:]
        ):
            return DescriptorRejection(
                "Native discrete conditional mutual information requires "
                "equally sized arrays."
            )
        return _PreparedMI(prepared_series, prepared_cond, n)

    if len(raw) < 2:
        return NOT_APPLICABLE
    prepared_series, rejection = prepare_variables(raw)
    if rejection is not None:
        return rejection
    n = prepared_series[0].rows
    if any(item.rows != n for item in prepared_series[1:]):
        return DescriptorRejection(
            "Native discrete mutual information requires equally sized arrays."
        )
    return _PreparedMI(prepared_series, None, n)


def _prepare_bayes_mi(estimator, cmi):
    prepared = _prepare_mi_series(estimator, cmi)
    if not isinstance(prepared, _PreparedMI):
        return prepared
    params, _ = _bayes_parameters(estimator, cmi)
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
    if cmi:
        return (prepared.series_wire, prepared.cond.wire)
    return (prepared.series_wire,)


def _mi_global_invoker(method, cmi):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        return resolve(native)(*_mi_call_args(prepared, cmi))

    return invoke


def _mi_local_invoker(method, cmi):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.n, dtype=float64)
        global_scaled = resolve(native)(
            *_mi_call_args(prepared, cmi),
            int(local_scaled.ctypes.data),
            scale,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _mi_bayes_global(cmi):
    method = "cmi_discrete_bayes_global" if cmi else "mi_discrete_bayes_global"
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        return resolve(native)(
            *_mi_call_args(prepared, cmi),
            prepared.alpha_kind,
            prepared.alpha_value,
            prepared.k_override,
        )

    return invoke


def _mi_ansb_global(cmi):
    """Run MI/CMI ANSB with Python-owned warning/undefined handling.

    Native contract: returns ``(global_nats, k_values)`` with one unique-count
    entry per legacy entropy space (marginal series and joint for MI;
    ``(X, Z)``, ``(Y, Z)``, ``(X, Y, Z)`` and ``Z`` for CMI). The native call
    is safe when any space has no coincidences (returns NaN), so the core
    warning latch stays untouched and Python owns all warnings.
    """
    method = "cmi_discrete_ansb_global" if cmi else "mi_discrete_ansb_global"
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        result = resolve(native)(*_mi_call_args(prepared, cmi))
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

    return invoke


def _mi_chao_wang_jost_global(cmi):
    """Run MI/CMI CWJ with native warning-metadata contract.

    Native contract: returns ``(global_nats, group_stats)`` with one
    ``(f1, f2)`` singleton/doubleton pair per legacy entropy space; Python
    owns the warning text.
    """
    method = (
        "cmi_discrete_chao_wang_jost_global"
        if cmi
        else "mi_discrete_chao_wang_jost_global"
    )
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        result = resolve(native)(*_mi_call_args(prepared, cmi))
        global_nats, group_stats = validate_native_tuple(
            result, 2, "Chao-Wang-Jost MI/CMI", ("global_nats", "group_stats")
        )
        for pair in group_stats:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise RuntimeError(
                    "Native Chao-Wang-Jost MI/CMI entry point must return "
                    "(global_nats, group_stats) with (f1, f2) pairs."
                )
            f1, f2 = pair
            warn_cwj_group(f1, f2)
        return global_nats

    return invoke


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
    with_local = approach in _LOCAL_APPROACHES
    if approach == "bayes":
        invoke_global = _mi_bayes_global(cmi)
    elif approach == "ansb":
        invoke_global = _mi_ansb_global(cmi)
    elif approach == "chao_wang_jost":
        invoke_global = _mi_chao_wang_jost_global(cmi)
    else:
        invoke_global = _mi_global_invoker(names.method("global"), cmi)
    invoke_local = _mi_local_invoker(names.method("local"), cmi) if with_local else None
    if approach == "bayes":
        validate = _validate_bayes_cmi if cmi else _validate_bayes_mi
    elif cmi and approach == "miller_madow":
        validate = _validate_miller_madow_cmi
    elif not cmi and approach in _DEDICATED_MI_APPROACHES:
        validate = _validate_dedicated_mi
    else:
        validate = _validate_cmi if cmi else _validate_mi
    register_operation(
        NativeOperation(
            estimator_type=estimator_type,
            capability=names.root,
            prepare=prepare,
            invoke_global=invoke_global,
            invoke_local=invoke_local,
            global_capability=names.global_capability,
            local_capability=names.local_capability if with_local else None,
            validate=validate,
            scaled_locals=with_local,
        )
    )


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

    for approach, (mi_class, cmi_class) in approach_classes.items():
        _register_mi_cmi_operation(approach, mi_class, False)
        _register_mi_cmi_operation(approach, cmi_class, True)
