"""Adapters for native discrete transfer and conditional transfer entropy."""

from dataclasses import dataclass
from functools import partial

from numpy import empty, float64, integer, issubdtype

from ..utils.config import logger
from .common import (
    validate_space_stats,
    warn_ansb_space,
    warn_cwj_group,
)
from .descriptors import DescriptorRejection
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
    is_supported_base,
    validate_bayes_parameters,
)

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
_RESAMPLE_UNSUPPORTED = (
    "Native discrete transfer entropy cannot orchestrate "
    "source permutation or resampling."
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
_LOCAL_APPROACHES = frozenset({"mle", "miller_madow", "shrink", "grassberger", "zhang"})
_SPACE_COUNT = 4


@dataclass(frozen=True, slots=True)
class _PreparedTransfer:
    source: PreparedVariable
    dest: PreparedVariable
    cond: PreparedVariable | None
    n: int
    src_hist_len: int
    dest_hist_len: int
    cond_hist_len: int
    step_size: int
    local_length: int

    @property
    def source_wire(self):
        return self.source.wire

    @property
    def dest_wire(self):
        return self.dest.wire

    @property
    def cond_wire(self):
        return None if self.cond is None else self.cond.wire


@dataclass(frozen=True, slots=True)
class _PreparedBayesTransfer(_PreparedTransfer):
    alpha_kind: str
    alpha_value: float
    k_override: int | None


def _array_rows(values) -> int:
    if isinstance(values, tuple):
        return _array_rows(values[0]) if values else 0
    if values is None:
        return 0
    try:
        return int(values.shape[0])
    except AttributeError:
        return len(values)


def _raw_cond(estimator):
    getter = getattr(estimator, "_native_cond_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "cond", None)


def _positive_integers(values, message: str) -> tuple[int, ...]:
    if not all(issubdtype(type(value), integer) and value > 0 for value in values):
        raise ValueError(message)
    return tuple(int(value) for value in values)


def _history_parameters(estimator, kind: str) -> tuple[int, ...]:
    if kind == "te":
        src_hist, dest_hist, step = _positive_integers(
            (estimator.src_hist_len, estimator.dest_hist_len, estimator.step_size),
            _TE_POSITIVE,
        )
        return src_hist, dest_hist, 1, step
    src_hist, dest_hist, cond_hist, step = _positive_integers(
        (
            estimator.src_hist_len,
            estimator.dest_hist_len,
            estimator.cond_hist_len,
            estimator.step_size,
        ),
        _CTE_POSITIVE,
    )
    return src_hist, dest_hist, cond_hist, step


def _history_message(kind: str) -> str:
    return _TE_HISTORY if kind == "te" else _CTE_HISTORY


def _step_warning(kind: str) -> str:
    return _TE_STEP_WARNING if kind == "te" else _CTE_STEP_WARNING


def _resampling_requested(estimator) -> bool:
    return bool(
        getattr(estimator, "permute_src", False)
        or getattr(estimator, "resample_src", False)
    )


def _warn_step_size(
    src_hist: int,
    dest_hist: int,
    cond_hist: int,
    step: int,
    kind: str,
) -> None:
    if (
        step > 1
        and src_hist == 1
        and dest_hist == 1
        and (kind == "te" or cond_hist == 1)
    ):
        logger.warning(_step_warning(kind))


def _validate_transfer(estimator, *, kind: str) -> str | None:
    if not is_supported_base(estimator.base):
        return _BASE_UNSUPPORTED
    src_hist, dest_hist, cond_hist, step = _history_parameters(estimator, kind)
    if any(value > _I64_MAX for value in (src_hist, dest_hist, cond_hist, step)):
        return _INTEGER_RANGE
    n = _array_rows(getattr(estimator, "source", None))
    if n == 0:
        _warn_step_size(src_hist, dest_hist, cond_hist, step, kind)
        raise ValueError(_history_message(kind))
    if _resampling_requested(estimator):
        return _RESAMPLE_UNSUPPORTED
    max_delay = max(src_hist, dest_hist, cond_hist) * step
    if max_delay >= n:
        # Match the Python reference/Python fallback warning before the window
        # error. Emit only on this failing path; successful native calls warn
        # once during descriptor preparation.
        _warn_step_size(src_hist, dest_hist, cond_hist, step, kind)
        raise ValueError(_history_message(kind))
    return None


def _transfer_measure(kind: str) -> str:
    return "transfer entropy" if kind == "te" else "conditional transfer entropy"


def _transfer_bayes_parameters(estimator, kind: str):
    measure = _transfer_measure(kind)
    arrays = [getattr(estimator, "source", None), getattr(estimator, "dest", None)]
    if kind == "cte":
        arrays.append(_raw_cond(estimator))
    n_bound = max((_array_rows(values) for values in arrays), default=0)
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


def _validate_bayes_transfer(estimator, *, kind: str) -> str | None:
    reason = _validate_transfer(estimator, kind=kind)
    if reason is not None:
        return reason
    params, reason = _transfer_bayes_parameters(estimator, kind)
    if params is None:
        return reason
    return None


def _prepare_transfer(estimator, *, kind: str):
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` means Python handles it."""
    if not is_supported_base(estimator.base):
        return NOT_APPLICABLE
    src_hist, dest_hist, cond_hist, step = _history_parameters(estimator, kind)
    if any(value > _I64_MAX for value in (src_hist, dest_hist, cond_hist, step)):
        return NOT_APPLICABLE
    source = getattr(estimator, "source", None)
    dest = getattr(estimator, "dest", None)
    n = _array_rows(source)
    if _resampling_requested(estimator):
        return NOT_APPLICABLE
    max_delay = max(src_hist, dest_hist, cond_hist) * step

    prepared_source = prepare_variable(source)
    if isinstance(prepared_source, DescriptorRejection):
        return prepared_source
    prepared_dest = prepare_variable(dest)
    if isinstance(prepared_dest, DescriptorRejection):
        return prepared_dest
    if prepared_source.rows != n or prepared_dest.rows != n:
        return DescriptorRejection(
            "Native discrete transfer entropy requires equally sized arrays."
        )

    cond = None
    if kind == "cte":
        raw_cond = _raw_cond(estimator)
        if raw_cond is None:
            return NOT_APPLICABLE
        prepared_cond = prepare_variable(raw_cond)
        if isinstance(prepared_cond, DescriptorRejection):
            return prepared_cond
        if prepared_cond.rows != n:
            return DescriptorRejection(
                "Native discrete conditional transfer entropy requires equally "
                "sized arrays."
            )
        cond = prepared_cond

    _warn_step_size(src_hist, dest_hist, cond_hist, step, kind)

    local_length = (n - max_delay + step - 1) // step
    return _PreparedTransfer(
        source=prepared_source,
        dest=prepared_dest,
        cond=cond,
        n=n,
        src_hist_len=src_hist,
        dest_hist_len=dest_hist,
        cond_hist_len=cond_hist,
        step_size=step,
        local_length=local_length,
    )


def _prepare_bayes_transfer(estimator, *, kind: str):
    prepared = _prepare_transfer(estimator, kind=kind)
    if not isinstance(prepared, _PreparedTransfer):
        return prepared
    params, _ = _transfer_bayes_parameters(estimator, kind)
    if params is None:
        return NOT_APPLICABLE
    alpha_kind, alpha_value, k_override = params
    return _PreparedBayesTransfer(
        source=prepared.source,
        dest=prepared.dest,
        cond=prepared.cond,
        n=prepared.n,
        src_hist_len=prepared.src_hist_len,
        dest_hist_len=prepared.dest_hist_len,
        cond_hist_len=prepared.cond_hist_len,
        step_size=prepared.step_size,
        local_length=prepared.local_length,
        alpha_kind=alpha_kind,
        alpha_value=alpha_value,
        k_override=k_override,
    )


def _call_args(prepared: _PreparedTransfer, kind: str) -> tuple:
    if kind == "te":
        return (
            prepared.source_wire,
            prepared.dest_wire,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.step_size,
        )
    return (
        prepared.source_wire,
        prepared.dest_wire,
        prepared.cond_wire,
        prepared.src_hist_len,
        prepared.dest_hist_len,
        prepared.cond_hist_len,
        prepared.step_size,
    )


def _transfer_global_invoker(method: str, kind: str):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        return resolve(native)(*_call_args(prepared, kind))

    return invoke


def _transfer_local_invoker(method: str, kind: str):
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.local_length, dtype=float64)
        global_scaled = resolve(native)(
            *_call_args(prepared, kind),
            int(local_scaled.ctypes.data),
            scale,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _transfer_bayes_global(kind: str):
    method = "te_discrete_bayes_global" if kind == "te" else "cte_discrete_bayes_global"
    resolve = method_resolver(method)

    def invoke(native, prepared, estimator):
        return resolve(native)(
            *_call_args(prepared, kind),
            prepared.alpha_kind,
            prepared.alpha_value,
            prepared.k_override,
        )

    return invoke


def _validate_space_statistics(stats, entry_point: str):
    if not isinstance(stats, (tuple, list)) or len(stats) != _SPACE_COUNT:
        raise RuntimeError(
            f"Native {entry_point} entry point must return compact statistics "
            f"for all {_SPACE_COUNT} transfer-entropy spaces as "
            "(n, k, f1, f2) tuples."
        )
    return tuple(validate_space_stats(entry, entry_point) for entry in stats)


def _transfer_ansb_global(kind: str):
    method = "te_discrete_ansb_global" if kind == "te" else "cte_discrete_ansb_global"
    resolve = method_resolver(method)
    entry_point = (
        "ANSB transfer entropy" if kind == "te" else "ANSB conditional transfer entropy"
    )

    def invoke(native, prepared, estimator):
        result = resolve(native)(*_call_args(prepared, kind))
        global_nats, stats = validate_native_tuple(
            result, 2, entry_point, ("global_nats", "space_statistics")
        )
        space_stats = _validate_space_statistics(stats, entry_point)
        threshold = estimator.undersampled
        undefined = False
        for n, k, _f1, _f2 in space_stats:
            if warn_ansb_space(n, k, threshold) or n <= k:
                undefined = True
        if undefined:
            return float("nan")
        return global_nats

    return invoke


def _transfer_chao_wang_jost_global(kind: str):
    method = (
        "te_discrete_chao_wang_jost_global"
        if kind == "te"
        else "cte_discrete_chao_wang_jost_global"
    )
    resolve = method_resolver(method)
    entry_point = (
        "Chao-Wang-Jost transfer entropy"
        if kind == "te"
        else "Chao-Wang-Jost conditional transfer entropy"
    )

    def invoke(native, prepared, estimator):
        result = resolve(native)(*_call_args(prepared, kind))
        global_nats, stats = validate_native_tuple(
            result, 2, entry_point, ("global_nats", "space_statistics")
        )
        space_stats = _validate_space_statistics(stats, entry_point)
        for _n, _k, f1, f2 in space_stats:
            warn_cwj_group(f1, f2)
        return global_nats

    return invoke


def _transfer_names(approach: str, kind: str):
    family = "te.discrete" if kind == "te" else "cte.discrete"
    return native_names(family, approach)


def _register_transfer_operation(approach: str, estimator_type, kind: str):
    names = _transfer_names(approach, kind)
    with_local = approach in _LOCAL_APPROACHES
    if approach == "bayes":
        prepare = partial(_prepare_bayes_transfer, kind=kind)
        validate = partial(_validate_bayes_transfer, kind=kind)
        invoke_global = _transfer_bayes_global(kind)
    else:
        prepare = partial(_prepare_transfer, kind=kind)
        validate = partial(_validate_transfer, kind=kind)
        if approach == "ansb":
            invoke_global = _transfer_ansb_global(kind)
        elif approach == "chao_wang_jost":
            invoke_global = _transfer_chao_wang_jost_global(kind)
        else:
            invoke_global = _transfer_global_invoker(names.method("global"), kind)
    invoke_local = (
        _transfer_local_invoker(names.method("local"), kind) if with_local else None
    )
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

    te_classes = {
        "mle": DiscreteTEEstimator,
        "miller_madow": MillerMadowTEEstimator,
        "shrink": ShrinkTEEstimator,
        "grassberger": GrassbergerTEEstimator,
        "zhang": ZhangTEEstimator,
        "chao_shen": ChaoShenTEEstimator,
        "bonachela": BonachelaTEEstimator,
        "chao_wang_jost": ChaoWangJostTEEstimator,
        "ansb": AnsbTEEstimator,
        "bayes": BayesTEEstimator,
    }
    cte_classes = {
        "mle": DiscreteCTEEstimator,
        "miller_madow": MillerMadowCTEEstimator,
        "shrink": ShrinkCTEEstimator,
        "grassberger": GrassbergerCTEEstimator,
        "zhang": ZhangCTEEstimator,
        "chao_shen": ChaoShenCTEEstimator,
        "bonachela": BonachelaCTEEstimator,
        "chao_wang_jost": ChaoWangJostCTEEstimator,
        "ansb": AnsbCTEEstimator,
        "bayes": BayesCTEEstimator,
    }
    for approach, estimator_type in te_classes.items():
        _register_transfer_operation(approach, estimator_type, "te")
    for approach, estimator_type in cte_classes.items():
        _register_transfer_operation(approach, estimator_type, "cte")
