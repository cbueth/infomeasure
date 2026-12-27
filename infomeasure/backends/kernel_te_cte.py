"""Adapters for native kernel transfer and conditional transfer entropy operations.

The Rust binding evaluates kernel TE and CTE from typed continuous descriptors
using the core runtime-dimensional TE/CTE APIs, including dynamic history/step
embedding. Python keeps O(1) metadata validation, exact history/max-delay
errors and step warnings, bandwidth, kernel and worker validation, base/scale
protocol handling, dimension/bandwidth fallback policy, resampling rejection
and pre-call fallback decisions. Constructor inputs arrive after Python has
applied `prop_time`/offset slicing and before any further conversion. The
adapter avoids value scans, copies, casts, ``column_stack``, embedding arrays
and KDE helpers on native paths. Dimensions above 32 per embedded density space
return a soft rejection so ``auto`` keeps Python reference behavior and explicit
``rust`` raises a clear unsupported error. Resampling flags also return a soft
rejection with a clear warning under ``auto`` and an unsupported error under
explicit ``rust``; statistical tests remain Python-owned. Non-finite numeric
values are rejected by Rust with a clear error.
"""

from dataclasses import dataclass

from numpy import empty, float64, integer, issubdtype, ndarray

from ..utils.config import logger
from .descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from .kernel_entropy import (
    _MAX_DIMENSION,
    _dimension_rejection,
    _extreme_bandwidth_rejection,
    _first_descriptor_rejection,
    _is_0d,
    _is_zero_column_nonempty,
    _parse_bandwidth,
    _policy_rejection,
    _shape_rejection,
    _validate_kernel,
    _worker_policy_request,
    _worker_request,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .validation import validate_supported_base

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
_TE_NAMES = NativeNames("te.kernel", "kernel_te")
_CTE_NAMES = NativeNames("cte.kernel", "kernel_cte")


@dataclass(frozen=True, slots=True)
class _PreparedKernelTE:
    source: NativeGroup
    dest: NativeGroup
    n: int
    src_hist_len: int
    dest_hist_len: int
    step_size: int
    local_length: int
    bandwidth: float
    kernel: str
    workers: int | None
    cond_hist_len: int = 1

    @property
    def source_wire(self):
        return self.source.wire

    @property
    def dest_wire(self):
        return self.dest.wire

    @property
    def cond_wire(self):
        return None

    @property
    def cond(self):
        return None

    @property
    def rows(self) -> int:
        return self.n


@dataclass(frozen=True, slots=True)
class _PreparedKernelCTE:
    source: NativeGroup
    dest: NativeGroup
    cond: NativeGroup
    n: int
    src_hist_len: int
    dest_hist_len: int
    cond_hist_len: int
    step_size: int
    local_length: int
    bandwidth: float
    kernel: str
    workers: int | None

    @property
    def source_wire(self):
        return self.source.wire

    @property
    def dest_wire(self):
        return self.dest.wire

    @property
    def cond_wire(self):
        return self.cond.wire

    @property
    def rows(self) -> int:
        return self.n


def _measure(kind: str) -> str:
    return (
        "kernel transfer entropy"
        if kind == "te"
        else "kernel conditional transfer entropy"
    )


def _validate_kernel_te(estimator):
    return validate_supported_base(estimator.base, measure="kernel transfer entropy")


def _validate_kernel_cte(estimator):
    return validate_supported_base(
        estimator.base, measure="kernel conditional transfer entropy"
    )


def _raw_source(estimator):
    getter = getattr(estimator, "_native_source_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "source", None)


def _raw_dest(estimator):
    getter = getattr(estimator, "_native_dest_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "dest", None)


def _raw_cond(estimator):
    getter = getattr(estimator, "_native_cond_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "cond", None)


def _array_rows(value):
    if isinstance(value, ndarray):
        return int(value.shape[0]) if value.ndim >= 1 else 0
    if isinstance(value, tuple) and value:
        return _array_rows(value[0])
    try:
        return len(value)
    except TypeError:
        return None


def _positive_integers(values, message: str) -> tuple[int, ...]:
    if not all(issubdtype(type(value), integer) and value > 0 for value in values):
        raise ValueError(message)
    return tuple(int(value) for value in values)


def _history_parameters(estimator, kind: str) -> tuple[int, int, int, int]:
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


def _step_warning_condition(
    src_hist: int,
    dest_hist: int,
    cond_hist: int,
    step: int,
    kind: str,
) -> bool:
    return (
        step > 1
        and src_hist == 1
        and dest_hist == 1
        and (kind == "te" or cond_hist == 1)
    )


def _raw_step_warning_condition(estimator, kind: str) -> bool:
    """Evaluate Python's TE warning condition before positive-int validation."""
    try:
        return bool(
            estimator.step_size > 1
            and estimator.src_hist_len == 1
            and estimator.dest_hist_len == 1
            and (kind == "te" or estimator.cond_hist_len == 1)
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _emit_step_warning(warn: bool, kind: str) -> None:
    if warn:
        logger.warning(_step_warning(kind))


def _row_count_rejection(
    rows: tuple[int, ...], measure: str
) -> DescriptorRejection | None:
    if not rows or any(row != rows[0] for row in rows[1:]):
        detail = (
            "all data and conditioning arrays"
            if measure == "kernel conditional transfer entropy"
            else "all data arrays"
        )
        return _policy_rejection(
            f"Native {measure} requires {detail} to have the same number of rows."
        )
    return None


def _resampling_rejection(measure: str):
    return _policy_rejection(
        f"Native {measure} cannot orchestrate source permutation or resampling."
    )


def _prepare_transfer(estimator, *, kind: str):
    """O(1) descriptor preparation; ``NOT_APPLICABLE`` means Python handles it."""
    measure = _measure(kind)
    source = _raw_source(estimator)
    dest = _raw_dest(estimator)
    if source is None or dest is None:
        return NOT_APPLICABLE
    cond = _raw_cond(estimator) if kind == "cte" else None
    if kind == "cte" and cond is None:
        return NOT_APPLICABLE
    arrays = (source, dest) if kind == "te" else (source, dest, cond)
    if any(_is_0d(value) for value in arrays):
        return _shape_rejection(measure)
    raw_step_warning = (
        _raw_step_warning_condition(estimator, kind) if kind == "te" else False
    )
    if kind == "te":
        try:
            src_hist, dest_hist, cond_hist, step = _history_parameters(estimator, kind)
        except Exception:
            _emit_step_warning(raw_step_warning, kind)
            raise
        step_warning = _step_warning_condition(
            src_hist, dest_hist, cond_hist, step, kind
        )
    else:
        src_hist, dest_hist, cond_hist, step = _history_parameters(estimator, kind)
        step_warning = _step_warning_condition(
            src_hist, dest_hist, cond_hist, step, kind
        )
    n = _array_rows(source)
    if n is None:
        return NOT_APPLICABLE
    max_hist = max(src_hist, dest_hist, cond_hist)
    max_delay = max_hist * step
    if n == 0 or max_delay >= n:
        _emit_step_warning(step_warning, kind)
        raise ValueError(_history_message(kind))
    try:
        bandwidth, bandwidth_rejection = _parse_bandwidth(estimator.bandwidth, measure)
    except Exception:
        _emit_step_warning(step_warning, kind)
        raise
    try:
        kernel = _validate_kernel(estimator.kernel)
    except Exception:
        _emit_step_warning(step_warning, kind)
        raise
    if any(_is_zero_column_nonempty(value) for value in arrays):
        return _shape_rejection(measure)
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    descriptors = [continuous_variable_descriptor(value) for value in arrays]
    rejection = _first_descriptor_rejection(descriptors)
    if rejection is not None:
        if rejection.hard:
            _emit_step_warning(step_warning, kind)
        return rejection
    if _resampling_requested(estimator):
        return _resampling_rejection(measure)
    row_rejection = _row_count_rejection(
        tuple(descriptor.rows for descriptor in descriptors), measure
    )
    if row_rejection is not None:
        return row_rejection
    src_cols = descriptors[0].column_count
    dest_cols = descriptors[1].column_count
    cond_cols = descriptors[2].column_count if kind == "cte" else 0
    embedded_dimension = (
        src_cols * src_hist + dest_cols * dest_hist + dest_cols + cond_cols * cond_hist
    )
    if embedded_dimension > _MAX_DIMENSION:
        return _dimension_rejection(measure)
    if worker_rejection is not None:
        return worker_rejection
    if bandwidth_rejection is not None:
        return bandwidth_rejection
    local_length = (n - max_delay + step - 1) // step
    scale_rejection = _extreme_bandwidth_rejection(
        bandwidth,
        kernel,
        embedded_dimension,
        local_length,
        measure,
    )
    if scale_rejection is not None:
        return scale_rejection
    _emit_step_warning(step_warning, kind)
    if kind == "te":
        return _PreparedKernelTE(
            source=descriptors[0],
            dest=descriptors[1],
            n=n,
            src_hist_len=src_hist,
            dest_hist_len=dest_hist,
            step_size=step,
            local_length=local_length,
            bandwidth=bandwidth,
            kernel=kernel,
            workers=workers,
        )
    return _PreparedKernelCTE(
        source=descriptors[0],
        dest=descriptors[1],
        cond=descriptors[2],
        n=n,
        src_hist_len=src_hist,
        dest_hist_len=dest_hist,
        cond_hist_len=cond_hist,
        step_size=step,
        local_length=local_length,
        bandwidth=bandwidth,
        kernel=kernel,
        workers=workers,
    )


def _prepare_kernel_te(estimator):
    """O(1) descriptor preparation for kernel transfer entropy."""
    return _prepare_transfer(estimator, kind="te")


def _prepare_kernel_cte(estimator):
    """O(1) descriptor preparation for kernel conditional transfer entropy."""
    return _prepare_transfer(estimator, kind="cte")


def _te_global_invoker():
    resolve = method_resolver(_TE_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.step_size,
            prepared.bandwidth,
            prepared.kernel,
            prepared.workers,
        )

    return invoke


def _te_local_invoker():
    resolve = method_resolver(_TE_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.local_length, dtype=float64)
        global_scaled = resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.step_size,
            prepared.bandwidth,
            prepared.kernel,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _cte_global_invoker():
    resolve = method_resolver(_CTE_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.cond_wire,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.cond_hist_len,
            prepared.step_size,
            prepared.bandwidth,
            prepared.kernel,
            prepared.workers,
        )

    return invoke


def _cte_local_invoker():
    resolve = method_resolver(_CTE_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.local_length, dtype=float64)
        global_scaled = resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.cond_wire,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.cond_hist_len,
            prepared.step_size,
            prepared.bandwidth,
            prepared.kernel,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def register():
    """Register native kernel TE and CTE operations."""
    from ..estimators.transfer_entropy.kernel import (
        KernelCTEEstimator,
        KernelTEEstimator,
    )

    register_operation(
        NativeOperation(
            estimator_type=KernelTEEstimator,
            capability=_TE_NAMES.root,
            prepare=_prepare_kernel_te,
            invoke_global=_te_global_invoker(),
            invoke_local=_te_local_invoker(),
            global_capability=_TE_NAMES.global_capability,
            local_capability=_TE_NAMES.local_capability,
            validate=_validate_kernel_te,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=KernelCTEEstimator,
            capability=_CTE_NAMES.root,
            prepare=_prepare_kernel_cte,
            invoke_global=_cte_global_invoker(),
            invoke_local=_cte_local_invoker(),
            global_capability=_CTE_NAMES.global_capability,
            local_capability=_CTE_NAMES.local_capability,
            validate=_validate_kernel_cte,
        )
    )
