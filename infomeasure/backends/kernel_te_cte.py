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

from numpy import empty, float64

from .descriptors import NativeGroup, continuous_variable_descriptor
from .kernel_entropy import (
    _MAX_DIMENSION,
    _dimension_rejection,
    _extreme_bandwidth_rejection,
    _first_descriptor_rejection,
    _is_0d,
    _is_zero_column_nonempty,
    _parse_bandwidth,
    _shape_rejection,
    _validate_kernel,
    _worker_policy_request,
    _worker_request,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .transfer_common import (
    _array_rows,
    _emit_step_warning,
    _history_message,
    _history_parameters,
    _positive_integers,
    _raw_cond,
    _raw_dest,
    _raw_source,
    _raw_step_warning_condition,
    _resampling_rejection,
    _resampling_requested,
    _row_count_rejection,
    _step_warning,
    _step_warning_condition,
)
from .validation import validate_supported_base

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
