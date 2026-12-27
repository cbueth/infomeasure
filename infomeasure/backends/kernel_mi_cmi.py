"""Adapters for native kernel mutual and conditional mutual information.

The Rust binding evaluates arbitrary-variable kernel MI and CMI from typed
continuous descriptors. Python keeps O(1) metadata validation, bandwidth,
kernel and worker validation, base/scale protocol handling, dimension fallback
policy and pre-call rejections. Constructor inputs arrive after Python has
applied offset and normalization and before eager 2D view conversion. The
adapter itself avoids value scans, copies, casts, ``column_stack`` and KDE
helpers on native paths. MI density spaces are the joint all-variable space
and each variable. CMI density spaces are all data variables with the
condition, each data variable with the condition and the condition. Dimensions
above 32 per density space return a soft fallback rejection so ``auto`` keeps
Python reference behavior and explicit ``rust`` raises a clear unsupported
error. Non-finite numeric values are rejected by Rust with a clear error.
Statistical tests and resampling remain Python-owned and observe the current
public data and conditional attributes.
"""

from dataclasses import dataclass

from numpy import empty, float64, ndarray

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
    _is_empty_rows,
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

_EMPTY_DATA_MESSAGE = "kernel estimator requires non-empty data"
_MI_NAMES = NativeNames("mi.kernel", "kernel_mi")
_CMI_NAMES = NativeNames("cmi.kernel", "kernel_cmi")


@dataclass(frozen=True, slots=True)
class _PreparedKernelMI:
    variables: tuple[NativeGroup, ...]
    rows: int
    bandwidth: float
    kernel: str
    workers: int | None

    @property
    def series_wire(self):
        return tuple(group.wire for group in self.variables)


@dataclass(frozen=True, slots=True)
class _PreparedKernelCMI:
    data: tuple[NativeGroup, ...]
    cond: NativeGroup
    rows: int
    bandwidth: float
    kernel: str
    workers: int | None

    @property
    def series_wire(self):
        return tuple(group.wire for group in self.data)

    @property
    def cond_wire(self):
        return self.cond.wire


def _raw_data(estimator):
    getter = getattr(estimator, "_native_raw_inputs", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "data", None)


def _raw_cond(estimator):
    getter = getattr(estimator, "_native_cond_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "cond", None)


def _validate_kernel_mi(estimator):
    return validate_supported_base(estimator.base, measure="kernel mutual information")


def _validate_kernel_cmi(estimator):
    return validate_supported_base(
        estimator.base, measure="kernel conditional mutual information"
    )


def _raise_if_empty(values) -> None:
    if any(_is_empty_rows(value) for value in values):
        raise ValueError(_EMPTY_DATA_MESSAGE)


def _has_zero_dimensional_or_zero_column(values) -> bool:
    return any(_is_0d(value) or _is_zero_column_nonempty(value) for value in values)


def _row_count_rejection(
    rows: tuple[int, ...], measure: str
) -> DescriptorRejection | None:
    if not rows or any(row != rows[0] for row in rows[1:]):
        detail = (
            "all data and conditioning arrays"
            if measure == "kernel conditional mutual information"
            else "all data arrays"
        )
        return _policy_rejection(
            f"Native {measure} requires {detail} to have the same number of rows."
        )
    return None


def _prepare_kernel_mi(estimator):
    """O(1) descriptor preparation for kernel mutual information."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) < 2:
        return NOT_APPLICABLE
    measure = "kernel mutual information"
    bandwidth, bandwidth_rejection = _parse_bandwidth(estimator.bandwidth, measure)
    _raise_if_empty(raw)
    kernel = _validate_kernel(estimator.kernel)
    if _has_zero_dimensional_or_zero_column(raw):
        return _shape_rejection(measure)
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    descriptors = [continuous_variable_descriptor(value) for value in raw]
    rejection = _first_descriptor_rejection(descriptors)
    if rejection is not None:
        return rejection
    row_rejection = _row_count_rejection(
        tuple(descriptor.rows for descriptor in descriptors), measure
    )
    if row_rejection is not None:
        return row_rejection
    total_dimension = sum(descriptor.column_count for descriptor in descriptors)
    if total_dimension > _MAX_DIMENSION:
        return _dimension_rejection(measure)
    if worker_rejection is not None:
        return worker_rejection
    if bandwidth_rejection is not None:
        return bandwidth_rejection
    scale_rejection = _extreme_bandwidth_rejection(
        bandwidth,
        kernel,
        total_dimension,
        descriptors[0].rows,
        measure,
    )
    if scale_rejection is not None:
        return scale_rejection
    return _PreparedKernelMI(
        tuple(descriptors),
        descriptors[0].rows,
        bandwidth,
        kernel,
        workers,
    )


def _prepare_kernel_cmi(estimator):
    """O(1) descriptor preparation for conditional mutual information."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) < 2:
        return NOT_APPLICABLE
    cond = _raw_cond(estimator)
    if cond is None:
        return NOT_APPLICABLE
    measure = "kernel conditional mutual information"
    bandwidth, bandwidth_rejection = _parse_bandwidth(estimator.bandwidth, measure)
    _raise_if_empty((*raw, cond))
    kernel = _validate_kernel(estimator.kernel)
    if _has_zero_dimensional_or_zero_column((*raw, cond)):
        return _shape_rejection(measure)
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    data_descriptors = [continuous_variable_descriptor(value) for value in raw]
    cond_descriptor = continuous_variable_descriptor(cond)
    descriptors = [*data_descriptors, cond_descriptor]
    rejection = _first_descriptor_rejection(descriptors)
    if rejection is not None:
        return rejection
    row_rejection = _row_count_rejection(
        tuple(descriptor.rows for descriptor in descriptors), measure
    )
    if row_rejection is not None:
        return row_rejection
    total_dimension = (
        sum(descriptor.column_count for descriptor in data_descriptors)
        + cond_descriptor.column_count
    )
    if total_dimension > _MAX_DIMENSION:
        return _dimension_rejection(measure)
    if worker_rejection is not None:
        return worker_rejection
    if bandwidth_rejection is not None:
        return bandwidth_rejection
    scale_rejection = _extreme_bandwidth_rejection(
        bandwidth,
        kernel,
        total_dimension,
        data_descriptors[0].rows,
        measure,
    )
    if scale_rejection is not None:
        return scale_rejection
    return _PreparedKernelCMI(
        tuple(data_descriptors),
        cond_descriptor,
        data_descriptors[0].rows,
        bandwidth,
        kernel,
        workers,
    )


def _mi_global_invoker():
    resolve = method_resolver(_MI_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.series_wire,
            prepared.bandwidth,
            prepared.kernel,
            prepared.workers,
        )

    return invoke


def _mi_local_invoker():
    resolve = method_resolver(_MI_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.rows, dtype=float64)
        global_scaled = resolve(native)(
            prepared.series_wire,
            prepared.bandwidth,
            prepared.kernel,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _cmi_global_invoker():
    resolve = method_resolver(_CMI_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.series_wire,
            prepared.cond_wire,
            prepared.bandwidth,
            prepared.kernel,
            prepared.workers,
        )

    return invoke


def _cmi_local_invoker():
    resolve = method_resolver(_CMI_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.rows, dtype=float64)
        global_scaled = resolve(native)(
            prepared.series_wire,
            prepared.cond_wire,
            prepared.bandwidth,
            prepared.kernel,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def register():
    """Register native kernel MI and CMI operations."""
    from ..estimators.mutual_information.kernel import (
        KernelCMIEstimator,
        KernelMIEstimator,
    )

    register_operation(
        NativeOperation(
            estimator_type=KernelMIEstimator,
            capability=_MI_NAMES.root,
            prepare=_prepare_kernel_mi,
            invoke_global=_mi_global_invoker(),
            invoke_local=_mi_local_invoker(),
            global_capability=_MI_NAMES.global_capability,
            local_capability=_MI_NAMES.local_capability,
            validate=_validate_kernel_mi,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=KernelCMIEstimator,
            capability=_CMI_NAMES.root,
            prepare=_prepare_kernel_cmi,
            invoke_global=_cmi_global_invoker(),
            invoke_local=_cmi_local_invoker(),
            global_capability=_CMI_NAMES.global_capability,
            local_capability=_CMI_NAMES.local_capability,
            validate=_validate_kernel_cmi,
        )
    )
