"""Adapters for native kernel entropy and cross-entropy operations.

The Rust binding evaluates kernel density and measure formulas from typed
continuous descriptors. Python keeps O(1) metadata validation, bandwidth,
kernel and worker validation, base/scale protocol handling, warning ownership
and pre-call fallback decisions. Invalid hard inputs (bad bandwidth type or
non-positive bandwidth, kernel names, empty data and mismatched cross
dimensions) raise Python-compatible errors. Unsupported native shapes,
extreme finite or non-finite bandwidths, dimensions above 32 and unsupported
worker requests return soft descriptor rejections so ``auto`` preserves Python
reference behavior while explicit ``rust`` raises a clear unsupported error.
The estimator constructor performs the historical O(1) 2D view conversion
through ``assure_2d_data``. Native preparation itself avoids value scans,
copies, casts, ``column_stack`` and KDE helpers.
"""

from dataclasses import dataclass
from io import UnsupportedOperation
from math import pi as math_pi
from sys import float_info, maxsize

from numpy import bool_, empty, float64, integer, isfinite, issubdtype, ndarray, number

from ..utils.exceptions import CROSS_ENTROPY_LOCAL_VALUES_ERROR
from .descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .validation import validate_supported_base

_BANDWIDTH_MESSAGE = "The bandwidth must be a positive number."
_CROSS_DIMENSION_MESSAGE = "The data and at must have the same number of dimensions."
_EMPTY_DATA_MESSAGE = "kernel estimator requires non-empty data"
_EMPTY_QUERY_MESSAGE = "query points must not be empty"
_WORKERS_MESSAGE = "kernel worker count must be -1 or a positive integer."
_MAX_DIMENSION = 32
_MIN_NORMAL = float_info.min
_ENTROPY_NAMES = NativeNames("entropy.kernel", "kernel_entropy")
_CROSS_NAMES = NativeNames("cross_entropy.kernel", "kernel_cross_entropy")


@dataclass(frozen=True, slots=True)
class _PreparedKernelEntropy:
    group: NativeGroup
    rows: int
    bandwidth: float
    kernel: str
    workers: int | None

    @property
    def wire(self):
        return self.group.wire


@dataclass(frozen=True, slots=True)
class _PreparedKernelCross:
    p: NativeGroup
    q: NativeGroup
    p_rows: int
    q_rows: int
    bandwidth: float
    kernel: str
    workers: int | None

    @property
    def p_wire(self):
        return self.p.wire

    @property
    def q_wire(self):
        return self.q.wire


def _policy_rejection(reason: str) -> DescriptorRejection:
    """Build a soft fallback rejection with a Python-owned warning."""
    warning = f"{reason.rstrip('.')}, using the Python backend instead."
    return DescriptorRejection(reason, warning)


def _dimension_rejection(measure: str) -> DescriptorRejection:
    return _policy_rejection(
        f"Native {measure} supports at most {_MAX_DIMENSION} dimensions per density space."
    )


def _shape_rejection(measure: str) -> DescriptorRejection:
    return _policy_rejection(
        f"Native {measure} does not support 0-dimensional or zero-column input arrays."
    )


def _bandwidth_scale_rejection(
    kernel: str, measure: str = "kernel entropy"
) -> DescriptorRejection:
    return _policy_rejection(
        f"Native {measure} does not support finite bandwidth values whose "
        f"{kernel} kernel scale underflows or overflows."
    )


def _raw_data(estimator):
    getter = getattr(estimator, "_native_raw_inputs", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "data", None)


def _input_count(estimator):
    raw = _raw_data(estimator)
    return None if raw is None else len(raw)


def _is_entropy(estimator):
    return _input_count(estimator) == 1


def _is_cross_entropy(estimator):
    return _input_count(estimator) == 2


def _validate_kernel_entropy(estimator):
    return validate_supported_base(estimator.base, measure="kernel entropy")


def _validate_kernel_cross_entropy(estimator):
    return validate_supported_base(estimator.base, measure="kernel cross-entropy")


def _parse_bandwidth(
    bandwidth, measure: str = "kernel entropy"
) -> tuple[float | None, DescriptorRejection | None]:
    """Validate bandwidth with Python precedence and range fallback policy.

    Non-number, bool and non-positive values raise the Python reference
    ``ValueError``. Huge integers that cannot convert to f64 and non-finite
    values return a soft fallback rejection so ``auto`` preserves the Python
    reference behavior and explicit ``rust`` raises a clear unsupported error.
    """
    try:
        is_number = issubdtype(type(bandwidth), number) and not isinstance(
            bandwidth, (bool, bool_)
        )
    except TypeError:
        is_number = False
    if not is_number:
        raise ValueError(_BANDWIDTH_MESSAGE)
    if bandwidth <= 0:
        raise ValueError(_BANDWIDTH_MESSAGE)
    try:
        value = float(bandwidth)
    except OverflowError:
        return None, _policy_rejection(
            f"Native {measure} cannot represent this bandwidth in f64."
        )
    if not isfinite(value):
        return None, _policy_rejection(
            f"Native {measure} does not support non-finite bandwidth values."
        )
    return value, None


def _validate_kernel(kernel) -> str:
    """Validate the exact case-sensitive Python kernel names."""
    if kernel != "box" and kernel != "gaussian":
        raise ValueError(f"Unsupported kernel type: {kernel}. Use 'gaussian' or 'box'.")
    return kernel


def _worker_mapping(requested) -> tuple[int | None, str | None]:
    if requested is None:
        return None, None
    if isinstance(requested, (bool, bool_)):
        return None, f"unsupported workers={requested!r}"
    try:
        if not issubdtype(type(requested), integer):
            return None, f"unsupported workers={requested!r}"
        value = int(requested)
    except (TypeError, ValueError, OverflowError):
        return None, f"unsupported workers={requested!r}"
    if value == -1:
        return None, None
    if 1 <= value <= maxsize:
        return value, None
    return None, f"unsupported workers={requested!r}"


def _worker_request(estimator) -> int | None:
    """Internal strict worker mapping helper used by tests and diagnostics.

    ``None`` and ``-1`` map to the core default pool, ``1`` forces serial
    evaluation and ``n >= 2`` selects a scoped pool of ``n`` threads.
    Unsupported values raise ``ValueError``; the public adapter path uses
    ``_worker_policy_request`` to turn them into soft fallback rejections.
    """
    requested = getattr(estimator, "_requested_workers", None)
    value, issue = _worker_mapping(requested)
    if issue is None:
        return value
    if not isinstance(requested, (bool, bool_)):
        try:
            is_integer = issubdtype(type(requested), integer)
        except TypeError:
            is_integer = False
        if is_integer:
            try:
                numeric = int(requested)
            except (TypeError, ValueError, OverflowError):
                numeric = None
            if numeric is not None and (numeric == 0 or numeric < -1):
                raise ValueError(
                    f"Invalid number of workers {numeric}, must be -1 or > 0"
                )
    raise ValueError(_WORKERS_MESSAGE)


def _worker_policy_request(
    estimator,
    measure: str = "kernel entropy",
) -> tuple[int | None, DescriptorRejection | None]:
    requested = getattr(estimator, "_requested_workers", None)
    value, issue = _worker_mapping(requested)
    if issue is None:
        return value, None
    return None, _policy_rejection(
        f"Native {measure} does not support this worker request."
    )


def _is_0d(value) -> bool:
    return isinstance(value, ndarray) and value.ndim == 0


def _is_empty_rows(value) -> bool:
    return isinstance(value, ndarray) and value.ndim >= 1 and int(value.shape[0]) == 0


def _is_zero_column_nonempty(value) -> bool:
    return (
        isinstance(value, ndarray)
        and value.ndim >= 1
        and int(value.shape[0]) > 0
        and value.size == 0
    )


def _zero_column_entropy(value) -> bool:
    if isinstance(value, tuple):
        return any(
            _is_zero_column_nonempty(part)
            for part in value
            if isinstance(part, ndarray)
        )
    return _is_zero_column_nonempty(value)


def _zero_dimensional_entropy(value) -> bool:
    if isinstance(value, tuple):
        return any(_is_0d(part) for part in value if isinstance(part, ndarray))
    return _is_0d(value)


def _raw_columns(value) -> int | None:
    if not isinstance(value, ndarray):
        return None
    if value.ndim == 0:
        return None
    if value.ndim == 1:
        return 1
    return int(value.shape[1])


def _raise_if_empty_entropy(value) -> None:
    if isinstance(value, tuple):
        if any(_is_empty_rows(part) for part in value):
            raise ValueError(_EMPTY_DATA_MESSAGE)
    elif _is_empty_rows(value):
        raise ValueError(_EMPTY_DATA_MESSAGE)


def _extreme_bandwidth_rejection(
    bandwidth: float,
    kernel: str,
    dimension: int,
    rows: int,
    measure: str = "kernel entropy",
) -> DescriptorRejection | None:
    """Reject finite bandwidths whose core scale underflows or overflows.

    Box density normalization uses ``bandwidth ** dimension`` and the sample
    count product, while the Gaussian model covariance scales by
    ``bandwidth ** 2`` and its normalization factor by ``bandwidth ** dimension``.
    Values that produce zero, non-finite or subnormal scales fall back to the
    Python reference before any data values are read.
    """
    try:
        if kernel == "box":
            volume = bandwidth**dimension
            if not isfinite(volume) or volume < _MIN_NORMAL:
                return _bandwidth_scale_rejection(kernel, measure)
            n_volume = volume * rows
            if not isfinite(n_volume) or n_volume < _MIN_NORMAL:
                return _bandwidth_scale_rejection(kernel, measure)
            return None
        squared = bandwidth**2
        if not isfinite(squared) or squared < _MIN_NORMAL:
            return _bandwidth_scale_rejection(kernel, measure)
        volume = bandwidth**dimension
        if not isfinite(volume) or volume < _MIN_NORMAL:
            return _bandwidth_scale_rejection(kernel, measure)
        normalization = (2.0 * math_pi) ** (dimension / 2.0) * volume
        if not isfinite(normalization) or normalization < _MIN_NORMAL:
            return _bandwidth_scale_rejection(kernel, measure)
    except OverflowError:
        return _bandwidth_scale_rejection(kernel, measure)
    return None


def _first_descriptor_rejection(
    descriptors,
) -> DescriptorRejection | None:
    rejections = [
        descriptor
        for descriptor in descriptors
        if isinstance(descriptor, DescriptorRejection)
    ]
    for rejection in rejections:
        if rejection.hard:
            return rejection
    return rejections[0] if rejections else None


def _prepare_kernel_entropy(estimator):
    """O(1) descriptor preparation for kernel entropy and joint entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    bandwidth, bandwidth_rejection = _parse_bandwidth(estimator.bandwidth)
    value = raw[0]
    if _zero_dimensional_entropy(value):
        return _shape_rejection("kernel entropy")
    _raise_if_empty_entropy(value)
    kernel = _validate_kernel(estimator.kernel)
    zero_column = _zero_column_entropy(value)
    if zero_column:
        return _shape_rejection("kernel entropy")
    workers, worker_rejection = _worker_policy_request(estimator)
    descriptor = continuous_variable_descriptor(value)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    if descriptor.column_count > _MAX_DIMENSION:
        return _dimension_rejection("kernel entropy")
    if worker_rejection is not None:
        return worker_rejection
    if bandwidth_rejection is not None:
        return bandwidth_rejection
    scale_rejection = _extreme_bandwidth_rejection(
        bandwidth, kernel, descriptor.column_count, descriptor.rows
    )
    if scale_rejection is not None:
        return scale_rejection
    return _PreparedKernelEntropy(
        descriptor,
        descriptor.rows,
        bandwidth,
        kernel,
        workers,
    )


def _prepare_kernel_cross_entropy(estimator):
    """O(1) descriptor preparation for kernel cross-entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    bandwidth, bandwidth_rejection = _parse_bandwidth(estimator.bandwidth)
    p, q = raw
    # Python's reference accesses Q rows first, then compares dimensions,
    # then checks P query rows, then validates the kernel name.
    if _is_0d(q):
        return _shape_rejection("kernel cross-entropy")
    if _is_empty_rows(q):
        raise ValueError(_EMPTY_DATA_MESSAGE)
    if _is_0d(p):
        return _shape_rejection("kernel cross-entropy")
    p_columns = _raw_columns(p)
    q_columns = _raw_columns(q)
    if p_columns is not None and q_columns is not None and p_columns != q_columns:
        raise ValueError(_CROSS_DIMENSION_MESSAGE)
    if _is_empty_rows(p):
        raise ValueError(_EMPTY_QUERY_MESSAGE)
    kernel = _validate_kernel(estimator.kernel)
    if _is_zero_column_nonempty(p) or _is_zero_column_nonempty(q):
        return _shape_rejection("kernel cross-entropy")
    workers, worker_rejection = _worker_policy_request(estimator)
    p_descriptor = continuous_variable_descriptor(p)
    q_descriptor = continuous_variable_descriptor(q)
    rejection = _first_descriptor_rejection((p_descriptor, q_descriptor))
    if rejection is not None:
        return rejection
    if p_descriptor.column_count != q_descriptor.column_count:
        raise ValueError(_CROSS_DIMENSION_MESSAGE)
    if (
        p_descriptor.column_count > _MAX_DIMENSION
        or q_descriptor.column_count > _MAX_DIMENSION
    ):
        return _dimension_rejection("kernel cross-entropy")
    if worker_rejection is not None:
        return worker_rejection
    if bandwidth_rejection is not None:
        return bandwidth_rejection
    scale_rejection = _extreme_bandwidth_rejection(
        bandwidth,
        kernel,
        p_descriptor.column_count,
        q_descriptor.rows,
    )
    if scale_rejection is not None:
        return scale_rejection
    return _PreparedKernelCross(
        p_descriptor,
        q_descriptor,
        p_descriptor.rows,
        q_descriptor.rows,
        bandwidth,
        kernel,
        workers,
    )


def _entropy_global_invoker():
    resolve = method_resolver(_ENTROPY_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.wire,
            prepared.bandwidth,
            prepared.kernel,
            prepared.workers,
        )

    return invoke


def _entropy_local_invoker():
    resolve = method_resolver(_ENTROPY_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.rows, dtype=float64)
        global_scaled = resolve(native)(
            prepared.wire,
            prepared.bandwidth,
            prepared.kernel,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _cross_global_invoker():
    resolve = method_resolver(_CROSS_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.p_wire,
            prepared.q_wire,
            prepared.bandwidth,
            prepared.kernel,
            prepared.workers,
        )

    return invoke


def _cross_local_error():
    return UnsupportedOperation(CROSS_ENTROPY_LOCAL_VALUES_ERROR)


def register():
    """Register kernel cross-entropy then kernel entropy native operations."""
    from ..estimators.entropy.kernel import KernelEntropyEstimator

    # Cross-entropy shares KernelEntropyEstimator and must be registered first
    # so two-input requests match it before the entropy predicate.
    register_operation(
        NativeOperation(
            estimator_type=KernelEntropyEstimator,
            capability=_CROSS_NAMES.root,
            prepare=_prepare_kernel_cross_entropy,
            invoke_global=_cross_global_invoker(),
            global_capability=_CROSS_NAMES.global_capability,
            predicate=_is_cross_entropy,
            validate=_validate_kernel_cross_entropy,
            local_unavailable_error=_cross_local_error,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=KernelEntropyEstimator,
            capability=_ENTROPY_NAMES.root,
            prepare=_prepare_kernel_entropy,
            invoke_global=_entropy_global_invoker(),
            invoke_local=_entropy_local_invoker(),
            global_capability=_ENTROPY_NAMES.global_capability,
            local_capability=_ENTROPY_NAMES.local_capability,
            predicate=_is_entropy,
            validate=_validate_kernel_entropy,
        )
    )
