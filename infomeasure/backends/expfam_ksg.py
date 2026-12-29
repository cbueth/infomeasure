"""Adapters for native KSG mutual and conditional mutual information.

The Rust binding evaluates KSG MI and CMI from typed continuous descriptors
using the core runtime-dimensional expfam API. Python owns O(1) metadata
validation, parameter validation, noise-seed derivation, base/scale protocol
handling, warnings, exceptions and pre-call fallback decisions. Constructor
inputs are captured as raw descriptors before eager 2D view conversion, and
native calculations use the post-offset/post-normalization inputs. The adapter
itself avoids value scans, copies, casts, ``column_stack`` and KD-tree helpers
on native paths.

MI accepts arbitrary variable blocks and rejects combined dimensions above 32
per joint density space before the call. CMI accepts exactly two data
variable blocks plus a conditioning block and generalizes arbitrary
multivariate blocks within the combined 32-dimension limit. Python KSG CMI
supports more than two data variables, so those arities return a soft pre-call
rejection. Empty arrays, zero-column arrays, degenerate ``k >= N`` bounds,
non-finite parameter values, unsupported RNGs for nonzero noise and unsupported
worker requests also return soft pre-call rejections so ``auto`` preserves
Python reference behavior and explicit ``rust`` raises a clear unsupported
error. Non-finite numeric values are rejected by Rust with the
Python-compatible error message.

Lazy local values are computed on demand from the current input contents, as
in the shared native protocol. If an input array is mutated in place after a
global-only result, a later ``local_vals()`` call observes the mutated data and
can differ from the cached global value. The Python reference caches both local
and global values during its single calculation. Structural reassignments
remain snapshot-safe and invalidate the normal estimator cache.

Known exact-tie limitation: with ``noise_level=0`` on symmetric or equispaced
grid data where distances tie exactly, Type I strict-boundary counting can
differ between SciPy and the core sorted-space scan because of floating-point
boundary rounding. Native values may therefore differ from the Python
reference on such tie cases even though ordinary and fixture data match. This
is a documented core tie-boundary limitation and the adapter does not attempt
to compensate for it in Python.
"""

from dataclasses import dataclass

from numpy import empty, float64

from .descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from .expfam_kl import (
    _derive_noise_seed,
    _noise_seed,
    _parse_k,
    _parse_ksg_id,
    _parse_minkowski_p,
    _parse_noise_level,
)
from .kernel_entropy import (
    _MAX_DIMENSION,
    _dimension_rejection,
    _first_descriptor_rejection,
    _is_0d,
    _is_empty_rows,
    _is_zero_column_nonempty,
    _policy_rejection,
    _shape_rejection,
    _worker_policy_request,
    _worker_request,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .validation import validate_supported_base

_MI_NAMES = NativeNames("mi.ksg", "ksg_mi")
_CMI_NAMES = NativeNames("cmi.ksg", "ksg_cmi")


@dataclass(frozen=True, slots=True)
class _PreparedKsgMI:
    variables: tuple[NativeGroup, ...]
    rows: int
    k: int
    ksg_id: int
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def series_wire(self):
        return tuple(group.wire for group in self.variables)


@dataclass(frozen=True, slots=True)
class _PreparedKsgCMI:
    data: tuple[NativeGroup, ...]
    cond: NativeGroup
    rows: int
    k: int
    ksg_id: int
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def data_wire(self):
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


def _validate_ksg_mi(estimator):
    return validate_supported_base(estimator.base, measure="KSG mutual information")


def _validate_ksg_cmi(estimator):
    return validate_supported_base(
        estimator.base, measure="KSG conditional mutual information"
    )


def _force_cpu(estimator) -> bool:
    return bool(getattr(estimator, "force_cpu", False))


def _empty_rejection(measure: str) -> DescriptorRejection:
    return _policy_rejection(f"Native {measure} does not support empty data arrays.")


def _row_count_rejection(
    rows: tuple[int, ...], measure: str, *, conditional: bool
) -> DescriptorRejection | None:
    if any(row != rows[0] for row in rows[1:]):
        detail = (
            "all data and conditioning arrays" if conditional else "all data arrays"
        )
        return _policy_rejection(
            f"Native {measure} requires {detail} to have the same number of rows."
        )
    return None


def _shape_has(values, predicate) -> bool:
    return any(predicate(value) for value in values)


def _ksg_parameters(estimator, measure: str):
    k = _parse_k(estimator)
    noise_level, noise_rejection = _parse_noise_level(estimator, measure)
    minkowski_p, metric_rejection = _parse_minkowski_p(estimator, measure)
    ksg_id = _parse_ksg_id(estimator)
    return (
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_rejection,
        metric_rejection,
    )


def _prepare_ksg_mi(estimator):
    """O(1) descriptor preparation for KSG mutual information."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) < 2:
        return NOT_APPLICABLE
    measure = "KSG mutual information"
    (
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_rejection,
        metric_rejection,
    ) = _ksg_parameters(estimator, measure)
    if _shape_has(raw, _is_0d):
        return _shape_rejection(measure)
    if _shape_has(raw, _is_empty_rows):
        return _empty_rejection(measure)
    if _shape_has(raw, _is_zero_column_nonempty):
        return _shape_rejection(measure)
    descriptors = [continuous_variable_descriptor(value) for value in raw]
    rejection = _first_descriptor_rejection(descriptors)
    if rejection is not None:
        return rejection
    rows = descriptors[0].rows
    row_rejection = _row_count_rejection(
        tuple(descriptor.rows for descriptor in descriptors),
        measure,
        conditional=False,
    )
    if row_rejection is not None:
        return row_rejection
    total_dimension = sum(descriptor.column_count for descriptor in descriptors)
    if total_dimension > _MAX_DIMENSION:
        return _dimension_rejection(measure)
    if k >= rows:
        return _policy_rejection(
            f"Native {measure} self-queries require k < number of samples "
            f"(k={k}, samples={rows})."
        )
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if noise_rejection is not None:
        return noise_rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    return _PreparedKsgMI(
        tuple(descriptors),
        rows,
        k,
        ksg_id,
        noise_level,
        noise_seed,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _prepare_ksg_cmi(estimator):
    """O(1) descriptor preparation for KSG conditional mutual information."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) < 2:
        return NOT_APPLICABLE
    cond = _raw_cond(estimator)
    if cond is None:
        return NOT_APPLICABLE
    measure = "KSG conditional mutual information"
    (
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_rejection,
        metric_rejection,
    ) = _ksg_parameters(estimator, measure)
    if len(raw) != 2:
        return _policy_rejection(
            f"Native {measure} supports exactly two data variables, got {len(raw)}."
        )
    values = (*raw, cond)
    if _shape_has(values, _is_0d):
        return _shape_rejection(measure)
    if _shape_has(values, _is_empty_rows):
        return _empty_rejection(measure)
    if _shape_has(values, _is_zero_column_nonempty):
        return _shape_rejection(measure)
    data_descriptors = [continuous_variable_descriptor(value) for value in raw]
    cond_descriptor = continuous_variable_descriptor(cond)
    descriptors = [*data_descriptors, cond_descriptor]
    rejection = _first_descriptor_rejection(descriptors)
    if rejection is not None:
        return rejection
    rows = data_descriptors[0].rows
    row_rejection = _row_count_rejection(
        tuple(descriptor.rows for descriptor in descriptors),
        measure,
        conditional=True,
    )
    if row_rejection is not None:
        return row_rejection
    total_dimension = (
        sum(descriptor.column_count for descriptor in data_descriptors)
        + cond_descriptor.column_count
    )
    if total_dimension > _MAX_DIMENSION:
        return _dimension_rejection(measure)
    if k >= rows:
        return _policy_rejection(
            f"Native {measure} self-queries require k < number of samples "
            f"(k={k}, samples={rows})."
        )
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if noise_rejection is not None:
        return noise_rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    return _PreparedKsgCMI(
        tuple(data_descriptors),
        cond_descriptor,
        rows,
        k,
        ksg_id,
        noise_level,
        noise_seed,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _mi_global_invoker():
    resolve = method_resolver(_MI_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.series_wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _mi_local_invoker():
    resolve = method_resolver(_MI_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.rows, dtype=float64)
        global_scaled = resolve(native)(
            prepared.series_wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
            prepared.force_cpu,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def _cmi_global_invoker():
    resolve = method_resolver(_CMI_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.data_wire,
            prepared.cond_wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _cmi_local_invoker():
    resolve = method_resolver(_CMI_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.rows, dtype=float64)
        global_scaled = resolve(native)(
            prepared.data_wire,
            prepared.cond_wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
            prepared.force_cpu,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def register():
    """Register native KSG mutual and conditional mutual information operations."""
    from ..estimators.mutual_information.kraskov_stoegbauer_grassberger import (
        KSGCMIEstimator,
        KSGMIEstimator,
    )

    register_operation(
        NativeOperation(
            estimator_type=KSGMIEstimator,
            capability=_MI_NAMES.root,
            prepare=_prepare_ksg_mi,
            invoke_global=_mi_global_invoker(),
            invoke_local=_mi_local_invoker(),
            global_capability=_MI_NAMES.global_capability,
            local_capability=_MI_NAMES.local_capability,
            validate=_validate_ksg_mi,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=KSGCMIEstimator,
            capability=_CMI_NAMES.root,
            prepare=_prepare_ksg_cmi,
            invoke_global=_cmi_global_invoker(),
            invoke_local=_cmi_local_invoker(),
            global_capability=_CMI_NAMES.global_capability,
            local_capability=_CMI_NAMES.local_capability,
            validate=_validate_ksg_cmi,
        )
    )
