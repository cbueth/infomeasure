"""Adapters for native KSG MI, CMI, TE and CTE.

The Rust binding evaluates KSG MI, CMI, TE and CTE from typed continuous
descriptors using the core runtime-dimensional expfam API. Python owns O(1)
metadata validation, parameter validation, noise-seed derivation, base/scale
protocol handling, warnings, exceptions and pre-call fallback decisions. Raw
constructor inputs are captured before eager view conversion, and native
calculations use the post-offset/post-normalization inputs. The adapter itself
avoids value scans, copies, casts, ``column_stack``, TE slicing helpers and
KD-tree helpers on native paths.

MI accepts arbitrary variable blocks and rejects combined dimensions above 32
per joint density space before the call. CMI accepts exactly two data variable
blocks plus a conditioning block and generalizes arbitrary multivariate blocks
within the combined 32-dimension limit. Python KSG CMI supports more than two
data variables, so those arities return a soft pre-call rejection. TE and CTE
apply the same automatic history/step embedding as the core runtime API and
keep Python history/max-delay validation and step-warning precedence. Their
local output length is ``S = ceil((n - max_delay) / step_size)`` and the self
query bound is checked against that embedded sample count. Empty arrays,
zero-column arrays, degenerate ``k >= N`` or ``k >= S`` bounds, non-finite
parameter values, unsupported RNGs for nonzero noise, resampling flags,
embedded dimensions above 32 and unsupported worker requests return soft
pre-call rejections so ``auto`` preserves Python reference behavior and explicit
``rust`` raises a clear unsupported error. Non-finite numeric values are
rejected by Rust with the Python-compatible error message.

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
to compensate for it in Python. Type I zero-radius duplicate fixtures with
finite metrics follow the #141 parity contract.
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
    _noise_level_overflows_f64,
    _noise_seed,
    _parse_k,
    _parse_ksg_id,
    _parse_minkowski_p,
    _parse_noise_level,
    _parse_optional_noise_level,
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
    _row_count_rejection as _transfer_row_count_rejection,
    _step_warning,
    _step_warning_condition,
)
from .validation import validate_supported_base

_MI_NAMES = NativeNames("mi.ksg", "ksg_mi")
_CMI_NAMES = NativeNames("cmi.ksg", "ksg_cmi")
_TE_NAMES = NativeNames("te.ksg", "ksg_te")
_CTE_NAMES = NativeNames("cte.ksg", "ksg_cte")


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


@dataclass(frozen=True, slots=True)
class _PreparedKsgTE:
    source: NativeGroup
    dest: NativeGroup
    n: int
    local_length: int
    k: int
    ksg_id: int
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    src_hist_len: int
    dest_hist_len: int
    step_size: int
    workers: int | None
    force_cpu: bool

    @property
    def source_wire(self):
        return self.source.wire

    @property
    def dest_wire(self):
        return self.dest.wire

    @property
    def rows(self) -> int:
        return self.n


@dataclass(frozen=True, slots=True)
class _PreparedKsgCTE:
    source: NativeGroup
    dest: NativeGroup
    cond: NativeGroup
    n: int
    local_length: int
    k: int
    ksg_id: int
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    src_hist_len: int
    dest_hist_len: int
    cond_hist_len: int
    step_size: int
    workers: int | None
    force_cpu: bool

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


def _raw_data(estimator):
    getter = getattr(estimator, "_native_raw_inputs", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "data", None)


def _validate_ksg_mi(estimator):
    return validate_supported_base(estimator.base, measure="KSG mutual information")


def _validate_ksg_cmi(estimator):
    return validate_supported_base(
        estimator.base, measure="KSG conditional mutual information"
    )


def _validate_ksg_te(estimator):
    return validate_supported_base(estimator.base, measure="KSG transfer entropy")


def _validate_ksg_cte(estimator):
    return validate_supported_base(
        estimator.base, measure="KSG conditional transfer entropy"
    )


def _transfer_measure(kind: str) -> str:
    return (
        "KSG transfer entropy" if kind == "te" else "KSG conditional transfer entropy"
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


def _ksg_parameters(
    estimator, measure: str, *, allow_none_noise: bool = False, noise=None
):
    k = _parse_k(estimator)
    if noise is None:
        parse_noise = (
            _parse_optional_noise_level if allow_none_noise else _parse_noise_level
        )
        noise_level, noise_rejection = parse_noise(estimator, measure)
    else:
        noise_level, noise_rejection = noise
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


def _prepare_transfer(estimator, *, kind: str):
    """O(1) descriptor preparation for KSG transfer and conditional TE."""
    measure = _transfer_measure(kind)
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
    # Python reference sampling applies noise before history validation and
    # slicing, so negative noise errors and unrepresentable integer noise
    # failures precede history errors and step warnings.
    noise = _parse_optional_noise_level(estimator, measure)
    if noise[1] is not None and _noise_level_overflows_f64(estimator.noise_level):
        return noise[1]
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
        (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_rejection,
            metric_rejection,
        ) = _ksg_parameters(estimator, measure, allow_none_noise=True, noise=noise)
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
    row_rejection = _transfer_row_count_rejection(
        tuple(descriptor.rows for descriptor in descriptors),
        measure,
        conditional=kind == "cte",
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
    local_length = (n - max_delay + step - 1) // step
    if k >= local_length:
        return _policy_rejection(
            f"Native {measure} self-queries require k < number of samples "
            f"(k={k}, samples={local_length})."
        )
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if noise_rejection is not None:
        return noise_rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    _emit_step_warning(step_warning, kind)
    if kind == "te":
        return _PreparedKsgTE(
            source=descriptors[0],
            dest=descriptors[1],
            n=n,
            local_length=local_length,
            k=k,
            ksg_id=ksg_id,
            noise_level=noise_level,
            noise_seed=noise_seed,
            minkowski_p=minkowski_p,
            src_hist_len=src_hist,
            dest_hist_len=dest_hist,
            step_size=step,
            workers=workers,
            force_cpu=_force_cpu(estimator),
        )
    return _PreparedKsgCTE(
        source=descriptors[0],
        dest=descriptors[1],
        cond=descriptors[2],
        n=n,
        local_length=local_length,
        k=k,
        ksg_id=ksg_id,
        noise_level=noise_level,
        noise_seed=noise_seed,
        minkowski_p=minkowski_p,
        src_hist_len=src_hist,
        dest_hist_len=dest_hist,
        cond_hist_len=cond_hist,
        step_size=step,
        workers=workers,
        force_cpu=_force_cpu(estimator),
    )


def _prepare_ksg_te(estimator):
    """O(1) descriptor preparation for KSG transfer entropy."""
    return _prepare_transfer(estimator, kind="te")


def _prepare_ksg_cte(estimator):
    """O(1) descriptor preparation for KSG conditional transfer entropy."""
    return _prepare_transfer(estimator, kind="cte")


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


def _te_global_invoker():
    resolve = method_resolver(_TE_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.step_size,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _te_local_invoker():
    resolve = method_resolver(_TE_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.local_length, dtype=float64)
        global_scaled = resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.step_size,
            prepared.noise_seed,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
            prepared.force_cpu,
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
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.cond_hist_len,
            prepared.step_size,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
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
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.cond_hist_len,
            prepared.step_size,
            prepared.noise_seed,
            int(local_scaled.ctypes.data),
            scale,
            prepared.workers,
            prepared.force_cpu,
        )
        return LocalResult(local_scaled, global_scaled)

    return invoke


def register():
    """Register native KSG MI, CMI, TE and CTE operations."""
    from ..estimators.mutual_information.kraskov_stoegbauer_grassberger import (
        KSGCMIEstimator,
        KSGMIEstimator,
    )
    from ..estimators.transfer_entropy.kraskov_stoegbauer_grassberger import (
        KSGCTEEstimator,
        KSGTEEstimator,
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
    register_operation(
        NativeOperation(
            estimator_type=KSGTEEstimator,
            capability=_TE_NAMES.root,
            prepare=_prepare_ksg_te,
            invoke_global=_te_global_invoker(),
            invoke_local=_te_local_invoker(),
            global_capability=_TE_NAMES.global_capability,
            local_capability=_TE_NAMES.local_capability,
            validate=_validate_ksg_te,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=KSGCTEEstimator,
            capability=_CTE_NAMES.root,
            prepare=_prepare_ksg_cte,
            invoke_global=_cte_global_invoker(),
            invoke_local=_cte_local_invoker(),
            global_capability=_CTE_NAMES.global_capability,
            local_capability=_CTE_NAMES.local_capability,
            validate=_validate_ksg_cte,
        )
    )
