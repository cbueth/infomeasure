"""Adapters for native Rényi and Tsallis transfer and conditional transfer entropy.

The Rust binding evaluates global-only exponential-family TE and CTE values
from typed continuous descriptors using the core runtime-dimensional API with
runtime histories, step embedding and one seeded native noise stage. Python
owns O(1) metadata validation, parameter validation, noise-seed derivation,
base/scale protocol handling, history and max-delay errors, exact warning
precedence, warnings, exceptions and pre-call fallback decisions. Constructor
inputs are captured after base ``prop_time``/offset slicing without value
conversion. The adapter avoids value scans, copies, casts,
``column_stack``, embedding arrays and KD-tree helpers on native paths.

Rényi and Tsallis with ``alpha == 1`` or ``q == 1`` use native natural-log
values with normal supported-base validation and Python scale conversion.
Tsallis with ``q != 1`` ignores the base entirely, including invalid or
non-finite bases, and resolves to scale ``1.0`` with natural values. Nonzero
noise levels derive one deterministic scalar seed from supported NumPy RNGs
only after all non-RNG checks pass. Embedded dimensions above 32, empty
arrays, zero-column arrays, degenerate ``k >= S`` bounds, integer parameters
above ``k + 1``, non-finite parameter values, unsupported RNGs for nonzero
noise, resampling flags and unsupported worker requests return soft pre-call
rejections so ``auto`` preserves Python reference behavior and explicit
``rust`` raises a clear unsupported error. Non-finite numeric values are
rejected by Rust with the Python-compatible error message.

Native operations are global only. Local-value requests compute the global
value once and then raise the estimator-level unavailable error in Python.
Statistical tests, warnings and validation remain Python-owned. If an input
array is mutated in place after a native calculation, a later explicit
recalculation observes the current storage as in the shared native protocol.
"""

from dataclasses import dataclass

from .descriptors import (
    NativeGroup,
    continuous_variable_descriptor,
)
from .expfam_kl import (
    _derive_noise_seed,
    _noise_level_overflows_f64,
    _parse_optional_noise_level,
)
from .expfam_renyi_tsallis import (
    _NATURAL_BASE,
    _force_cpu,
    _parameter_pole_rejection,
    _parse_alpha,
    _parse_k,
    _parse_minkowski_p,
    _parse_q,
    _tsallis_scale,
    _tsallis_uses_base,
)
from .kernel_entropy import (
    _MAX_DIMENSION,
    _dimension_rejection,
    _first_descriptor_rejection,
    _is_0d,
    _is_zero_column_nonempty,
    _policy_rejection,
    _shape_rejection,
    _worker_policy_request,
)
from .models import NOT_APPLICABLE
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

_TE_RENYI_NAMES = NativeNames("te.renyi", "renyi_te")
_CTE_RENYI_NAMES = NativeNames("cte.renyi", "renyi_cte")
_TE_TSALLIS_NAMES = NativeNames("te.tsallis", "tsallis_te")
_CTE_TSALLIS_NAMES = NativeNames("cte.tsallis", "tsallis_cte")


@dataclass(frozen=True, slots=True)
class _PreparedRenyiTE:
    source: NativeGroup
    dest: NativeGroup
    n: int
    local_length: int
    k: int
    alpha: float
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
class _PreparedRenyiCTE:
    source: NativeGroup
    dest: NativeGroup
    cond: NativeGroup
    n: int
    local_length: int
    k: int
    alpha: float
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


@dataclass(frozen=True, slots=True)
class _PreparedTsallisTE:
    source: NativeGroup
    dest: NativeGroup
    n: int
    local_length: int
    k: int
    q: float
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
class _PreparedTsallisCTE:
    source: NativeGroup
    dest: NativeGroup
    cond: NativeGroup
    n: int
    local_length: int
    k: int
    q: float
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


def _transfer_measure(family: str, kind: str) -> str:
    label = "Renyi" if family == "renyi" else "Tsallis"
    suffix = "transfer entropy" if kind == "te" else "conditional transfer entropy"
    return f"{label} {suffix}"


def _validate_renyi_te(estimator):
    return validate_supported_base(estimator.base, measure="Renyi transfer entropy")


def _validate_renyi_cte(estimator):
    return validate_supported_base(
        estimator.base, measure="Renyi conditional transfer entropy"
    )


def _validate_tsallis_te(estimator):
    if not _tsallis_uses_base(estimator):
        return None
    return validate_supported_base(estimator.base, measure="Tsallis transfer entropy")


def _validate_tsallis_cte(estimator):
    if not _tsallis_uses_base(estimator):
        return None
    return validate_supported_base(
        estimator.base, measure="Tsallis conditional transfer entropy"
    )


def _transfer_parameters(estimator, family: str, measure: str, noise):
    if family == "renyi":
        parameter, parameter_rejection = _parse_alpha(estimator, measure)
    else:
        parameter, parameter_rejection = _parse_q(estimator, measure)
    k = _parse_k(estimator)
    noise_level, noise_rejection = noise
    minkowski_p, metric_rejection = _parse_minkowski_p(estimator, measure)
    return (
        parameter,
        k,
        noise_level,
        minkowski_p,
        parameter_rejection,
        noise_rejection,
        metric_rejection,
    )


def _prepare_transfer(estimator, *, family: str, kind: str):
    """O(1) descriptor preparation for Rényi/Tsallis TE and CTE."""
    measure = _transfer_measure(family, kind)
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
    # The Python reference adds noise before history validation and slicing,
    # so unrepresentable integer noise errors precede history errors and
    # warnings while non-finite noise keeps history validation precedence.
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
            parameter,
            k,
            noise_level,
            minkowski_p,
            parameter_rejection,
            noise_rejection,
            metric_rejection,
        ) = _transfer_parameters(estimator, family, measure, noise)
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
    if parameter_rejection is not None:
        return parameter_rejection
    pole_rejection = _parameter_pole_rejection(k, parameter, measure)
    if pole_rejection is not None:
        return pole_rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    _emit_step_warning(step_warning, kind)
    prepared_cls = {
        ("renyi", "te"): _PreparedRenyiTE,
        ("renyi", "cte"): _PreparedRenyiCTE,
        ("tsallis", "te"): _PreparedTsallisTE,
        ("tsallis", "cte"): _PreparedTsallisCTE,
    }[(family, kind)]
    common = dict(
        n=n,
        local_length=local_length,
        k=k,
        noise_level=noise_level,
        noise_seed=noise_seed,
        minkowski_p=minkowski_p,
        src_hist_len=src_hist,
        dest_hist_len=dest_hist,
        step_size=step,
        workers=workers,
        force_cpu=_force_cpu(estimator),
    )
    parameter_name = "alpha" if family == "renyi" else "q"
    if kind == "te":
        return prepared_cls(
            source=descriptors[0],
            dest=descriptors[1],
            **{parameter_name: parameter},
            **common,
        )
    return prepared_cls(
        source=descriptors[0],
        dest=descriptors[1],
        cond=descriptors[2],
        **{parameter_name: parameter},
        cond_hist_len=cond_hist,
        **common,
    )


def _prepare_renyi_te(estimator):
    """O(1) descriptor preparation for Rényi transfer entropy."""
    return _prepare_transfer(estimator, family="renyi", kind="te")


def _prepare_renyi_cte(estimator):
    """O(1) descriptor preparation for Rényi conditional transfer entropy."""
    return _prepare_transfer(estimator, family="renyi", kind="cte")


def _prepare_tsallis_te(estimator):
    """O(1) descriptor preparation for Tsallis transfer entropy."""
    return _prepare_transfer(estimator, family="tsallis", kind="te")


def _prepare_tsallis_cte(estimator):
    """O(1) descriptor preparation for Tsallis conditional transfer entropy."""
    return _prepare_transfer(estimator, family="tsallis", kind="cte")


def _te_global_invoker(names, parameter_name):
    resolve = method_resolver(names.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.k,
            getattr(prepared, parameter_name),
            _NATURAL_BASE,
            prepared.minkowski_p,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.step_size,
            prepared.noise_level,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _cte_global_invoker(names, parameter_name):
    resolve = method_resolver(names.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.source_wire,
            prepared.dest_wire,
            prepared.cond_wire,
            prepared.k,
            getattr(prepared, parameter_name),
            _NATURAL_BASE,
            prepared.minkowski_p,
            prepared.src_hist_len,
            prepared.dest_hist_len,
            prepared.cond_hist_len,
            prepared.step_size,
            prepared.noise_level,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def register():
    """Register native Rényi and Tsallis TE and CTE operations."""
    from ..estimators.transfer_entropy.renyi import (
        RenyiCTEEstimator,
        RenyiTEEstimator,
    )
    from ..estimators.transfer_entropy.tsallis import (
        TsallisCTEEstimator,
        TsallisTEEstimator,
    )

    register_operation(
        NativeOperation(
            estimator_type=RenyiTEEstimator,
            capability=_TE_RENYI_NAMES.root,
            prepare=_prepare_renyi_te,
            invoke_global=_te_global_invoker(_TE_RENYI_NAMES, "alpha"),
            global_capability=_TE_RENYI_NAMES.global_capability,
            validate=_validate_renyi_te,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=RenyiCTEEstimator,
            capability=_CTE_RENYI_NAMES.root,
            prepare=_prepare_renyi_cte,
            invoke_global=_cte_global_invoker(_CTE_RENYI_NAMES, "alpha"),
            global_capability=_CTE_RENYI_NAMES.global_capability,
            validate=_validate_renyi_cte,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=TsallisTEEstimator,
            capability=_TE_TSALLIS_NAMES.root,
            prepare=_prepare_tsallis_te,
            invoke_global=_te_global_invoker(_TE_TSALLIS_NAMES, "q"),
            global_capability=_TE_TSALLIS_NAMES.global_capability,
            validate=_validate_tsallis_te,
            scale=_tsallis_scale,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=TsallisCTEEstimator,
            capability=_CTE_TSALLIS_NAMES.root,
            prepare=_prepare_tsallis_cte,
            invoke_global=_cte_global_invoker(_CTE_TSALLIS_NAMES, "q"),
            global_capability=_CTE_TSALLIS_NAMES.global_capability,
            validate=_validate_tsallis_cte,
            scale=_tsallis_scale,
        )
    )
