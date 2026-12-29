"""Adapters for native Rényi and Tsallis mutual and conditional mutual information.

The Rust binding evaluates global-only exponential-family MI and CMI values
from typed continuous descriptors using the core runtime-dimensional API.
Python owns O(1) metadata validation, parameter validation, noise-seed
derivation, base/scale protocol handling, warnings, exceptions and pre-call
fallback decisions. Constructor inputs are captured as raw post-offset and
post-normalization arrays without mutating public arrays or converting them to
2D views. The adapter avoids value scans, copies, casts, ``column_stack`` and
KD-tree helpers on native paths.

MI accepts arbitrary variable blocks and CMI accepts arbitrary data variable
blocks plus a conditioning block, matching the Python generalized formulas
within the combined 32-dimension limit. Rényi and Tsallis with ``alpha == 1``
or ``q == 1`` use native natural-log values with normal supported-base
validation and Python scale conversion. Tsallis with ``q != 1`` ignores the
base entirely and resolves to scale ``1.0``. Nonzero noise levels derive one
deterministic scalar seed from supported NumPy RNGs only after all non-RNG
checks pass. Empty arrays, zero-column arrays, degenerate sample bounds,
unsupported RNGs and unsupported worker requests return soft pre-call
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
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from .expfam_kl import _derive_noise_seed, _parse_noise_level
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
    _is_empty_rows,
    _is_zero_column_nonempty,
    _policy_rejection,
    _shape_rejection,
    _worker_policy_request,
)
from .models import NOT_APPLICABLE
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .validation import validate_supported_base

_RENYI_MI_NAMES = NativeNames("mi.renyi", "renyi_mi")
_RENYI_CMI_NAMES = NativeNames("cmi.renyi", "renyi_cmi")
_TSALLIS_MI_NAMES = NativeNames("mi.tsallis", "tsallis_mi")
_TSALLIS_CMI_NAMES = NativeNames("cmi.tsallis", "tsallis_cmi")


@dataclass(frozen=True, slots=True)
class _PreparedRenyiMI:
    variables: tuple[NativeGroup, ...]
    rows: int
    k: int
    alpha: float
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def series_wire(self):
        return tuple(group.wire for group in self.variables)


@dataclass(frozen=True, slots=True)
class _PreparedRenyiCMI:
    data: tuple[NativeGroup, ...]
    cond: NativeGroup
    rows: int
    k: int
    alpha: float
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
class _PreparedTsallisMI:
    variables: tuple[NativeGroup, ...]
    rows: int
    k: int
    q: float
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def series_wire(self):
        return tuple(group.wire for group in self.variables)


@dataclass(frozen=True, slots=True)
class _PreparedTsallisCMI:
    data: tuple[NativeGroup, ...]
    cond: NativeGroup
    rows: int
    k: int
    q: float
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


def _validate_renyi_mi(estimator):
    return validate_supported_base(estimator.base, measure="Renyi mutual information")


def _validate_renyi_cmi(estimator):
    return validate_supported_base(
        estimator.base, measure="Renyi conditional mutual information"
    )


def _validate_tsallis_mi(estimator):
    if not _tsallis_uses_base(estimator):
        return None
    return validate_supported_base(estimator.base, measure="Tsallis mutual information")


def _validate_tsallis_cmi(estimator):
    if not _tsallis_uses_base(estimator):
        return None
    return validate_supported_base(
        estimator.base, measure="Tsallis conditional mutual information"
    )


def _empty_rejection(measure: str) -> DescriptorRejection:
    return _policy_rejection(f"Native {measure} does not support empty data arrays.")


def _measure_noise_level(estimator, measure: str):
    if estimator.noise_level is None:
        return 0.0, None
    return _parse_noise_level(estimator, measure)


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


def _measure_parameters(estimator, family: str, measure: str):
    if family == "renyi":
        parameter, parameter_rejection = _parse_alpha(estimator, measure)
    else:
        parameter, parameter_rejection = _parse_q(estimator, measure)
    k = _parse_k(estimator)
    noise_level, noise_rejection = _measure_noise_level(estimator, measure)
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


def _parameter_rejections(
    parameter,
    k,
    measure,
    parameter_rejection,
    noise_rejection,
    metric_rejection,
    worker_rejection,
):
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
    return None


def _prepare_mi(estimator, family: str, measure: str, prepared_cls):
    raw = _raw_data(estimator)
    if raw is None or not isinstance(raw, (tuple, list)) or len(raw) < 2:
        return NOT_APPLICABLE
    (
        parameter,
        k,
        noise_level,
        minkowski_p,
        parameter_rejection,
        noise_rejection,
        metric_rejection,
    ) = _measure_parameters(estimator, family, measure)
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
    rejection = _parameter_rejections(
        parameter,
        k,
        measure,
        parameter_rejection,
        noise_rejection,
        metric_rejection,
        worker_rejection,
    )
    if rejection is not None:
        return rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    return prepared_cls(
        tuple(descriptors),
        rows,
        k,
        parameter,
        noise_level,
        noise_seed,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _prepare_cmi(estimator, family: str, measure: str, prepared_cls):
    raw = _raw_data(estimator)
    if raw is None or not isinstance(raw, (tuple, list)) or len(raw) < 2:
        return NOT_APPLICABLE
    cond = _raw_cond(estimator)
    if cond is None:
        return NOT_APPLICABLE
    (
        parameter,
        k,
        noise_level,
        minkowski_p,
        parameter_rejection,
        noise_rejection,
        metric_rejection,
    ) = _measure_parameters(estimator, family, measure)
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
    rejection = _parameter_rejections(
        parameter,
        k,
        measure,
        parameter_rejection,
        noise_rejection,
        metric_rejection,
        worker_rejection,
    )
    if rejection is not None:
        return rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    return prepared_cls(
        tuple(data_descriptors),
        cond_descriptor,
        rows,
        k,
        parameter,
        noise_level,
        noise_seed,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _prepare_renyi_mi(estimator):
    """O(1) descriptor preparation for Rényi mutual information."""
    return _prepare_mi(estimator, "renyi", "Renyi mutual information", _PreparedRenyiMI)


def _prepare_renyi_cmi(estimator):
    """O(1) descriptor preparation for Rényi conditional mutual information."""
    return _prepare_cmi(
        estimator,
        "renyi",
        "Renyi conditional mutual information",
        _PreparedRenyiCMI,
    )


def _prepare_tsallis_mi(estimator):
    """O(1) descriptor preparation for Tsallis mutual information."""
    return _prepare_mi(
        estimator, "tsallis", "Tsallis mutual information", _PreparedTsallisMI
    )


def _prepare_tsallis_cmi(estimator):
    """O(1) descriptor preparation for Tsallis conditional mutual information."""
    return _prepare_cmi(
        estimator,
        "tsallis",
        "Tsallis conditional mutual information",
        _PreparedTsallisCMI,
    )


def _mi_global_invoker(names, parameter_name):
    resolve = method_resolver(names.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.series_wire,
            prepared.k,
            getattr(prepared, parameter_name),
            _NATURAL_BASE,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _cmi_global_invoker(names, parameter_name):
    resolve = method_resolver(names.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.data_wire,
            prepared.cond_wire,
            prepared.k,
            getattr(prepared, parameter_name),
            _NATURAL_BASE,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def register():
    """Register native Rényi and Tsallis MI and CMI operations."""
    from ..estimators.mutual_information.renyi import (
        RenyiCMIEstimator,
        RenyiMIEstimator,
    )
    from ..estimators.mutual_information.tsallis import (
        TsallisCMIEstimator,
        TsallisMIEstimator,
    )

    register_operation(
        NativeOperation(
            estimator_type=RenyiMIEstimator,
            capability=_RENYI_MI_NAMES.root,
            prepare=_prepare_renyi_mi,
            invoke_global=_mi_global_invoker(_RENYI_MI_NAMES, "alpha"),
            global_capability=_RENYI_MI_NAMES.global_capability,
            validate=_validate_renyi_mi,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=RenyiCMIEstimator,
            capability=_RENYI_CMI_NAMES.root,
            prepare=_prepare_renyi_cmi,
            invoke_global=_cmi_global_invoker(_RENYI_CMI_NAMES, "alpha"),
            global_capability=_RENYI_CMI_NAMES.global_capability,
            validate=_validate_renyi_cmi,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=TsallisMIEstimator,
            capability=_TSALLIS_MI_NAMES.root,
            prepare=_prepare_tsallis_mi,
            invoke_global=_mi_global_invoker(_TSALLIS_MI_NAMES, "q"),
            global_capability=_TSALLIS_MI_NAMES.global_capability,
            validate=_validate_tsallis_mi,
            scale=_tsallis_scale,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=TsallisCMIEstimator,
            capability=_TSALLIS_CMI_NAMES.root,
            prepare=_prepare_tsallis_cmi,
            invoke_global=_cmi_global_invoker(_TSALLIS_CMI_NAMES, "q"),
            global_capability=_TSALLIS_CMI_NAMES.global_capability,
            validate=_validate_tsallis_cmi,
            scale=_tsallis_scale,
        )
    )
