"""Adapters for native Rényi and Tsallis entropy and cross-entropy.

The Rust binding evaluates the global-only exponential-family measures from
typed continuous descriptors using the core runtime-dimensional API. Python
owns O(1) metadata validation, parameter validation, base policy handling,
warnings, exceptions and pre-call fallback decisions. Constructor inputs are
captured as raw descriptors before eager 2D view conversion, and native joint
entropy never mutates ``self.data`` through ``column_stack``. The adapter
avoids value scans, copies, casts and KD-tree helpers on native paths.

Rényi and Tsallis with ``alpha == 1`` or ``q == 1`` use native natural-log
values with normal supported-base validation and Python scale conversion.
Tsallis with ``q != 1`` ignores the base entirely, including invalid or
non-finite bases, and resolves to scale ``1.0`` with natural values. Dimensions
above 32 per density space, empty arrays, degenerate sample bounds and
unsupported worker requests return soft pre-call rejections so ``auto``
preserves Python reference behavior and explicit ``rust`` raises a clear
unsupported error.
"""

from dataclasses import dataclass
from io import UnsupportedOperation
from math import e as _NATURAL_BASE, isfinite

from numpy import inf, integer, issubdtype

from ..utils.exceptions import CROSS_ENTROPY_LOCAL_VALUES_ERROR
from .common import entropy_scale
from .descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from .kernel_entropy import (
    _MAX_DIMENSION,
    _dimension_rejection,
    _first_descriptor_rejection,
    _is_0d,
    _is_empty_rows,
    _is_zero_column_nonempty,
    _policy_rejection,
    _raw_columns,
    _shape_rejection,
    _worker_policy_request,
    _worker_request,
)
from .models import NOT_APPLICABLE
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .validation import validate_supported_base

_RENYI_ENTROPY_NAMES = NativeNames("entropy.renyi", "renyi_entropy")
_RENYI_CROSS_NAMES = NativeNames("cross_entropy.renyi", "renyi_cross_entropy")
_TSALLIS_ENTROPY_NAMES = NativeNames("entropy.tsallis", "tsallis_entropy")
_TSALLIS_CROSS_NAMES = NativeNames("cross_entropy.tsallis", "tsallis_cross_entropy")
_CROSS_DIMENSION_MESSAGE = (
    "The data and parameter at which to evaluate the entropy components "
    "must have the same dimensionality."
)


@dataclass(frozen=True, slots=True)
class _PreparedRenyiEntropy:
    group: NativeGroup
    rows: int
    k: int
    alpha: float
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def wire(self):
        return self.group.wire


@dataclass(frozen=True, slots=True)
class _PreparedRenyiCross:
    p: NativeGroup
    q: NativeGroup
    p_rows: int
    q_rows: int
    k: int
    alpha: float
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def p_wire(self):
        return self.p.wire

    @property
    def q_wire(self):
        return self.q.wire


@dataclass(frozen=True, slots=True)
class _PreparedTsallisEntropy:
    group: NativeGroup
    rows: int
    k: int
    q: float
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def wire(self):
        return self.group.wire


@dataclass(frozen=True, slots=True)
class _PreparedTsallisCross:
    p: NativeGroup
    q_data: NativeGroup
    p_rows: int
    q_rows: int
    k: int
    q: float
    minkowski_p: float
    workers: int | None
    force_cpu: bool

    @property
    def p_wire(self):
        return self.p.wire

    @property
    def q_wire(self):
        return self.q_data.wire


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


def _validate_renyi_entropy(estimator):
    return validate_supported_base(estimator.base, measure="Renyi entropy")


def _validate_renyi_cross_entropy(estimator):
    return validate_supported_base(estimator.base, measure="Renyi cross-entropy")


def _tsallis_uses_base(estimator):
    return estimator.q == 1


def _validate_tsallis_entropy(estimator):
    if not _tsallis_uses_base(estimator):
        return None
    return validate_supported_base(estimator.base, measure="Tsallis entropy")


def _validate_tsallis_cross_entropy(estimator):
    if not _tsallis_uses_base(estimator):
        return None
    return validate_supported_base(estimator.base, measure="Tsallis cross-entropy")


def _tsallis_scale(estimator):
    if not _tsallis_uses_base(estimator):
        return 1.0
    return entropy_scale(estimator.base)


def _parse_k(estimator) -> int:
    k = estimator.k
    if not issubdtype(type(k), integer) or k <= 0:
        raise ValueError("The number of nearest neighbors must be a positive integer.")
    return int(k)


def _parse_alpha(estimator, measure: str):
    alpha = estimator.alpha
    if not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError("The Renyi parameter must be a positive number.")
    try:
        value = float(alpha)
    except OverflowError:
        return None, _policy_rejection(
            f"Native {measure} cannot represent this alpha in f64."
        )
    if not isfinite(value):
        return None, _policy_rejection(
            f"Native {measure} does not support non-finite alpha values."
        )
    return value, None


def _parse_q(estimator, measure: str):
    q = estimator.q
    if not isinstance(q, (int, float)) or q <= 0:
        raise ValueError("The Tsallis parameter ``q`` must be a positive number.")
    try:
        value = float(q)
    except OverflowError:
        return None, _policy_rejection(
            f"Native {measure} cannot represent this q in f64."
        )
    if not isfinite(value):
        return None, _policy_rejection(
            f"Native {measure} does not support non-finite q values."
        )
    return value, None


def _parse_minkowski_p(estimator, measure: str):
    minkowski_p = getattr(estimator, "minkowski_p", 2.0)
    if not (1 <= minkowski_p <= inf):
        raise ValueError(
            f"The Minkowski power parameter must be positive, but got {minkowski_p}."
        )
    try:
        value = float(minkowski_p)
    except OverflowError:
        return None, _policy_rejection(
            f"Native {measure} cannot represent this minkowski_p in f64."
        )
    if value != inf and not isfinite(value):
        return None, _policy_rejection(
            f"Native {measure} does not support non-finite minkowski_p values."
        )
    return value, None


def _force_cpu(estimator) -> bool:
    return bool(getattr(estimator, "force_cpu", False))


def _parameter_pole_rejection(k: int, parameter: float, measure: str):
    """Reject integer parameters above k + 1 where core and Python gamma poles differ."""
    if parameter > k + 1 and parameter.is_integer():
        return _policy_rejection(
            f"Native {measure} does not support integer parameter values above "
            "k + 1 because the core gamma pole behavior differs from Python."
        )
    return None


def _empty_rejection(measure: str) -> DescriptorRejection:
    return _policy_rejection(
        f"Native {measure} does not support empty data or empty query/reference arrays."
    )


def _entropy_values(value):
    return value if isinstance(value, tuple) else (value,)


def _entropy_has(value, predicate) -> bool:
    return any(predicate(item) for item in _entropy_values(value))


def _prepare_entropy_descriptor(value, measure: str):
    if isinstance(value, tuple) and not value:
        return None, _empty_rejection(measure)
    if _entropy_has(value, _is_0d):
        return None, _shape_rejection(measure)
    if _entropy_has(value, _is_empty_rows):
        return None, _empty_rejection(measure)
    if _entropy_has(value, _is_zero_column_nonempty):
        return None, _shape_rejection(measure)
    descriptor = continuous_variable_descriptor(value)
    if isinstance(descriptor, DescriptorRejection):
        return None, descriptor
    if descriptor.column_count > _MAX_DIMENSION:
        return None, _dimension_rejection(measure)
    return descriptor, None


def _prepare_cross_descriptors(p, q, measure: str):
    if _is_0d(q) or _is_0d(p):
        return None, None, _shape_rejection(measure)
    p_columns = _raw_columns(p)
    q_columns = _raw_columns(q)
    if p_columns is not None and q_columns is not None and p_columns != q_columns:
        raise ValueError(_CROSS_DIMENSION_MESSAGE)
    if _is_empty_rows(q) or _is_empty_rows(p):
        return None, None, _empty_rejection(measure)
    if _is_zero_column_nonempty(p) or _is_zero_column_nonempty(q):
        return None, None, _shape_rejection(measure)
    p_descriptor = continuous_variable_descriptor(p)
    q_descriptor = continuous_variable_descriptor(q)
    rejection = _first_descriptor_rejection((p_descriptor, q_descriptor))
    if rejection is not None:
        return None, None, rejection
    if p_descriptor.column_count != q_descriptor.column_count:
        raise ValueError(_CROSS_DIMENSION_MESSAGE)
    if (
        p_descriptor.column_count > _MAX_DIMENSION
        or q_descriptor.column_count > _MAX_DIMENSION
    ):
        return None, None, _dimension_rejection(measure)
    return p_descriptor, q_descriptor, None


def _prepare_renyi_entropy(estimator):
    """O(1) descriptor preparation for Rényi entropy and joint entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    measure = "Renyi entropy"
    alpha, alpha_rejection = _parse_alpha(estimator, measure)
    k = _parse_k(estimator)
    minkowski_p, metric_rejection = _parse_minkowski_p(estimator, measure)
    descriptor, rejection = _prepare_entropy_descriptor(raw[0], measure)
    if rejection is not None:
        return rejection
    if k >= descriptor.rows:
        return _policy_rejection(
            f"Native {measure} self-queries require k < number of samples "
            f"(k={k}, samples={descriptor.rows})."
        )
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if alpha_rejection is not None:
        return alpha_rejection
    pole_rejection = _parameter_pole_rejection(k, alpha, measure)
    if pole_rejection is not None:
        return pole_rejection
    return _PreparedRenyiEntropy(
        descriptor,
        descriptor.rows,
        k,
        alpha,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _prepare_renyi_cross_entropy(estimator):
    """O(1) descriptor preparation for Rényi cross-entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    measure = "Renyi cross-entropy"
    alpha, alpha_rejection = _parse_alpha(estimator, measure)
    k = _parse_k(estimator)
    minkowski_p, metric_rejection = _parse_minkowski_p(estimator, measure)
    p, q = raw
    p_descriptor, q_descriptor, rejection = _prepare_cross_descriptors(p, q, measure)
    if rejection is not None:
        return rejection
    if k > q_descriptor.rows:
        return _policy_rejection(
            f"Native {measure} requires k <= reference sample count "
            f"(k={k}, samples={q_descriptor.rows})."
        )
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if alpha_rejection is not None:
        return alpha_rejection
    pole_rejection = _parameter_pole_rejection(k, alpha, measure)
    if pole_rejection is not None:
        return pole_rejection
    return _PreparedRenyiCross(
        p_descriptor,
        q_descriptor,
        p_descriptor.rows,
        q_descriptor.rows,
        k,
        alpha,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _prepare_tsallis_entropy(estimator):
    """O(1) descriptor preparation for Tsallis entropy and joint entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    measure = "Tsallis entropy"
    q, q_rejection = _parse_q(estimator, measure)
    k = _parse_k(estimator)
    minkowski_p, metric_rejection = _parse_minkowski_p(estimator, measure)
    descriptor, rejection = _prepare_entropy_descriptor(raw[0], measure)
    if rejection is not None:
        return rejection
    if k >= descriptor.rows:
        return _policy_rejection(
            f"Native {measure} self-queries require k < number of samples "
            f"(k={k}, samples={descriptor.rows})."
        )
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if q_rejection is not None:
        return q_rejection
    pole_rejection = _parameter_pole_rejection(k, q, measure)
    if pole_rejection is not None:
        return pole_rejection
    return _PreparedTsallisEntropy(
        descriptor,
        descriptor.rows,
        k,
        q,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _prepare_tsallis_cross_entropy(estimator):
    """O(1) descriptor preparation for Tsallis cross-entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    measure = "Tsallis cross-entropy"
    q, q_rejection = _parse_q(estimator, measure)
    k = _parse_k(estimator)
    minkowski_p, metric_rejection = _parse_minkowski_p(estimator, measure)
    p, q_data = raw
    p_descriptor, q_descriptor, rejection = _prepare_cross_descriptors(
        p, q_data, measure
    )
    if rejection is not None:
        return rejection
    if k > q_descriptor.rows:
        return _policy_rejection(
            f"Native {measure} requires k <= reference sample count "
            f"(k={k}, samples={q_descriptor.rows})."
        )
    workers, worker_rejection = _worker_policy_request(estimator, measure)
    if worker_rejection is not None:
        return worker_rejection
    if metric_rejection is not None:
        return metric_rejection
    if q_rejection is not None:
        return q_rejection
    pole_rejection = _parameter_pole_rejection(k, q, measure)
    if pole_rejection is not None:
        return pole_rejection
    return _PreparedTsallisCross(
        p_descriptor,
        q_descriptor,
        p_descriptor.rows,
        q_descriptor.rows,
        k,
        q,
        minkowski_p,
        workers,
        _force_cpu(estimator),
    )


def _renyi_entropy_global_invoker():
    resolve = method_resolver(_RENYI_ENTROPY_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.wire,
            prepared.k,
            prepared.alpha,
            _NATURAL_BASE,
            prepared.minkowski_p,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _renyi_cross_global_invoker():
    resolve = method_resolver(_RENYI_CROSS_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.p_wire,
            prepared.q_wire,
            prepared.k,
            prepared.alpha,
            _NATURAL_BASE,
            prepared.minkowski_p,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _tsallis_entropy_global_invoker():
    resolve = method_resolver(_TSALLIS_ENTROPY_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.wire,
            prepared.k,
            prepared.q,
            _NATURAL_BASE,
            prepared.minkowski_p,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _tsallis_cross_global_invoker():
    resolve = method_resolver(_TSALLIS_CROSS_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.p_wire,
            prepared.q_wire,
            prepared.k,
            prepared.q,
            _NATURAL_BASE,
            prepared.minkowski_p,
            prepared.workers,
            prepared.force_cpu,
        )

    return invoke


def _cross_local_error():
    return UnsupportedOperation(CROSS_ENTROPY_LOCAL_VALUES_ERROR)


def register():
    """Register native Rényi and Tsallis cross-entropy then entropy operations."""
    from ..estimators.entropy.renyi import RenyiEntropyEstimator
    from ..estimators.entropy.tsallis import TsallisEntropyEstimator

    # Cross-entropy shares each estimator class with simple/joint entropy and
    # must be registered first so two-input requests match before entropy.
    register_operation(
        NativeOperation(
            estimator_type=RenyiEntropyEstimator,
            capability=_RENYI_CROSS_NAMES.root,
            prepare=_prepare_renyi_cross_entropy,
            invoke_global=_renyi_cross_global_invoker(),
            global_capability=_RENYI_CROSS_NAMES.global_capability,
            predicate=_is_cross_entropy,
            validate=_validate_renyi_cross_entropy,
            local_unavailable_error=_cross_local_error,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=TsallisEntropyEstimator,
            capability=_TSALLIS_CROSS_NAMES.root,
            prepare=_prepare_tsallis_cross_entropy,
            invoke_global=_tsallis_cross_global_invoker(),
            global_capability=_TSALLIS_CROSS_NAMES.global_capability,
            predicate=_is_cross_entropy,
            validate=_validate_tsallis_cross_entropy,
            scale=_tsallis_scale,
            local_unavailable_error=_cross_local_error,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=RenyiEntropyEstimator,
            capability=_RENYI_ENTROPY_NAMES.root,
            prepare=_prepare_renyi_entropy,
            invoke_global=_renyi_entropy_global_invoker(),
            global_capability=_RENYI_ENTROPY_NAMES.global_capability,
            predicate=_is_entropy,
            validate=_validate_renyi_entropy,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=TsallisEntropyEstimator,
            capability=_TSALLIS_ENTROPY_NAMES.root,
            prepare=_prepare_tsallis_entropy,
            invoke_global=_tsallis_entropy_global_invoker(),
            global_capability=_TSALLIS_ENTROPY_NAMES.global_capability,
            predicate=_is_entropy,
            validate=_validate_tsallis_entropy,
            scale=_tsallis_scale,
        )
    )
