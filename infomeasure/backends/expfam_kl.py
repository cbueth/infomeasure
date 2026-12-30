"""Adapters for native Kozachenko-Leonenko entropy and cross-entropy.

The Rust binding evaluates KL entropy/joint entropy and cross-entropy from
typed continuous descriptors using the core runtime-dimensional expfam API.
Python owns O(1) metadata validation, parameter validation, noise-seed
derivation, base/scale protocol handling, warnings, exceptions and pre-call
fallback decisions. Constructor inputs are captured as raw descriptors before
eager 2D view conversion, and native joint entropy does not mutate
``self.data`` through ``column_stack``. The adapter itself avoids value scans,
copies, casts, ``column_stack`` and KD-tree helpers on native paths. Dimensions
above 32 per density space, Python numeric edge cases (empty arrays, self-query
``k >= N``, cross ``k > len(Q)``), unsupported bases, non-finite noise levels
and unsupported worker requests return soft pre-call rejections so ``auto``
preserves Python reference behavior and explicit ``rust`` raises a clear
unsupported error. Non-finite numeric values are rejected by Rust with the
Python-compatible error message.

Lazy local values are computed on demand from the current input contents, as
in the shared native protocol. If an input array is mutated in place after a
global-only result, a later ``local_vals()`` call observes the mutated data and
can differ from the cached global value. The Python reference caches both local
and global values during its single calculation. Structural reassignments
remain snapshot-safe and invalidate the normal estimator cache.
"""

from dataclasses import dataclass
from io import UnsupportedOperation
from math import isfinite

from numpy import empty, float64, inf, integer, issubdtype, uint64

from ..utils.exceptions import CROSS_ENTROPY_LOCAL_VALUES_ERROR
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
    _shape_rejection,
    _worker_policy_request,
    _worker_request,
)
from .models import NOT_APPLICABLE, LocalResult
from .native import method_resolver
from .protocol import NativeNames, NativeOperation, register_operation
from .validation import validate_supported_base

_ENTROPY_NAMES = NativeNames("entropy.kl", "kl_entropy")
_CROSS_NAMES = NativeNames("cross_entropy.kl", "kl_cross_entropy")


@dataclass(frozen=True, slots=True)
class _PreparedKLEntropy:
    group: NativeGroup
    rows: int
    k: int
    ksg_id: int
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    workers: int | None

    @property
    def wire(self):
        return self.group.wire


@dataclass(frozen=True, slots=True)
class _PreparedKLCross:
    p: NativeGroup
    q: NativeGroup
    p_rows: int
    q_rows: int
    k: int
    ksg_id: int
    noise_level: float
    noise_seed: int | None
    minkowski_p: float
    workers: int | None

    @property
    def p_wire(self):
        return self.p.wire

    @property
    def q_wire(self):
        return self.q.wire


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


def _validate_kl_entropy(estimator):
    return validate_supported_base(estimator.base, measure="KL entropy")


def _validate_kl_cross_entropy(estimator):
    return validate_supported_base(estimator.base, measure="KL cross-entropy")


def _parse_k(estimator) -> int:
    k = estimator.k
    if not issubdtype(type(k), integer) or k <= 0:
        raise ValueError(
            "The number of nearest neighbors (k) must be a positive "
            f"integer, but got {k}."
        )
    return int(k)


def _parse_ksg_id(estimator) -> int:
    ksg_id = estimator.ksg_id
    if ksg_id not in {1, 2}:
        raise ValueError(f"ksg_id must be 1 or 2, but got {ksg_id}.")
    return 1 if ksg_id == 1 else 2


def _parse_minkowski_p(estimator, measure: str):
    minkowski_p = estimator.minkowski_p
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


def _noise_seed(rng) -> int | None:
    """Derive an advancing O(1) scalar seed from a supported Python RNG.

    Standard NumPy ``Generator`` (``integers``) and legacy ``RandomState``
    (``randint``) objects supply one uint64 seed draw per native calculation,
    so repeated calculations advance the Python stream like the reference
    while the native Gaussian stage remains deterministic for that seed.
    Unsupported RNG objects return ``None`` so nonzero noise falls back under
    ``auto`` or raises under explicit ``rust`` instead of silently using an
    unseeded native RNG. Native noise is not expected to match NumPy's normal
    stream bit-for-bit.
    """
    if rng is None:
        return None
    for name in ("integers", "randint"):
        draw = getattr(rng, name, None)
        if not callable(draw):
            continue
        try:
            value = draw(0, 1 << 64, dtype=uint64)
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if isinstance(value, (int, integer)) and not isinstance(value, bool):
            scalar = int(value)
            if 0 <= scalar < 1 << 64:
                return scalar
    return None


def _parse_noise_level(estimator, measure: str):
    noise_level = estimator.noise_level
    if noise_level < 0:
        raise ValueError(
            f"The noise level must be non-negative, but got {noise_level}."
        )
    try:
        level = float(noise_level)
    except OverflowError:
        return None, _policy_rejection(
            f"Native {measure} cannot represent this noise_level in f64."
        )
    if not isfinite(level):
        return None, _policy_rejection(
            f"Native {measure} does not support non-finite noise_level values."
        )
    return level, None


def _parse_optional_noise_level(estimator, measure: str):
    """Parse noise levels that may use ``None`` as disabled noise."""
    if estimator.noise_level is None:
        return 0.0, None
    return _parse_noise_level(estimator, measure)


def _noise_level_overflows_f64(value) -> bool:
    """Whether converting a noise level to f64 raises ``OverflowError``."""
    try:
        float(value)
    except OverflowError:
        return True
    return False


def _derive_noise_seed(estimator, noise_level: float, measure: str):
    if noise_level == 0.0:
        return None, None
    seed = _noise_seed(getattr(estimator, "rng", None))
    if seed is None:
        return None, _policy_rejection(
            f"Native {measure} does not support this RNG for nonzero noise_level "
            "(requires a NumPy Generator or RandomState)."
        )
    return seed, None


def _empty_rejection(measure: str) -> DescriptorRejection:
    return _policy_rejection(
        f"Native {measure} does not support empty data or empty query/reference arrays."
    )


def _entropy_values(value):
    return value if isinstance(value, tuple) else (value,)


def _entropy_has(value, predicate) -> bool:
    return any(predicate(item) for item in _entropy_values(value))


def _kl_parameters(estimator, measure: str):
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


def _prepare_kl_entropy(estimator):
    """O(1) descriptor preparation for KL entropy and joint entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 1:
        return NOT_APPLICABLE
    measure = "KL entropy"
    (
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_rejection,
        metric_rejection,
    ) = _kl_parameters(estimator, measure)
    value = raw[0]
    if isinstance(value, tuple) and not value:
        return _empty_rejection(measure)
    if _entropy_has(value, _is_0d):
        return _shape_rejection(measure)
    if _entropy_has(value, _is_empty_rows):
        return _empty_rejection(measure)
    if _entropy_has(value, _is_zero_column_nonempty):
        return _shape_rejection(measure)
    descriptor = continuous_variable_descriptor(value)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    if descriptor.column_count > _MAX_DIMENSION:
        return _dimension_rejection(measure)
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
    if noise_rejection is not None:
        return noise_rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    return _PreparedKLEntropy(
        descriptor,
        descriptor.rows,
        k,
        ksg_id,
        noise_level,
        noise_seed,
        minkowski_p,
        workers,
    )


def _prepare_kl_cross_entropy(estimator):
    """O(1) descriptor preparation for KL cross-entropy."""
    raw = _raw_data(estimator)
    if raw is None or len(raw) != 2:
        return NOT_APPLICABLE
    measure = "KL cross-entropy"
    (
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_rejection,
        metric_rejection,
    ) = _kl_parameters(estimator, measure)
    p, q = raw
    # Python checks empty query/reference clouds before touching KDTree and
    # returns NaN for either empty input. Structural Q checks and the later
    # Rust Q-before-P decode preserve Python's error precedence ahead of any
    # P/Q dimension mismatch.
    if _is_0d(q):
        return _shape_rejection(measure)
    if _is_empty_rows(q):
        return _empty_rejection(measure)
    if _is_0d(p):
        return _shape_rejection(measure)
    if _is_empty_rows(p):
        return _empty_rejection(measure)
    if _is_zero_column_nonempty(p) or _is_zero_column_nonempty(q):
        return _shape_rejection(measure)
    p_descriptor = continuous_variable_descriptor(p)
    q_descriptor = continuous_variable_descriptor(q)
    rejection = _first_descriptor_rejection((p_descriptor, q_descriptor))
    if rejection is not None:
        return rejection
    if (
        p_descriptor.column_count > _MAX_DIMENSION
        or q_descriptor.column_count > _MAX_DIMENSION
    ):
        return _dimension_rejection(measure)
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
    if noise_rejection is not None:
        return noise_rejection
    noise_seed, seed_rejection = _derive_noise_seed(estimator, noise_level, measure)
    if seed_rejection is not None:
        return seed_rejection
    return _PreparedKLCross(
        p_descriptor,
        q_descriptor,
        p_descriptor.rows,
        q_descriptor.rows,
        k,
        ksg_id,
        noise_level,
        noise_seed,
        minkowski_p,
        workers,
    )


def _entropy_global_invoker():
    resolve = method_resolver(_ENTROPY_NAMES.method("global"))

    def invoke(native, prepared, estimator):
        return resolve(native)(
            prepared.wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            prepared.workers,
        )

    return invoke


def _entropy_local_invoker():
    resolve = method_resolver(_ENTROPY_NAMES.method("local"))

    def invoke(native, prepared, estimator, scale):
        local_scaled = empty(prepared.rows, dtype=float64)
        global_scaled = resolve(native)(
            prepared.wire,
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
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
            prepared.k,
            prepared.ksg_id,
            prepared.noise_level,
            prepared.minkowski_p,
            prepared.noise_seed,
            prepared.workers,
        )

    return invoke


def _cross_local_error():
    return UnsupportedOperation(CROSS_ENTROPY_LOCAL_VALUES_ERROR)


def register():
    """Register native KL cross-entropy then KL entropy operations."""
    from ..estimators.entropy.kozachenko_leonenko import (
        KozachenkoLeonenkoEntropyEstimator,
    )

    # Cross-entropy shares KozachenkoLeonenkoEntropyEstimator and must be
    # registered first so two-input requests match before the entropy predicate.
    register_operation(
        NativeOperation(
            estimator_type=KozachenkoLeonenkoEntropyEstimator,
            capability=_CROSS_NAMES.root,
            prepare=_prepare_kl_cross_entropy,
            invoke_global=_cross_global_invoker(),
            global_capability=_CROSS_NAMES.global_capability,
            predicate=_is_cross_entropy,
            validate=_validate_kl_cross_entropy,
            local_unavailable_error=_cross_local_error,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=KozachenkoLeonenkoEntropyEstimator,
            capability=_ENTROPY_NAMES.root,
            prepare=_prepare_kl_entropy,
            invoke_global=_entropy_global_invoker(),
            invoke_local=_entropy_local_invoker(),
            global_capability=_ENTROPY_NAMES.global_capability,
            local_capability=_ENTROPY_NAMES.local_capability,
            predicate=_is_entropy,
            validate=_validate_kl_entropy,
        )
    )
