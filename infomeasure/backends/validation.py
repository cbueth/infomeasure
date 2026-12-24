"""Shared validation primitives for native discrete adapters.

All estimator families use these helpers so base support, concentration
parsing, overflow guards, ANSB parameters and observation/count validation
cannot drift apart. Returned reasons are passed to the backend policy: ``auto``
falls back to Python and explicit ``rust`` raises them.
"""

from math import isfinite, isinf

from numpy import iinfo, int64, uintp

from .common import raw_discrete_inputs

USIZE_MAX = int(iinfo(uintp).max)
INT64_MAX = int(iinfo(int64).max)

_GENERAL_ALPHA_ERROR = (
    "Concentration parameter must be a float or one of the following"
    "strings: \n'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
    "Received: {}"
)
_CASE_MISMATCH_ALPHA_ERROR = (
    "Concentration parameter '{}' not recognized. "
    "Must be a float or one of the following strings: \n"
    "'jeffrey', 'laplace', 'sch-grass', 'min-max'\n"
    "Received: {}"
)


def is_supported_base(base) -> bool:
    """Whether a logarithmic base is finite, positive and not 1."""
    if isinstance(base, str):
        return base == "e"
    if isinstance(base, bool):
        return False
    try:
        if isinstance(base, int):
            if base <= 0 or base == 1:
                return False
            # Preserve fallback for Python integers that cannot be represented
            # as a finite float (matching float(base) conversion in Python).
            return bool(isfinite(float(base)))
        return bool(isfinite(base) and base > 0 and base != 1)
    except (TypeError, ValueError, OverflowError):
        return False


def validate_supported_base(base, *, measure: str) -> str | None:
    """Return an unsupported reason when ``base`` is not native-compatible."""
    if not is_supported_base(base):
        return f"Native {measure} requires a positive base other than 1."
    return None


def count_override(value, *, max_value=None):
    """Validate an optional non-negative integer override."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return NotImplemented
    if max_value is not None and value > max_value:
        return NotImplemented
    return value


def bayes_alpha_kind(
    alpha,
    *,
    numeric_as_float=True,
    case_mismatch_error=False,
    overflow_to_none=False,
):
    """Parse a Bayes concentration parameter into a native kind/value pair."""
    if isinstance(alpha, (int, float)):
        if not numeric_as_float:
            return "value", alpha
        try:
            return "value", float(alpha)
        except OverflowError:
            if overflow_to_none:
                return None
            raise
    if isinstance(alpha, str):
        lowered = alpha.lower()
        if lowered in ("jeffrey", "laplace", "sch-grass"):
            return lowered, 0.0
        if alpha == "min-max":
            return "min-max", 0.0
        if case_mismatch_error and lowered == "min-max":
            raise ValueError(_CASE_MISMATCH_ALPHA_ERROR.format(alpha, alpha))
    raise ValueError(_GENERAL_ALPHA_ERROR.format(alpha))


def numeric_alpha_value(alpha, n_k_pairs):
    """Validate and convert a numeric Bayes alpha against N/K bounds."""
    max_n = max(n for n, _ in n_k_pairs)
    if isinstance(alpha, int):
        if alpha < 0 or alpha > INT64_MAX - max_n:
            return NotImplemented
    value = float(alpha)
    if not isfinite(value) or value < 0:
        return NotImplemented
    for n, k in n_k_pairs:
        if not isfinite(n + k * value):
            return NotImplemented
    return value


def validate_bayes_parameters(
    alpha,
    k_param,
    *,
    measure: str,
    n_bound: int = 0,
    k_pairs=None,
    numeric_as_float: bool = True,
    numeric_reason: str | None = None,
    overflow_reason: str | None = None,
    count_first: bool = True,
):
    """Validate Bayes ``alpha``/``K`` for any discrete estimator family.

    Returns ``((alpha_kind, alpha_value, k_override), None)`` or
    ``(None, reason)``. ``count_first`` selects each family's alpha/K parsing
    and error precedence: entropy validates ``K`` first, while cross-entropy
    parses ``alpha`` first.
    """
    if count_first:
        k_override = count_override(k_param, max_value=USIZE_MAX)
        if k_override is NotImplemented:
            return None, f"Native Bayes {measure} requires a non-negative integer K."
        alpha_kind, alpha_value = bayes_alpha_kind(
            alpha,
            numeric_as_float=numeric_as_float,
            case_mismatch_error=True,
        )
    else:
        alpha_kind, alpha_value = bayes_alpha_kind(
            alpha,
            numeric_as_float=numeric_as_float,
            case_mismatch_error=True,
        )
        k_override = count_override(k_param, max_value=USIZE_MAX)
        if k_override is NotImplemented:
            return None, f"Native Bayes {measure} requires a non-negative integer K."

    if k_pairs is None:
        effective_pairs = [
            (
                int(n_bound),
                max(int(n_bound), k_override if k_override is not None else 0, 1),
            )
        ]
    else:
        effective_pairs = [
            (int(n), k_override if k_override is not None else int(k))
            for n, k in k_pairs
        ]
    max_n = max((n for n, _ in effective_pairs), default=0)
    numeric_message = numeric_reason or (
        f"Native Bayes {measure} requires a finite non-negative numeric alpha."
    )
    overflow_message = overflow_reason or numeric_message

    if alpha_kind == "value":
        if numeric_as_float:
            if isinstance(alpha, int) and (alpha < 0 or alpha > INT64_MAX - max_n):
                return None, numeric_message
            if not isfinite(alpha_value) or alpha_value < 0:
                return None, numeric_message
            for n, k in effective_pairs:
                if (
                    isinf(alpha_value * k)
                    or isinf(alpha_value + n)
                    or isinf(n + k * alpha_value)
                ):
                    return None, overflow_message
        else:
            alpha_value = numeric_alpha_value(alpha, effective_pairs)
            if alpha_value is NotImplemented:
                return None, numeric_message

    if k_override == 0 and alpha_kind in ("sch-grass", "min-max"):
        return (
            None,
            f"Native Bayes {measure} requires a positive K for adaptive alpha.",
        )
    return (alpha_kind, alpha_value, k_override), None


def validate_ansb_parameters(k_value, threshold, *, measure: str = "entropy"):
    """Validate ANSB ``K``/``undersampled`` parameters for any family."""
    k_override = count_override(k_value, max_value=USIZE_MAX)
    if (
        k_override is NotImplemented
        or k_override == 0
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
    ):
        return (
            None,
            f"Native ANSB {measure} requires a positive integer K and numeric "
            "undersampled threshold.",
        )
    return (k_override, threshold), None


def validate_observations(
    estimator,
    *,
    expected_count: int | None = None,
    length_reason: str | None = None,
) -> str | None:
    """Return an unsupported reason for counts-only or wrong-arity inputs."""
    raw = raw_discrete_inputs(estimator)
    if raw is None:
        return (
            "Native discrete estimator requires observations, not counts or "
            "probabilities."
        )
    if expected_count is not None and len(raw) != expected_count:
        return length_reason or (
            f"Native discrete estimator requires {expected_count} data arrays."
        )
    return None


def observation_lengths(estimator, expected_count: int = 1):
    """Return observation lengths without materializing raw inputs."""
    raw = raw_discrete_inputs(estimator)
    if raw is None:
        discrete = getattr(estimator, "_discrete_data", None)
        if discrete and len(discrete) == expected_count:
            return tuple(int(item.N) for item in discrete)
        return None
    if len(raw) != expected_count:
        return None
    try:
        return tuple(len(values) for values in raw)
    except TypeError:
        return None


def observation_n_bound(estimator, expected_count: int = 1) -> int:
    """Return the maximum observation length bound, or 0 when unavailable."""
    lengths = observation_lengths(estimator, expected_count)
    return max(lengths) if lengths else 0


def observation_n_k_pairs(estimator, expected_count: int = 2):
    """Return ``(n, k_upper_bound)`` pairs for multi-array Bayes bounds."""
    raw = raw_discrete_inputs(estimator)
    if raw is None:
        discrete = getattr(estimator, "_discrete_data", None)
        if discrete and len(discrete) == expected_count:
            return [(int(item.N), int(item.K)) for item in discrete]
        return None
    if len(raw) != expected_count:
        return None
    try:
        lengths = [len(values) for values in raw]
    except TypeError:
        return None
    max_n = max(lengths)
    return [(length, max_n) for length in lengths]
