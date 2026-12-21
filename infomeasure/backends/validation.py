"""Shared validation primitives for native discrete adapters.

Legacy and protocol paths use these helpers so base support, concentration
parsing and numeric overflow guards cannot drift apart.
"""

from math import isfinite

from numpy import iinfo, int64, uintp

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
            return base > 0 and base != 1
        return bool(isfinite(base) and base > 0 and base != 1)
    except (TypeError, ValueError, OverflowError):
        return False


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
