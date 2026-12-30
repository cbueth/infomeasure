"""Shared validation and warning helpers for native transfer-entropy adapters.

Kernel and KSG TE/CTE adapters share Python-owned history/step validation,
warning precedence, resampling rejection and raw-input getters. The helpers
operate on O(1) metadata only and never scan, copy or convert input values.
"""

from numpy import integer, issubdtype, ndarray

from ..utils.config import logger
from .descriptors import DescriptorRejection
from .kernel_entropy import _policy_rejection

_TE_POSITIVE = "src_hist_len, dest_hist_len, and step_size must be positive integers."
_CTE_POSITIVE = (
    "src_hist_len, dest_hist_len, cond_hist_len, and step_size "
    "must be positive integers."
)
_TE_HISTORY = (
    "The history demanded by the source and destination data "
    "is greater than the length of the data and results in empty arrays."
)
_CTE_HISTORY = (
    "The history demanded by the source, destination, and condition data "
    "is greater than the length of the data and results in empty arrays."
)
_TE_STEP_WARNING = (
    "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
    "having ``step_size`` > 1 does not impact the TE calculation."
)
_CTE_STEP_WARNING = (
    "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` are 1, "
    "having ``step_size`` > 1 does not impact the TE calculation."
)


def _raw_source(estimator):
    getter = getattr(estimator, "_native_source_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "source", None)


def _raw_dest(estimator):
    getter = getattr(estimator, "_native_dest_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "dest", None)


def _raw_cond(estimator):
    getter = getattr(estimator, "_native_cond_input", None)
    if getter is not None:
        return getter()
    return getattr(estimator, "cond", None)


def _array_rows(value):
    if isinstance(value, ndarray):
        return int(value.shape[0]) if value.ndim >= 1 else 0
    if isinstance(value, tuple) and value:
        return _array_rows(value[0])
    try:
        return len(value)
    except TypeError:
        return None


def _positive_integers(values, message: str) -> tuple[int, ...]:
    if not all(issubdtype(type(value), integer) and value > 0 for value in values):
        raise ValueError(message)
    return tuple(int(value) for value in values)


def _history_parameters(estimator, kind: str) -> tuple[int, int, int, int]:
    if kind == "te":
        src_hist, dest_hist, step = _positive_integers(
            (estimator.src_hist_len, estimator.dest_hist_len, estimator.step_size),
            _TE_POSITIVE,
        )
        return src_hist, dest_hist, 1, step
    src_hist, dest_hist, cond_hist, step = _positive_integers(
        (
            estimator.src_hist_len,
            estimator.dest_hist_len,
            estimator.cond_hist_len,
            estimator.step_size,
        ),
        _CTE_POSITIVE,
    )
    return src_hist, dest_hist, cond_hist, step


def _history_message(kind: str) -> str:
    return _TE_HISTORY if kind == "te" else _CTE_HISTORY


def _step_warning(kind: str) -> str:
    return _TE_STEP_WARNING if kind == "te" else _CTE_STEP_WARNING


def _resampling_requested(estimator) -> bool:
    return bool(
        getattr(estimator, "permute_src", False)
        or getattr(estimator, "resample_src", False)
    )


def _step_warning_condition(
    src_hist: int,
    dest_hist: int,
    cond_hist: int,
    step: int,
    kind: str,
) -> bool:
    return (
        step > 1
        and src_hist == 1
        and dest_hist == 1
        and (kind == "te" or cond_hist == 1)
    )


def _raw_step_warning_condition(estimator, kind: str) -> bool:
    """Evaluate Python's TE warning condition before positive-int validation."""
    try:
        return bool(
            estimator.step_size > 1
            and estimator.src_hist_len == 1
            and estimator.dest_hist_len == 1
            and (kind == "te" or estimator.cond_hist_len == 1)
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _emit_step_warning(warn: bool, kind: str) -> None:
    if warn:
        logger.warning(_step_warning(kind))


def _row_count_rejection(
    rows: tuple[int, ...], measure: str, *, conditional: bool | None = None
) -> DescriptorRejection | None:
    if conditional is None:
        conditional = "conditional transfer entropy" in measure
    if not rows or any(row != rows[0] for row in rows[1:]):
        detail = (
            "all data and conditioning arrays" if conditional else "all data arrays"
        )
        return _policy_rejection(
            f"Native {measure} requires {detail} to have the same number of rows."
        )
    return None


def _resampling_rejection(measure: str):
    return _policy_rejection(
        f"Native {measure} cannot orchestrate source permutation or resampling."
    )
