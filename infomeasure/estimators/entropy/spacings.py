"""Module for the spacings-family entropy estimators."""

from numpy import (
    any as np_any,
    euler_gamma,
    integer,
    isfinite,
    issubdtype,
    log,
    ndarray,
    sort,
    sum as np_sum,
)

from ..base import EntropyEstimator
from ... import Config
from ...utils.config import logger
from ...utils.exceptions import TheoreticalInconsistencyError
from ...utils.types import LogBaseType


def _validate_m(m) -> int:
    """Validate a spacing order ``m``."""
    if isinstance(m, bool) or not issubdtype(type(m), integer):
        raise ValueError(f"m must be a positive integer, not {m!r} ({type(m)}).")
    m = int(m)
    if m < 1:
        raise ValueError(f"m must be at least 1, not {m}.")
    return m


class SpacingsEntropyEstimator(EntropyEstimator):
    r"""Spacings-family entropy estimator for one-dimensional continuous data.

    The spacings estimators estimate differential entropy directly from the
    gaps between sorted samples, without estimating a density. They are only
    defined for one-dimensional continuous variables and run in :math:`O(N \log N)`
    time due to the sorting step.

    Currently available via ``method``:

    - ``"spacing1"``: fixed :math:`m=1`, bias-corrected form
      :cite:p:`beirlantNonparametricEntropyEstimation1997`,

      .. math::

          \hat{H}_{1} = \frac{1}{N} \sum_{i=1}^{N-1}
          \log\left(N (X_{(i+1)} - X_{(i)})\right) + \gamma,

      where :math:`\gamma` is the Euler-Mascheroni constant.

    If any spacing is zero, the estimate is ``-inf``.

    Parameters
    ----------
    *data : array-like
        One-dimensional continuous data. Only simple entropy is supported;
        joint/multivariate entropy and cross-entropy are not defined for
        spacings estimators.
    method : str, default="spacing1"
        Variant to use: ``"spacing1"``.
    m : int, optional
        Spacing order. For ``"spacing1"`` it must be 1 or omitted.
    base : LogBaseType, default=Config.get("base")
        Logarithm base for the entropy calculation. Calculations are done in
        nats and converted at the end.

    Raises
    ------
    TypeError
        If the input data is not one-dimensional.
    ValueError
        If ``method`` is unknown, ``m`` is invalid for the data/variant, or
        the input contains non-finite values.
    """

    _METHODS = ("spacing1",)

    def __init__(
        self,
        *data,
        method: str = "spacing1",
        m: int = None,
        base: LogBaseType = Config.get("base"),
    ):
        """Initialize the spacings entropy estimator."""
        super().__init__(*data, base=base)

        if not isinstance(method, str) or method.lower() not in self._METHODS:
            raise ValueError(
                f"Unknown spacings method: {method!r}. "
                f"Available methods: {', '.join(self._METHODS)}."
            )
        self.method = method.lower()

        for var in self.data:
            if isinstance(var, ndarray):
                if var.ndim != 1:
                    raise TypeError(
                        "Spacings entropy only supports one-dimensional data."
                    )
                if not isfinite(var).all():
                    raise ValueError("Spacings entropy requires finite input data.")
            elif isinstance(var, tuple):
                for marginal in var:
                    if marginal.ndim != 1:
                        raise TypeError(
                            "Spacings entropy only supports one-dimensional data."
                        )
                    if not isfinite(marginal).all():
                        raise ValueError("Spacings entropy requires finite input data.")

        if m is not None:
            m = _validate_m(m)

        if self.method == "spacing1":
            if m is not None and m != 1:
                raise ValueError(
                    f"m must be 1 or omitted for method='spacing1', not {m}."
                )
            m = 1

        if isinstance(self.data[0], ndarray) and len(self.data[0]) < 2:
            raise ValueError("Spacings entropy requires at least 2 samples.")
        self.m = m

    def _simple_entropy(self) -> float:
        """Calculate the entropy using the selected spacings variant."""
        data = self.data[0]
        n = len(data)
        order_stats = sort(data)

        spacings = order_stats[1:] - order_stats[:-1]
        if np_any(spacings == 0):
            logger.warning(
                "Zero spacing encountered; returning -inf for differential "
                "entropy estimate."
            )
            return float("-inf")
        entropy_nats = np_sum(log(n * spacings)) / n + euler_gamma

        if self.base != "e":
            entropy_nats /= log(self.base)
        return float(entropy_nats)

    def _joint_entropy(self) -> float:
        """Raise for unsupported joint/multivariate entropy."""
        raise TheoreticalInconsistencyError(
            "Spacings entropy estimators are only defined for one-dimensional "
            "continuous entropy and do not support joint or multivariate entropy."
        )

    def _extract_local_values(self):
        """Raise for unsupported local values."""
        raise NotImplementedError(
            "Local values are not available for spacings entropy estimators."
        )

    def _cross_entropy(self) -> float:
        """Raise for unsupported cross-entropy."""
        raise TheoreticalInconsistencyError(
            "Cross-entropy is not defined for spacings entropy estimators. "
            "They estimate one-dimensional differential entropy from a single sample."
        )
