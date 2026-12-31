"""Module for the SENECA entropy estimator."""

from numpy import clip, e, errstate, expm1, log1p, sum as np_sum
from scipy.optimize import root_scalar

from .chao_shen import HorvitzThompsonEntropyEstimator
from ...utils.config import logger
from ... import Config
from ...utils.types import LogBaseType


class SenecaEntropyEstimator(HorvitzThompsonEntropyEstimator):
    r"""SENECA entropy estimator.

    SENECA is a :class:`HorvitzThompsonEntropyEstimator`, like the Chao-Shen
    estimator, that employs an alternative "self-consistent" missing mass
    estimate :cite:p:`mccabeSENECASmallSampleDiscrete2026`.

    Parameters
    ----------
    *data : array-like
        The data used to estimate the entropy.
    K : int, optional
        The total support size (i.e., the number of both observed and unobserved
        categories). If not provided or not larger than the number of observed
        categories, it is estimated.
    base : LogBaseType, default=Config.get("base")
        The logarithm base for entropy calculation.

    Attributes
    ----------
    *data : array-like
        The data used to estimate the entropy.
    upsilon : float
        A clipped estimate of the number of unobserved categories.

    Examples
    --------
    >>> import infomeasure as im
    >>>
    >>> data = [0, 1, 0, 5, 2, 2, 0, 3, 4, 1]
    >>> h_seneca = im.entropy(data, approach="seneca", base="e")
    >>> print(f"SENECA: {h_seneca:.3f} nats")
    SENECA: 2.148 nats
    """

    def __init__(self, *data, K: int = None, base: LogBaseType = Config.get("base")):
        """Initialize the SENECA entropy estimator."""
        super().__init__(*data, base=base)
        self.upsilon = self._clipped_excess_support_estimate(K)

    def _clipped_excess_support_estimate(self, K=None):
        r"""Obtain a "clipped" estimate of the number of unobserved categories.

        This follows the authors' Eq. 6 :cite:p:`mccabeSENECASmallSampleDiscrete2026`:

        .. math::

            \upsilon = \begin{cases}
            \max\left(\min\left(K - K_{obs}, \frac{N}{2}\right), 1\right)
            & \text{if } N \in [2, 3] \\
            \max\left(\min\left(K - K_{obs}, B(N)\right), 1\right)
            & \text{otherwise}
            \end{cases}

        where :math:`N` is the sample size, :math:`K` is the total support size,
        :math:`K_{obs}` is the number of observed categories, and

        .. math::

            B(N) = \min\left(\frac{N(N-2)^2 + N - 2}{2N},
            \left(\left(\frac{N+1}{N-1}\right)^{N-1} - e + 1\right) N\right)

        is the bound from the authors' Theorem 2.

        If :math:`K` is not provided or not larger than :math:`K_{obs}`, it is
        estimated by the bias-corrected version
        :cite:p:`chaoSpeciesEstimationApplications2005` of the Chao1 estimator
        :cite:p:`chaoNonparametricEstimationNumber1984`:

        .. math::

            \hat{K} = K_{obs} + \frac{f_1 (f_1 - 1)}{2 (f_2 + 1)}

        where :math:`f_1` and :math:`f_2` are the numbers of singletons and
        doubletons (categories observed exactly once and twice, respectively).

        Parameters
        ----------
        K : int, optional
            The total support size.

        Returns
        -------
        float
            The clipped estimate of the number of unobserved categories.
        """

        def B(N):
            return min(
                (N * (N - 2) ** 2 + N - 2) / (2 * N),
                (((N + 1) / (N - 1)) ** (N - 1) - e + 1) * N,
            )

        observed = self.data[0].K
        if K is not None and K < observed + 1:
            logger.warning(
                f"K ({K}) must be larger than the observed support size "
                f"({observed}), so it is replaced with an estimate."
            )
            K = None
        if K is None:
            # Bias-corrected Chao1 support size estimate
            f1 = np_sum(self.data[0].counts == 1)
            f2 = np_sum(self.data[0].counts == 2)
            K = observed + f1 * (f1 - 1) / (2 * (f2 + 1))

        N = self.data[0].N
        upper = max(N / 2, 1) if N <= 3 else B(N)
        return clip(K - observed, 1, upper)

    def _missing_mass(self):
        r"""Estimate the "self-consistent" missing mass.

        If only one category is observed, the missing mass estimate is 0.
        Otherwise, it is the fixed point of the following:

        .. math::

            \mu(m) = (1 - m) \sum_{i=1}^{K_{obs}} \hat{p}_i^{ML}
            \left(1 - (1 - m) \hat{p}_i^{ML}\right)^N
            + m \left(1 - \frac{m}{\upsilon}\right)^N

        where :math:`\hat{p}_i^{ML}` is the maximum likelihood probability estimate,
        :math:`N` is the sample size, :math:`K_{obs}` is the number of observed
        categories, and :math:`\upsilon` is the clipped estimate of the number of
        unobserved categories.

        To ensure reliable convergence when :math:`m` is small (vs. explicit
        fixed-point iteration), we calculate the fixed point as the root of
        :math:`m - \mu(m)` on :math:`[0, 1]`. The expression in the ``residual``
        subfunction arises from:

        .. math::

            m - \mu(m)
            &= m - m \left(1 - \frac{m}{\upsilon}\right)^N - \mu_{obs}(m) \\
            &= m \left(1 - \left(1 - \frac{m}{\upsilon}\right)^N\right)
            - \mu_{obs}(m) \\
            &= -m \left(\exp\left(N \log\left(1 - \frac{m}{\upsilon}\right)\right)
            - 1\right) - \mu_{obs}(m)

        where :math:`\mu_{obs}(m)` is the observed part (i.e., first term) of
        :math:`\mu`. We use this form for improved accuracy when
        :math:`m / \upsilon` is very small.

        Returns
        -------
        float
            The estimated missing mass.
        """
        if self.data[0].K == 1:
            return 0.0

        p = self.data[0].probabilities
        N = self.data[0].N

        def residual(m):
            """This is equivalent to m - mu(m).

            When upsilon = m = 1, we get log1p(-1) = -inf. In this case, numpy
            emits a divide-by-zero warning, but the calculation is nonetheless
            correct (seen = 1). Hence, we suppress the divide-by-zero warning,
            which only occurs when upsilon = m = 1.
            """
            observed_part = (1 - m) * np_sum(p * (1 - (1 - m) * p) ** N)
            with errstate(divide="ignore"):
                seen = -expm1(N * log1p(-m / self.upsilon))
            return m * seen - observed_part

        return float(root_scalar(residual, bracket=[0, 1], method="brentq").root)
