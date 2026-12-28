"""Module for the Chao-Shen entropy estimator."""

from abc import ABC, abstractmethod

from numpy import sum as np_sum, log

from infomeasure.estimators.base import DiscreteHEstimator
from ...utils.exceptions import TheoreticalInconsistencyError


class HorvitzThompsonEntropyEstimator(DiscreteHEstimator, ABC):
    r"""Horvitz-Thompson-style entropy estimator with coverage adjustment.

    This class takes the general "Horvitz-Thompson-style" structure of the classic
    Chao-Shen estimator and genericizes it to handle potentially alternative
    characterizations of the missing mass (i.e., other than Good-Turing).

    .. math::

        \hat{H}_{HT} = - \sum_{i=1}^{K} \frac{\hat{p}_i^{HT} \log \hat{p}_i^{HT}}{1 - (1 - \hat{p}_i^{ML} C)^N}

    where

    .. math::

        \hat{p}_i^{HT} = C \cdot \hat{p}_i^{ML}

    and :math:`C = 1 - \hat{M}` is the estimated coverage,
    :math:`\hat{M}` is the estimated missing mass: the total probability of species
    not seen in the sample,
    :math:`\hat{p}_i^{ML}` is the maximum likelihood probability estimate,
    :math:`N` is the sample size, and :math:`K` is the number of observed species
    :cite:p:`chaoNonparametricEstimationShannons2003`.
    Subclasses estimate :math:`\hat{M}` by implementing :meth:`_missing_mass`.

    Attributes
    ----------
    *data : array-like
        The data used to estimate the entropy.
    """

    @abstractmethod
    def _missing_mass(self):
        """Estimate the missing mass.

        Returns
        -------
        float
            The estimated missing mass.
        """

    def _simple_entropy(self):
        """Calculate the Horvitz-Thompson-style total entropy of the data.

        Returns
        -------
        ndarray[float]
            The calculated local values of entropy.
        """
        N = self.data[0].N

        # Estimated coverage
        C = 1 - self._missing_mass()
        pa = (  # Coverage adjusted empirical frequencies
            C * self.data[0].probabilities
        )
        la = 1 - (1 - pa) ** N  # Probability to see a bin (species) in the sample

        # Chao-Shen (2003) entropy estimator
        h = -np_sum(pa * log(pa) / la)

        if self.base != "e":
            h /= log(self.base)

        return h

    def _cross_entropy(self):
        """Calculate cross-entropy between two distributions.

        Raises
        ------
        TheoreticalInconsistencyError
            Cross-entropy is not theoretically sound for Horvitz-Thompson-style
            estimators due to fundamental issues with mixing bias corrections from
            different distributions.
        """
        raise TheoreticalInconsistencyError(
            "Cross-entropy is not implemented for Horvitz-Thompson-style estimators, "
            "such as the Chao-Shen estimator. "
            "The coverage correction creates theoretical inconsistencies when applied to cross-entropy: "
            "(1) Asymmetric nature problem - unclear which distribution should use the coverage correction; "
            "(2) Coverage estimation issues - different coverage estimates for each distribution lack "
            "theoretical foundation when mixed; "
            "(3) Denominator complexity - the correction involves sample-specific denominators "
            "that are tied to individual distributions, making cross-distribution application arbitrary."
        )


class ChaoShenEntropyEstimator(HorvitzThompsonEntropyEstimator):
    r"""Chao-Shen entropy estimator.

    .. math::

        \hat{H}_{CS} = - \sum_{i=1}^{K} \frac{\hat{p}_i^{CS} \log \hat{p}_i^{CS}}{1 - (1 - \hat{p}_i^{ML} C)^N}

    where

    .. math::

        \hat{p}_i^{CS} = C \cdot \hat{p}_i^{ML}

    and :math:`C = 1 - \frac{f_1}{N}` is the estimated coverage,
    :math:`f_1` is the number of singletons (species observed exactly once),
    :math:`\hat{p}_i^{ML}` is the maximum likelihood probability estimate,
    :math:`N` is the sample size, and :math:`K` is the number of observed species
    :cite:p:`chaoNonparametricEstimationShannons2003`.
    It is a :class:`HorvitzThompsonEntropyEstimator` that estimates the missing mass
    as :math:`\frac{f_1}{N}`.
    The Chao-Shen estimator provides a bias-corrected estimate of Shannon entropy
    that accounts for unobserved species through coverage estimation.

    Attributes
    ----------
    *data : array-like
        The data used to estimate the entropy.
    """

    def _missing_mass(self):
        """Estimate the missing mass as the fraction of singletons.

        Returns
        -------
        float
            The estimated missing mass, :math:`f_1 / N`.
        """
        N = self.data[0].N
        # Number of singletons
        f1 = np_sum(self.data[0].counts == 1)
        if f1 == N:
            f1 -= 1  # Avoid C=0

        return f1 / N
