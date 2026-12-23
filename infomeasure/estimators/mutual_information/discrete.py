"""Module for the discrete mutual information estimator."""

from abc import ABC

from numpy import asarray, ndarray

from ..base import (
    MutualInformationEstimator,
    ConditionalMutualInformationEstimator,
)
from ..mixins import DiscreteMIMixin
from ..utils.discrete_interaction_information import (
    mutual_information_global,
    mutual_information_local,
    conditional_mutual_information_global,
    conditional_mutual_information_local,
)
from ..utils.ordinal import reduce_joint_space
from ... import Config
from ...utils.types import LogBaseType


class BaseDiscreteMIEstimator(DiscreteMIMixin, ABC):
    """Base class for discrete mutual information estimators.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the (conditional) mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
        For conditional mutual information, only two data arrays are allowed.
    cond : array-like or tuple of array-like, optional
        The conditional data used to estimate the conditional mutual information.
        Multiple RVs can be passed as tuples and will be treated as joint distributions.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
        Not compatible with the ``cond`` parameter / conditional MI.
    """

    def __init__(
        self,
        *data,
        cond=None,
        offset: int = 0,
        base: LogBaseType = Config.get("base"),
        **kwargs,
    ):
        """Initialize the BaseDiscreteMIEstimator.

        Parameters
        ----------
        *data : array-like, shape (n_samples,)
            The data used to estimate the (conditional) mutual information.
            You can pass an arbitrary number of data arrays as positional arguments.
            For conditional mutual information, only two data arrays are allowed.
        cond : array-like or tuple of array-like, optional
            The conditional data used to estimate the conditional mutual information.
            Multiple RVs can be passed as tuples and will be treated as joint
            distributions.
        offset : int, optional
            Number of positions to shift the X and Y data arrays relative to each other.
            Delay/lag/shift between the variables. Default is no shift.
            Not compatible with the ``cond`` parameter / conditional MI.
        """
        self.data: tuple[ndarray] = None

        if cond is None:
            super().__init__(*data, offset=offset, normalize=False, base=base, **kwargs)
        else:
            # Keep the raw conditioning input for O(1) native descriptors and
            # defer reduce_joint_space until public ``cond`` access or the
            # Python calculation needs the reduced joint codes.
            super().__init__(
                *data, cond=cond, offset=offset, normalize=False, base=base, **kwargs
            )
        self._check_data_mi()

    def _prepare_condition(self, cond):
        self._cond_joint_supported = isinstance(cond, (tuple, ndarray))
        if isinstance(cond, tuple):
            if not cond:
                raise ValueError("Data array must be a numpy array or tuple of arrays.")
            arrays = tuple(
                item if isinstance(item, ndarray) else asarray(item) for item in cond
            )
            if any(item.ndim not in (1, 2) for item in arrays):
                raise ValueError("Data array must be 1D or 2D.")
            rows = arrays[0].shape[0]
            if any(item.shape[0] != rows for item in arrays[1:]):
                raise ValueError(
                    "All elements of a joint random variable must have the same length."
                )
            return rows, arrays
        if isinstance(cond, ndarray):
            if cond.ndim == 1:
                return len(cond), cond
            if cond.ndim == 2:
                return cond.shape[0], cond
            raise ValueError("Data array must be 1D or 2D.")
        return len(cond), asarray(cond)

    def _set_cond(self, cond):
        if isinstance(cond, tuple):
            self._cond_raw = cond
        elif isinstance(cond, ndarray):
            self._cond_raw = cond
        else:
            self._cond_raw = asarray(cond)
        self._cond_cache = None

    @property
    def cond(self):
        try:
            raw = self._cond_raw
        except AttributeError as error:
            raise AttributeError("Conditional data is not available.") from error
        if self._cond_cache is None:
            if self._cond_joint_supported and (
                isinstance(raw, tuple) or (isinstance(raw, ndarray) and raw.ndim > 1)
            ):
                self._cond_cache = reduce_joint_space(raw)
            elif isinstance(raw, ndarray):
                self._cond_cache = raw
            else:
                self._cond_cache = asarray(raw)
        return self._cond_cache

    @cond.setter
    def cond(self, value):
        self._cond_raw = value
        self._cond_cache = None

    def _native_cond_input(self):
        return self._cond_raw

    def _conditional_float_dtype(self):
        raw = getattr(self, "_cond_raw", None)
        if raw is None or isinstance(raw, tuple):
            return None
        if isinstance(raw, ndarray):
            if raw.ndim != 1 and getattr(self, "_cond_joint_supported", True):
                return None
            return raw.dtype if raw.dtype.kind == "f" else None
        converted = asarray(raw)
        return converted.dtype if converted.dtype.kind == "f" else None


class DiscreteMIEstimator(BaseDiscreteMIEstimator, MutualInformationEstimator):
    """Estimator for the discrete mutual information.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
    """

    def _calculate(self):
        """Calculate the mutual information of the data.

        Returns
        -------
        float
            The calculated mutual information.
        """
        return mutual_information_global(*self.data, log_func=self._log_base)

    def _extract_local_values(self) -> ndarray[float]:
        """Separately calculate the local values.

        Returns
        -------
        ndarray[float]
            The calculated local values of mi.
        """
        return mutual_information_local(*self.data, log_func=self._log_base)


class DiscreteCMIEstimator(
    BaseDiscreteMIEstimator, ConditionalMutualInformationEstimator
):
    """Estimator for the discrete conditional mutual information.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the conditional mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    cond : array-like
        The conditional data used to estimate the conditional mutual information.
    """

    def _calculate(self):
        """Calculate the conditional mutual information of the data.

        Returns
        -------
        float
            The calculated conditional mutual information.
        """
        return conditional_mutual_information_global(
            *self.data, cond=self.cond, log_func=self._log_base
        )

    def _extract_local_values(self) -> ndarray:
        """Separately calculate the local values.

        Returns
        -------
        ndarray[float]
            The calculated local values of cmi.
        """
        return conditional_mutual_information_local(
            *self.data, cond=self.cond, log_func=self._log_base
        )
