"""Module for the discrete transfer entropy estimator."""

from abc import ABC

from numpy import asarray, ndarray

from ..base import (
    ConditionalTransferEntropyEstimator,
    TransferEntropyEstimator,
)
from ..mixins import DiscreteTEMixin
from ..utils.discrete_transfer_entropy import combined_te_form
from ..utils.ordinal import reduce_joint_space
from ..utils.te_slicing import cte_observations, te_observations
from ... import Config
from ...utils.types import LogBaseType


class BaseDiscreteTEEstimator(DiscreteTEMixin, ABC):
    """Base class for discrete transfer entropy estimators.

    Attributes
    ----------
    source, dest : array-like
        The source (X) and destination (Y) data used to estimate the transfer entropy.
    cond : array-like or tuple of array-like, optional
        The conditional data used to estimate the conditional transfer entropy.
        Multiple RVs can be passed as tuples and will be treated as joint distributions.
    prop_time : int, optional
        Number of positions to shift the data arrays relative to each other (multiple of
        ``step_size``).
        Delay/lag/shift between the variables, representing propagation time.
        Assumed time taken by info to transfer from source to destination.
        Not compatible with the ``cond`` parameter / conditional TE.
        Alternatively called `offset`.
    step_size : int, optional
        Step size between elements for the state space reconstruction.
    src_hist_len, dest_hist_len : int, optional
        Number of past observations to consider for the source and destination data.
    cond_hist_len : int, optional
        Number of past observations to consider for the conditional data.
        Only used for conditional transfer entropy.
    """

    def __init__(
        self,
        source,
        dest,
        *,  # Enforce keyword-only arguments
        cond=None,
        prop_time: int = 0,
        step_size: int = 1,
        src_hist_len: int = 1,
        dest_hist_len: int = 1,
        cond_hist_len: int = 1,
        offset: int = None,
        base: LogBaseType = Config.get("base"),
        **kwargs,
    ):
        """Initialize the BaseDiscreteTEEstimator.

        Parameters
        ----------
        source, dest : array-like
            The source (X) and destination (Y) data used to estimate the transfer entropy.
        cond : array-like or tuple of array-like, optional
            The conditional data used to estimate the conditional transfer entropy.
            Multiple RVs can be passed as tuples and will be treated as joint distributions.
        prop_time : int, optional
            Number of positions to shift the data arrays relative to each other (multiple of
            ``step_size``).
            Delay/lag/shift between the variables, representing propagation time.
            Assumed time taken by info to transfer from source to destination
            Not compatible with the ``cond`` parameter / conditional TE.
            Alternatively called `offset`.
        step_size : int, optional
            Step size between elements for the state space reconstruction.
        src_hist_len, dest_hist_len : int, optional
            Number of past observations to consider for the source and destination data.
        cond_hist_len : int, optional
            Number of past observations to consider for the conditional data.
            Only used for conditional transfer entropy.
        """
        self.source = source
        self.dest = dest
        if cond is None:
            super().__init__(
                source,
                dest,
                prop_time=prop_time,
                src_hist_len=src_hist_len,
                dest_hist_len=dest_hist_len,
                step_size=step_size,
                offset=offset,
                base=base,
                **kwargs,
            )
        else:
            # Keep the raw conditioning input for O(1) native descriptors and
            # defer reduce_joint_space until public ``cond`` access or the
            # Python calculation needs the reduced joint codes.
            super().__init__(
                source,
                dest,
                cond=cond,
                step_size=step_size,
                src_hist_len=src_hist_len,
                dest_hist_len=dest_hist_len,
                cond_hist_len=cond_hist_len,
                prop_time=prop_time,
                offset=offset,
                base=base,
                **kwargs,
            )
        self._check_data_te()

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
        self._cond_raw = cond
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


class DiscreteTEEstimator(BaseDiscreteTEEstimator, TransferEntropyEstimator):
    """Estimator for discrete transfer entropy.

    Attributes
    ----------
    source, dest : array-like
        The source (X) and destination (Y) data used to estimate the transfer entropy.
    prop_time : int, optional
        Number of positions to shift the data arrays relative to each other (multiple of
        ``step_size``).
        Delay/lag/shift between the variables, representing propagation time.
        Assumed time taken by info to transfer from source to destination.
        Alternatively called `offset`.
    step_size : int
        Step size between elements for the state space reconstruction.
    src_hist_len, dest_hist_len : int
        Number of past observations to consider for the source and destination data.
    """

    def _calculate(self):
        """Estimate the Discrete Transfer Entropy."""
        return combined_te_form(
            te_observations,
            self.source,
            self.dest,
            local=False,
            log_func=self._log_base,
            src_hist_len=self.src_hist_len,
            dest_hist_len=self.dest_hist_len,
            step_size=self.step_size,
            permute_src=self.permute_src,
            resample_src=self.resample_src,
        )

    def _extract_local_values(self) -> ndarray:
        """Separately calculate the local values.

        Returns
        -------
        ndarray[float]
            The calculated local values of cmi.
        """
        return combined_te_form(
            te_observations,
            self.source,
            self.dest,
            local=True,
            log_func=self._log_base,
            src_hist_len=self.src_hist_len,
            dest_hist_len=self.dest_hist_len,
            step_size=self.step_size,
            permute_src=self.permute_src,
            resample_src=self.resample_src,
        )


class DiscreteCTEEstimator(
    BaseDiscreteTEEstimator, ConditionalTransferEntropyEstimator
):
    """Estimator for discrete conditional transfer entropy.

    Attributes
    ----------
    source, dest, cond : array-like
        The source (X), destination (Y), and conditional (Z) data used to estimate the
        conditional transfer entropy.
    step_size : int
        Step size between elements for the state space reconstruction.
    src_hist_len, dest_hist_len, cond_hist_len : int, optional
        Number of past observations to consider for the source, destination,
        and conditional data.
    prop_time : int, optional
        Not compatible with the ``cond`` parameter / conditional TE.
    """

    def _calculate(self):
        """Estimate the Discrete Transfer Entropy."""
        return combined_te_form(
            cte_observations,
            self.source,
            self.dest,
            self.cond,
            local=False,
            log_func=self._log_base,
            src_hist_len=self.src_hist_len,
            dest_hist_len=self.dest_hist_len,
            cond_hist_len=self.cond_hist_len,
            step_size=self.step_size,
            permute_src=self.permute_src,
            resample_src=self.resample_src,
        )

    def _extract_local_values(self) -> ndarray:
        """Separately calculate the local values.

        Returns
        -------
        ndarray[float]
            The calculated local values of cmi.
        """
        return combined_te_form(
            cte_observations,
            self.source,
            self.dest,
            self.cond,
            local=True,
            log_func=self._log_base,
            src_hist_len=self.src_hist_len,
            dest_hist_len=self.dest_hist_len,
            cond_hist_len=self.cond_hist_len,
            step_size=self.step_size,
            permute_src=self.permute_src,
            resample_src=self.resample_src,
        )
