"""Module for the Ordinal / Permutation mutual information estimator."""

from abc import ABC

from numpy import issubdtype, integer, ndarray

from ..base import (
    MutualInformationEstimator,
    ConditionalMutualInformationEstimator,
)
from ..utils.discrete_interaction_information import (
    mutual_information_global,
    mutual_information_local,
    conditional_mutual_information_global,
    conditional_mutual_information_local,
)
from ..utils.ordinal import symbolize_series, reduce_joint_space
from ... import Config
from ...utils.config import logger
from ...utils.types import LogBaseType


class BaseOrdinalMIEstimator(ABC):
    r"""Base class for the Ordinal mutual information.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the (conditional) mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
        For conditional mutual information, only two data arrays are allowed.
    cond : array-like, optional
        The conditional data used to estimate the conditional mutual information.
    embedding_dim : int
        The size of the permutation patterns.
    step_size : int, optional
        Step size between elements for the state space reconstruction (delay).
    stable : bool, optional
        If True, when sorting the data, the order of equal elements is preserved.
        This can be useful for reproducibility and testing, but might be slower.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
        Not compatible with the ``cond`` parameter / conditional MI.
    *symbols : array-like, shape (n_samples,)
        The symbolized data used to estimate the mutual information.

    Notes
    -----
    - The ordinality will be determined via :func:`numpy.argsort() <numpy.argsort>`.
      There is no ``normalize`` option, as this would not influence the order of the data.
    - If ``embedding_dim`` is set to 1, the mutual information is always 0.

    Raises
    ------
    ValueError
        If the ``embedding_dim`` is negative or not an integer.
    ValueError
        If ``offset`` and ``embedding_dim`` are such that the data is too small.
    TypeError
        If the data are not 1d array-like(s).
    """

    def __init__(
        self,
        *data,
        cond=None,
        embedding_dim: int = None,
        step_size: int = 1,
        stable: bool = False,
        offset: int = 0,
        base: LogBaseType = Config.get("base"),
        **kwargs,
    ):
        """Initialize the OrdinalMIEstimator."""
        # pop step_size if it was passed by im.estimator (but we use it here too)
        kwargs.pop("step_size", 1)
        if cond is None:
            super().__init__(*data, offset=offset, normalize=False, base=base, **kwargs)
        else:
            super().__init__(
                *data, cond=cond, offset=offset, normalize=False, base=base, **kwargs
            )

        if not issubdtype(type(embedding_dim), integer) or embedding_dim < 0:
            raise ValueError("The embedding_dim must be a non-negative integer.")
        if embedding_dim == 1:
            logger.warning(
                "The Ordinal mutual information is always 0 for embedding_dim=1. "
                "Consider using a higher embedding_dim for more meaningful results."
            )
        if not issubdtype(type(step_size), integer) or step_size < 1:
            raise ValueError("The step_size must be a positive integer.")

        # Validate that all input data arrays are 1D; raise clear TypeError otherwise
        from numpy import asarray as _np_asarray

        for var in self.data:
            arr = _np_asarray(var)
            if arr.ndim != 1:
                raise TypeError(
                    "The data must be tuples of 1D arrays. "
                    "Ordinal patterns can only be computed from 1D arrays."
                )
        if cond is not None:
            cond_arr = _np_asarray(self.cond)
            if cond_arr.ndim != 1:
                raise TypeError("The conditional variable must be an 1d array,")

        if len(self.data[0]) < (embedding_dim - 1) * step_size + 1:
            raise ValueError(
                "The data is too small for the given embedding_dim and step_size."
            )

        self.embedding_dim = embedding_dim
        self.step_size = step_size
        self.stable = stable

        self.symbols = [self._symbolize_variable(var) for var in self.data]

        if cond is not None:
            self.symbols_cond = self._symbolize_variable(self.cond)

        self._symbol_cache = (
            tuple(self.data),
            getattr(self, "cond", None),
            self.symbols,
            getattr(self, "symbols_cond", None),
        )
        self._original_symbol_cache = self._symbol_cache

    def _symbolize_variable(self, var):
        """Symbolize and reduce one variable to joint permutation codes."""
        return reduce_joint_space(
            symbolize_series(
                var,
                self.embedding_dim,
                self.step_size,
                stable=self.stable,
                to_int=False,
            )
        )

    @staticmethod
    def _same_source_refs(cached_refs, current_refs):
        return len(cached_refs) == len(current_refs) and all(
            cached is current for cached, current in zip(cached_refs, current_refs)
        )

    def _symbol_cache_matches(self, cache, include_cond):
        data_refs, cond_ref = cache[0], cache[1]
        if not self._same_source_refs(data_refs, self.data):
            return False
        if include_cond:
            return cond_ref is self.cond
        return True

    def _current_symbols(self, include_cond=False):
        """Return symbols for the current data/cond, symbolizing only on change.

        The constructor fills the symbol cache once. Normal calculations and
        local extraction reuse it while the current data and condition array
        objects are unchanged. Statistical tests replace ``self.data`` with
        resampled arrays, which invalidates the cache and updates the public
        ``symbols``/``symbols_cond`` values. Restoring the original sources
        restores the original cached symbols without re-symbolizing.
        """
        if not self._symbol_cache_matches(self._symbol_cache, include_cond):
            if self._symbol_cache_matches(self._original_symbol_cache, include_cond):
                self._symbol_cache = self._original_symbol_cache
                self.symbols = self._symbol_cache[2]
                if include_cond:
                    self.symbols_cond = self._symbol_cache[3]
            else:
                self.symbols = [self._symbolize_variable(var) for var in self.data]
                if include_cond:
                    self.symbols_cond = self._symbolize_variable(self.cond)
                self._symbol_cache = (
                    tuple(self.data),
                    getattr(self, "cond", None),
                    self.symbols,
                    getattr(self, "symbols_cond", None),
                )
        if include_cond:
            return self.symbols, self.symbols_cond
        return self.symbols

    def _test_mi(self, n_tests, method, block_len=None):
        try:
            return super()._test_mi(n_tests, method, block_len)
        finally:
            self._current_symbols(include_cond=hasattr(self, "symbols_cond"))


class OrdinalMIEstimator(BaseOrdinalMIEstimator, MutualInformationEstimator):
    r"""Estimator for the Ordinal mutual information.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    embedding_dim : int
        The size of the permutation patterns.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
    *symbols : array-like, shape (n_samples,)
        The symbolized data used to estimate the mutual information.

    Notes
    -----
    - The ordinality will be determined via :func:`numpy.argsort() <numpy.argsort>`.
      There is no ``normalize`` option, as this would not influence the order of the data.
    - If ``embedding_dim`` is set to 1, the mutual information is always 0.

    Raises
    ------
    ValueError
    ------
    ValueError
        If the ``embedding_dim`` is negative or not an integer.
    ValueError
        If ``offset`` and ``embedding_dim`` are such that the data is too small.
    """

    def _calculate(self) -> float:
        """Calculate the mutual information of the data."""

        if self.embedding_dim == 1:
            return 0.0

        symbols = self._current_symbols()
        return mutual_information_global(*symbols, log_func=self._log_base)

    def _extract_local_values(self) -> ndarray[float]:
        """Separately calculate the local values.

        Returns
        -------
        ndarray[float]
            The calculated local values of mi.
        """
        symbols = self._current_symbols()
        return mutual_information_local(*symbols, log_func=self._log_base)


class OrdinalCMIEstimator(
    BaseOrdinalMIEstimator, ConditionalMutualInformationEstimator
):
    """Estimator for the Ordinal conditional mutual information.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the conditional mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    cond : array-like
        The conditional data used to estimate the conditional mutual information.
    embedding_dim : int
        The size of the permutation patterns.
    *symbols : array-like, shape (n_samples,)
        The symbolized data used to estimate the mutual information.
    symbols_cond : array-like, shape (n_samples,)
        The symbolized conditional data used to estimate the
        conditional mutual information.

    Notes
    -----
    - The order will be determined via :func:`numpy.argsort() <numpy.argsort>`.
      There is no ``normalize`` option, as this would not influence the order of the data.
    - If ``embedding_dim`` is set to 1, the mutual information is always 0.

    Raises
    ------
    ValueError
        If the ``embedding_dim`` is negative or not an integer.
    ValueError
        If ``offset`` and ``embedding_dim`` are such that the data is too small.
    """

    def _calculate(self) -> float:
        """Calculate the conditional mutual information of the data."""

        if self.embedding_dim == 1:
            return 0.0

        symbols, symbols_cond = self._current_symbols(include_cond=True)
        return conditional_mutual_information_global(
            *symbols,
            cond=symbols_cond,
            log_func=self._log_base,
        )

    def _extract_local_values(self) -> ndarray:
        """Separately calculate the local values.

        Returns
        -------
        ndarray[float]
            The calculated local values of cmi.
        """
        symbols, symbols_cond = self._current_symbols(include_cond=True)
        return conditional_mutual_information_local(
            *symbols, cond=symbols_cond, log_func=self._log_base
        )
