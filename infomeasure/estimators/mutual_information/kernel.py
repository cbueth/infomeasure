"""Module for the kernel-based mutual information estimator."""

from abc import ABC

from numpy import column_stack, ndarray, prod

from ..base import (
    MutualInformationEstimator,
    ConditionalMutualInformationEstimator,
)
from ..mixins import WorkersMixin
from ..utils.array import assure_2d_data
from ..utils.kde import kde_probability_density_function
from ... import Config
from ...utils.types import LogBaseType

_MISSING_DATA = object()


def _ndarray_metadata_key(value):
    return (
        int(value.ctypes.data),
        value.shape,
        value.strides,
        value.dtype,
    )


def _snapshot_raw_lookup(snapshot, raw):
    """Map every snapshot ndarray view metadata key to its raw input."""
    lookup = {}

    def visit(snapshot_item, raw_item):
        if isinstance(snapshot_item, ndarray):
            if isinstance(raw_item, ndarray):
                lookup[_ndarray_metadata_key(snapshot_item)] = raw_item
            return
        if isinstance(snapshot_item, (tuple, list)):
            raw_items = raw_item if isinstance(raw_item, (tuple, list)) else ()
            for index, item in enumerate(snapshot_item):
                if index < len(raw_items):
                    visit(item, raw_items[index])

    if isinstance(snapshot, (tuple, list)):
        raw_items = raw if isinstance(raw, (tuple, list)) else ()
        for index, item in enumerate(snapshot):
            if index < len(raw_items):
                visit(item, raw_items[index])
    else:
        visit(snapshot, raw)
    return lookup


class BaseKernelMIEstimator(WorkersMixin, ABC):
    """Base class for mutual information using Kernel Density Estimation (KDE).

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the (conditional) mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
        Each data array may be 1D or multivariate with shape
        (n_samples, n_features).
    cond : array-like, optional
        The conditional data used to estimate the conditional mutual information.
        It may be 1D or multivariate with shape (n_samples, n_features).
    bandwidth : float | int
        The bandwidth for the kernel.
    kernel : str
        Type of kernel to use, compatible with the KDE
        implementation :func:`kde_probability_density_function() <infomeasure.estimators.utils.kde.kde_probability_density_function>`.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
        Not compatible with the ``cond`` parameter / conditional MI.
    normalize : bool, optional
        If True, normalize the data before analysis.
    workers : int, optional
       Number of workers to use for parallel processing.
       Default is 1, meaning no parallel processing.
       If set to -1, all available CPU cores will be used.

    Notes
    -----
    **Native backend data**: ``self.data`` keeps the historical public
    attribute semantics with eager 2D view conversion for each variable and
    ``self.cond`` keeps its eager 2D view for conditional MI. The Rust backend
    captures the raw post-offset/post-normalization inputs before that O(1)
    view conversion for descriptor preparation, and native MI/CMI calculation
    does not mutate ``self.data`` or ``self.cond`` through ``column_stack``.
    The Python backend retains the historical ``column_stack`` calculation.

    **Native validation and fallback**: invalid bandwidth types, non-positive
    bandwidths, unsupported kernel names, empty data, and constructor row or
    conditional length errors raise the same Python-compatible errors.
    Non-numeric dtypes return a soft fallback rejection: ``auto`` uses the
    Python reference and explicit ``rust`` raises an unsupported error.
    Unsupported numeric layouts, non-native byte order and unaligned buffers
    are hard errors under both ``auto`` and explicit ``rust``. Other soft
    fallback cases such as 0-dimensional or zero-column arrays, dimensions
    above 32 per density space, non-finite or extreme finite bandwidths,
    unsupported worker values and reassigned row mismatches use the Python
    reference under ``auto`` and raise a clear unsupported error under
    explicit ``rust``. Non-finite numeric input raises a clear error under both
    backends.
    """

    def __init__(
        self,
        *data,
        cond=None,
        bandwidth: float | int = None,
        kernel: str = None,
        offset: int = 0,
        workers: int = 1,
        normalize: bool = False,
        base: LogBaseType = Config.get("base"),
        **kwargs,
    ):
        """Initialize the estimator with specific bandwidth and kernel.

        Parameters
        ----------
        *data : array-like, shape (n_samples,)
            The data used to estimate the (conditional) mutual information.
            You can pass an arbitrary number of data arrays as positional arguments.
            Each data array may be 1D or multivariate with shape
            (n_samples, n_features).
        cond : array-like, optional
            The conditional data used to estimate the conditional mutual information.
            It may be 1D or multivariate with shape (n_samples, n_features).
        bandwidth : float | int
            The bandwidth for the kernel.
        kernel : str
            Type of kernel to use, compatible with the KDE
            implementation :func:`kde_probability_density_function() <infomeasure.estimators.utils.kde.kde_probability_density_function>`.
        workers : int, optional
           Number of workers to use for parallel processing.
        offset : int, optional
            Number of positions to shift the X and Y data arrays relative to each other.
            Delay/lag/shift between the variables. Default is no shift.
            Not compatible with the ``cond`` parameter / conditional MI.
        normalize
            If True, normalize the data before analysis.
        """
        self.data: tuple[ndarray] = None
        self.cond = None
        if cond is None:
            super().__init__(
                *data,
                offset=offset,
                workers=workers,
                normalize=normalize,
                base=base,
                **kwargs,
            )
        else:
            super().__init__(
                *data,
                cond=cond,
                offset=offset,
                workers=workers,
                normalize=normalize,
                base=base,
                **kwargs,
            )
        # Keep raw inputs after offset/normalization and before the eager 2D
        # view conversion so native adapters can describe strided views
        # without copying values.
        raw_data = self.data
        raw_cond = self.cond
        self._native_raw_data = raw_data
        self._native_raw_cond = raw_cond
        if cond is not None:
            # Ensure self.cond is a 2D array
            self.cond = assure_2d_data(self.cond)
        self.bandwidth = bandwidth
        self.kernel = kernel
        # Ensure self.data are 2D arrays
        self.data = tuple(assure_2d_data(var) for var in raw_data)
        self._native_data_snapshot = self.data
        self._native_cond_snapshot = self.cond if cond is not None else None

    def _native_raw_inputs(self):
        """Raw observation arrays for zero-copy native kernel adapters.

        Public ``self.data`` keeps normal attribute semantics. Construction
        captures raw inputs after base offset/normalization and before eager
        2D view conversion. A metadata lookup over all snapshot variable views
        maps any current ndarray matching a snapshot view (including
        slice/``view()`` wrappers, reordered, duplicated, or arity-changed
        snapshot views) to its original raw descriptor regardless of position.
        Other ndarrays are accepted only as new 2D-assured assignments. Bare
        ndarrays, tuples with fewer than two variables, non-ndarray variable
        entries, unassured 1D variables and missing attributes return ``None``
        so the shared protocol falls back to Python under ``auto`` and raises
        an unsupported error under explicit Rust.
        """
        current = getattr(self, "data", _MISSING_DATA)
        if current is _MISSING_DATA or current is None:
            return None
        if not isinstance(current, (tuple, list)):
            return None
        if len(current) < 2:
            return None
        snapshot = getattr(self, "_native_data_snapshot", None)
        raw = getattr(self, "_native_raw_data", None)
        lookup = _snapshot_raw_lookup(snapshot, raw)
        mapped = []
        for value in current:
            if not isinstance(value, ndarray):
                return None
            raw_value = lookup.get(_ndarray_metadata_key(value), _MISSING_DATA)
            if raw_value is not _MISSING_DATA:
                if not isinstance(raw_value, ndarray):
                    return None
                mapped.append(raw_value)
                continue
            if value.ndim == 2:
                mapped.append(value)
                continue
            return None
        return tuple(mapped)

    def _native_cond_input(self):
        """Raw conditional array for zero-copy native kernel CMI adapters.

        Construction captures the raw conditioning array before eager 2D view
        conversion. Current ``self.cond`` snapshot views map back to that raw
        array. New valid 2D ndarray assignments are accepted. Missing,
        deleted, non-ndarray or unassured 1D assignments return ``None`` so
        the shared protocol falls back to Python under ``auto`` and raises an
        unsupported error under explicit Rust.
        """
        current = getattr(self, "cond", _MISSING_DATA)
        if current is _MISSING_DATA or current is None:
            return None
        if not isinstance(current, ndarray):
            return None
        snapshot = getattr(self, "_native_cond_snapshot", None)
        raw = getattr(self, "_native_raw_cond", None)
        lookup = _snapshot_raw_lookup(snapshot, raw)
        raw_value = lookup.get(_ndarray_metadata_key(current), _MISSING_DATA)
        if raw_value is not _MISSING_DATA:
            return raw_value if isinstance(raw_value, ndarray) else None
        if current.ndim == 2:
            return current
        return None


class KernelMIEstimator(BaseKernelMIEstimator, MutualInformationEstimator):
    r"""Estimator for mutual information using Kernel Density Estimation (KDE).

    .. math::

        I(X;Y) = \sum_{i=1}^{n} p(x_i, y_i) \log
                 \left( \frac{p(x_i, y_i)}{p(x_i)p(y_i)} \right)

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    bandwidth : float | int
        The bandwidth for the kernel.
    kernel : str
        Type of kernel to use, compatible with the KDE
        implementation :func:`kde_probability_density_function() <infomeasure.estimators.utils.kde.kde_probability_density_function>`.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
    normalize : bool, optional
        If True, normalize the data before analysis.

    Notes
    -----
    A small ``bandwidth`` can lead to under-sampling,
    while a large ``bandwidth`` may over-smooth the data, obscuring details.

    The Rust backend evaluates kernel MI from raw post-offset and
    post-normalization inputs without mutating ``self.data``. Unsupported
    dimensions, dtypes, layouts, bandwidths and worker requests follow the
    shared kernel fallback policy documented on the base estimator.
    """

    def _calculate(self) -> ndarray:
        """Calculate the mutual information of the data.

        Returns
        -------
        local_mi_values : array
            The mutual information between the two datasets.
        """
        # Combine data into a joint dataset
        joint_data = column_stack([*self.data])

        # Compute joint density using KDE for each point in the joint data
        # densities.shape=(n_points, len(data) + 1)
        # densities[i] = [p(x_i, y_i, ...), p(x_i), p(y_i), ...]
        densities = column_stack(
            [
                kde_probability_density_function(
                    joint_data,
                    self.bandwidth,
                    kernel=self.kernel,
                    workers=self.n_workers,
                ),
                *(
                    kde_probability_density_function(
                        var, self.bandwidth, kernel=self.kernel, workers=self.n_workers
                    )
                    for var in self.data
                ),
            ]
        )

        # Compute local mutual information values
        local_mi_values = self._log_base(  # p(x_i, y_i, ...) / (p(x_i) * p(y_i) * ...)
            densities[:, 0] / prod(densities[:, 1:], axis=1)
        )
        return local_mi_values


class KernelCMIEstimator(BaseKernelMIEstimator, ConditionalMutualInformationEstimator):
    r"""Estimator for conditional mutual information using
    Kernel Density Estimation (KDE).

    .. math::

        I(X;Y|Z) = \sum_{i=1}^{n} p(x_i, y_i, z_i) \log
                   \left( \frac{p(z_i)p(x_i, y_i, z_i)}{p(x_i, z_i)p(y_i, z_i)} \right)

    For more than two data variables the generalized formula is

    .. math::

        I(X_1; \ldots; X_k | Z) = -\sum p(x_1, \ldots, x_k, z) \log
            \left( \frac{p(x_1, \ldots, x_k, z) p(z)}
            {\prod_{i=1}^{k} p(x_i, z)} \right)

    where each :math:`X_i` and :math:`Z` may be multivariate arrays. All data
    and conditional arrays must have the same number of rows.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the conditional mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
        Each data array may be 1D or multivariate with shape
        (n_samples, n_features).
    cond : array-like
        The conditional data used to estimate the conditional mutual information.
        It may be 1D or multivariate with shape (n_samples, n_features).
    bandwidth : float | int
        The bandwidth for the kernel.
    kernel : str
        Type of kernel to use, compatible with the KDE
        implementation :func:`kde_probability_density_function() <infomeasure.estimators.utils.kde.kde_probability_density_function>`.
    normalize : bool, optional
        If True, normalize the data before analysis.

    Notes
    -----
    A small ``bandwidth`` can lead to under-sampling,
    while a large ``bandwidth`` may over-smooth the data, obscuring details.

    The Rust backend evaluates kernel CMI from raw post-normalization data
    and conditional inputs without mutating ``self.data`` or ``self.cond``.
    Unsupported dimensions, dtypes, layouts, bandwidths and worker requests
    follow the shared kernel fallback policy documented on the base estimator.
    """

    def _calculate(self) -> ndarray:
        """Calculate the conditional mutual information of the data.

        Returns
        -------
        local_mi_values : array
            The mutual information between the two datasets.
        """
        # Combine data into a joint dataset: all data variables, then condition.
        joint_all = column_stack([*self.data, self.cond])

        # Compute densities for all points in the joint dataset.
        # densities.shape=(n_points, len(data) + 2)
        # densities[i] = [p(x_1, ..., x_k, cond), p(x_1, cond), ..., p(x_k, cond),
        #                 p(cond)]
        # Each variable and the condition may contain multiple columns. Use whole
        # column blocks instead of single-column indices.
        densities = column_stack(
            [
                kde_probability_density_function(
                    joint_all,
                    self.bandwidth,
                    kernel=self.kernel,
                    workers=self.n_workers,
                ),
                *(
                    kde_probability_density_function(
                        column_stack((var, self.cond)),
                        self.bandwidth,
                        kernel=self.kernel,
                        workers=self.n_workers,
                    )
                    for var in self.data
                ),
                kde_probability_density_function(
                    self.cond,
                    self.bandwidth,
                    kernel=self.kernel,
                    workers=self.n_workers,
                ),
            ]
        )

        # Compute local conditional mutual information values:
        # log(p(x_1, ..., x_k, cond) * p(cond) /
        #     prod_i p(x_i, cond)).
        local_mi_values = self._log_base(
            (densities[:, 0] * densities[:, -1]) / prod(densities[:, 1:-1], axis=1)
        )
        return local_mi_values
