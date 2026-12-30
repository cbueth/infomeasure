"""Module for the Kraskov-Stoegbauer-Grassberger (KSG) mutual information estimator.

Known exact-tie limitation: with ``noise_level=0`` on symmetric or equispaced
grid data where distances tie exactly, Type I strict-boundary counting in the
native core sorted-space scan can differ from SciPy by floating-point boundary
rounding. Native values may therefore differ from the Python reference on such
tie cases even though ordinary and fixture data match.
"""

from abc import ABC

from numpy import (
    array,
    column_stack,
    inf,
    integer,
    issubdtype,
    log,
    ndarray,
    nextafter,
)
from scipy.spatial import KDTree
from scipy.special import digamma

from ..base import (
    MutualInformationEstimator,
    ConditionalMutualInformationEstimator,
)
from ..utils.array import assure_2d_data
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
    """Map every snapshot ndarray view metadata key to its raw descriptor."""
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
    elif isinstance(snapshot, ndarray) and isinstance(raw, ndarray):
        lookup[_ndarray_metadata_key(snapshot)] = raw
    return lookup


class BaseKSGMIEstimator(ABC):
    r"""Base class for mutual information using the Kraskov-Stoegbauer-Grassberger (KSG)
    method.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the (conditional) mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
        For conditional mutual information, only two data arrays are allowed.
    cond : array-like, optional
        The conditional data used to estimate the conditional mutual information.
    k : int
        The number of nearest neighbors to consider.
    noise_level : float
        The standard deviation of the Gaussian noise to add to the data to avoid
        issues with zero distances.
    minkowski_p : float, :math:`1 \leq p \leq \infty`
        The power parameter for the Minkowski metric.
        Default is np.inf for maximum norm. Use 2 for Euclidean distance.
    ksg_id : int, default=1
        The KSG estimator variant to use (1 or 2).
        Type I uses strict inequality for neighbor counting and the corresponding
        formula. Type II uses non-strict inequality and a different formula.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
        Not compatible with the ``cond`` parameter / conditional MI.
    normalize : bool, optional
        If True, normalize the data before analysis.

    Notes
    -----
    The Rust backend captures raw post-offset/post-normalization inputs before
    the eager 2D view conversion for zero-copy descriptors. Native ``self.data``
    and ``self.cond`` attributes keep their normal public view semantics and are
    not mutated during calculation. Statistical tests and resampling remain
    Python-owned. Unsupported dimensions, dtypes, layouts, RNGs and degenerate
    sample bounds follow the shared fallback and explicit-error policy.

    With ``noise_level=0`` on symmetric or equispaced grid data with exact
    distance ties, Type I strict-boundary counting can differ from SciPy due
    to core tie-boundary floating-point rounding. This is a documented core
    limitation and Python does not attempt to compensate for it.
    """

    def __init__(
        self,
        *data,
        cond=None,
        k: int = 4,
        ksg_id: int = 1,
        noise_level=1e-10,
        minkowski_p=inf,
        offset: int = 0,
        normalize: bool = False,
        base: LogBaseType = Config.get("base"),
        **kwargs,
    ):
        r"""Initialize the estimator with specific parameters.

        Parameters
        ----------
        *data : array-like, shape (n_samples,)
            The data used to estimate the (conditional) mutual information.
            You can pass an arbitrary number of data arrays as positional arguments.
            For conditional mutual information, only two data arrays are allowed.
        cond : array-like, optional
            The conditional data used to estimate the conditional mutual information.
        k : int
            The number of nearest neighbors to consider.
        noise_level : float
            The standard deviation of the Gaussian noise to add to the data to avoid
            issues with zero distances.
        minkowski_p : float, :math:`1 \leq p \leq \infty`
            The power parameter for the Minkowski metric.
            Default is np.inf for maximum norm. Use 2 for Euclidean distance.
        ksg_id : int, default=1
            The KSG estimator variant to use (1 or 2).
        normalize
            If True, normalize the data before analysis.
        offset : int, optional
            Number of positions to shift the data arrays relative to each other.
            Delay/lag/shift between the variables. Default is no shift.
            Not compatible with the ``cond`` parameter / conditional MI.
        """
        if not issubdtype(type(k), integer) or k <= 0:
            raise ValueError(
                "The number of nearest neighbors (k) must be a positive "
                f"integer, but got {k}."
            )
        if noise_level < 0:
            raise ValueError(
                f"The noise level must be non-negative, but got {noise_level}."
            )
        if not (1 <= minkowski_p <= inf):
            raise ValueError(
                "The Minkowski power parameter must be positive, "
                f"but got {minkowski_p}."
            )
        self.data: tuple[ndarray] = None
        self.cond = None
        if cond is None:
            super().__init__(
                *data,
                offset=offset,
                normalize=normalize,
                base=base,
                **kwargs,
            )
        else:
            super().__init__(
                *data,
                cond=cond,
                offset=offset,
                normalize=normalize,
                base=base,
                **kwargs,
            )
        raw_data = self.data
        raw_cond = self.cond
        # Capture raw post-offset/post-normalization inputs before eager 2D
        # view conversion so native adapters can use O(1) descriptors.
        self._native_raw_data = raw_data
        self._native_raw_cond = raw_cond
        if cond is not None:
            # Ensure self.cond is a 2D array
            self.cond = assure_2d_data(self.cond)
        self.k = k
        if ksg_id not in {1, 2}:
            raise ValueError(f"ksg_id must be 1 or 2, but got {ksg_id}.")
        self.ksg_id = ksg_id
        self.noise_level = noise_level
        self.minkowski_p = minkowski_p
        # Ensure self.data are 2D arrays
        self.data = tuple(assure_2d_data(var) for var in raw_data)
        self._native_data_snapshot = self.data
        self._native_cond_snapshot = self.cond if cond is not None else None

    def _native_raw_inputs(self):
        """Raw observation arrays for zero-copy native KSG adapters.

        Public ``self.data`` keeps normal attribute semantics. Construction
        captures raw inputs after offset/normalization and before eager 2D view
        conversion. A metadata lookup over all snapshot variable views maps any
        current ndarray matching a snapshot view (including slice/``view()``
        wrappers, reordered, duplicated, or arity-changed snapshot views) to
        its original raw descriptor regardless of position. Other ndarrays are
        accepted only as new 2D-assured assignments. Bare ndarrays, tuples with
        fewer than two variables, non-ndarray variable entries, unassured 1D
        variables and missing attributes return ``None`` so the shared
        protocol falls back to Python under ``auto`` and raises an unsupported
        error under explicit Rust.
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
                mapped.append(raw_value)
                continue
            if value.ndim == 2:
                mapped.append(value)
                continue
            return None
        return tuple(mapped)

    def _native_cond_input(self):
        """Raw conditional array for zero-copy native KSG CMI adapters.

        Construction captures the raw conditioning array after
        offset/normalization and before eager 2D view conversion. Current
        ``self.cond`` snapshot views map back to that raw array. New valid 2D
        ndarray assignments are accepted. Missing, deleted, non-ndarray or
        unassured 1D assignments return ``None`` so the shared protocol falls
        back to Python under ``auto`` and raises an unsupported error under
        explicit Rust.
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
            return raw_value
        if current.ndim == 2:
            return current
        return None


class KSGMIEstimator(BaseKSGMIEstimator, MutualInformationEstimator):
    r"""Estimator for mutual information using the Kraskov-Stoegbauer-Grassberger (KSG)
    method.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    k : int
        The number of nearest neighbors to consider.
    noise_level : float
        The standard deviation of the Gaussian noise to add to the data to avoid
        issues with zero distances.
    minkowski_p : float, :math:`1 \leq p \leq \infty`
        The power parameter for the Minkowski metric.
        Default is np.inf for maximum norm. Use 2 for Euclidean distance.
    offset : int, optional
        Number of positions to shift the data arrays relative to each other.
        Delay/lag/shift between the variables. Default is no shift.
    normalize : bool, optional
        If True, normalize the data before analysis.

    Notes
    -----
    The estimator supports two variants:

    - **Type I** (``ksg_id=1``): Uses strict inequality for counting neighbors in
      marginal spaces (dist < eps).
    - **Type II** (``ksg_id=2``): Uses non-strict inequality (dist <= eps) and a
      modified formula.

    Changing the number of nearest neighbors ``k`` can change the outcome,
    but the default value of :math:`k=4` is recommended by :cite:p:`miKSG2004`.
    """

    def _calculate(self) -> ndarray:
        """Calculate the mutual information of the data.

        Returns
        -------
        local_mi : array
            Local mutual information for each point.
        """
        # Copy the data to avoid modifying the original
        data = [var.astype(float).copy() for var in self.data]

        # Add Gaussian noise to the data if the flag is set
        if self.noise_level and self.noise_level != 0:
            for i in range(len(data)):
                for j in range(len(data[i])):
                    data[i][j] += self.rng.normal(0, self.noise_level, data[i][j].shape)

        # Stack the X and Y data to form joint observations
        data_joint = column_stack(data)

        # Create a KDTree for joint data to find nearest neighbors using the maximum
        # norm
        tree_joint = KDTree(data_joint)  # default leafsize is 10

        # Find the k-th nearest neighbor distance for each point in joint space using
        # the maximum norm
        distances, _ = tree_joint.query(data_joint, k=self.k + 1, p=self.minkowski_p)
        kth_distances = distances[:, -1]

        # Create KDTree objects for X and Y to count neighbors in marginal spaces using
        # the maximum norm
        trees_marginal = [KDTree(var) for var in data]

        # Count neighbors within k-th nearest neighbor distance in X and Y spaces
        if self.ksg_id == 1:
            # Type I uses strict inequality: dist < d
            # nextafter(d, -inf) gives the largest float strictly less than d
            counts_marginal = [
                tree.query_ball_point(
                    var,
                    r=nextafter(kth_distances, -inf),
                    p=self.minkowski_p,
                    return_length=True,
                )
                - (kth_distances > 0).astype(int)
                for tree, var in zip(trees_marginal, data)
            ]
        else:
            # Type II uses non-strict inequality: dist <= d
            # We include the point itself in the count for Type II formula
            counts_marginal = [
                tree.query_ball_point(
                    var, r=kth_distances, p=self.minkowski_p, return_length=True
                )
                for tree, var in zip(trees_marginal, data)
            ]

        # Compute mutual information using the KSG estimator formula
        N = len(data[0])
        m = len(data)  # number of variables
        # Compute local mutual information for each point
        if self.ksg_id == 1:
            local_mi = array(
                [
                    digamma(self.k)
                    - sum(digamma(n + 1) for n in counts)
                    + (m - 1) * digamma(N)
                    for counts in zip(*counts_marginal)
                ]
            )
        else:
            local_mi = array(
                [
                    digamma(self.k)
                    - 1.0 / self.k
                    - sum(digamma(n) for n in counts)
                    + (m - 1) * digamma(N)
                    for counts in zip(*counts_marginal)
                ]
            )

        return local_mi / log(self.base) if self.base != "e" else local_mi


class KSGCMIEstimator(BaseKSGMIEstimator, ConditionalMutualInformationEstimator):
    r"""Estimator for conditional mutual information using
    the Kraskov-Stoegbauer-Grassberger (KSG) method.

    Attributes
    ----------
    *data : array-like, shape (n_samples,)
        The data used to estimate the conditional mutual information.
        You can pass an arbitrary number of data arrays as positional arguments.
    cond : array-like
        The conditional data used to estimate the conditional mutual information.
    k : int
        The number of nearest neighbors to consider.
    noise_level : float
        The standard deviation of the Gaussian noise to add once to each data
        array and the conditional data to avoid issues with zero distances.
    minkowski_p : float, :math:`1 \leq p \leq \infty`
        The power parameter for the Minkowski metric.
        Default is np.inf for maximum norm. Use 2 for Euclidean distance.
    normalize : bool, optional
        If True, normalize the data before analysis.

    Notes
    -----
    Changing the number of nearest neighbors ``k`` can change the outcome,
    but the default value of :math:`k=4` is recommended by :cite:p:`miKSG2004`.
    """

    def _calculate(self) -> ndarray:
        """Calculate the conditional mutual information of the data.

        Returns
        -------
        local_cmi : array
            Local conditional mutual information for each point.
        """
        # Copy the data to avoid modifying the original
        data = [var.astype(float).copy() for var in self.data]
        cond = self.cond.astype(float).copy()

        # Add Gaussian noise once to each data array and the conditional data
        if self.noise_level and self.noise_level != 0:
            for i in range(len(data)):
                data[i] += self.rng.normal(0, self.noise_level, data[i].shape)
            cond += self.rng.normal(0, self.noise_level, cond.shape)

        # Stack the X, Y, and Z data to form joint observations
        data_joint = column_stack((*data, cond))

        # Create KDTree for efficient nearest neighbor search in joint space
        tree_joint = KDTree(data_joint)

        # Find k-th nearest neighbor distances in joint space
        distances, _ = tree_joint.query(data_joint, k=self.k + 1, p=self.minkowski_p)
        kth_distances = distances[:, -1]

        # Count neighbors within k-th nearest neighbor distance in marginal spaces
        trees_marginal_cond = [KDTree(column_stack((var, cond))) for var in data]
        tree_cond = KDTree(cond)

        if self.ksg_id == 1:
            r_strict = nextafter(kth_distances, -inf)
            counts_marginal_cond = [
                tree.query_ball_point(
                    column_stack((var, cond)),
                    r=r_strict,
                    p=self.minkowski_p,
                    return_length=True,
                )
                - (kth_distances > 0).astype(int)
                for tree, var in zip(trees_marginal_cond, data)
            ]
            count_cond = tree_cond.query_ball_point(
                cond, r=r_strict, p=self.minkowski_p, return_length=True
            ) - (kth_distances > 0).astype(int)

            # Compute local CMI for each data point
            local_cmi = digamma(self.k) + array(
                [
                    digamma(cz + 1) - sum(digamma(c + 1) for c in counts)
                    for cz, *counts in zip(count_cond, *counts_marginal_cond)
                ]
            )
        else:
            counts_marginal_cond = [
                tree.query_ball_point(
                    column_stack((var, cond)),
                    r=kth_distances,
                    p=self.minkowski_p,
                    return_length=True,
                )
                for tree, var in zip(trees_marginal_cond, data)
            ]
            count_cond = tree_cond.query_ball_point(
                cond, r=kth_distances, p=self.minkowski_p, return_length=True
            )

            # Compute local CMI for each data point
            local_cmi = (
                digamma(self.k)
                - 1.0 / self.k
                + array(
                    [
                        digamma(cz) - sum(digamma(c) for c in counts)
                        for cz, *counts in zip(count_cond, *counts_marginal_cond)
                    ]
                )
            )

        return local_cmi / log(self.base) if self.base != "e" else local_cmi
