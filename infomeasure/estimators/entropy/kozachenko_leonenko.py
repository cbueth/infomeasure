"""Module for the Kozachenko-Leonenko entropy estimator."""

from numpy import column_stack, sum as np_sum, nan, isnan
from numpy import inf, log, issubdtype, integer, ndarray
from scipy.spatial import KDTree
from scipy.special import digamma

from ..base import EntropyEstimator
from ..mixins import RandomGeneratorMixin
from ..utils.array import assure_2d_data
from ..utils.unit_ball_volume import unit_ball_volume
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
    return lookup


class KozachenkoLeonenkoEntropyEstimator(RandomGeneratorMixin, EntropyEstimator):
    r"""Kozachenko-Leonenko entropy estimator for continuous data.

    The Kozachenko-Leonenko estimator computes the Shannon entropy of continuous
    data using nearest neighbor distances. The estimator is based on the method
    from :cite:p:`kozachenko1987sample` and follows the implementation approach
    described in :cite:p:`miKSG2004`.

    For a sample of size :math:`N` in :math:`d` dimensions, the entropy is

    .. math::

        \hat{H}_{KL} = -\psi(k) + \psi(N) + \log(c_d) + \frac{d}{N} \sum_{i=1}^{N} \log(2\rho_{k,i})

    where :math:`\psi` is the digamma function, :math:`k` is the number of nearest
    neighbors, :math:`N` is the number of data points, :math:`d` is the dimensionality,
    :math:`c_d` is the volume of the :math:`d`-dimensional unit ball for the chosen
    Minkowski norm, and :math:`\rho_{k,i}` is the distance to the :math:`k`-th nearest
    neighbor of point :math:`i`.

    For cross-entropy between query samples :math:`P` of size :math:`N` and
    reference samples :math:`Q` of size :math:`M`, the estimate is

    .. math::

        \hat{H}_Q(P) = -\psi(k) + \psi(M) + \log(c_d) + \frac{d}{N} \sum_{i=1}^{N} \log(2\check{\rho}_{k,i})

    where :math:`\check{\rho}_{k,i}` is the distance from the :math:`i`-th query
    sample to its :math:`k`-th nearest neighbor in the reference sample. The
    distance term is averaged over the :math:`N` query samples while the reference
    sample size :math:`M` enters only the digamma finite-sample bias correction
    :math:`\psi(M)`, and the dimensionality :math:`d` determines the unit-ball
    term :math:`\log(c_d)`. Only strictly positive distances enter the sum.
    This normalization follows the nearest-neighbor estimator of Leonenko,
    Pronzato and Savani (2006, 2008)
    :cite:p:`leonenkoEstimationEntropiesDivergences2006,leonenkoClassRenyiInformation2008`,
    the multidimensional cross-entropy implementation of Álvarez Chaves et al.
    (2024) :cite:p:`alvarezChavesAccurateEstimationInformation2024`, and the
    digamma finite-sample bias convention of Çadırcı and Singull (2026)
    :cite:p:`cadirciNewEstimatorKullback2026`. If either sample is empty, the
    cross-entropy estimate is ``nan``.

    This estimator is particularly suitable for continuous multivariate data and
    provides asymptotically unbiased estimates of differential entropy. The method
    works by exploiting the relationship between nearest neighbor distances and
    local density, making it effective for high-dimensional data where traditional
    histogram-based methods fail.

    Parameters
    ----------
    *data : array-like
        The continuous data used to estimate the entropy. For multivariate data,
        each variable should be a column.
    k : int, default=4
        The number of nearest neighbors to consider. Higher values provide more
        stable estimates but may introduce bias. The default value of 4 is
        recommended by :cite:p:`miKSG2004`.
    noise_level : float, default=1e-10
        The standard deviation of Gaussian noise added to the data to avoid
        issues with zero distances between identical points. Set to 0 to disable
        noise addition.
    minkowski_p : float, default=inf
        The power parameter for the Minkowski metric used in distance calculations.
        Common values are 2 (Euclidean distance) and inf (maximum norm/Chebyshev
        distance). Must satisfy :math:`1 \leq p \leq \infty`.
    ksg_id : int, default=1
        The KSG estimator variant to use (1 or 2).
        Type I uses the standard formula. Type II uses a modified formula with
        :math:`\psi(k) - 1/k`.
    base : LogBaseType, default=Config.get("base")
        The logarithm base for entropy calculation. Can be 2, 10, "e", or any
        positive number.

    Attributes
    ----------
    *data : tuple[array-like]
        The processed data used to estimate the entropy, converted to 2D arrays.
    k : int
        The number of nearest neighbors to consider.
    noise_level : float
        The standard deviation of the Gaussian noise added to the data.
    minkowski_p : float
        The power parameter for the Minkowski metric.
    ksg_id : int
        The KSG estimator variant to use.

    Raises
    ------
    ValueError
        If the number of nearest neighbors is not a positive integer.
    ValueError
        If the noise level is negative.
    ValueError
        If the Minkowski power parameter is invalid (not in range [1, ∞]).

    Notes
    -----
    The choice of the number of nearest neighbors :math:`k` affects the bias-variance
    tradeoff of the estimator. Smaller values of :math:`k` reduce bias but increase
    variance, while larger values have the opposite effect. The default value of
    :math:`k=4` provides a good balance for most applications.

    The noise addition helps handle datasets with repeated values or points that
    are exactly identical, which would otherwise result in zero distances and
    numerical issues. The noise level should be small enough not to significantly
    alter the underlying distribution.

    For high-dimensional data, the curse of dimensionality may affect the estimator's
    performance, as nearest neighbor distances become less informative. In such cases,
    dimensionality reduction or alternative entropy estimation methods may be preferable.

    Examples
    --------
    >>> import numpy as np
    >>> import infomeasure as im
    >>>
    >>> # Generate 2D Gaussian data
    >>> np.random.seed(176250)
    >>> data = np.random.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 1000)
    >>>
    >>> # Estimate entropy
    >>> estimator = im.estimator(data, measure="h", approach="kl", k=4)
    >>> entropy_value = estimator.result()
    >>> print(f"Estimated entropy: {entropy_value:.3f}")
    Estimated entropy: 2.678
    >>> print(f"Local values: {estimator.local_vals()}")
    Local values: [ 3.15330798  2.02688591  2.52250064  2.95236651  3.58801879  1.42033673
        ...
        2.91254223  1.92823136  3.63647704  2.05589055]
    >>> # Use different distance metric
    >>> estimator_euclidean = KozachenkoLeonenkoEntropyEstimator(data, k=4, minkowski_p=2)
    >>> entropy_euclidean = estimator_euclidean.entropy()
    np.float64(2.6772465397252208)
    """

    def __init__(
        self,
        *data,
        k: int = 4,
        ksg_id: int = 1,
        noise_level=1e-10,
        minkowski_p=inf,
        base: LogBaseType = Config.get("base"),
    ):
        r"""Initialize the Kozachenko-Leonenko estimator.

        Parameters
        ----------
        k : int
            The number of nearest neighbors to consider.
        noise_level : float
            The standard deviation of the Gaussian noise to add to the data to avoid
            issues with zero distances.
        minkowski_p : float, :math:`1 \leq p \leq \infty`
            The power parameter for the Minkowski metric.
            Default is np.inf for maximum norm. Use 2 for Euclidean distance.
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
        super().__init__(*data, base=base)
        raw_data = self.data
        # Capture raw inputs before eager 2D view conversion so native adapters
        # can describe strided 1D views without copying values.
        self._native_raw_data = raw_data
        self.data = tuple(assure_2d_data(var) for var in raw_data)
        self._native_data_snapshot = self.data
        self.k = k
        if ksg_id not in {1, 2}:
            raise ValueError(f"ksg_id must be 1 or 2, but got {ksg_id}.")
        self.ksg_id = ksg_id
        self.noise_level = noise_level
        self.minkowski_p = minkowski_p

    def _native_raw_inputs(self):
        """Raw observation arrays for zero-copy native KL adapters.

        Public ``self.data`` keeps normal attribute semantics. Construction
        snapshots raw inputs before eager 2D view conversion. A metadata
        lookup over all snapshot elements and joint components maps any
        current ndarray matching a snapshot view (including slice/``view()``
        wrappers, reordered, duplicated, or arity-changed snapshot views) to
        its original raw descriptor regardless of position. Other ndarrays are
        accepted only as new 2D-assured assignments for the current context.

        Simple/joint data requires one 2D ndarray or a non-empty tuple of 2D
        ndarrays. Cross-entropy requires two top-level 2D ndarrays. Bare
        arrays, tuple/list cross variables, list-valued joint variables,
        unassured 1D variables, invalid lengths and missing attributes return
        ``None`` so the shared protocol falls back to Python under ``auto``
        and raises an unsupported error under explicit Rust. Snapshot-mapped
        original elements keep their raw descriptors even for shapes that the
        descriptors reject deterministically.
        """
        current = getattr(self, "data", _MISSING_DATA)
        if current is _MISSING_DATA or current is None:
            return None
        if not isinstance(current, (tuple, list)):
            return None
        length = len(current)
        if length not in (1, 2):
            return None
        snapshot = getattr(self, "_native_data_snapshot", None)
        raw = getattr(self, "_native_raw_data", None)
        lookup = _snapshot_raw_lookup(snapshot, raw)
        if length == 1:
            value = current[0]
            if isinstance(value, ndarray):
                raw_value = lookup.get(_ndarray_metadata_key(value), _MISSING_DATA)
                if raw_value is not _MISSING_DATA:
                    return (raw_value,)
                if value.ndim == 2:
                    return (value,)
                return None
            if isinstance(value, tuple):
                if not value:
                    return (value,)
                mapped_components = []
                for component in value:
                    if isinstance(component, ndarray):
                        raw_component = lookup.get(
                            _ndarray_metadata_key(component), _MISSING_DATA
                        )
                        if raw_component is not _MISSING_DATA:
                            mapped_components.append(raw_component)
                            continue
                        if component.ndim == 2:
                            mapped_components.append(component)
                            continue
                    return None
                return (tuple(mapped_components),)
            return None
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

    def _simple_entropy(self):
        """Calculate the entropy of the data.

        Returns
        -------
        float
            The calculated entropy.
        """
        # Copy the data to avoid modifying the original
        data_noisy = self.data[0].astype(float).copy()
        # Add small Gaussian noise to data to avoid issues with zero distances
        if self.noise_level and self.noise_level != 0:
            data_noisy += self.rng.normal(0, self.noise_level, self.data[0].shape)

        # Build a KDTree for efficient nearest neighbor search with maximum norm
        tree = KDTree(data_noisy)

        # Find the k-th nearest neighbors for each point
        distances, _ = tree.query(data_noisy, self.k + 1, p=self.minkowski_p)
        # Only keep the k-th nearest neighbor distance
        distances = distances[:, -1]

        # Constants for the entropy formula
        N = self.data[0].shape[0]
        d = self.data[0].shape[1]
        # Volume of the d-dimensional unit ball for maximum norm
        c_d = unit_ball_volume(d, r=1 / 2, p=self.minkowski_p)

        distances[distances == 0] = nan
        # Compute the local entropies
        psi_k = digamma(self.k)
        if self.ksg_id == 2:
            psi_k -= 1.0 / self.k

        local_h = -psi_k + digamma(N) + log(c_d) + d * log(2 * distances)
        local_h[isnan(local_h)] = 0.0
        # return in desired base
        return local_h / log(self.base) if self.base != "e" else local_h

    def _joint_entropy(self):
        """Calculate the joint entropy of the data.

        This is done by joining the variables into one space
        and calculating the entropy.

        Returns
        -------
        float
            The calculated joint entropy.
        """
        self.data = (column_stack(self.data[0]),)
        return self._simple_entropy()

    def _cross_entropy(self) -> float:
        """Calculate the cross-entropy between two distributions.

        Returns
        -------
        float
            The calculated cross-entropy.
        """

        # Sizes of the query sample P and reference sample Q
        N = self.data[0].shape[0]
        M = self.data[1].shape[0]
        if N == 0 or M == 0:
            return nan

        # Copy the data to avoid modifying the original
        data_noisy_p = self.data[0].astype(float).copy()
        data_noisy_q = self.data[1].astype(float).copy()
        # Add small Gaussian noise to data to avoid issues with zero distances
        if self.noise_level and self.noise_level != 0:
            data_noisy_p += self.rng.normal(0, self.noise_level, self.data[0].shape)
            data_noisy_q += self.rng.normal(0, self.noise_level, self.data[1].shape)

        # Build a KDTree for efficient nearest neighbor search with maximum norm
        tree = KDTree(data_noisy_q)

        # Find the k-th nearest neighbors for each point
        distances, _ = tree.query(data_noisy_p, self.k, p=self.minkowski_p)
        # Only keep the k-th nearest neighbor distance
        if distances.ndim > 1:
            distances = distances[:, -1]

        # Constants for the entropy formula
        d = self.data[1].shape[1]
        # Volume of the d-dimensional unit ball for maximum norm
        c_d = unit_ball_volume(d, r=1 / 2, p=self.minkowski_p)

        # Compute the cross-entropy
        psi_k = digamma(self.k)
        if self.ksg_id == 2:
            psi_k -= 1.0 / self.k

        hx = (
            -psi_k
            + digamma(M)
            + log(c_d)
            + d * np_sum(log(2 * distances[distances > 0])) / N
        )
        # return in desired base
        return hx / log(self.base) if self.base != "e" else hx
