"""Kernel Density Estimation (KDE) utilities."""

from multiprocessing import Pool, cpu_count

from numpy import (
    argsort,
    array_split,
    asarray,
    concatenate,
    cov,
    dot,
    inf,
    isfinite,
    issubdtype,
    number,
)
from numpy import sum as np_sum
from numpy.linalg import eigh
from scipy.spatial import KDTree
from scipy.stats import gaussian_kde

from ...utils.config import logger

_EMPTY_DATA_ERROR = "kernel estimator requires non-empty data"
_EMPTY_QUERY_ERROR = "query points must not be empty"


def _gaussian_rank_zero_error(eigen_threshold: float) -> ValueError:
    return ValueError(
        "Gaussian covariance has effective rank zero "
        f"(all eigenvalues <= {eigen_threshold:g}); "
        "data are constant or degenerate"
    )


def _gaussian_too_few_samples_error(n_samples: int) -> ValueError:
    return ValueError(f"Gaussian kernel requires at least 2 samples, got {n_samples}")


def _validate_sample_count(data) -> None:
    """Reject empty sample sets for both kernels."""
    if data.shape[1] == 0:
        raise ValueError(_EMPTY_DATA_ERROR)


def _validate_query_points(at) -> None:
    """Reject empty query sets for both kernels."""
    if at.shape[1] == 0:
        raise ValueError(_EMPTY_QUERY_ERROR)


def kde_probability_density_function(
    data, bandwidth, at=None, kernel="box", workers=-1
):
    """
    Estimate the probability density function for a given data set using
    Kernel Density Estimation (KDE).

    Parameters
    ----------
    data : array
        A numpy array of data points, where each column represents a dimension.
    bandwidth : float
        The bandwidth for the kernel.
    at : array, optional
        A numpy array of points at which to evaluate the KDE.
        If None, the KDE is evaluated at the data points.
    kernel : str
        Type of kernel to use (``'gaussian'`` or ``'box'``).
    workers : int
        Number of parallel processes to use.
        -1: Use all available CPU cores.
        Default is 1.

    Returns
    -------
    ndarray[float]
        One-dimensional KDE density array with one value per query point.
        The result is never squeezed to a scalar for zero or one query point.

    Raises
    ------
    ValueError
        If the kernel type is not supported, the bandwidth is not a positive
        number, the data is empty, the query points are empty, or the Gaussian
        kernel gets too few samples or constant/rank-zero data.
    """
    logger.debug(
        f"Called kde_probability_density_function with "
        f"kernel: {kernel}, workers: {workers}"
    )
    if not issubdtype(type(bandwidth), number) or bandwidth <= 0:
        raise ValueError("The bandwidth must be a positive number.")

    if data.shape[0] == 0:
        raise ValueError(_EMPTY_DATA_ERROR)
    if at is None:
        at = data
    else:
        # make sure ``data`` and ``at`` share the same dimensionality
        if data.shape[1] != at.shape[1]:
            raise ValueError("The data and at must have the same number of dimensions.")
        if at.shape[0] == 0:
            raise ValueError(_EMPTY_QUERY_ERROR)

    if kernel == "gaussian":
        if workers == -1:
            workers = cpu_count()
        return gaussian_kernel_densities(data.T, bandwidth, at=at.T, workers=workers)
    elif kernel == "box":
        # Get the number of data points (N) and the number of dimensions (d)
        N, d = data.shape

        # Calculate the volume of the box kernel
        volume = bandwidth**d

        logger.debug("Creating KDTree from data points for box KDE... ")
        tree = KDTree(data)
        logger.debug(
            f"KDTree created with {N} data points and {d} dimensions. "
            f"Querying KDTree for ball points with {workers} workers."
        )
        counts = tree.query_ball_point(
            at,
            bandwidth / 2,
            p=inf,
            return_length=True,
            workers=workers,
        )
        densities = counts / (N * volume)

        # Keep densities as a 1D array, including zero or one query point.
        return asarray(densities).reshape(-1)
    # Another approach to box kernel density estimation
    else:  # TODO: Add more kernel types as needed
        raise ValueError(f"Unsupported kernel type: {kernel}. Use 'gaussian' or 'box'.")


def gaussian_kernel_densities(
    data, bandwidth, at=None, workers=1, eigen_threshold: float = 1e-10
):
    """Calculate kde for gaussian kernel.

    In case of multivariate data, checks rank of data and reduces dimensions
    if eigenvalues are below threshold.
    If already full rank, does no reprojection.

    Parameters
    ----------
    data : ndarray, shape (d, N)
        Data points to estimate density for.
    bandwidth : float
        Bandwidth parameter for kernel density estimation.
    at : array, optional
        A numpy array of points at which to evaluate the KDE.
        If None, the KDE is evaluated at the data points.
    workers : int, optional
        Number of workers to use for parallel processing. Default is 1.
    eigen_threshold : float, optional
        Threshold for eigenvalues to determine rank of data. Default is 1e-10.

    Returns
    -------
    densities : ndarray, shape (n,)
        Estimated density values at data points.

    Raises
    ------
    ValueError
        If the data or query points are empty, fewer than two samples are
        provided, or the covariance has effective rank zero (for example
        constant data or a single univariate value).
    """
    logger.debug(f"Calculating Gaussian KDE with bandwidth {bandwidth}...")
    n_samples = data.shape[1]
    _validate_sample_count(data)
    if n_samples < 2:
        raise _gaussian_too_few_samples_error(n_samples)
    if at is not None:
        _validate_query_points(at)

    if data.shape[0] > 1:  # Multivariate case
        # Calculate covariance matrix
        covariance_matrix = cov(data)
        # Get eigenvalues and eigenvectors
        values, vectors = eigh(covariance_matrix)
        sorted_indices = argsort(values)[::-1]
        values_sorted = values[sorted_indices]
        vectors_sorted = vectors[:, sorted_indices]
        # Get the number of eigenvalues greater than the threshold
        num_non_zero_eigenvalues = int(np_sum(values_sorted > eigen_threshold))
        if num_non_zero_eigenvalues == 0:
            raise _gaussian_rank_zero_error(eigen_threshold)
        # Check projection necessary
        if num_non_zero_eigenvalues < data.shape[0]:
            logger.debug(
                f"Reducing dimensionality from {data.shape[0]} to "
                f"{num_non_zero_eigenvalues} dimensions."
            )
            # Project the data onto the reduced space
            pca_components = vectors_sorted[:, :num_non_zero_eigenvalues]
            data_projected = dot(data.T, pca_components).T
            logger.debug("Reprojected data, evaluate kde...")
            # each worker gets a chunk of data and evaluates KDE on it
            return parallel_kde_evaluate(
                data_projected,
                data_projected if at is None else dot(at.T, pca_components).T,
                bandwidth,
                workers,
            )
    else:  # Univariate case
        variance = float(cov(data))
        if not isfinite(variance) or variance <= eigen_threshold:
            raise _gaussian_rank_zero_error(eigen_threshold)

    at = data if at is None else at
    return parallel_kde_evaluate(data, at, bandwidth, workers)


def query_chunk(params):
    """Evaluate KDE on a chunk of data."""
    full_data, query_data, bandwidth = params
    kde = gaussian_kde(full_data, bw_method=bandwidth)
    return asarray(kde.evaluate(query_data)).reshape(-1)


def parallel_kde_evaluate(data, at, bandwidth, workers):
    """Evaluate KDE on a set of data in parallel.

    Parameters
    ----------
    data : array-like
        The data to evaluate the KDE on.
    at : array-like
        The points at which to evaluate the KDE.
    bandwidth : float or str
       The bandwidth to use for the KDE.
    workers : int
        The number of worker processes to use for evaluation.

    Notes
    -----
    If the data is < 100000 samples or the number of workers is 1,
    evaluate the KDE on a single worker.
    """
    # parallelization just gets really effective, if chunk size is not too small
    # if data is not too large, use less workers than possible
    if workers == 1 or data.shape[1] < 20000:
        logger.debug(f"Evaluating kde on a single worker with query size {at.shape}.")
        kde = gaussian_kde(data, bw_method=bandwidth)
        return asarray(kde.evaluate(at)).reshape(-1)

    workers = min(workers, max(1, at.shape[1] // 8000))
    query_chunks = array_split(at, workers, axis=1)
    logger.debug(
        f"Evaluating kde on {workers} workers with data size {at.shape} and "
        f"query chunks shape: {query_chunks[0].shape}."
    )
    pool = Pool(processes=workers)
    results = pool.map(
        query_chunk,
        zip([data] * len(query_chunks), query_chunks, [bandwidth] * len(query_chunks)),
    )
    pool.close()
    pool.join()
    return concatenate(results, axis=0)
