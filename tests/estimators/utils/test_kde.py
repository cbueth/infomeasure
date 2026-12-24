"""Tests for KDE utilities and degenerate kernel inputs."""

import numpy as np
import pytest

from infomeasure.estimators.utils.kde import (
    gaussian_kernel_densities,
    kde_probability_density_function,
)

KERNELS = ["box", "gaussian"]


@pytest.mark.parametrize("kernel", KERNELS)
def test_kde_single_query_stays_one_dimensional(kernel):
    """A single evaluation point returns a length-1 array, not a scalar."""
    data = np.array([[0.0], [1.0], [2.0]])
    density = kde_probability_density_function(
        data, 1.0, at=np.array([[0.5]]), kernel=kernel
    )
    assert isinstance(density, np.ndarray)
    assert density.shape == (1,)
    assert np.isfinite(density[0])
    assert density[0] > 0


@pytest.mark.parametrize("kernel", KERNELS)
def test_kde_rejects_empty_data(kernel):
    with pytest.raises(ValueError, match="kernel estimator requires non-empty data"):
        kde_probability_density_function(np.empty((0, 1)), 1.0, kernel=kernel)


@pytest.mark.parametrize("kernel", KERNELS)
def test_kde_rejects_empty_query_points(kernel):
    with pytest.raises(ValueError, match="query points must not be empty"):
        kde_probability_density_function(
            np.array([[0.0], [1.0]]),
            1.0,
            at=np.empty((0, 1)),
            kernel=kernel,
        )


def test_box_kde_allows_single_sample():
    density = kde_probability_density_function(np.array([[1.0]]), 1.0, kernel="box")
    assert density.shape == (1,)
    assert density[0] == pytest.approx(1.0)


def test_gaussian_kde_rejects_single_sample():
    with pytest.raises(
        ValueError, match=r"Gaussian kernel requires at least 2 samples, got 1"
    ):
        kde_probability_density_function(np.array([[1.0]]), 1.0, kernel="gaussian")


@pytest.mark.parametrize(
    "data",
    [
        np.array([[1.0], [1.0], [1.0]]),
        np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]),
    ],
)
def test_gaussian_kde_rejects_rank_zero_constant_data(data):
    with pytest.raises(ValueError, match="effective rank zero"):
        kde_probability_density_function(data, 1.0, kernel="gaussian")


@pytest.mark.parametrize(
    "data",
    [
        np.array([[0.0], [1e-6]]),  # sample variance 5e-13
        np.array([[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6], [1e-6, 1e-6]]),
    ],
)
def test_gaussian_kde_rejects_near_constant_below_threshold(data):
    with pytest.raises(ValueError, match="effective rank zero"):
        kde_probability_density_function(data, 1.0, kernel="gaussian")


def test_gaussian_kde_univariate_accepts_variance_above_threshold():
    data = np.array([[0.0], [1e-4]])  # sample variance 5e-9 > 1e-10
    density = kde_probability_density_function(data, 1.0, kernel="gaussian")
    assert density.shape == (2,)
    assert np.all(np.isfinite(density))


def test_gaussian_kde_custom_eigen_threshold_message_and_behavior():
    data = np.array([[0.0], [1e-4]])  # sample variance 5e-9
    with pytest.raises(ValueError, match=r"all eigenvalues <= 1e-08"):
        gaussian_kernel_densities(data.T, 1.0, workers=1, eigen_threshold=1e-8)
    density = gaussian_kernel_densities(data.T, 1.0, workers=1, eigen_threshold=1e-10)
    assert density.shape == (2,)
    assert np.all(np.isfinite(density))


def test_gaussian_kde_projects_rank_deficient_nonconstant_data():
    data = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    density = kde_probability_density_function(data, 1.0, kernel="gaussian")
    assert density.shape == (4,)
    assert np.all(np.isfinite(density))


def test_gaussian_kernel_densities_single_query_is_one_dimensional():
    data = np.array([[0.0, 1.0, 2.0]])
    at = np.array([[0.5]])
    density = gaussian_kernel_densities(data, 1.0, at=at, workers=1)
    assert density.shape == (1,)
    assert np.isfinite(density[0])
