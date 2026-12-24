"""Explicit kernel mutual information estimator tests."""

import pytest
from numpy import allclose, ndarray, column_stack, mean
import numpy as np

from tests.conftest import (
    generate_autoregressive_series,
    generate_autoregressive_series_condition,
)
from infomeasure.estimators.entropy import KernelEntropyEstimator
from infomeasure.estimators.mutual_information import (
    KernelMIEstimator,
    KernelCMIEstimator,
)

KERNELS = ["gaussian", "box"]


@pytest.mark.parametrize("bandwidth", [0.1, 1, 10])
@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_mi(bandwidth, kernel, default_rng):
    """Test the kernel mutual information estimator."""
    data_x = default_rng.normal(0, 1, 100)
    data_y = default_rng.normal(0, 1, 100)
    est = KernelMIEstimator(data_x, data_y, bandwidth=bandwidth, kernel=kernel)
    assert isinstance(est.result(), float)
    assert isinstance(est.local_vals(), ndarray)


@pytest.mark.parametrize(
    "rng_int,bandwidth,kernel,expected",
    [
        (5, 0.01, "gaussian", 4.469608036963662),
        (5, 0.01, "box", 9.538895559637568),
        (5, 0.1, "gaussian", 0.4206212233457012),
        (5, 0.1, "box", 7.067571502526608),
        (5, 1, "gaussian", 0.04866184805475981),
        (5, 1, "box", 1.8066997932708635),
    ],
)
def test_kernel_mi_values(rng_int, bandwidth, kernel, expected):
    """Test the kernel mutual information estimator with specific values."""
    data_x, data_y = generate_autoregressive_series(rng_int, 0.5, 0.6, 0.4)
    est = KernelMIEstimator(data_x, data_y, bandwidth=bandwidth, kernel=kernel, base=2)
    assert isinstance(est.result(), float)
    assert est.result() == pytest.approx(expected)
    assert isinstance(est.local_vals(), ndarray)


@pytest.mark.parametrize(
    "rng_int,bandwidth,kernel,expected",
    [
        (5, 0.01, "gaussian", 2.7659996851),
        (5, 0.01, "box", 0.2563985),
        (5, 0.1, "gaussian", 1.76267892),
        (5, 0.1, "box", 1.7303813472),
        (5, 1, "gaussian", 0.0592152641),
        (5, 1, "box", 3.6203671293),
    ],
)
def test_kernel_cmi_values(rng_int, bandwidth, kernel, expected):
    """Test the kernel conditional mutual information estimator with specific values."""
    data_x, data_y, cond = generate_autoregressive_series_condition(
        rng_int, alpha=(0.5, 0.1), beta=0.6, gamma=(0.4, 0.2)
    )
    est = KernelCMIEstimator(
        data_x, data_y, cond=cond, bandwidth=bandwidth, kernel=kernel, base=2
    )
    assert isinstance(est.result(), float)
    assert est.result() == pytest.approx(expected)
    assert isinstance(est.local_vals(), ndarray)


@pytest.mark.parametrize("rng_int", [1, 2])
@pytest.mark.parametrize("workers", [-1, 1])
@pytest.mark.parametrize("kernel", ["gaussian", "box"])
def test_kernel_mi_parallelization(rng_int, workers, kernel):
    """Test the Kernel MI estimator with different worker counts."""
    data_x, data_y = generate_autoregressive_series(
        rng_int, 0.5, 0.6, 0.4, length=int(20001)
    )
    est_parallel = KernelMIEstimator(
        data_x,
        data_y,
        bandwidth=0.5,
        kernel=kernel,
        base=2,
        workers=workers,
    )
    est_serial = KernelMIEstimator(
        data_x,
        data_y,
        cond=None,
        bandwidth=0.5,
        kernel=kernel,
        base=2,
        workers=1,
    )
    assert est_parallel.global_val() == pytest.approx(est_serial.global_val())
    assert allclose(est_parallel.local_vals(), est_serial.local_vals())


@pytest.mark.parametrize(
    "rng_int,method,p_mi,m_cmi",
    [
        (1, "permutation_test", 0.58, 0.14),
        (1, "bootstrap", 0.02, 0.08),
        (2, "permutation_test", 0.5, 0.28),
        (2, "bootstrap", 0.04, 0.2),
        (3, "permutation_test", 1.0, 0.14),
        (4, "permutation_test", 0.98, 0.88),
    ],
)
def test_kernel_mi_statistical_test(rng_int, method, p_mi, m_cmi):
    """Test the kernel MI for p-values. Fix rng."""
    data_x, data_y, cond = generate_autoregressive_series_condition(
        rng_int, alpha=(0.5, 0.1), beta=0.6, gamma=(0.4, 0.2)
    )
    est_mi = KernelMIEstimator(
        data_x, data_y, bandwidth=0.5, kernel="box", base=2, seed=8
    )
    est_cmi = KernelCMIEstimator(
        data_x, data_y, cond=cond, bandwidth=0.5, kernel="box", base=2, seed=8
    )
    test = est_mi.statistical_test(method=method, n_tests=50)
    assert test.p_value == pytest.approx(p_mi)
    test = est_cmi.statistical_test(method=method, n_tests=50)
    assert test.p_value == pytest.approx(m_cmi)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("n_vars", [2, 3])
def test_kernel_cmi_multivariate_blocks_match_generalized_formula(kernel, n_vars):
    """Multivariate variables/conditions use per-variable column blocks."""
    rng = np.random.default_rng(1234)
    n_samples = 80
    shared = rng.normal(size=(n_samples, 2))
    variables = [
        shared + rng.normal(scale=0.4, size=(n_samples, 2)) for _ in range(n_vars)
    ]
    cond = -0.5 * shared + rng.normal(scale=0.5, size=(n_samples, 2))
    kwargs = {"bandwidth": 0.7, "kernel": kernel, "base": 2}
    est = KernelCMIEstimator(*variables, cond=cond, **kwargs)
    value = est.result()

    cond_h = KernelEntropyEstimator(cond, **kwargs).result()
    marginals_h = sum(
        KernelEntropyEstimator(column_stack((var, cond)), **kwargs).result()
        for var in variables
    )
    joint_h = KernelEntropyEstimator(
        column_stack((*variables, cond)), **kwargs
    ).result()
    expected = marginals_h - joint_h - cond_h
    assert value == pytest.approx(expected, abs=1e-10)
    local = est.local_vals()
    assert local.shape == (n_samples,)
    assert mean(local) == pytest.approx(value, abs=1e-10)


def test_kernel_cmi_validates_all_data_lengths():
    x = np.zeros((10, 2), dtype=float)
    y = np.zeros((10, 2), dtype=float)
    z = np.zeros((9, 2), dtype=float)
    cond = np.zeros((10, 2), dtype=float)
    with pytest.raises(ValueError, match="Data arrays must be of the same length"):
        KernelCMIEstimator(x, y, z, cond=cond, bandwidth=1.0, kernel="box")


@pytest.mark.parametrize("kernel", KERNELS)
def test_kernel_cmi_multivariate_condition_length_validation(kernel):
    x = np.zeros((10, 2), dtype=float)
    y = np.zeros((10, 2), dtype=float)
    cond = np.zeros((9, 2), dtype=float)
    with pytest.raises(ValueError, match="Data arrays must be of the same length"):
        KernelCMIEstimator(x, y, cond=cond, bandwidth=1.0, kernel=kernel)


def test_kernel_cmi_requires_at_least_two_data_arrays():
    cond = np.arange(5, dtype=float)
    with pytest.raises(
        ValueError,
        match="At least two data arrays are required for CMI estimation.",
    ):
        KernelCMIEstimator(cond=cond, bandwidth=1.0, kernel="box")
    with pytest.raises(
        ValueError,
        match="At least two data arrays are required for CMI estimation.",
    ):
        KernelCMIEstimator(
            np.arange(5, dtype=float), cond=cond, bandwidth=1.0, kernel="box"
        )


@pytest.mark.parametrize(
    "method,block_len",
    [
        ("permutation_test", None),
        ("bootstrap", None),
        ("block_bootstrap", 4),
    ],
)
def test_kernel_cmi_multivariate_statistical_test(method, block_len):
    rng = np.random.default_rng(4321)
    n_samples = 80
    shared = rng.normal(size=(n_samples, 2))
    x = shared + rng.normal(scale=0.4, size=(n_samples, 2))
    y = shared + rng.normal(scale=0.4, size=(n_samples, 2))
    cond = -0.5 * shared + rng.normal(scale=0.5, size=(n_samples, 2))
    est = KernelCMIEstimator(
        x, y, cond=cond, bandwidth=0.7, kernel="box", base=2, seed=8
    )
    original_data = est.data
    result = est.statistical_test(n_tests=5, method=method, block_len=block_len)
    assert est.data is original_data
    assert result.method == method
    assert result.n_tests == 5
    assert result.test_values.shape == (5,)
    assert result.observed_value == pytest.approx(est.global_val())
    assert 0 <= result.p_value <= 1
    assert np.ptp(result.test_values) > 0
