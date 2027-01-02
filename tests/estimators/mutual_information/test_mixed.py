"""Tests for the mixed discrete/continuous mutual information estimator."""

from io import UnsupportedOperation

import numpy as np
import pytest

import infomeasure as im
from infomeasure.estimators.mutual_information import MixedMIEstimator


def test_independence():
    """Independent continuous and discrete variables should have MI near zero."""
    rng = np.random.default_rng(42)
    n = 1500
    c = rng.normal(0.0, 1.0, size=n)
    d = rng.integers(0, 3, size=n)

    mi = im.mutual_information(c, d, approach="mixed", seed=42)
    assert abs(mi) < 0.05


def test_deterministic_mapping():
    """When D is a deterministic function of C, I(C; D) == H(D)."""
    rng = np.random.default_rng(123)
    n_per_bin = 600
    d = np.repeat([0, 1, 2], n_per_bin)
    # Disjoint uniform intervals [0, 1), [2, 3), [4, 5)
    c = np.concatenate(
        [
            rng.uniform(0.0, 1.0, size=n_per_bin),
            rng.uniform(2.0, 3.0, size=n_per_bin),
            rng.uniform(4.0, 5.0, size=n_per_bin),
        ]
    )

    mi_nats = im.mutual_information(c, d, approach="mixed", base="e", seed=123)
    assert mi_nats == pytest.approx(np.log(3.0), abs=0.06)

    mi_bits = im.mutual_information(c, d, approach="mixed", base=2, seed=123)
    assert mi_bits == pytest.approx(np.log2(3.0), abs=0.08)


def test_thresholded_gaussian():
    """For C ~ N(0, 1) and D = (C > 0), I(C; D) = ln(2) nats = 1 bit."""
    rng = np.random.default_rng(7)
    c = rng.normal(0.0, 1.0, size=3000)
    d = (c > 0.0).astype(int)

    mi_nats = im.mutual_information(c, d, approach="mixed", base="e", seed=7)
    assert mi_nats == pytest.approx(np.log(2.0), abs=0.05)

    mi_bits = im.mutual_information(c, d, approach="mixed", base=2, seed=7)
    assert mi_bits == pytest.approx(1.0, abs=0.07)


def test_multivariate_continuous_with_binary_discrete():
    """Multivariate 2D continuous C with binary discrete D."""
    rng = np.random.default_rng(99)
    n_per_class = 800
    d = np.array([0] * n_per_class + [1] * n_per_class)
    # Well-separated 2D Gaussians -> MI close to ln(2)
    c0 = rng.normal(loc=[-3.0, -3.0], scale=1.0, size=(n_per_class, 2))
    c1 = rng.normal(loc=[3.0, 3.0], scale=1.0, size=(n_per_class, 2))
    c = np.vstack([c0, c1])

    mi = im.mutual_information(c, d, approach="mixed", base="e", seed=99)
    assert mi == pytest.approx(np.log(2.0), abs=0.08)


def test_base_conversion():
    """Base conversion scales MI by 1 / ln(base)."""
    rng = np.random.default_rng(11)
    c = rng.normal(0.0, 1.0, size=1000)
    d = (c > 0.0).astype(int)

    mi_e = im.mutual_information(c, d, approach="mixed", base="e", seed=11)
    mi_2 = im.mutual_information(c, d, approach="mixed", base=2, seed=11)
    mi_10 = im.mutual_information(c, d, approach="mixed", base=10, seed=11)

    assert mi_2 == pytest.approx(mi_e / np.log(2.0), rel=1e-12)
    assert mi_10 == pytest.approx(mi_e / np.log(10.0), rel=1e-12)


@pytest.mark.parametrize(
    "order_xy,discrete_arg",
    [
        (True, "y"),
        (True, 1),
        (False, "x"),
        (False, 0),
    ],
)
def test_variable_orders_and_discrete_selection(order_xy, discrete_arg):
    """Both variable orders and discrete='x'/'y'/0/1 give identical results."""
    rng = np.random.default_rng(21)
    c = rng.normal(0.0, 1.0, size=500)
    d = np.where(c > 0.0, "pos", "neg")

    ref = im.mutual_information(c, d, approach="mixed", discrete="y", seed=21)
    args = (c, d) if order_xy else (d, c)
    val = im.mutual_information(*args, approach="mixed", discrete=discrete_arg, seed=21)
    assert val == pytest.approx(ref, rel=1e-12)


def test_estimator_factory_and_kernel_approach():
    """Test im.estimator(..., measure='mi', approach='mixed') and kernel backend."""
    rng = np.random.default_rng(5)
    c = rng.normal(0.0, 1.0, size=400)
    d = (c > 0.0).astype(int)

    est = im.estimator(c, d, measure="mi", approach="mixed", seed=5)
    assert isinstance(est, MixedMIEstimator)
    assert est.result() > 0.4

    est_kernel = im.estimator(
        c,
        d,
        measure="mi",
        approach="mixed",
        continuous_approach="kernel",
        kernel="gaussian",
        bandwidth=0.3,
    )
    assert est_kernel.result() > 0.4


def test_small_bin_guard():
    """Small bins are guarded; all-small bins raise ValueError."""
    rng = np.random.default_rng(31)
    c = rng.normal(0.0, 1.0, size=201)
    # Two large bins (100 each) and one singleton bin (count=1 < k+1=5)
    d = np.array([0] * 100 + [1] * 100 + [2])
    c[:100] -= 2.0
    c[100:200] += 2.0

    mi = im.mutual_information(c, d, approach="mixed", seed=31)
    assert np.isfinite(mi)
    assert mi > 0.3

    # Every bin has only 2 samples (< default min_samples=5) -> ValueError
    c_small = rng.normal(size=10)
    d_small = np.repeat(np.arange(5), 2)
    with pytest.raises(ValueError, match="No discrete bin has at least"):
        im.mutual_information(c_small, d_small, approach="mixed")


def test_offset_and_statistical_test():
    """Verify offset and statistical_test work for both variable orders."""
    rng = np.random.default_rng(17)
    n = 300
    c = rng.normal(0.0, 1.0, size=n)
    d = np.roll((c > 0.0).astype(int), 1)

    mi_no_offset = im.mutual_information(c, d, approach="mixed", offset=0, seed=17)
    mi_offset = im.mutual_information(c, d, approach="mixed", offset=1, seed=17)
    assert mi_offset > mi_no_offset

    est_y = im.estimator(c, d, measure="mi", approach="mixed", discrete="y", seed=17)
    res_y = est_y.statistical_test(n_tests=10, method="permutation_test")
    assert 0.0 <= res_y.p_value <= 1.0

    est_x = im.estimator(d, c, measure="mi", approach="mixed", discrete="x", seed=17)
    res_x = est_x.statistical_test(n_tests=10, method="permutation_test")
    assert 0.0 <= res_x.p_value <= 1.0


def test_local_vals_unsupported():
    """local_vals() should raise UnsupportedOperation."""
    rng = np.random.default_rng(3)
    c = rng.normal(size=50)
    d = (c > 0).astype(int)
    est = MixedMIEstimator(c, d, seed=3)
    with pytest.raises(UnsupportedOperation):
        est.local_vals()


def test_invalid_inputs():
    """Invalid arguments and malformed data should raise ValueError."""
    rng = np.random.default_rng(8)
    c = rng.normal(size=40)
    d = (c > 0).astype(int)

    with pytest.raises(ValueError, match="exactly two data arrays"):
        MixedMIEstimator(c, d, d)

    with pytest.raises(ValueError, match="Normalization is not supported"):
        MixedMIEstimator(c, d, normalize=True)

    with pytest.raises(ValueError, match="discrete must be"):
        MixedMIEstimator(c, d, discrete="z")

    with pytest.raises(ValueError, match="discrete must be"):
        MixedMIEstimator(c, d, discrete=True)

    with pytest.raises(ValueError, match="Unsupported continuous_approach"):
        MixedMIEstimator(c, d, continuous_approach="discrete")

    with pytest.raises(ValueError, match="min_samples_per_bin"):
        MixedMIEstimator(c, d, min_samples_per_bin=0)

    c_nan = c.copy()
    c_nan[0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        MixedMIEstimator(c_nan, d)

    d_nan = d.astype(float)
    d_nan[0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        MixedMIEstimator(c, d_nan)

    with pytest.raises(ValueError, match="1-dimensional"):
        MixedMIEstimator(c, rng.integers(0, 2, size=(40, 2)))
