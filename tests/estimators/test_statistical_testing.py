"""Test for the statistical testing functionality."""

from inspect import signature

import numpy as np
import pytest

import infomeasure as im
from infomeasure.estimators.mixins import StatisticalTestingMixin
from infomeasure.utils.data import StatisticalTestResult


@pytest.mark.parametrize("n_tests", [2, 5, 300])
def test_mutual_information_statistical_test(mi_estimator, n_tests):
    """Test the statistical test for mutual information."""
    # Use data with some correlation to get meaningful p-values and t-scores
    np.random.seed(42)
    data_x = np.random.normal(0, 1, 50)
    data_y = data_x + np.random.normal(0, 0.5, 50)  # Correlated data
    estimator, kwargs = mi_estimator
    estimator = estimator(data_x, data_y, **kwargs)
    result = estimator.statistical_test(n_tests)
    assert isinstance(result, StatisticalTestResult)
    assert isinstance(result.p_value, float)
    assert 0 <= result.p_value <= 1
    assert isinstance(result.t_score, float)
    assert result.n_tests == n_tests
    assert result.method in ["permutation_test", "bootstrap"]
    # Test percentiles can be calculated on demand
    percentiles_95 = result.percentile([2.5, 97.5])  # 95% CI
    assert len(percentiles_95) == 2
    if not np.isnan(estimator.global_val()):
        assert percentiles_95[0] <= percentiles_95[1]


@pytest.mark.parametrize("n_tests", [2, 5, 300])
def test_mi_statistical_test_comprehensive(mi_estimator, n_tests):
    """Test comprehensive statistical test for MI with different confidence levels."""
    # Use data with some dependency to get meaningful results
    np.random.seed(123)
    source = np.random.exponential(1, 50)
    dest = source * 0.8 + np.random.normal(0, 0.3, 50)  # Dependent data
    estimator, kwargs = mi_estimator
    estimator = estimator(source, dest, **kwargs)
    result = estimator.statistical_test(n_tests)
    assert isinstance(result, StatisticalTestResult)
    assert isinstance(result.t_score, float)
    assert result.n_tests == n_tests
    assert result.method in ["permutation_test", "bootstrap"]
    # Test multiple confidence levels can be calculated on demand using percentiles
    percentiles_90 = result.percentile([5, 95])  # 90% CI
    percentiles_95 = result.percentile([2.5, 97.5])  # 95% CI
    percentiles_99 = result.percentile([0.5, 99.5])  # 99% CI
    assert len(percentiles_90) == 2
    assert len(percentiles_95) == 2
    assert len(percentiles_99) == 2
    # 99% CI should be wider than 95% CI which should be wider than 90% CI
    if not np.isnan(estimator.global_val()):
        assert (
            (percentiles_99[1] - percentiles_99[0])
            >= (percentiles_95[1] - percentiles_95[0])
            >= (percentiles_90[1] - percentiles_90[0])
        )


@pytest.mark.parametrize("n_tests", [2, 5, 50])
def test_transfer_entropy_statistical_test(te_estimator, n_tests):
    """Test the statistical test for transfer entropy."""
    # Use data with some temporal dependency to get meaningful results
    np.random.seed(456)
    source = np.random.randint(0, 3, 100)
    dest = np.zeros(100, dtype=int)
    # Create some temporal dependency: dest[t] depends on source[t-1]
    for t in range(1, 100):
        if source[t - 1] == 0:
            dest[t] = np.random.choice([0, 1], p=[0.7, 0.3])
        else:
            dest[t] = np.random.choice([0, 1], p=[0.3, 0.7])

    estimator, kwargs = te_estimator
    estimator = estimator(source, dest, **kwargs)
    result = estimator.statistical_test(n_tests)
    assert isinstance(result, StatisticalTestResult)
    assert isinstance(result.p_value, float)
    assert 0 <= result.p_value <= 1
    assert isinstance(result.t_score, float)
    assert result.n_tests == n_tests
    assert result.method in ["permutation_test", "bootstrap"]
    # Test percentiles can be calculated on demand
    percentiles_95 = result.percentile([2.5, 97.5])  # 95% CI
    assert len(percentiles_95) == 2
    assert percentiles_95[0] <= percentiles_95[1]
    # Test that results are consistent when called multiple times
    result2 = estimator.statistical_test(n_tests)
    assert isinstance(result2, StatisticalTestResult)


@pytest.mark.parametrize("n_tests", [2, 5, 25])
def test_te_statistical_test_comprehensive(te_estimator, n_tests):
    """Test comprehensive statistical test for TE with different methods."""
    # Use data with temporal dependency for meaningful results
    np.random.seed(789)
    source = np.random.randint(0, 2, 100)
    dest = np.zeros(100, dtype=int)
    # Create temporal dependency
    for t in range(1, 100):
        dest[t] = (source[t - 1] + np.random.randint(0, 2)) % 2

    estimator, kwargs = te_estimator
    estimator = estimator(source, dest, **kwargs)

    # Test with permutation test
    result_perm = estimator.statistical_test(n_tests, method="permutation_test")
    assert isinstance(result_perm, StatisticalTestResult)
    assert isinstance(result_perm.t_score, float)
    assert result_perm.method == "permutation_test"
    assert result_perm.n_tests == n_tests

    # Test with bootstrap
    result_boot = estimator.statistical_test(n_tests, method="bootstrap")
    assert isinstance(result_boot, StatisticalTestResult)
    assert isinstance(result_boot.t_score, float)
    assert result_boot.method == "bootstrap"
    assert result_boot.n_tests == n_tests


@pytest.mark.parametrize(
    "observed_value, test_values, p_value, t_score",
    [
        (0.5, [0.1, 0.2, 0.3, 0.4, 0.5], 0.0, 1.2649110640),
        (0.25, [0.1, 0.2, 0.3, 0.4, 0.5], 0.6, -0.316227766),
        (0.3, [0.1, 0.2, 0.3, 0.4, 0.5], 0.4, 0.0),
        (0.35, [0.1, 0.2, 0.3, 0.4, 0.5], 0.4, 0.3162277660),
        (0.1, [0.1, 0.2, 0.3, 0.4, 0.5], 0.8, -1.264911064),
        (0.0, [0.1, 0.2, 0.3, 0.4, 0.5], 1.0, -1.897366596),
        (0.09, [0.1, 0.2, 0.3, 0.4, 0.5], 1.0, -1.328156617),
        (1.0, [-1, 1], 0.0, 0.707106781),
        (0.0, [-2, 0], 0.0, 0.707106781),
        (1.0, [1, 1], 0, np.nan),  # Not enough variance in test_values
        (0.0, [2.0] * 10, 1.0, np.nan),  # Not enough variance in test_values
    ],
)
def test_statistical_test_result(observed_value, test_values, p_value, t_score):
    """Test the comprehensive statistical test result calculation."""
    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )
    assert isinstance(result, StatisticalTestResult)
    assert result.p_value == pytest.approx(p_value, abs=1e-6)
    if not np.isnan(t_score):
        assert result.t_score == pytest.approx(t_score, abs=1e-6)
    else:
        assert np.isnan(result.t_score)

    # Test metadata
    assert result.n_tests == len(test_values)
    assert result.method == "permutation_test"

    # Test percentiles can be calculated on demand
    percentiles_95 = result.percentile([2.5, 97.5])  # 95% CI
    assert len(percentiles_95) == 2
    assert percentiles_95[0] <= percentiles_95[1]  # Lower bound <= upper bound


@pytest.mark.parametrize("n_test_vals", [0, 1])
def test_statistical_test_result_not_enough_test_values(n_test_vals):
    """Test the statistical test result calculation with not enough test values."""
    with pytest.raises(ValueError, match="Not enough test values for statistical test"):
        StatisticalTestingMixin._statistical_test_result(
            1.0, [1] * n_test_vals, n_tests=n_test_vals, method="permutation_test"
        )


def test_statistical_test_result_percentiles():
    """Test percentile calculation with multiple levels."""
    test_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    observed_value = 0.55

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="bootstrap"
    )

    assert isinstance(result, StatisticalTestResult)
    assert result.n_tests == len(test_values)
    assert result.method == "bootstrap"

    # Test multiple percentiles can be calculated on demand
    percentile_levels = [10, 25, 50, 75, 90, 95, 99]
    for p in percentile_levels:
        percentile_value = result.percentile(p)
        assert np.isscalar(percentile_value)

    # Test percentile method with multiple values
    percentiles_95 = result.percentile([2.5, 97.5])  # 95% CI
    assert isinstance(percentiles_95, np.ndarray)
    assert len(percentiles_95) == 2

    # Test that wider confidence intervals are indeed wider
    percentiles_80 = result.percentile([10, 90])  # 80% CI
    percentiles_99 = result.percentile([0.5, 99.5])  # 99% CI
    assert isinstance(percentiles_80, np.ndarray)
    assert isinstance(percentiles_99, np.ndarray)
    assert (
        (percentiles_99[1] - percentiles_99[0])
        >= (percentiles_95[1] - percentiles_95[0])
        >= (percentiles_80[1] - percentiles_80[0])
    )


def test_statistical_test_result_percentile_methods():
    """Test percentile method with different parameters."""
    test_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    observed_value = 0.3

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )

    # Test single percentile
    median = result.percentile(50)
    assert np.isscalar(median)
    assert median == 0.3  # Median of [0.1, 0.2, 0.3, 0.4, 0.5]

    # Test multiple percentiles
    quartiles = result.percentile([25, 75])
    assert isinstance(quartiles, np.ndarray)
    assert len(quartiles) == 2
    assert quartiles[0] <= quartiles[1]

    # Test different methods
    p95_linear = result.percentile(95, method="linear")
    p95_nearest = result.percentile(95, method="nearest")
    assert np.isscalar(p95_linear)
    assert np.isscalar(p95_nearest)


def test_percentile_comprehensive():
    """Test comprehensive percentile functionality."""
    test_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    observed_value = 5.5

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )

    # Test boundary percentiles
    min_val = result.percentile(0)
    max_val = result.percentile(100)
    assert min_val == 1.0
    assert max_val == 10.0

    # Test median
    median = result.percentile(50)
    assert median == 5.5

    # Test quartiles
    q1 = result.percentile(25)
    q3 = result.percentile(75)
    assert q1 < median < q3

    # Test multiple percentiles at once
    percentiles = result.percentile([10, 25, 50, 75, 90])
    assert isinstance(percentiles, np.ndarray)
    assert len(percentiles) == 5
    assert all(
        percentiles[i] <= percentiles[i + 1] for i in range(len(percentiles) - 1)
    )

    # Test different interpolation methods
    methods = ["linear", "lower", "higher", "midpoint", "nearest"]
    for method in methods:
        p50 = result.percentile(50, method=method)
        assert np.isscalar(p50)

    # Test edge case with single percentile
    single_p = result.percentile(42.5)
    assert np.isscalar(single_p)


def test_percentile_edge_cases():
    """Test percentile method with edge cases."""
    # Test with small dataset
    test_values = [1.0, 2.0]
    observed_value = 1.5

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="bootstrap"
    )

    # Test with small dataset
    p50 = result.percentile(50)
    assert np.isscalar(p50)

    # Test with identical values
    test_values_identical = [5.0, 5.0, 5.0, 5.0, 5.0]
    result_identical = StatisticalTestingMixin._statistical_test_result(
        5.0,
        test_values_identical,
        n_tests=len(test_values_identical),
        method="permutation_test",
    )

    p25 = result_identical.percentile(25)
    p75 = result_identical.percentile(75)
    assert p25 == p75 == 5.0

    # Test with array input
    percentiles_array = result.percentile(np.array([25, 50, 75]))
    assert isinstance(percentiles_array, np.ndarray)
    assert len(percentiles_array) == 3


def test_confidence_interval_basic():
    """Test basic confidence interval functionality."""
    test_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    observed_value = 0.55

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )

    # Test 95% confidence interval
    ci_95 = result.confidence_interval(95)
    assert isinstance(ci_95, np.ndarray)
    assert len(ci_95) == 2
    assert ci_95[0] <= ci_95[1]  # Lower bound <= upper bound

    # Verify it matches manual percentile calculation
    manual_ci_95 = result.percentile([2.5, 97.5])
    assert np.array_equal(ci_95, manual_ci_95)

    # Test 90% confidence interval
    ci_90 = result.confidence_interval(90)
    assert isinstance(ci_90, np.ndarray)
    assert len(ci_90) == 2
    assert ci_90[0] <= ci_90[1]

    # Verify it matches manual percentile calculation
    manual_ci_90 = result.percentile([5, 95])
    assert np.array_equal(ci_90, manual_ci_90)

    # Test 99% confidence interval
    ci_99 = result.confidence_interval(99)
    assert isinstance(ci_99, np.ndarray)
    assert len(ci_99) == 2
    assert ci_99[0] <= ci_99[1]

    # Verify it matches manual percentile calculation
    manual_ci_99 = result.percentile([0.5, 99.5])
    assert np.array_equal(ci_99, manual_ci_99)


def test_confidence_interval_ordering():
    """Test that wider confidence intervals are indeed wider."""
    test_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    observed_value = 5.5

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="bootstrap"
    )

    # Get different confidence intervals
    ci_80 = result.confidence_interval(80)
    ci_90 = result.confidence_interval(90)
    ci_95 = result.confidence_interval(95)
    ci_99 = result.confidence_interval(99)

    # Check that wider CIs are indeed wider
    width_80 = ci_80[1] - ci_80[0]
    width_90 = ci_90[1] - ci_90[0]
    width_95 = ci_95[1] - ci_95[0]
    width_99 = ci_99[1] - ci_99[0]

    assert width_99 >= width_95 >= width_90 >= width_80


def test_confidence_interval_methods():
    """Test confidence interval with different interpolation methods."""
    test_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    observed_value = 0.3

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )

    # Test different interpolation methods
    methods = ["linear", "lower", "higher", "midpoint", "nearest"]
    for method in methods:
        ci = result.confidence_interval(95, method=method)
        assert isinstance(ci, np.ndarray)
        assert len(ci) == 2
        assert ci[0] <= ci[1]

        # Verify it matches manual percentile calculation
        manual_ci = result.percentile([2.5, 97.5], method=method)
        assert np.array_equal(ci, manual_ci)


def test_confidence_interval_edge_cases():
    """Test confidence interval with edge cases."""
    # Test with small dataset
    test_values = [1.0, 2.0]
    observed_value = 1.5

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="bootstrap"
    )

    # Test with small dataset
    ci_95 = result.confidence_interval(95)
    assert isinstance(ci_95, np.ndarray)
    assert len(ci_95) == 2

    # Test with identical values
    test_values_identical = [5.0, 5.0, 5.0, 5.0, 5.0]
    result_identical = StatisticalTestingMixin._statistical_test_result(
        5.0,
        test_values_identical,
        n_tests=len(test_values_identical),
        method="permutation_test",
    )

    ci_identical = result_identical.confidence_interval(95)
    assert isinstance(ci_identical, np.ndarray)
    assert len(ci_identical) == 2
    assert ci_identical[0] == ci_identical[1] == 5.0  # All values are the same

    # Test very narrow confidence interval
    ci_1 = result.confidence_interval(1)
    assert isinstance(ci_1, np.ndarray)
    assert len(ci_1) == 2
    assert ci_1[0] <= ci_1[1]

    # Test very wide confidence interval
    ci_99_9 = result.confidence_interval(99.9)
    assert isinstance(ci_99_9, np.ndarray)
    assert len(ci_99_9) == 2
    assert ci_99_9[0] <= ci_99_9[1]


def test_confidence_interval_invalid_levels():
    """Test error handling for invalid confidence levels."""
    test_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    observed_value = 0.3

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )

    # Test confidence level >= 100
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 100"):
        result.confidence_interval(100)

    with pytest.raises(ValueError, match="Confidence level must be between 0 and 100"):
        result.confidence_interval(101)

    # Test confidence level <= 0
    with pytest.raises(ValueError, match="Confidence level must be between 0 and 100"):
        result.confidence_interval(0)

    with pytest.raises(ValueError, match="Confidence level must be between 0 and 100"):
        result.confidence_interval(-5)


def test_confidence_interval_comprehensive():
    """Test comprehensive confidence interval functionality."""
    test_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    observed_value = 5.5

    result = StatisticalTestingMixin._statistical_test_result(
        observed_value, test_values, n_tests=len(test_values), method="permutation_test"
    )

    # Test common confidence levels
    common_levels = [50, 68, 80, 90, 95, 99, 99.9]
    for level in common_levels:
        ci = result.confidence_interval(level)
        assert isinstance(ci, np.ndarray)
        assert len(ci) == 2
        assert ci[0] <= ci[1]

        # Verify calculation is correct
        y = (100 - level) / 2
        expected_ci = result.percentile([y, 100 - y])
        assert np.array_equal(ci, expected_ci)

    # Test fractional confidence levels
    fractional_levels = [95.5, 99.95, 68.27]
    for level in fractional_levels:
        ci = result.confidence_interval(level)
        assert isinstance(ci, np.ndarray)
        assert len(ci) == 2
        assert ci[0] <= ci[1]


@pytest.mark.parametrize("block_len", [1, 5, 1000])
def test_mi_statistical_test_block_bootstrap(mi_estimator, block_len):
    """MI statistical test with block bootstrap runs for every MI estimator."""
    rng = np.random.default_rng(42)
    data_x = rng.normal(0, 1, 60)
    data_y = data_x + rng.normal(0, 0.5, 60)
    estimator, kwargs = mi_estimator
    estimator = estimator(data_x, data_y, **kwargs)
    result = estimator.statistical_test(
        5, method="block_bootstrap", block_len=block_len
    )
    assert isinstance(result, StatisticalTestResult)
    assert result.method == "block_bootstrap"
    assert result.n_tests == 5
    assert result.test_values.shape == (5,)
    np.testing.assert_allclose(
        result.observed_value,
        estimator.global_val(),
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result.null_mean,
        np.mean(result.test_values),
        atol=1e-12,
        equal_nan=True,
    )
    assert 0 <= result.p_value <= 1


@pytest.mark.parametrize("block_len", [1, 4, 1000])
def test_te_statistical_test_block_bootstrap(te_estimator, block_len):
    """TE statistical test with block bootstrap runs for every TE estimator."""
    rng = np.random.default_rng(789)
    source = rng.integers(0, 2, 100)
    dest = np.roll(source, 1)
    estimator, kwargs = te_estimator
    estimator = estimator(source, dest, **kwargs)
    result = estimator.statistical_test(
        5, method="block_bootstrap", block_len=block_len
    )
    assert isinstance(result, StatisticalTestResult)
    assert result.method == "block_bootstrap"
    assert result.n_tests == 5
    assert result.test_values.shape == (5,)
    np.testing.assert_allclose(
        result.observed_value,
        estimator.global_val(),
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        result.null_mean,
        np.mean(result.test_values),
        atol=1e-12,
        equal_nan=True,
    )
    assert 0 <= result.p_value <= 1


@pytest.mark.parametrize("measure", ["mi", "te", "cte"])
@pytest.mark.parametrize("block_len_offset", [0, 1, 10])
def test_block_bootstrap_identity_test_values(measure, block_len_offset):
    """A block covering all rows yields identity test values for MI, TE and CTE."""
    rng = np.random.default_rng(12)
    source = rng.integers(0, 4, 80)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 80)
    kwargs = {"measure": measure, "approach": "discrete", "seed": 3}
    if measure == "mi":
        est = im.estimator(source, dest, **kwargs)
        n_rows = len(source)
    else:
        if measure == "cte":
            est = im.estimator(source, dest, cond=cond, **kwargs)
        else:
            est = im.estimator(source, dest, **kwargs)
        n_rows = len(source) - 1
    observed = est.global_val()
    result = est.statistical_test(
        4,
        method="block_bootstrap",
        block_len=n_rows + block_len_offset,
    )
    assert result.method == "block_bootstrap"
    np.testing.assert_allclose(result.test_values, observed, atol=1e-12)
    assert result.null_std == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(result.t_score)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_block_bootstrap_counts_embedded_rows(measure):
    """For TE/CTE, block_len is in embedded rows, which can be fewer than samples."""
    rng = np.random.default_rng(13)
    source = rng.integers(0, 4, 100)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 100)
    kwargs = {
        "measure": measure,
        "approach": "discrete",
        "seed": 4,
        "step_size": 2,
        "src_hist_len": 2,
        "dest_hist_len": 2,
    }
    if measure == "cte":
        est = im.estimator(source, dest, cond=cond, cond_hist_len=2, **kwargs)
    else:
        est = im.estimator(source, dest, **kwargs)
    # max delay is 4, step size 2 => rows at offsets 4, 6, ..., 98
    n_rows = len(range(4, len(source), 2))
    assert n_rows < len(source)
    observed = est.global_val()
    result = est.statistical_test(4, method="block_bootstrap", block_len=n_rows)
    np.testing.assert_allclose(result.test_values, observed, atol=1e-12)


def test_mi_block_bootstrap_seeded_reproducible():
    """Two MI estimators with the same seed give the same block bootstrap values."""
    rng = np.random.default_rng(3)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    values = [
        im.estimator(source, dest, measure="mi", approach="discrete", seed=seed)
        .statistical_test(10, method="block_bootstrap", block_len=4)
        .test_values
        for seed in (7, 7, 8)
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])


def test_te_block_bootstrap_seeded_reproducible():
    """Two TE estimators with the same seed give the same block bootstrap values."""
    rng = np.random.default_rng(3)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    values = [
        im.estimator(source, dest, measure="te", approach="discrete", seed=seed)
        .statistical_test(10, method="block_bootstrap", block_len=4)
        .test_values
        for seed in (7, 7, 8)
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])


def test_cte_block_bootstrap_seeded_reproducible():
    """Two CTE estimators with the same seed give the same block bootstrap values."""
    rng = np.random.default_rng(3)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 200)
    values = [
        im.estimator(
            source, dest, cond=cond, measure="cte", approach="discrete", seed=seed
        )
        .statistical_test(10, method="block_bootstrap", block_len=4)
        .test_values
        for seed in (7, 7, 8)
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])


def test_cte_block_bootstrap_resamples(cte_estimator):
    """Block bootstrap on CTE changes the resampled values for every CTE estimator."""
    rng = np.random.default_rng(11)
    source = rng.integers(0, 3, 80).astype(float)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 80).astype(float)
    estimator, kwargs = cte_estimator
    if "noise_level" in signature(estimator).parameters:
        kwargs = {**kwargs, "noise_level": 0}
    est = estimator(source, dest, cond=cond, seed=7, **kwargs)
    observed = est.global_val()
    result = est.statistical_test(4, method="block_bootstrap", block_len=4)
    assert result.method == "block_bootstrap"
    assert result.test_values.shape == (4,)
    assert not np.allclose(result.test_values, observed)
    identity = est.statistical_test(
        4, method="block_bootstrap", block_len=len(source) - 1
    )
    np.testing.assert_allclose(
        identity.test_values, observed, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("measure", ["mi", "te", "cte"])
def test_config_default_block_bootstrap(measure):
    """Config default block_bootstrap is used and still requires block_len."""
    previous_method = im.Config.get("statistical_test_method")
    try:
        im.Config.set("statistical_test_method", "block_bootstrap")
        rng = np.random.default_rng(5)
        source = rng.integers(0, 3, 100)
        dest = np.roll(source, 1)
        cond = rng.integers(0, 2, 100)
        kwargs = {"cond": cond} if measure == "cte" else {}
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", seed=1, **kwargs
        )

        result = est.statistical_test(3, block_len=4)
        assert result.method == "block_bootstrap"
        assert result.n_tests == 3
        assert result.test_values.shape == (3,)

        with pytest.raises(ValueError, match="block_len is required.*Config"):
            est.statistical_test(3)
    finally:
        im.Config.set("statistical_test_method", previous_method)


def test_effective_val_block_bootstrap():
    """Effective value matches one-draw block bootstrap and identity gives zero."""
    rng = np.random.default_rng(5)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    est = im.estimator(source, dest, measure="te", approach="discrete", seed=1)
    est_ref = im.estimator(source, dest, measure="te", approach="discrete", seed=1)
    expected = (
        est_ref.global_val()
        - est_ref.statistical_test(
            2, method="block_bootstrap", block_len=5
        ).test_values[0]
    )
    assert est.effective_val(method="block_bootstrap", block_len=5) == pytest.approx(
        expected
    )
    est_identity = im.estimator(source, dest, measure="te", approach="discrete", seed=1)
    assert est_identity.effective_val(
        method="block_bootstrap", block_len=len(source) + 1
    ) == pytest.approx(0.0)


@pytest.mark.parametrize("block_len", [None, 0, -3, 2.5, True])
def test_block_bootstrap_invalid_block_len(block_len):
    """A missing or invalid block length raises a ValueError."""
    rng = np.random.default_rng(0)
    source = rng.integers(0, 2, 50)
    est = im.estimator(source, np.roll(source, 1), measure="te", approach="discrete")
    with pytest.raises(ValueError):
        est.statistical_test(3, method="block_bootstrap", block_len=block_len)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("block_len", [None, 0, -3, 2.5, True])
def test_effective_val_invalid_block_len(measure, block_len):
    """Effective value rejects missing or invalid block lengths."""
    rng = np.random.default_rng(0)
    source = rng.integers(0, 2, 50)
    kwargs = {"cond": rng.integers(0, 2, 50)} if measure == "cte" else {}
    est = im.estimator(
        source, np.roll(source, 1), measure=measure, approach="discrete", **kwargs
    )
    with pytest.raises(ValueError):
        est.effective_val(method="block_bootstrap", block_len=block_len)


@pytest.mark.parametrize("measure", ["mi", "te", "cte"])
def test_statistical_test_restores_state_on_error(measure, monkeypatch):
    """A failing calculation leaves resampling state and data untouched."""
    rng = np.random.default_rng(8)
    source = rng.integers(0, 3, 60)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 60)
    if measure == "mi":
        est = im.estimator(source, dest, measure="mi", approach="discrete", seed=2)
        original_data = est.data
        monkeypatch.setattr(
            est,
            "_calculate",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="boom"):
            est.statistical_test(2, method="block_bootstrap", block_len=3)
        assert est.data is original_data
        assert est.original_data is None
        assert not hasattr(est, "permute_src")
        assert not hasattr(est, "resample_src")
        return

    kwargs = {"cond": cond} if measure == "cte" else {}
    est = im.estimator(
        source, dest, measure=measure, approach="discrete", seed=2, **kwargs
    )
    sentinel_data = np.array([0, 1])
    est.data = sentinel_data
    est.permute_src = "previous_permute"
    est.resample_src = "previous_resample"
    calls = 0

    def failing():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("boom")
        return original_calculate()

    original_calculate = est._calculate
    monkeypatch.setattr(est, "_calculate", failing)
    with pytest.raises(RuntimeError, match="boom"):
        est.statistical_test(2, method="block_bootstrap", block_len=3)
    assert calls == 2
    assert est.data is sentinel_data
    assert est.permute_src == "previous_permute"
    assert est.resample_src == "previous_resample"


@pytest.mark.parametrize("measure", ["mi", "te", "cte"])
def test_statistical_test_restores_state_on_resampling_error(measure, monkeypatch):
    """A failing resampling draw leaves data and resampling flags untouched."""
    rng = np.random.default_rng(9)
    source = rng.integers(0, 3, 60)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 60)
    kwargs = {"cond": cond} if measure == "cte" else {}
    est = im.estimator(
        source, dest, measure=measure, approach="discrete", seed=2, **kwargs
    )
    original_data = getattr(est, "data", None)
    previous_permute_src = getattr(est, "permute_src", False)
    previous_resample_src = getattr(est, "resample_src", False)
    monkeypatch.setattr(
        "infomeasure.estimators.mixins.block_bootstrap_indices",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("resample boom")),
    )
    with pytest.raises(RuntimeError, match="resample boom"):
        est.statistical_test(2, method="block_bootstrap", block_len=3)
    if measure == "mi":
        assert est.data is original_data
        assert est.original_data is None
        assert not hasattr(est, "permute_src")
        assert not hasattr(est, "resample_src")
    else:
        assert not hasattr(est, "data")
        assert est.permute_src == previous_permute_src
        assert est.resample_src == previous_resample_src


@pytest.mark.parametrize("block_len", [1, 5, 1000])
def test_mi_statistical_test_block_permutation(mi_estimator, block_len):
    """MI statistical test with block permutation runs for every MI estimator."""
    rng = np.random.default_rng(42)
    data_x = rng.normal(0, 1, 60)
    data_y = data_x + rng.normal(0, 0.5, 60)
    estimator, kwargs = mi_estimator
    estimator = estimator(data_x, data_y, **kwargs)
    result = estimator.statistical_test(
        5, method="block_permutation", block_len=block_len
    )
    assert isinstance(result, StatisticalTestResult)
    assert result.method == "block_permutation"
    assert result.n_tests == 5
    assert 0 <= result.p_value <= 1


@pytest.mark.parametrize("block_len", [1, 4, 1000])
def test_te_statistical_test_block_permutation(te_estimator, block_len):
    """TE statistical test with block permutation runs for every TE estimator."""
    rng = np.random.default_rng(789)
    source = rng.integers(0, 2, 100)
    dest = np.roll(source, 1)
    estimator, kwargs = te_estimator
    estimator = estimator(source, dest, **kwargs)
    result = estimator.statistical_test(
        5, method="block_permutation", block_len=block_len
    )
    assert isinstance(result, StatisticalTestResult)
    assert result.method == "block_permutation"
    assert result.n_tests == 5
    assert 0 <= result.p_value <= 1


def test_te_block_permutation_seeded_reproducible():
    """Two TE estimators with the same seed give the same block permutation values."""
    rng = np.random.default_rng(3)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    values = [
        im.estimator(source, dest, measure="te", approach="discrete", seed=seed)
        .statistical_test(10, method="block_permutation", block_len=4)
        .test_values
        for seed in (7, 7, 8)
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])


def test_effective_val_block_permutation():
    """Effective value matches one-draw block permutation and identity gives zero."""
    rng = np.random.default_rng(5)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    est = im.estimator(source, dest, measure="te", approach="discrete", seed=1)
    est_ref = im.estimator(source, dest, measure="te", approach="discrete", seed=1)
    expected = (
        est_ref.global_val()
        - est_ref.statistical_test(
            2, method="block_permutation", block_len=5
        ).test_values[0]
    )
    assert est.effective_val(method="block_permutation", block_len=5) == pytest.approx(
        expected
    )
    est_identity = im.estimator(source, dest, measure="te", approach="discrete", seed=1)
    assert est_identity.effective_val(
        method="block_permutation", block_len=len(source) + 1
    ) == pytest.approx(0.0)


@pytest.mark.parametrize("block_len", [None, 0, -3, 2.5, True])
def test_block_permutation_invalid_block_len(block_len):
    """A missing or invalid block length raises a ValueError."""
    from infomeasure import estimator

    rng = np.random.default_rng(0)
    source = rng.integers(0, 2, 50)
    est = estimator(source, np.roll(source, 1), measure="te", approach="discrete")
    with pytest.raises(ValueError):
        est.statistical_test(3, method="block_permutation", block_len=block_len)


@pytest.mark.parametrize(
    "src_hist_len,step_size,prop_time",
    [
        (1, 1, 0),
        (2, 1, 0),
        (1, 2, 0),
        (2, 2, 0),
        (1, 1, 1),
        (2, 1, 1),
        (1, 2, 1),
        (2, 2, 1),
    ],
)
def test_te_block_permutation_with_embedding_parameters(
    src_hist_len, step_size, prop_time
):
    """Block permutation works with TE history, step size, and propagation time."""
    from infomeasure import estimator

    rng = np.random.default_rng(123)
    source = rng.integers(0, 3, 300)
    dest = np.roll(source, 1)

    est = estimator(
        source,
        dest,
        measure="te",
        approach="discrete",
        seed=42,
        src_hist_len=src_hist_len,
        step_size=step_size,
        prop_time=prop_time,
    )

    result = est.statistical_test(
        5,
        method="block_permutation",
        block_len=4,
    )

    assert isinstance(result, StatisticalTestResult)
    assert result.method == "block_permutation"
    assert result.n_tests == 5
    assert len(result.test_values) == 5
    assert np.all(np.isfinite(result.test_values))
    assert 0 <= result.p_value <= 1


@pytest.mark.parametrize("block_len", [1, 4, 1000])
def test_cte_statistical_test_block_permutation(block_len):
    """CTE statistical test accepts block permutation."""
    rng = np.random.default_rng(321)
    source = rng.integers(0, 3, 150)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 150)
    est = im.estimator(
        source,
        dest,
        cond=cond,
        measure="cte",
        approach="discrete",
        seed=42,
    )
    result = est.statistical_test(5, method="block_permutation", block_len=block_len)
    assert isinstance(result, StatisticalTestResult)
    assert result.method == "block_permutation"
    assert result.n_tests == 5
    assert 0 <= result.p_value <= 1


def test_cte_effective_val_block_permutation():
    """Effective CTE accepts block permutation."""
    rng = np.random.default_rng(654)
    source = rng.integers(0, 3, 150)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 150)
    est = im.estimator(
        source,
        dest,
        cond=cond,
        measure="cte",
        approach="discrete",
        seed=42,
    )
    value = est.effective_val(
        method="block_permutation",
        block_len=4,
    )
    assert np.isfinite(value)


def test_mi_block_permutation_resamples(mi_estimator, request):
    """Block permutation changes MI values across the estimator matrix."""
    rng = np.random.default_rng(11)
    estimator, kwargs = mi_estimator

    name = estimator.__name__

    if name == "OrdinalMIEstimator":
        request.node.add_marker(
            pytest.mark.xfail(
                reason="Pre-existing ordinal MI stale symbol cache; see PR #89",
                strict=True,
            )
        )

    if name in (
        "KSGMIEstimator",
        "RenyiMIEstimator",
        "TsallisMIEstimator",
        "OrdinalMIEstimator",
    ):
        source = rng.normal(size=100)
        dest = source + rng.normal(0, 0.2, 100)
        block_len = 4
    elif name == "NsbMIEstimator":
        source = rng.integers(0, 3, 60)
        dest = source.copy()
        block_len = 4
    else:
        source = rng.integers(0, 4, 200)
        dest = source.copy()
        block_len = 4

    if "noise_level" in signature(estimator).parameters:
        kwargs = {**kwargs, "noise_level": 0}

    est = estimator(source, dest, seed=7, **kwargs)
    observed = est.global_val()

    result = est.statistical_test(4, method="block_permutation", block_len=block_len)

    assert np.isfinite(observed)
    assert np.all(np.isfinite(result.test_values))
    assert not np.allclose(result.test_values, observed)


def test_te_block_permutation_resamples(te_estimator):
    """Block permutation changes TE values across the estimator matrix."""
    rng = np.random.default_rng(11)
    source = rng.integers(0, 3, 100).astype(float)
    dest = np.roll(source, 1)
    estimator, kwargs = te_estimator
    if "noise_level" in signature(estimator).parameters:
        kwargs = {**kwargs, "noise_level": 0}
    est = estimator(source, dest, seed=7, **kwargs)
    observed = est.global_val()
    result = est.statistical_test(4, method="block_permutation", block_len=4)
    assert not np.allclose(result.test_values, observed)


@pytest.mark.parametrize("measure", ["mi", "te", "cte"])
@pytest.mark.parametrize("block_len_offset", [0, 1, 10])
def test_block_permutation_identity_test_values(measure, block_len_offset):
    """A block covering all rows yields identity test values for MI, TE and CTE."""
    rng = np.random.default_rng(12)
    source = rng.integers(0, 4, 80)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 80)
    kwargs = {"measure": measure, "approach": "discrete", "seed": 3}
    if measure == "mi":
        est = im.estimator(source, dest, **kwargs)
        n_rows = len(source)
    else:
        if measure == "cte":
            est = im.estimator(source, dest, cond=cond, **kwargs)
        else:
            est = im.estimator(source, dest, **kwargs)
        n_rows = len(source) - 1
    observed = est.global_val()
    result = est.statistical_test(
        4,
        method="block_permutation",
        block_len=n_rows + block_len_offset,
    )
    assert result.method == "block_permutation"
    np.testing.assert_allclose(result.test_values, observed, atol=1e-12)
    assert result.null_std == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(result.t_score)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_block_permutation_counts_embedded_rows(measure):
    """For TE/CTE, block_len is in embedded rows, which can be fewer than samples."""
    rng = np.random.default_rng(13)
    source = rng.integers(0, 4, 100)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 100)
    kwargs = {
        "measure": measure,
        "approach": "discrete",
        "seed": 4,
        "step_size": 2,
        "src_hist_len": 2,
        "dest_hist_len": 2,
    }
    if measure == "cte":
        est = im.estimator(source, dest, cond=cond, cond_hist_len=2, **kwargs)
    else:
        est = im.estimator(source, dest, **kwargs)
    # max delay is 4, step size 2 => rows at offsets 4, 6, ..., 98
    n_rows = len(range(4, len(source), 2))
    assert n_rows < len(source)
    observed = est.global_val()
    result = est.statistical_test(4, method="block_permutation", block_len=n_rows)
    np.testing.assert_allclose(result.test_values, observed, atol=1e-12)


def test_mi_block_permutation_seeded_reproducible():
    """Two MI estimators with the same seed give the same block permutation values."""
    rng = np.random.default_rng(3)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    values = [
        im.estimator(source, dest, measure="mi", approach="discrete", seed=seed)
        .statistical_test(10, method="block_permutation", block_len=4)
        .test_values
        for seed in (7, 7, 8)
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])


def test_cte_block_permutation_seeded_reproducible():
    """Two CTE estimators with the same seed give the same block permutation values."""
    rng = np.random.default_rng(3)
    source = rng.integers(0, 3, 200)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 200)
    values = [
        im.estimator(
            source, dest, cond=cond, measure="cte", approach="discrete", seed=seed
        )
        .statistical_test(10, method="block_permutation", block_len=4)
        .test_values
        for seed in (7, 7, 8)
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])


def test_cte_block_permutation_resamples(cte_estimator):
    """Block permutation on CTE changes the resampled values for every CTE estimator."""
    rng = np.random.default_rng(11)
    source = rng.integers(0, 3, 80).astype(float)
    dest = np.roll(source, 1)
    cond = rng.integers(0, 2, 80).astype(float)
    estimator, kwargs = cte_estimator
    if "noise_level" in signature(estimator).parameters:
        kwargs = {**kwargs, "noise_level": 0}
    est = estimator(source, dest, cond=cond, seed=7, **kwargs)
    observed = est.global_val()
    result = est.statistical_test(4, method="block_permutation", block_len=4)
    assert result.method == "block_permutation"
    assert result.test_values.shape == (4,)
    assert not np.allclose(result.test_values, observed)
    identity = est.statistical_test(
        4, method="block_permutation", block_len=len(source) - 1
    )
    np.testing.assert_allclose(
        identity.test_values, observed, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("measure", ["mi", "te", "cte"])
def test_config_default_block_permutation(measure):
    """Config default block_permutation is used and still requires block_len."""
    previous_method = im.Config.get("statistical_test_method")
    try:
        im.Config.set("statistical_test_method", "block_permutation")
        rng = np.random.default_rng(5)
        source = rng.integers(0, 3, 100)
        dest = np.roll(source, 1)
        cond = rng.integers(0, 2, 100)
        kwargs = {"cond": cond} if measure == "cte" else {}
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", seed=1, **kwargs
        )

        result = est.statistical_test(3, block_len=4)
        assert result.method == "block_permutation"
        assert result.n_tests == 3
        assert result.test_values.shape == (3,)

        with pytest.raises(ValueError, match="block_len is required.*Config"):
            est.statistical_test(3)
    finally:
        im.Config.set("statistical_test_method", previous_method)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("block_len", [None, 0, -3, 2.5, True])
def test_effective_val_block_permutation_invalid_block_len(measure, block_len):
    """Effective value rejects missing or invalid block lengths."""
    rng = np.random.default_rng(0)
    source = rng.integers(0, 2, 50)
    kwargs = {"cond": rng.integers(0, 2, 50)} if measure == "cte" else {}
    est = im.estimator(
        source, np.roll(source, 1), measure=measure, approach="discrete", **kwargs
    )
    with pytest.raises(ValueError):
        est.effective_val(method="block_permutation", block_len=block_len)
