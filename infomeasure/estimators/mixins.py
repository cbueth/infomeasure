"""Mixin classes for estimators from .base.py."""

from io import UnsupportedOperation
from typing import Union, Callable

from numpy import (
    issubdtype,
    integer,
    ndarray,
    asarray,
    mean as np_mean,
    std,
    sum as np_sum,
    nan,
)
from numpy.random import default_rng

from infomeasure import Config
from infomeasure.backends import backend
from infomeasure.estimators.utils.surrogates import (
    block_bootstrap_indices,
    validate_block_len,
)
from infomeasure.utils.config import logger
from infomeasure.utils.data import StatisticalTestResult


class RandomGeneratorMixin:
    """Mixin for random state generation.

    Attributes
    ----------
    rng : Generator
        The random state generator.
    """

    def __init__(self, *args, seed=None, **kwargs):
        """Initialize the random state generator."""
        self.rng = default_rng(seed)
        super().__init__(*args, **kwargs)


class StatisticalTestingMixin(RandomGeneratorMixin):
    """Mixin for comprehensive statistical testing including *p*-values, *t*-scores,
    and confidence intervals.

    There are three methods to perform statistical tests:

    - Permutation test: shuffle the data and calculate the measure.
    - Bootstrap: resample the data and calculate the measure.
    - Block bootstrap: resample contiguous blocks of ``block_len`` rows of the
      source (or embedded source history for transfer entropy) with replacement.
      Block starts are drawn independently and uniformly from all valid starts,
      so sampled blocks can overlap or leave gaps.
      ``block_len`` is required per call and is not stored in the configuration.
      For transfer and conditional transfer entropy, blocks are counted in rows
      of the embedded source history (not raw samples when ``step_size > 1``).
      Values greater than or equal to the number of rows return the identity
      order, producing a degenerate null distribution where ``p_value`` is
      ``0.0`` and ``t_score`` is ``nan``.

    The :func:`statistical_test` method provides comprehensive statistical analysis
    including *p*-value, *t*-score, and confidence intervals in a single call.

    To be used as a mixin class with other :class:`Estimator` Estimator classes.
    Inherit before the main class.

    Notes
    -----
    The permutation test is a non-parametric statistical test to determine if the
    observed effect is significant. The null hypothesis is that the measure is
    not different from random, and the *p*-value is the proportion of permuted
    measures greater than the observed measure.

    Confidence intervals are calculated using percentiles of the null distribution
    from the resampling procedure.

    Raises
    ------
    NotImplementedError
        If the statistical test is not implemented for the estimator.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the statistical test mixin."""
        self.original_data = None
        super().__init__(*args, **kwargs)
        if not any(
            name in [cls.__name__ for cls in self.__class__.__mro__]
            for name in [
                "MutualInformationEstimator",
                "ConditionalMutualInformationEstimator",
                "TransferEntropyEstimator",
                "ConditionalTransferEntropyEstimator",
            ]
        ):
            raise NotImplementedError(
                "Statistical test is not implemented for the estimator."
            )

    def statistical_test(
        self, n_tests: int = None, method: str = None, block_len: int = None
    ) -> StatisticalTestResult:
        """Perform comprehensive statistical test including *p*-value, *t*-score,
        and confidence intervals.

        Method can be "permutation_test", "bootstrap" or "block_bootstrap".

        - Permutation test: shuffle the data and calculate the measure.
        - Bootstrap: resample the data and calculate the measure.
        - Block bootstrap: resample contiguous blocks of ``block_len`` samples
          of the source with replacement, which keeps its short-range
          autocorrelation. Use it for autocorrelated time series.

        Parameters
        ----------
        n_tests : int, optional
            Number of resampling draws (permutations or bootstrap/block-bootstrap
            samples). Needs to be a positive integer.
            Default is the value set in the configuration.
        method : str, optional
            The method to calculate the statistical test.
            Options are "permutation_test", "bootstrap" or "block_bootstrap".
            Default is the value set in the configuration.
        block_len : int, optional
            Block length for ``method="block_bootstrap"``. Required for that
            method and ignored otherwise. It is a per-call argument and is not
            stored in :class:`~infomeasure.utils.config.Config`. Must be a
            positive integer. For transfer and conditional transfer entropy,
            blocks are counted in rows of the embedded source history (not raw
            samples when ``step_size > 1``). Block starts are drawn independently
            and uniformly from all valid starts, so sampled blocks can overlap or
            leave gaps. Values greater than or equal to the number of rows give
            the identity order, yielding a degenerate null distribution with
            ``p_value=0.0`` and ``t_score=nan``.

        Returns
        -------
        ~infomeasure.utils.data.StatisticalTestResult
            Comprehensive statistical test result containing *p*-value, *t*-score,
            and metadata. Percentiles can be calculated on demand using
            the percentile() method.

        Raises
        ------
        ValueError
            If the chosen method is unknown.
        io.UnsupportedOperation
            If the statistical test is not supported for the estimator type.

        Notes
        -----
        Statistical tests always run on the Python backend. A cached observed
        result is reused regardless of whether Python or the native backend
        produced it, without consuming additional RNG. An uncached estimator is
        evaluated on the Python path without changing its cache. For fresh
        stochastic estimators, repeated calls therefore recompute the noisy
        observed value from the advancing RNG stream.
        """
        with backend("python"):
            local_snapshot = self._local.snapshot()
            try:
                method, n_tests, test_values = self._statistical_test(
                    method, n_tests, block_len=block_len, min_tests=2
                )
                observed_value = self._python_observed_value()
                # Make a test result
                return self._statistical_test_result(
                    observed_value=observed_value,
                    test_values=test_values,
                    n_tests=n_tests,
                    method=method,
                )
            finally:
                self._local.restore(local_snapshot)

    def _python_observed_value(self):
        """Return the observed value without mutating caches.

        A cached result is reused regardless of whether Python or the native
        backend produced it, so stochastic estimators do not consume extra
        noise RNG or change their cached global/local values. Uncached
        estimators are recomputed through the Python calculation path, with the
        original cache restored afterwards.
        """
        if self.res_global is not None:
            return self.res_global
        cached = (self.res_global, self.res_local, self.backend_used)
        local_snapshot = self._local.snapshot()
        try:
            self.calculate()
            return self.res_global
        finally:
            self.res_global, self.res_local, self.backend_used = cached
            self._local.restore(local_snapshot)

    def _statistical_test(self, method, n_tests, block_len=None, min_tests=1):
        with backend("python"):
            # Set defaults
            if n_tests is None:
                n_tests = Config.get("statistical_test_n_tests")
            if method is None:
                method = Config.get("statistical_test_method")
            logger.debug(
                "Calculating statistical test "
                f"of the measure {self.__class__.__name__} "
                f"using the {method} method with {n_tests} tests."
            )
            # Validate inputs
            if not issubdtype(type(n_tests), integer) or n_tests < 1:
                raise ValueError(
                    "Number of tests must be a positive integer, "
                    f"not {n_tests} ({type(n_tests)})."
                )
            if method == "block_bootstrap":
                if block_len is None:
                    raise ValueError(
                        "block_len is required for the block_bootstrap method. "
                        "Pass it per call (Config only stores the default method)."
                    )
                block_len = validate_block_len(block_len)
            class_names = [cls.__name__ for cls in self.__class__.__mro__]
            if any(
                name in class_names
                for name in [
                    "MutualInformationEstimator",
                    "ConditionalMutualInformationEstimator",
                ]
            ):
                if len(self.data) != 2:
                    raise UnsupportedOperation(
                        "Statistical test on mutual information is only supported "
                        "for two variables."
                    )
                test_method = self._test_mi
            elif any(
                name in class_names
                for name in [
                    "TransferEntropyEstimator",
                    "ConditionalTransferEntropyEstimator",
                ]
            ):
                test_method = self._test_te
            else:
                raise NotImplementedError(
                    "Statistical test is not implemented for this estimator."
                )
            if n_tests < min_tests:
                raise ValueError("Not enough test values for statistical test.")
            # Generate test values and calculate comprehensive result
            test_values = test_method(n_tests, method, block_len)
            return method, n_tests, test_values

    @staticmethod
    def _statistical_test_result(
        observed_value: float,
        test_values: Union[ndarray, list, tuple],
        n_tests: int,
        method: str,
    ) -> StatisticalTestResult:
        """
        Calculate comprehensive statistical test result including *p*-value, *t*-score,
        and confidence intervals.

        Parameters
        ----------
        observed_value : float
            The observed value.
        test_values : array-like
            The test values from permutation/bootstrap/block-bootstrap sampling.
        n_tests : int
            Number of resampling draws performed.
        method : str
            The statistical test method used ("permutation_test", "bootstrap"
            or "block_bootstrap").

        Returns
        -------
        StatisticalTestResult
            Comprehensive statistical test result object.

        Raises
        ------
        ValueError
            If the observed value is not numeric.
        ValueError
            If the test values are not array-like.
        """
        # Input validation
        if not isinstance(observed_value, (int, float)):
            raise ValueError("Observed value must be numeric.")
        if not isinstance(test_values, (ndarray, list, tuple)):
            raise ValueError("Test values must be array-like.")
        if len(test_values) < 2:
            raise ValueError("Not enough test values for statistical test.")

        test_values = asarray(test_values)

        # Calculate basic statistics
        null_mean = np_mean(test_values)
        null_std = std(test_values, ddof=1)  # Unbiased estimator (dividing by N-1)

        # Compute *p*-value: proportion of test values greater than the observed value
        p_value = np_sum(test_values > observed_value) / len(test_values)

        # Compute *t*-score
        t_score = (observed_value - null_mean) / null_std if null_std > 0 else nan

        return StatisticalTestResult(
            p_value=p_value,
            t_score=t_score,
            test_values=test_values.copy(),
            observed_value=float(observed_value),
            null_mean=null_mean,
            null_std=null_std,
            n_tests=n_tests,
            method=method,
        )

    def _calculate_mi_with_data_selection(self, method_resample_src: Callable):
        """Calculate the measure for the resampled data using specific method."""
        if len(self.original_data) != 2:
            raise ValueError(
                "MI with data selection is only supported for two variables."
            )
        # Shuffle the data
        self.data = (
            method_resample_src(self.original_data[0]),
            self.original_data[1],
        )
        # Calculate the measure
        res_permuted = self._calculate()
        return (
            res_permuted if isinstance(res_permuted, float) else np_mean(res_permuted)
        )

    def _test_mi(self, n_tests: int, method: str, block_len: int = None) -> ndarray:
        """Generate test values for mutual information using permutation test,
        bootstrap or block bootstrap.

        Parameters
        ----------
        n_tests : int
            The number of resampling draws.
        method : str
            The method to use ("permutation_test", "bootstrap" or
            "block_bootstrap").
        block_len : int, optional
            Block length, used only by "block_bootstrap".

        Returns
        -------
        ndarray
            Array of test values from resampling.

        Raises
        ------
        ValueError
            If the method is invalid.
        """
        # Set up resampling method
        if method == "permutation_test":
            method_resample_src = lambda data_src: self.rng.permutation(
                data_src, axis=0
            )
        elif method == "bootstrap":
            method_resample_src = lambda data_src: self.rng.choice(
                data_src, size=data_src.shape[0], replace=True, axis=0
            )
        elif method == "block_bootstrap":
            method_resample_src = lambda data_src: data_src[
                block_bootstrap_indices(data_src.shape[0], block_len, self.rng)
            ]
        else:
            raise ValueError(f"Invalid statistical test method: {method}.")

        # Store unshuffled data and resampling state
        original_data = self.data
        previous_original_data = self.original_data
        self.original_data = original_data
        has_permute_src = hasattr(self, "permute_src")
        has_resample_src = hasattr(self, "resample_src")
        previous_permute_src = getattr(self, "permute_src", False)
        previous_resample_src = getattr(self, "resample_src", False)

        try:
            # Generate test values
            permuted_values = [
                self._calculate_mi_with_data_selection(method_resample_src)
                for _ in range(n_tests)
            ]
        finally:
            # Restore the original data and resampling state
            self.data = original_data
            self.original_data = previous_original_data
            if has_permute_src:
                self.permute_src = previous_permute_src
            elif hasattr(self, "permute_src"):
                del self.permute_src
            if has_resample_src:
                self.resample_src = previous_resample_src
            elif hasattr(self, "resample_src"):
                del self.resample_src
        return asarray(permuted_values)

    def _test_te(self, n_tests: int, method: str, block_len: int = None) -> ndarray:
        """Generate test values for transfer entropy using permutation test,
        bootstrap or block bootstrap.

        Parameters
        ----------
        n_tests : int
            The number of resampling draws.
        method : str
            The method to use ("permutation_test", "bootstrap" or
            "block_bootstrap").
        block_len : int, optional
            Block length, used only by "block_bootstrap". Blocks are counted in
            rows of the embedded source history (one row per time step used).

        Returns
        -------
        ndarray
            Array of test values from resampling.

        Raises
        ------
        ValueError
            If the method is invalid.
        """
        # Save resampling state
        has_data = hasattr(self, "data")
        previous_data = getattr(self, "data", None)
        has_permute_src = hasattr(self, "permute_src")
        previous_permute_src = getattr(self, "permute_src", False)
        has_resample_src = hasattr(self, "resample_src")
        previous_resample_src = getattr(self, "resample_src", False)

        # Set up resampling method
        if method == "permutation_test":
            self.permute_src = self.rng
            self.resample_src = False
        elif method == "bootstrap":
            self.permute_src = False
            self.resample_src = self.rng
        elif method == "block_bootstrap":
            self.permute_src = False
            self.resample_src = lambda n: block_bootstrap_indices(
                n, block_len, self.rng
            )
        else:
            raise ValueError(f"Invalid statistical test method: {method}.")

        try:
            # Generate test values
            permuted_values = [self._calculate() for _ in range(n_tests)]
            if isinstance(permuted_values[0], ndarray):
                permuted_values = [np_mean(x) for x in permuted_values]
        finally:
            # Restore the previous resampling state
            if has_permute_src:
                self.permute_src = previous_permute_src
            elif hasattr(self, "permute_src"):
                del self.permute_src
            if has_resample_src:
                self.resample_src = previous_resample_src
            elif hasattr(self, "resample_src"):
                del self.resample_src
            if has_data:
                self.data = previous_data
            elif hasattr(self, "data"):
                del self.data
        return asarray(permuted_values)


class DiscreteMIMixin:
    """Mixin for handling discrete mutual information computations.

    Provides utilities and checks necessary for estimating discrete mutual
    information and conditional mutual information.
    Ensures that input data is suitable for these calculations and provides warnings
    when pre-processing steps, such as symbolizing or discretizing, are required.

    Attributes
    ----------
    data : Any
        The primary data to be used in mutual information estimation.
        It should be symbolized or discretized if it contains floating-point types.

    cond : Any, optional
        The conditional data for conditional mutual information estimation.
        If provided, it should also be symbolized or discretized if it contains
        floating-point types.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _check_data_mi(self):
        """Check the input data for discrete mutual information calculations.

        Verifies the types of the data attribute and condition attribute (if present)
        to ensure they are suitable for mutual information estimation. Warns if the
        data contains floating-point types and suggests appropriate transformations.

        Notes
        -----
        This method checks if the data attribute contains elements with a floating-point
        data type. If such types are detected, it logs a warning suggesting the need for
        symbolization or discretization for mutual information calculations. Similarly,
        if the `cond` attribute is present and has a floating-point type, the method logs
        a warning suggesting preprocessing for conditional mutual information calculations.
        This step ensures the validity and reliability of the mutual information estimation.

        Attributes
        ----------
        data : Any
            The primary data used in the computation. It must be symbolized or
            discretized for mutual information estimation if floating-point types
            are present.

        cond : Any, optional
            The conditional data used for conditional mutual information estimation.
            If present, it must also be symbolized or discretized if it contains
            elements of floating-point types.
        """
        if any(var.dtype.kind == "f" for var in self.data):
            logger.warning(
                "The data looks like a float array ("
                f"{[var.dtype for var in self.data]}). "
                "Make sure it is properly symbolized or discretized "
                "for the mutual information estimation."
            )
        getter = getattr(self, "_conditional_float_dtype", None)
        float_dtype = getter() if getter is not None else None
        if float_dtype is not None:
            logger.warning(
                "The conditional data looks like a float array ("
                f"{float_dtype}). "
                "Make sure it is properly symbolized or discretized "
                "for the conditional mutual information estimation."
            )


class DiscreteTEMixin:
    """
    Mixin class for discrete transfer entropy calculations.

    Provides functionality to validate input data types for transfer entropy
    estimation processes. Ensures that source, destination, and conditional
    datasets are properly symbolized or discretized to prevent invalid results
    from using continuous floating-point data.

    Attributes
    ----------
    source : array-like
        The source data array utilized in transfer entropy calculations.
    dest : array-like
        The destination data array utilized in transfer entropy calculations.
    cond : array-like, optional
        The conditional data array utilized in transfer entropy calculations
        when applicable.
    """

    def _check_data_te(self):
        """Check the input data for discrete transfer entropy calculations.

        Checks the data types of the source, destination, and conditional data
        attributes involved in the transfer entropy estimation process.
        Issues warnings if any of these datasets are floating-point,
        as they may need proper symbolization or discretization in order to ensure the
        validity of the calculations.

        Notes
        -----
        Transfer entropy estimation requires input data to be symbolized or discretized,
        as raw continuous floating-point arrays may lead to incorrect results.
        This method specifically warns users when it detects floating-point arrays for
        critical data inputs (source, destination, or conditional data).

        Attributes
        ----------
        source : array-like
            The source data array whose data type is validated in this method.
        dest : array-like
            The destination data array whose data type is validated in this method.
        cond : array-like, optional
            The conditional data array whose data type is validated in this method if
            present.

        Warnings
        --------
        Issues a warning when the data type of `source` or `dest` is floating-point.
        If the conditional data array (`cond`) exists and its data type is
        floating-point, a separate warning will be issued.
        """
        if self.source.dtype.kind == "f" or self.dest.dtype.kind == "f":
            logger.warning(
                "The data looks like a float array ("
                f"source: {self.source.dtype}, dest: {self.dest.dtype}). "
                "Make sure the data is properly symbolized or discretized "
                "for the transfer entropy estimation."
            )

        getter = getattr(self, "_conditional_float_dtype", None)
        float_dtype = getter() if getter is not None else None
        if float_dtype is not None:
            logger.warning(
                "The conditional data looks like a float array ("
                f"{float_dtype}). "
                "Make sure the data is properly symbolized or discretized "
                "for the conditional transfer entropy estimation."
            )


class EffectiveValueMixin(StatisticalTestingMixin):
    """Mixin for effective value calculation.

    To be used as a mixin class with :class:`TransferEntropyEstimator` derived classes.
    Inherit before the main class.

    Attributes
    ----------
    res_effective : float | None
        The effective transfer entropy.

    Notes
    -----
    The effective value is the difference between the original
    value and the value calculated for the permuted data.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the estimator with the effective value."""
        self.res_effective = None
        super().__init__(*args, **kwargs)

    def effective_val(self, method: str = None, block_len: int = None):
        """Return the effective value.

        Calculates the effective value if not already done,
        otherwise returns the stored value.

        Parameters
        ----------
        method : str, optional
            Resampling method, see :meth:`statistical_test`.
        block_len : int, optional
            Block length, required for ``method="block_bootstrap"``. Passed per
            call. It is not stored in :class:`~infomeasure.utils.config.Config`.
            For transfer and conditional transfer entropy, blocks are counted in
            rows of the embedded source history. Values greater than or equal to
            the number of rows yield the identity (a degenerate null with
            ``p_value=0.0`` and ``t_score=nan`` in ``statistical_test``).

        Returns
        -------
        effective : float
            The effective value.
        """
        with backend("python"):
            _, _, test_values = self._statistical_test(
                n_tests=1, method=method, block_len=block_len
            )
            return self._python_observed_value() - test_values[0]


class WorkersMixin:
    """Mixin that adds an attribute for the numbers of workers to use.

    Attributes
    ----------
        n_workers : int
            Resolved number of workers to use. Default is 1.
            -1: Use as many workers as CPU cores available.
        _requested_workers : int
            Original ``workers`` value as requested by the caller before
            resolving ``-1`` to the CPU count. Used by binding adapters to
            distinguish omitted/default, explicit counts, and all-CPU requests.
    """

    def __init__(self, *args, workers=1, **kwargs):
        self._requested_workers = workers
        if workers == -1:
            from multiprocessing import cpu_count

            workers = cpu_count()
        super().__init__(*args, **kwargs)
        self.n_workers = workers
