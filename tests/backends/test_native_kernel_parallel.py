"""Large-N native kernel parallel worker parity tests."""

import warnings

import pytest
from numpy import roll
from numpy.random import default_rng
from numpy.testing import assert_allclose

import infomeasure as im

# Core PARALLEL_DENSITY_MIN_QUERIES is 512. TE/CTE embed N - 1 rows for unit
# histories/step, so N=600 exercises the query-parallel branch for all kernel
# measures.
LARGE_N = 600
RNG = default_rng(20261228)
DATA_X = RNG.normal(size=LARGE_N)
DATA_Y = 0.6 * roll(DATA_X, 1) + RNG.normal(scale=0.7, size=LARGE_N)
DATA_Z = 0.4 * DATA_Y + RNG.normal(scale=0.8, size=LARGE_N)
MEASURES = ("entropy", "cross_entropy", "mi", "cmi", "te", "cte")
KERNELS = ("box", "gaussian")
WORKERS = (1, 2, 3, -1)


def _inputs(measure):
    if measure == "entropy":
        return (DATA_X,), None
    if measure in ("cross_entropy", "mi", "te"):
        return (DATA_X, DATA_Y), None
    return (DATA_X, DATA_Y), DATA_Z


def _native_large_estimate(measure, kernel, workers):
    data, cond = _inputs(measure)
    extra = {"cond": cond} if cond is not None else {}
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel=kernel,
            base=2,
            workers=workers,
            **extra,
        )
        if measure == "cross_entropy":
            global_value = estimator.global_val()
            local_values = None
        else:
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert estimator._requested_workers == workers
    return global_value, local_values


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("kernel", KERNELS)
def test_native_kernel_large_n_worker_modes_parallel_parity(
    require_native, prep_guard, measure, kernel
):
    guard = prep_guard()
    expected_global, expected_local = _native_large_estimate(measure, kernel, 1)
    # workers=2/3 install scoped Rayon pools; workers=-1 uses the global pool.
    for workers in WORKERS[1:]:
        global_value, local_values = _native_large_estimate(measure, kernel, workers)
        assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
        if expected_local is not None:
            assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []
