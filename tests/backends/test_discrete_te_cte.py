"""Tests for native discrete transfer and conditional transfer entropy adapters."""

from io import UnsupportedOperation
import logging
from math import isnan
import sys
from types import SimpleNamespace
import warnings

import numpy as np
from numpy import (
    arange,
    array,
    bool_,
    complex128,
    dtype as np_dtype,
    errstate,
    e as np_e,
    float64,
    full,
    int8,
    int16,
    int32,
    int64,
    isnan as np_isnan,
    nan,
    ndarray,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.testing import assert_allclose
import pytest

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import discrete_te_cte as te_adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    NativeGroup,
    discrete_variable_descriptor,
)
from infomeasure.estimators.mixins import StatisticalTestingMixin
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

ESTIMATORS = [
    ("discrete", {}),
    ("miller_madow", {}),
    ("shrink", {}),
    ("grassberger", {}),
    ("zhang", {}),
    ("chao_shen", {}),
    ("bonachela", {}),
    ("chao_wang_jost", {}),
    ("ansb", {}),
    ("bayes", {"alpha": "jeffrey"}),
]
LOCAL_ESTIMATORS = frozenset(
    {"discrete", "miller_madow", "shrink", "grassberger", "zhang"}
)
CAPABILITY_APPROACH = {"discrete": "mle"}
LOCAL_APPROACHES = [
    (approach, kwargs)
    for approach, kwargs in ESTIMATORS
    if approach in LOCAL_ESTIMATORS
]
GLOBAL_ONLY_APPROACHES = [
    (approach, kwargs)
    for approach, kwargs in ESTIMATORS
    if approach not in LOCAL_ESTIMATORS
]
MEASURES = ("te", "cte")
FOREIGN_INT32 = np_dtype(">i4" if sys.byteorder == "little" else "<i4")


def _data(n=72, seed=123):
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 4, n)
    dest = np.zeros(n, dtype=int)
    for i in range(1, n):
        dest[i] = (source[i - 1] + rng.integers(0, 2) + rng.integers(0, 2)) % 4
    cond = rng.integers(0, 3, n)
    return source, dest, cond


def _extra(measure, cond):
    return {"cond": cond} if measure == "cte" else {}


def _positive_error_message(measure):
    if measure == "te":
        return "src_hist_len, dest_hist_len, and step_size must be positive integers."
    return (
        "src_hist_len, dest_hist_len, cond_hist_len, and step_size "
        "must be positive integers."
    )


def _history_error_message(measure):
    if measure == "te":
        return (
            "The history demanded by the source and destination data "
            "is greater than the length of the data and results in empty arrays."
        )
    return (
        "The history demanded by the source, destination, and condition data "
        "is greater than the length of the data and results in empty arrays."
    )


def _unwrap_metadata_result(result):
    return result[0] if isinstance(result, tuple) else result


def _noncontiguous_arrays(measure, bad_side):
    source, dest, cond = _data(n=32)
    if bad_side == "source":
        source = NON_CONTIGUOUS_2D
    elif bad_side == "destination":
        dest = NON_CONTIGUOUS_2D
    else:
        cond = NON_CONTIGUOUS_2D
    return source, dest, cond


def _mixed_multidim_arrays(field):
    rng = np.random.default_rng(9)
    source = rng.integers(0, 3, 32)
    dest = rng.integers(0, 3, 32)
    cond = rng.integers(0, 2, 32)
    if field == "source":
        source = rng.integers(0, 3, (32, 2))
    else:
        dest = rng.integers(0, 3, (32, 2))
    return source, dest, cond


def _arrays(measure, n=72, seed=123):
    source, dest, cond = _data(n=n, seed=seed)
    if measure == "cte":
        return source, dest, cond
    return source, dest


def _split_measure_arrays(measure, arrays, cond):
    if measure == "cte" and cond is None and len(arrays) == 3:
        return arrays[:2], arrays[2]
    return arrays, cond


def _reference(measure, approach, arrays, *, base=2, cond=None, local=False, **kwargs):
    arrays, cond = _split_measure_arrays(measure, arrays, cond)
    extra = dict(kwargs)
    if cond is not None:
        extra["cond"] = cond
    with im.backend("python"), warnings.catch_warnings(), errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays, measure=measure, approach=approach, base=base, **extra
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _native_estimator(measure, approach, arrays, *, base=2, cond=None, **kwargs):
    arrays, cond = _split_measure_arrays(measure, arrays, cond)
    extra = dict(kwargs)
    if cond is not None:
        extra["cond"] = cond
    return im.estimator(*arrays, measure=measure, approach=approach, base=base, **extra)


def _exercise_native_flow(
    measure, approach, arrays, flow, *, base=2, cond=None, **kwargs
):
    if measure == "cte" and cond is None and len(arrays) == 3:
        arrays, cond = arrays[:2], arrays[2]
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure, approach, arrays, base=base, cond=cond, **kwargs
        )
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
    raise ValueError(f"Unknown flow: {flow!r}")


def _warning_messages(caplog, needle=None):
    messages = [record.getMessage() for record in caplog.records]
    if needle is None:
        return messages
    return [message for message in messages if needle in message]


def _outcome(callback):
    try:
        with errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return ("value", callback())
    except Exception as exc:  # pragma: no cover - asserted via helpers
        return ("error", type(exc), str(exc))


def _assert_outcomes_equal(actual, expected):
    assert actual[0] == expected[0]
    if expected[0] == "error":
        assert actual[1] is expected[1]
        assert actual[2] == expected[2]
    else:
        assert_allclose(actual[1], expected[1], equal_nan=True)


def _descriptor_wire(values):
    group = discrete_variable_descriptor(values)
    assert isinstance(group, NativeGroup), group
    return group.wire


def _capacity_approach(approach):
    return CAPABILITY_APPROACH.get(approach, approach)


def _auto_backend_used_for_outcome(measure, arrays, py_outcome, base, extra):
    """Check backend selection only when the Python reference yields a value."""
    if py_outcome[0] != "value":
        return None
    return _auto_backend(measure, arrays, base=base, **extra)


def _assert_invalid_base_fallback(measure, arrays, py, base, extra):
    _assert_outcomes_equal(
        _outcome(
            lambda: _measure_with_backend(
                "auto", measure, "discrete", arrays, base=base, extra=extra
            )
        ),
        py,
    )
    backend_used = _auto_backend_used_for_outcome(measure, arrays, py, base, extra)
    assert backend_used in (None, "python")


def _joint_condition(cond, kind):
    if kind == "2d":
        return np.stack([cond, cond % 2], axis=1)
    return np.stack([cond, cond % 2], axis=1).tolist()


def _resampling_attr(measure):
    return "permute_src" if measure == "te" else "resample_src"


def _configure_resampling(estimator, measure, rng):
    setattr(estimator, _resampling_attr(measure), rng)


def _ansb_problem_messages(caplog):
    return [
        message
        for message in _warning_messages(caplog)
        if message.startswith(
            ("Data is not sufficiently undersampled", "No coincidences")
        )
    ]


def _cwj_data(case):
    if case == "constant":
        return (np.ones(24, dtype=int), np.ones(24, dtype=int), np.ones(24, dtype=int))
    return _data(n=30)


def _malformed_metadata_native(return_value):
    class BadNative(FakeLazyNative):
        CAPABILITIES = (
            "te.discrete.ansb.global",
            "te.discrete.chao_wang_jost.global",
            "cte.discrete.ansb.global",
            "cte.discrete.chao_wang_jost.global",
        )

        def te_discrete_ansb_global(self, *args):
            return return_value

        def te_discrete_chao_wang_jost_global(self, *args):
            return return_value

        def cte_discrete_ansb_global(self, *args):
            return return_value

        def cte_discrete_chao_wang_jost_global(self, *args):
            return return_value

    return BadNative()


def _request_value(estimator, request_kind):
    if request_kind == "global":
        return estimator.global_val()
    return estimator.local_vals()


def _all_backend_outcomes(measure, approach, alpha, arrays, extra):
    outcomes = []
    for backend_name in ("python", "auto", "rust"):
        with im.backend(backend_name):
            outcomes.append(
                _outcome(
                    lambda: im.estimator(
                        *arrays[:2],
                        measure=measure,
                        approach=approach,
                        alpha=alpha,
                        base=2,
                        **extra,
                    ).global_val()
                )
            )
    return outcomes


@pytest.mark.parametrize("measure,family", (("te", "te"), ("cte", "cte")))
@pytest.mark.parametrize("public,kwargs", ESTIMATORS)
def test_capabilities_registered_and_old_abi_removed(
    require_native, measure, family, public, kwargs
):
    capabilities = set(require_native.CAPABILITIES)
    approach = _capacity_approach(public)
    expected_local = public in LOCAL_ESTIMATORS
    assert f"{family}.discrete.{approach}.global" in capabilities
    assert (f"{family}.discrete.{approach}.local" in capabilities) is expected_local
    assert f"{family}.discrete.{approach}" not in capabilities
    assert not hasattr(require_native, f"discrete_{measure}_{approach}")
    assert callable(getattr(require_native, f"{measure}_discrete_{approach}_global"))
    local_method = getattr(require_native, f"{measure}_discrete_{approach}_local", None)
    assert (local_method is not None) is expected_local
    assert not expected_local or callable(local_method)
    assert "te.discrete.nsb.global" not in capabilities
    assert "cte.discrete.nsb.global" not in capabilities


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach,kwargs", ESTIMATORS)
@pytest.mark.parametrize("base", [2, "e", 10])
def test_global_operations_match_python(
    require_native, measure, approach, kwargs, base
):
    arrays = _arrays(measure)
    python_global = _reference(measure, approach, arrays, base=base, **kwargs)
    estimator, global_value, _ = _exercise_native_flow(
        measure, approach, arrays, "global", base=base, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(global_value, python_global, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach,kwargs", LOCAL_APPROACHES)
@pytest.mark.parametrize("flow", ["local", "local_first", "global_then_local"])
def test_local_flows_match_python(require_native, measure, approach, kwargs, flow):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    python_global, python_local = _reference(
        measure, approach, arrays[:2], cond=cond, local=True, **kwargs
    )
    estimator, global_value, local_values = _exercise_native_flow(
        measure, approach, arrays, flow, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert isinstance(local_values, ndarray)
    assert local_values.dtype == float64
    assert local_values.shape == (len(arrays[0]) - 1,)
    assert_allclose(local_values, python_local, rtol=1e-9, atol=1e-12)
    assert_allclose(global_value, python_global, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach,kwargs", LOCAL_APPROACHES)
def test_local_first_derives_global_from_locals(
    require_native, measure, approach, kwargs
):
    arrays = _arrays(measure)
    estimator, global_value, local_values = _exercise_native_flow(
        measure, approach, arrays, "local_first", **kwargs
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is local_values
    assert_allclose(global_value, float(local_values.mean()), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach,kwargs", GLOBAL_ONLY_APPROACHES)
def test_global_only_approaches_raise_for_local_values(
    require_native, measure, approach, kwargs
):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    estimator, global_value, _ = _exercise_native_flow(
        measure, approach, arrays, "global", **kwargs
    )
    assert estimator.backend_used == "rust"
    assert not np_isnan(global_value)
    with pytest.raises(UnsupportedOperation):
        estimator.local_vals()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach,kwargs", LOCAL_APPROACHES)
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"src_hist_len": 2, "dest_hist_len": 1, "cond_hist_len": 2},
        {"src_hist_len": 2, "dest_hist_len": 3, "cond_hist_len": 2},
        {
            "src_hist_len": 2,
            "dest_hist_len": 2,
            "cond_hist_len": 2,
            "step_size": 2,
        },
        {
            "src_hist_len": 3,
            "dest_hist_len": 1,
            "cond_hist_len": 2,
            "step_size": 3,
        },
    ],
)
def test_local_lengths_and_histories_match_python(
    require_native, measure, approach, kwargs, settings
):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    python_global, python_local = _reference(
        measure, approach, arrays[:2], cond=cond, local=True, **settings, **kwargs
    )
    estimator, global_value, local_values = _exercise_native_flow(
        measure, approach, arrays, "global_then_local", **settings, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert local_values.shape == (
        _expected_local_length(len(arrays[0]), settings, measure),
    )
    assert_allclose(local_values, python_local, rtol=1e-9, atol=1e-12)
    assert_allclose(global_value, python_global, rtol=1e-9, atol=1e-12)


def _expected_local_length(n, settings, measure):
    max_hist = max(
        settings.get("src_hist_len", 1),
        settings.get("dest_hist_len", 1),
        settings.get("cond_hist_len", 1) if measure == "cte" else 1,
    )
    step = settings.get("step_size", 1)
    return (n - max_hist * step + step - 1) // step


@pytest.mark.parametrize("approach", ["discrete", "miller_madow", "shrink"])
@pytest.mark.parametrize("prop_time", [-2, -1, 0, 1, 2])
def test_te_prop_time_and_offset(require_native, approach, prop_time):
    arrays = _arrays("te")
    expected = _reference("te", approach, arrays, prop_time=prop_time)
    estimator, value, _ = _exercise_native_flow(
        "te", approach, arrays, "global", prop_time=prop_time
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)
    offset_estimator, offset_value, _ = _exercise_native_flow(
        "te", approach, arrays, "global", offset=prop_time
    )
    assert offset_estimator.backend_used == "rust"
    assert_allclose(offset_value, expected)


@pytest.mark.parametrize("params", [{"prop_time": 1}, {"offset": 1}])
def test_cte_rejects_prop_time_and_offset_before_native(require_native, params):
    source, dest, cond = _data(n=24)
    with im.backend("rust"), pytest.raises(ValueError, match="not compatible"):
        im.estimator(
            source, dest, measure="cte", approach="discrete", cond=cond, **params
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "base", [np.int64(2), np.int32(10), np.float64(2.5), np.float32(2.5)]
)
def test_numpy_scalar_bases_use_native(require_native, measure, base):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    expected = _reference(measure, "discrete", arrays[:2], cond=cond, base=base)
    estimator, value, _ = _exercise_native_flow(
        measure, "discrete", arrays, "global", base=base
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("base", [0, 1])
def test_edge_base_auto_falls_back_and_rust_rejects(measure, base):
    arrays = _arrays(measure, n=24)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    py = _outcome(
        lambda: im.estimator(
            *arrays[:2], measure=measure, approach="discrete", base=base, **extra
        ).global_val()
    )
    auto = _outcome(
        lambda: _measure_with_backend(
            "auto", measure, "discrete", arrays, base=base, extra=extra
        )
    )
    _assert_outcomes_equal(auto, py)
    assert _auto_backend(measure, arrays, base=base, **extra) == "python"
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="logarithmic bases"),
    ):
        im.estimator(
            *arrays[:2], measure=measure, approach="discrete", base=base, **extra
        ).global_val()


def _measure_with_backend(backend_name, measure, approach, arrays, *, base, extra=None):
    extra = extra or {}
    with im.backend(backend_name):
        return im.estimator(
            *arrays[:2], measure=measure, approach=approach, base=base, **extra
        ).global_val()


def _auto_backend(measure, arrays, *, base, **extra):
    with warnings.catch_warnings(), errstate(all="ignore"), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays[:2], measure=measure, approach="discrete", base=base, **extra
        )
        estimator.global_val()
    return estimator.backend_used


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "base",
    [
        float("inf"),
        float("nan"),
        np.inf,
        np.nan,
        "bad",
        None,
        2 + 0j,
        True,
        10**400,
        -2,
    ],
)
def test_invalid_bases_fall_back_and_are_rejected_in_rust(
    require_native, measure, base
):
    arrays = _arrays(measure, n=24)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    py = _outcome(
        lambda: im.estimator(
            *arrays[:2], measure=measure, approach="discrete", base=base, **extra
        ).global_val()
    )
    _assert_invalid_base_fallback(measure, arrays, py, base, extra)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="logarithmic bases"),
    ):
        im.estimator(
            *arrays[:2], measure=measure, approach="discrete", base=base, **extra
        ).global_val()


@pytest.mark.parametrize("measure", ["cte"])
@pytest.mark.parametrize("approach,kwargs", ESTIMATORS)
@pytest.mark.parametrize("condition_kind", ["2d", "list"])
def test_joint_2d_and_list_conditions_match_python(
    require_native, measure, approach, kwargs, condition_kind
):
    source, dest, cond = _data()
    condition = _joint_condition(cond, condition_kind)
    expected = _reference("cte", approach, (source, dest), cond=condition, **kwargs)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            "cte", approach, (source, dest), cond=condition, **kwargs
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "cond",
    [
        (
            array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int64),
            array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64),
        ),
        (
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 1, 1, 0, 0, 1, 1],
        ),
    ],
    ids=["tuple-arrays", "tuple-lists"],
)
def test_cte_mle_tuple_conditions_match_python(require_native, cond):
    source = array([0, 1, 0, 1, 0, 1, 0, 1], dtype=int64)
    dest = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
    expected = _reference("cte", "discrete", (source, dest), cond=cond, base=2)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            "cte", "discrete", (source, dest), cond=cond, base=2
        )
        assert estimator._cond_cache is None
        value = estimator.global_val()
        assert estimator._cond_cache is None
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize(
    "approach,kwargs",
    [(approach, kwargs) for approach, kwargs in ESTIMATORS if approach != "discrete"],
)
@pytest.mark.parametrize("backend_name", ["auto", "rust"])
def test_cte_tuple_condition_non_discrete_preserves_python_error(
    require_native, approach, kwargs, backend_name
):
    source = array([0, 1, 0, 1, 0, 1, 0, 1], dtype=int64)
    dest = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
    cond = (
        array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int64),
        array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64),
    )
    py = _outcome(
        lambda: im.estimator(
            source, dest, measure="cte", approach=approach, cond=cond, **kwargs
        ).global_val()
    )
    outcome = _outcome(
        lambda: _with_backend_value(
            backend_name,
            lambda: im.estimator(
                source,
                dest,
                measure="cte",
                approach=approach,
                cond=cond,
                base=2,
                **kwargs,
            ).global_val(),
        )
    )
    assert py[0] == "error"
    assert outcome[0] == "error"
    assert outcome[1] is py[1]
    assert outcome[2] == py[2]


def _with_backend_value(backend_name, callback):
    with im.backend(backend_name):
        return callback()


@pytest.mark.parametrize("approach,kwargs", ESTIMATORS)
def test_cte_list_of_lists_condition_native_parity(require_native, approach, kwargs):
    source = array([0, 1, 0, 1, 0, 1, 0, 1], dtype=int64)
    dest = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
    cond = [
        [0, 0],
        [0, 0],
        [1, 1],
        [1, 1],
        [0, 0],
        [0, 0],
        [1, 1],
        [1, 1],
    ]
    expected = _reference("cte", approach, (source, dest), cond=cond, base=2, **kwargs)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            "cte", approach, (source, dest), cond=cond, base=2, **kwargs
        )
        assert_allclose(estimator.global_val(), expected)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach", ["discrete", "miller_madow"])
def test_strided_and_mixed_dtype_inputs_match_python(require_native, measure, approach):
    source_storage = array([1, 99, 2, 99, 1, 99, 3, 99, 2, 99, 1, 99], dtype=int32)
    dest_storage = array([0, 5, 1, 5, 0, 5, 1, 5, 1, 5, 0, 5], dtype=int64)
    cond_storage = array([0, 9, 0, 9, 1, 9, 1, 9, 0, 9, 1, 9], dtype=int16)
    source = source_storage[::2]
    dest = dest_storage[::2]
    cond = cond_storage[::2]
    arrays = (source, dest, cond) if measure == "cte" else (source, dest)
    kwargs = _extra(measure, cond)
    python_global, python_local = _reference(
        measure,
        approach,
        (source, dest),
        cond=cond if measure == "cte" else None,
        local=True,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(measure, approach, (source, dest), **kwargs)
        assert_allclose(estimator.global_val(), python_global)
        assert_allclose(estimator.local_vals(), python_local)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "values",
    [
        array([-128, -1, 0, 127, -1, 0, 127, -128], dtype=int8),
        array([-32768, -1, 0, 32767, 0, -1, 7, 7], dtype=int16),
        array([-(2**31), -1, 0, 2**31 - 1, 0, 7, -1, 0], dtype=int32),
        array([-(2**63), -1, 0, 2**63 - 1, 0, 7, -1, 0], dtype=int64),
        array([0, 1, 255, 0, 255, 1, 7, 0], dtype=uint8),
        array([0, 1, 65535, 0, 65535, 1, 7, 0], dtype=uint16),
        array([0, 2**31, 2**32 - 1, 0, 2**31, 1, 0, 7], dtype=uint32),
        array([0, 2**63, 2**64 - 1, 0, 2**63, 1, 0, 7], dtype=uint64),
        array([True, False, True, False, True, False, True, False], dtype=bool_),
    ],
)
@pytest.mark.parametrize("approach", ["discrete", "bayes"])
def test_supported_dtypes_and_wide_labels_match_python(
    require_native, measure, values, approach
):
    dest = array([0, 1, 0, 1, 1, 0, 0, 1], dtype=int64)
    cond = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
    kwargs = {"alpha": "jeffrey"} if approach == "bayes" else {}
    extra = _extra(measure, cond)
    arrays = (values, dest, cond) if measure == "cte" else (values, dest)
    expected = _reference(
        measure,
        approach,
        (values, dest),
        **({"cond": cond} if measure == "cte" else {}),
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure, approach, (values, dest), **extra, **kwargs
        )
        assert_allclose(estimator.global_val(), expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach", ["discrete", "shrink"])
def test_multidim_c_contiguous_inputs_match_python(require_native, measure, approach):
    rng = np.random.default_rng(4)
    source = rng.integers(0, 3, (40, 2), dtype=int32)
    dest = rng.integers(0, 3, (40, 3), dtype=int64)
    cond = rng.integers(0, 2, (40, 2), dtype=uint8)
    expected = _reference(
        measure,
        approach,
        (source, dest),
        cond=cond if measure == "cte" else None,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure,
            approach,
            (source, dest),
            **_extra(measure, cond),
        )
        assert_allclose(estimator.global_val(), expected)
    assert estimator.backend_used == "rust"


UNSUPPORTED_LABELS = (
    array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0], dtype=float64),
    array([1.0, nan, 2.0, nan, 1.0, nan, 2.0, nan], dtype=float64),
    array([1 + 0j, 2 + 0j] * 4, dtype=complex128),
    array(["1", "2"] * 4),
    array([1, 2] * 4, dtype=object),
)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("bad_labels", UNSUPPORTED_LABELS)
def test_unsupported_label_dtype_policy(require_native, caplog, measure, bad_labels):
    other = array([0, 1, 0, 1, 1, 0, 0, 1], dtype=int64)
    cond = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
    python = _outcome(
        lambda: _reference(
            measure,
            "discrete",
            (bad_labels, other),
            cond=cond if measure == "cte" else None,
        )
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        errstate(all="ignore"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        auto = _outcome(
            lambda: _with_backend_value(
                "auto",
                lambda: _native_estimator(
                    measure,
                    "discrete",
                    (bad_labels, other),
                    **_extra(measure, cond),
                ).global_val(),
            )
        )
    dtype_messages = _warning_messages(caplog, "does not support label dtype")
    assert len(dtype_messages) == 1
    assert "using the Python backend instead" in dtype_messages[0]
    assert "Encode categorical labels as integers" in dtype_messages[0]
    assert "NaN" not in dtype_messages[0]
    _assert_outcomes_equal(auto, python)

    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("python"):
        _outcome(
            lambda: _reference(
                measure,
                "discrete",
                (bad_labels, other),
                cond=cond if measure == "cte" else None,
            )
        )
    assert _warning_messages(caplog, "does not support label dtype") == []

    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        _native_estimator(
            measure,
            "discrete",
            (bad_labels, other),
            **_extra(measure, cond),
        ).global_val()


@pytest.mark.parametrize("measure", ["cte"])
def test_unsupported_condition_dtype_policy(require_native, caplog, measure):
    x, y, _ = _data(n=32)
    bad_cond = array([1.0, 2.0, 1.0, 2.0] * 8, dtype=float64)
    expected = _reference("cte", "discrete", (x, y), cond=bad_cond, base=2)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = im.estimator(
            x, y, measure="cte", approach="discrete", cond=bad_cond, base=2
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    messages = _warning_messages(caplog, "does not support label dtype")
    assert len(messages) == 1
    assert "Encode categorical labels as integers" in messages[0]
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.estimator(
            x, y, measure="cte", approach="discrete", cond=bad_cond, base=2
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
def test_non_native_endianness_policy(require_native, caplog, measure):
    source = array([1, 2, 1, 2, 1, 2, 1, 2], dtype=FOREIGN_INT32)
    dest = array([0, 1, 0, 1, 1, 0, 0, 1], dtype=int64)
    cond = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
    expected = _reference(
        measure,
        "discrete",
        (source, dest),
        cond=cond if measure == "cte" else None,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = _native_estimator(
            measure, "discrete", (source, dest), **_extra(measure, cond)
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    messages = _warning_messages(caplog, "non-native byte order")
    assert len(messages) == 1
    assert "using the Python backend instead" in messages[0]
    assert "native byte order" in messages[0]
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-native byte order"),
    ):
        _native_estimator(
            measure, "discrete", (source, dest), **_extra(measure, cond)
        ).global_val()


NON_CONTIGUOUS_2D = np.tile(array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=int64), (16, 1))[
    :, ::2
]


@pytest.mark.parametrize(
    "measure,bad_side",
    [
        (measure, bad_side)
        for measure in MEASURES
        for bad_side in ("source", "destination", "condition")
        if measure == "cte" or bad_side != "condition"
    ],
)
def test_noncontiguous_multidim_layout_rejected_pre_call(
    require_native, caplog, measure, bad_side
):
    source, dest, cond = _noncontiguous_arrays(measure, bad_side)
    expected = _reference(
        measure,
        "discrete",
        (source, dest),
        cond=cond if measure == "cte" else None,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = _native_estimator(
            measure, "discrete", (source, dest), **_extra(measure, cond)
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    messages = _warning_messages(caplog, "multi-dimensional")
    assert len(messages) == 1
    assert "materialize or reshape" in messages[0]
    assert "tuple" in messages[0]
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="multi-dimensional"),
    ):
        _native_estimator(
            measure, "discrete", (source, dest), **_extra(measure, cond)
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
def test_three_dimensional_labels_rejected_pre_call(require_native, caplog, measure):
    source, dest, cond = _data(n=24)
    bad = np.array([[[0, 1]]] * 24, dtype=int64)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        _outcome(
            lambda: _native_estimator(
                measure, "discrete", (bad, dest), **_extra(measure, cond)
            ).global_val()
        )
    messages = _warning_messages(caplog, "3D arrays")
    assert len(messages) == 1
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="3D arrays"),
    ):
        _native_estimator(
            measure, "discrete", (bad, dest), **_extra(measure, cond)
        ).global_val()


@pytest.mark.parametrize(
    "measure,field",
    [
        (measure, field)
        for measure in MEASURES
        for field in (
            ("src_hist_len", "dest_hist_len", "step_size")
            if measure == "te"
            else ("src_hist_len", "dest_hist_len", "cond_hist_len", "step_size")
        )
    ],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
@pytest.mark.parametrize("backend_name", ["auto", "rust"])
def test_invalid_positive_history_or_step_errors(
    require_native, measure, field, value, backend_name
):
    source, dest, cond = _data(n=24)
    extra = _extra(measure, cond)
    message = _positive_error_message(measure)
    with im.backend(backend_name), pytest.raises(ValueError, match=message):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **{field: value},
            **extra,
        ).global_val()


@pytest.mark.parametrize(
    "measure,field",
    [
        (measure, field)
        for measure in MEASURES
        for field in (
            ("src_hist_len", "dest_hist_len", "step_size")
            if measure == "te"
            else ("src_hist_len", "dest_hist_len", "cond_hist_len", "step_size")
        )
    ],
)
def test_huge_history_or_step_falls_back_without_overflow(
    require_native, measure, field
):
    source, dest, cond = _data(n=24)
    extra = _extra(measure, cond)
    settings = {field: 2**100}
    with im.backend("auto"), pytest.raises(ValueError, match="history demanded"):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **extra,
            **settings,
        ).global_val()
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="64-bit"),
    ):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **extra,
            **settings,
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "settings",
    [
        {"src_hist_len": 1000},
        {"dest_hist_len": 1000},
        {"step_size": 1000},
        {"src_hist_len": 30, "dest_hist_len": 30},
    ],
)
@pytest.mark.parametrize("backend_name", ["python", "auto", "rust"])
def test_too_short_history_errors(require_native, measure, settings, backend_name):
    source, dest, cond = _data(n=24)
    extra = _extra(measure, cond)
    message = _history_error_message(measure)
    with im.backend(backend_name), pytest.raises(ValueError, match=message):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **extra,
            **settings,
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("backend_name", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "settings",
    [
        {"src_hist_len": 1, "dest_hist_len": 1, "step_size": 2},
        {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2},
    ],
)
def test_too_short_history_emits_step_warning_once_before_error(
    require_native, caplog, measure, backend_name, settings
):
    source = array([0, 1], dtype=int64)
    dest = array([0, 1], dtype=int64)
    cond = array([0, 1], dtype=int64)
    extra = _extra(measure, cond)
    step_warning = (
        "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
        "having ``step_size`` > 1 does not impact the TE calculation."
        if measure == "te"
        else "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` "
        "are 1, having ``step_size`` > 1 does not impact the TE calculation."
    )
    silent = settings["src_hist_len"] > 1 or settings["dest_hist_len"] > 1
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend(backend_name):
        with pytest.raises(ValueError, match=_history_error_message(measure)):
            im.estimator(
                source,
                dest,
                measure=measure,
                approach="discrete",
                base=2,
                **extra,
                **settings,
            ).global_val()
    messages = _warning_messages(caplog, step_warning)
    assert messages == ([] if silent else [step_warning])


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("backend_name", ["python", "auto", "rust"])
def test_empty_data_raises_history_error(require_native, measure, backend_name):
    empty = array([], dtype=int64)
    extra = {"cond": empty} if measure == "cte" else {}
    with im.backend(backend_name), pytest.raises(ValueError, match="history demanded"):
        im.estimator(
            empty, empty, measure=measure, approach="discrete", base=2, **extra
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("field", ["source", "destination"])
def test_mixed_multidim_inputs_match_python(require_native, measure, field):
    source, dest, cond = _mixed_multidim_arrays(field)
    expected = _reference(
        measure,
        "discrete",
        (source, dest),
        cond=cond if measure == "cte" else None,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure, "discrete", (source, dest), **_extra(measure, cond)
        )
        assert_allclose(estimator.global_val(), expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", MEASURES)
def test_step_size_warning_and_invalid_window_errors(require_native, caplog, measure):
    source, dest, cond = _data(n=32)
    extra = _extra(measure, cond)
    warning = (
        "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
        "having ``step_size`` > 1 does not impact the TE calculation."
        if measure == "te"
        else "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` "
        "are 1, having ``step_size`` > 1 does not impact the TE calculation."
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        estimator = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            step_size=2,
            base=2,
            **extra,
        )
        estimator.global_val()
    assert warning in caplog.text
    caplog.clear()
    with (
        im.backend("rust"),
        pytest.raises(
            ValueError,
            match="src_hist_len, dest_hist_len, and step_size must be positive integers."
            if measure == "te"
            else "src_hist_len, dest_hist_len, cond_hist_len, and step_size "
            "must be positive integers.",
        ),
    ):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **extra,
            **({"src_hist_len": 0} if measure == "te" else {"cond_hist_len": 2.5}),
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.5},
        {"alpha": "laplace"},
        {"alpha": "sch-grass"},
        {"alpha": "min-max"},
        {"alpha": 1.0, "K": 7},
    ],
)
def test_bayes_parameter_coverage(require_native, measure, kwargs):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    expected = _reference(measure, "bayes", arrays[:2], cond=cond, **kwargs)
    estimator, value, _ = _exercise_native_flow(
        measure, "bayes", arrays, "global", **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("alpha", ["bad", "MIN-MAX"])
@pytest.mark.parametrize("backend_name", ["python", "auto", "rust"])
def test_bayes_invalid_alpha_matches_python_error(
    require_native, measure, alpha, backend_name
):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    outcomes = _all_backend_outcomes(measure, "bayes", alpha, arrays, extra)
    with im.backend(backend_name):
        outcome = _outcome(
            lambda: im.estimator(
                *arrays[:2],
                measure=measure,
                approach="bayes",
                alpha=alpha,
                base=2,
                **extra,
            ).global_val()
        )
    assert outcome[0] == "error"
    assert outcome[1] is ValueError
    assert outcome[2] == outcomes[0][2]


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("alpha", [10**400, 2**63, 10**30, 10**100])
def test_bayes_overflow_alpha_preserves_python_error(require_native, measure, alpha):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    with im.backend("python"), pytest.raises(OverflowError):
        im.estimator(
            *arrays[:2], measure=measure, approach="bayes", alpha=alpha, base=2, **extra
        ).global_val()
    with im.backend("auto"), pytest.raises(OverflowError):
        im.estimator(
            *arrays[:2], measure=measure, approach="bayes", alpha=alpha, base=2, **extra
        ).global_val()
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            *arrays[:2], measure=measure, approach="bayes", alpha=alpha, base=2, **extra
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("alpha", [-1, nan, float("inf"), 1e308, 2**63 - 1])
def test_bayes_nonfinite_or_negative_alpha_falls_back(require_native, measure, alpha):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    with im.backend("python"), errstate(invalid="ignore", divide="ignore"):
        expected = im.estimator(
            *arrays[:2], measure=measure, approach="bayes", alpha=alpha, base=2, **extra
        ).global_val()
    with errstate(invalid="ignore", divide="ignore"):
        auto = _outcome(
            lambda: _with_backend_value(
                "auto",
                lambda: im.estimator(
                    *arrays[:2],
                    measure=measure,
                    approach="bayes",
                    alpha=alpha,
                    base=2,
                    **extra,
                ).global_val(),
            )
        )
        assert auto[0] == "value"
        assert_allclose(auto[1], expected, equal_nan=True)
        with im.backend("auto"):
            est = im.estimator(
                *arrays[:2],
                measure=measure,
                approach="bayes",
                alpha=alpha,
                base=2,
                **extra,
            )
            est.global_val()
        assert est.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            *arrays[:2], measure=measure, approach="bayes", alpha=alpha, base=2, **extra
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
def test_bayes_huge_k_falls_back(require_native, measure):
    arrays = _arrays(measure)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    expected = _reference(
        measure, "bayes", arrays[:2], cond=cond, alpha="jeffrey", K=10**30
    )
    with im.backend("auto"):
        estimator = im.estimator(
            *arrays[:2],
            measure=measure,
            approach="bayes",
            alpha="jeffrey",
            K=10**30,
            base=2,
            **extra,
        )
        assert_allclose(estimator.global_val(), expected)
    assert estimator.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            *arrays[:2],
            measure=measure,
            approach="bayes",
            alpha="jeffrey",
            K=10**30,
            base=2,
            **extra,
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "threshold,expected_warnings", [(0.1, 4), (10.0, 4), (1000.0, 0)]
)
def test_ansb_warnings_match_python_and_core_stderr_suppressed(
    require_native, caplog, capfd, measure, threshold, expected_warnings
):
    source = np.ones(30, dtype=int)
    dest = np.ones(30, dtype=int)
    cond = np.ones(30, dtype=int)
    extra = _extra(measure, cond)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach="ansb",
            base=2,
            undersampled=threshold,
            **extra,
        )
        py_value = py.global_val()
    py_messages = _ansb_problem_messages(caplog)

    caplog.clear()
    capfd.readouterr()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="ansb",
            base=2,
            undersampled=threshold,
            **extra,
        )
        rust_value = est.global_val()
    rust_messages = _ansb_problem_messages(caplog)
    captured = capfd.readouterr()
    assert est.backend_used == "rust"
    assert_allclose(rust_value, py_value, equal_nan=True)
    assert rust_messages == py_messages
    assert len(rust_messages) == expected_warnings
    assert "Warning: Data is not sufficiently undersampled" not in captured.err


@pytest.mark.parametrize("measure", MEASURES)
def test_ansb_no_coincidences_matches_python_without_core_stderr(
    require_native, caplog, capfd, measure
):
    source = arange(8)
    dest = arange(8)
    cond = arange(8)
    extra = _extra(measure, cond)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="ansb", base=2, **extra
        )
        py_value = py.global_val()
    py_messages = _ansb_problem_messages(caplog)
    caplog.clear()
    capfd.readouterr()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="ansb", base=2, **extra
        )
        rust_value = est.global_val()
    rust_messages = _ansb_problem_messages(caplog)
    captured = capfd.readouterr()
    assert est.backend_used == "rust"
    assert np_isnan(py_value) and np_isnan(rust_value)
    assert rust_messages == py_messages
    assert (
        rust_messages.count("No coincidences in data - ANSB estimator is undefined")
        == 4
    )
    assert "Warning: No coincidences in data" not in captured.err


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("data_case", ["constant", "random"])
def test_chao_wang_jost_warnings_match_python_per_space(
    require_native, caplog, measure, data_case
):
    source, dest, cond = _cwj_data(data_case)
    extra = _extra(measure, cond)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **extra,
        )
        py_value = py.global_val()
        py_messages = _warning_messages(caplog, "singletons and doubletons")
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **extra,
        )
        rust_value = est.global_val()
        rust_messages = _warning_messages(caplog, "singletons and doubletons")
    assert est.backend_used == "rust"
    assert_allclose(rust_value, py_value)
    assert rust_messages == py_messages


@pytest.mark.parametrize("measure", MEASURES)
def test_chao_wang_jost_constant_data_warns_for_all_four_spaces(
    require_native, caplog, measure
):
    source = np.ones(24, dtype=int)
    dest = np.ones(24, dtype=int)
    cond = np.ones(24, dtype=int)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **_extra(measure, cond),
        )
        est.global_val()
    messages = _warning_messages(caplog, "singletons and doubletons")
    assert est.backend_used == "rust"
    assert len(messages) == 4
    assert all(
        message == "There are no singletons and doubletons in the data, "
        "the corrections becomes negible."
        for message in messages
    )


@pytest.mark.parametrize("measure", MEASURES)
def test_resampling_orchestration_stays_python(require_native, measure):
    source, dest, cond = _data()
    extra = _extra(measure, cond)
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        _configure_resampling(auto, measure, np.random.default_rng(7))
        auto_value = auto.global_val()
    assert auto.backend_used == "python"
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        _configure_resampling(py, measure, np.random.default_rng(7))
        py_value = py.global_val()
    assert_allclose(auto_value, py_value)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="orchestrate"),
    ):
        strict = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        strict.permute_src = True
        strict.global_val()


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("approach", ["discrete", "shrink"])
def test_statistical_test_and_effective_value_match_python(
    require_native, measure, approach
):
    source, dest, cond = _data(n=56)
    extra = _extra(measure, cond)
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach=approach, base=2, seed=8, **extra
        )
        py_result = py.statistical_test(method="permutation_test", n_tests=5)
        py_effective = py.effective_val(method="bootstrap")
    with im.backend("rust"):
        native = im.estimator(
            source, dest, measure=measure, approach=approach, base=2, seed=8, **extra
        )
        result = native.statistical_test(method="permutation_test", n_tests=5)
        effective = native.effective_val(method="bootstrap")
    assert native.backend_used is None
    assert_allclose(result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(result.test_values, py_result.test_values, atol=1e-12)
    assert_allclose(result.p_value, py_result.p_value)
    assert_allclose(effective, py_effective, atol=1e-12)


@pytest.mark.parametrize("backend_name", ["auto", "rust"])
@pytest.mark.parametrize("approach", ["discrete", "shrink"])
@pytest.mark.parametrize("measure", MEASURES)
def test_statistical_test_preserves_precomputed_rust_cache(
    require_native, backend_name, approach, measure
):
    source, dest, cond = _data(n=56)
    extra = _extra(measure, cond)
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach=approach, base=2, seed=8, **extra
        )
        py_result = py.statistical_test(method="permutation_test", n_tests=5)
        py_effective = py.effective_val(method="bootstrap")
    with im.backend(backend_name):
        native = im.estimator(
            source, dest, measure=measure, approach=approach, base=2, seed=8, **extra
        )
        cached_global = native.global_val()
        cached_local = np.array(native.local_vals(), copy=True)
        assert native.backend_used == "rust"
        result = native.statistical_test(method="permutation_test", n_tests=5)
        assert native.res_global == cached_global
        assert np.array_equal(native.res_local, cached_local)
        assert native.backend_used == "rust"
        effective = native.effective_val(method="bootstrap")
        assert native.res_global == cached_global
        assert np.array_equal(native.res_local, cached_local)
        assert native.backend_used == "rust"
    assert_allclose(result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(result.test_values, py_result.test_values, atol=1e-12)
    assert_allclose(result.p_value, py_result.p_value)
    assert_allclose(effective, py_effective, atol=1e-12)


@pytest.mark.parametrize("measure", MEASURES)
def test_statistical_test_works_under_explicit_rust(require_native, measure):
    source, dest, cond = _data(n=40)
    extra = _extra(measure, cond)
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, seed=8, **extra
        )
        py_result = py.statistical_test(method="permutation_test", n_tests=5)
        py_effective = py.effective_val(method="bootstrap")
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, seed=8, **extra
        )
        result = est.statistical_test(method="permutation_test", n_tests=5)
        effective = est.effective_val(method="bootstrap")
        assert est.backend_used is None
        assert est.res_global is None
        native_value = est.global_val()
        assert est.backend_used == "rust"
    assert_allclose(result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(result.test_values, py_result.test_values, atol=1e-12)
    assert_allclose(result.p_value, py_result.p_value)
    assert_allclose(effective, py_effective, atol=1e-12)
    assert_allclose(native_value, py_result.observed_value, rtol=1e-9, atol=1e-9)


def test_statistical_test_nested_estimators_stay_python(monkeypatch, require_native):
    source, dest, _ = _data(n=40)
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure="te", approach="shrink", base=2, seed=8
        )
        cached_global = est.global_val()
        cached_local = np.array(est.local_vals(), copy=True)
        assert est.backend_used == "rust"

        def fail_native():
            raise AssertionError("native backend used during statistical test")

        monkeypatch.setattr(common, "load_native", fail_native)
        result = est.statistical_test(method="permutation_test", n_tests=5)
        effective = est.effective_val(method="bootstrap")
        assert est.res_global == cached_global
        assert np.array_equal(est.res_local, cached_local)
        assert est.backend_used == "rust"
    assert 0 <= result.p_value <= 1
    assert np.isfinite(effective)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("method", ["permutation_test", "bootstrap"])
@pytest.mark.parametrize("n_tests", [0, -2, 1.5, False, True, np.int64(0)])
def test_statistical_test_invalid_n_tests_rejected(
    require_native, measure, method, n_tests
):
    source, dest, cond = _data(n=24)
    with im.backend("python"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **_extra(measure, cond),
        )
        with pytest.raises(ValueError, match="Number of tests must be a positive"):
            est.statistical_test(method=method, n_tests=n_tests)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("n_tests", [0, -2, 1.5, False])
def test_statistical_test_invalid_n_tests_preserves_rust_cache(
    require_native, measure, n_tests
):
    source, dest, cond = _data(n=24)
    with im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **_extra(measure, cond),
        )
        cached_global = est.global_val()
        cached_local = np.array(est.res_local, copy=True)
        with pytest.raises(ValueError, match="Number of tests must be a positive"):
            est.statistical_test(method="permutation_test", n_tests=n_tests)
        assert est.res_global == cached_global
        assert np.array_equal(est.res_local, cached_local)
        assert est.backend_used == "rust"


@pytest.mark.parametrize(
    "observed_value,test_values,match",
    [
        ("bad", [0.1, 0.2], "Observed value must be numeric"),
        (0.5, 1.0, "Test values must be array-like"),
        (0.5, [1.0], "Not enough test values for statistical test"),
    ],
)
def test_statistical_test_result_validation(observed_value, test_values, match):
    with pytest.raises(ValueError, match=match):
        StatisticalTestingMixin._statistical_test_result(
            observed_value,
            test_values,
            n_tests=2,
            method="permutation_test",
        )


def test_statistical_testing_mixin_rejects_unsupported_class():
    class UnsupportedEstimator(StatisticalTestingMixin):
        pass

    with pytest.raises(
        NotImplementedError,
        match="Statistical test is not implemented for the estimator",
    ):
        UnsupportedEstimator()


@pytest.mark.parametrize("measure", MEASURES)
def test_missing_native_extension_falls_back_and_errors(
    require_native, monkeypatch, measure
):
    source, dest, cond = _data(n=24)
    extra = _extra(measure, cond)
    expected = _reference(
        measure, "discrete", (source, dest), cond=cond if measure == "cte" else None
    )
    monkeypatch.setattr(common, "load_native", lambda: None)
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        ).global_val()


@pytest.mark.parametrize("measure", MEASURES)
def test_missing_native_capability_falls_back_and_is_rejected(
    require_native, monkeypatch, measure
):
    source, dest, cond = _data(n=24)
    extra = _extra(measure, cond)
    expected = _reference(
        measure, "discrete", (source, dest), cond=cond if measure == "cte" else None
    )
    monkeypatch.setattr(common, "native_capabilities", lambda native: frozenset())
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        ).global_val()


@pytest.mark.parametrize("public,kwargs", ESTIMATORS)
def test_direct_descriptor_abi_global(require_native, public, kwargs):
    source, dest, cond = _data(n=24)
    source_wire = _descriptor_wire(source)
    dest_wire = _descriptor_wire(dest)
    cond_wire = _descriptor_wire(cond)
    approach = _capacity_approach(public)
    extra = ("jeffrey", 0.0, None) if approach == "bayes" else ()
    expected_te = _reference("te", public, (source, dest), base=np_e, **kwargs)
    method = getattr(require_native, f"te_discrete_{approach}_global")
    direct = _unwrap_metadata_result(method(source_wire, dest_wire, 1, 1, 1, *extra))
    assert_allclose(direct, expected_te, rtol=1e-9, atol=1e-12)
    expected_cte = _reference(
        "cte", public, (source, dest), cond=cond, base=np_e, **kwargs
    )
    cte_method = getattr(require_native, f"cte_discrete_{approach}_global")
    direct_cte = _unwrap_metadata_result(
        cte_method(source_wire, dest_wire, cond_wire, 1, 1, 1, 1, *extra)
    )
    assert_allclose(direct_cte, expected_cte, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("public,kwargs", LOCAL_APPROACHES)
def test_direct_descriptor_abi_local(require_native, public, kwargs):
    source, dest, cond = _data(n=24)
    source_wire = _descriptor_wire(source)
    dest_wire = _descriptor_wire(dest)
    cond_wire = _descriptor_wire(cond)
    approach = _capacity_approach(public)
    local_length = len(source) - 1
    expected_te, expected_te_local = _reference(
        "te", public, (source, dest), base=np_e, local=True, **kwargs
    )
    out = full(local_length, 424242.0, dtype=float64)
    local_method = getattr(require_native, f"te_discrete_{approach}_local")
    global_scaled = local_method(
        source_wire, dest_wire, 1, 1, 1, int(out.ctypes.data), 1.0
    )
    assert_allclose(out, expected_te_local, rtol=1e-9, atol=1e-12)
    assert_allclose(global_scaled, expected_te, rtol=1e-9, atol=1e-12)
    expected_cte, expected_cte_local = _reference(
        "cte", public, (source, dest), cond=cond, base=np_e, local=True, **kwargs
    )
    out_cte = full(local_length, 424242.0, dtype=float64)
    cte_local = getattr(require_native, f"cte_discrete_{approach}_local")
    cte_global = cte_local(
        source_wire,
        dest_wire,
        cond_wire,
        1,
        1,
        1,
        1,
        int(out_cte.ctypes.data),
        1.0,
    )
    assert_allclose(out_cte, expected_cte_local, rtol=1e-9, atol=1e-12)
    assert_allclose(cte_global, expected_cte, rtol=1e-9, atol=1e-12)


def test_direct_metadata_contracts_and_descriptor_validation(require_native):
    source, dest, cond = _data(n=16)
    source_wire = _descriptor_wire(source)
    dest_wire = _descriptor_wire(dest)
    cond_wire = _descriptor_wire(cond)
    te_ansb = require_native.te_discrete_ansb_global(source_wire, dest_wire, 2, 2, 1)
    assert len(te_ansb) == 2
    assert len(te_ansb[1]) == 4
    assert all(len(entry) == 4 for entry in te_ansb[1])
    te_cwj = require_native.te_discrete_chao_wang_jost_global(
        source_wire, dest_wire, 2, 2, 1
    )
    assert len(te_cwj) == 2
    assert len(te_cwj[1]) == 4
    cte_ansb = require_native.cte_discrete_ansb_global(
        source_wire, dest_wire, cond_wire, 2, 2, 2, 1
    )
    assert len(cte_ansb) == 2
    assert len(cte_ansb[1]) == 4
    cte_cwj = require_native.cte_discrete_chao_wang_jost_global(
        source_wire, dest_wire, cond_wire, 2, 2, 2, 1
    )
    assert len(cte_cwj) == 2
    assert len(cte_cwj[1]) == 4

    short_source = arange(4, dtype=int64)
    short_wire = _descriptor_wire(short_source)
    other_wire = _descriptor_wire(arange(5, dtype=int64))
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.te_discrete_mle_global(short_wire, other_wire, 1, 1, 1)
    with pytest.raises(ValueError, match="positive integers"):
        require_native.te_discrete_mle_global(short_wire, short_wire, 0, 1, 1)
    with pytest.raises(ValueError, match="history demanded"):
        require_native.te_discrete_mle_global(short_wire, short_wire, 10, 1, 1)
    out = zeros(len(short_source) - 1, dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.te_discrete_mle_local(short_wire, short_wire, 1, 1, 1, 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.te_discrete_mle_local(
            short_wire, short_wire, 1, 1, 1, int(out.ctypes.data) + 1, 1.0
        )


@pytest.mark.parametrize(
    "value,match",
    [
        (("not-a-tuple",), None),
        ((1.0,), None),
        ((1.0, [(8, 4, 2, 1)]), None),
        ((1.0, [(8, 4, 2, 1)] * 3), None),
        ((1.0, 42), None),
        ((1.0, [(1, 2, 3)] * 4), "compact"),
        ((1.0, [1] * 4), "compact"),
    ],
)
@pytest.mark.parametrize(
    "measure,approach",
    [("te", "ansb"), ("cte", "chao_wang_jost")],
)
def test_direct_metadata_malformed_contracts(
    monkeypatch, value, match, measure, approach
):
    source, dest, cond = _data(n=16)
    monkeypatch.setattr(
        common, "load_native", lambda: _malformed_metadata_native(value)
    )
    with im.backend("rust"), pytest.raises(RuntimeError, match=match):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach=approach,
            cond=cond if measure == "cte" else None,
        ).global_val()


def test_runtime_error_after_native_call_starts_does_not_fall_back(monkeypatch):
    class BrokenNative(FakeLazyNative):
        CAPABILITIES = ("te.discrete.mle.global", "te.discrete.mle.local")

        def te_discrete_mle_global(self, *args):
            raise RuntimeError("te native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with im.backend("auto"):
        estimator = im.estimator(
            *_data(n=24)[:2], measure="te", approach="discrete", base=2
        )
        with pytest.raises(RuntimeError, match="te native failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


@pytest.mark.parametrize("measure", MEASURES)
def test_nsb_remains_on_python_and_explicit_rust_rejected(require_native, measure):
    source, dest, cond = _data(n=24)
    extra = _extra(measure, cond)
    expected = _reference(
        measure, "nsb", (source, dest), cond=cond if measure == "cte" else None
    )
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="nsb", base=2, **extra
        )
        assert_allclose(auto.global_val(), expected, equal_nan=True)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            source, dest, measure=measure, approach="nsb", base=2, **extra
        ).global_val()


def test_cte_condition_validation_errors():
    source = array([0, 1, 0, 1], dtype=int64)
    dest = array([0, 0, 1, 1], dtype=int64)
    cond_3d = array([[[0], [0]], [[1], [1]], [[0], [0]], [[1], [1]]], dtype=int64)
    with pytest.raises(ValueError, match="numpy array or tuple of arrays"):
        im.estimator(source, dest, measure="cte", approach="discrete", cond=())
    with pytest.raises(ValueError, match="1D or 2D"):
        im.estimator(
            source,
            dest,
            measure="cte",
            approach="discrete",
            cond=(array([0, 1, 0, 1], dtype=int64), cond_3d),
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        im.estimator(source, dest, measure="cte", approach="discrete", cond=cond_3d)
    with pytest.raises(ValueError, match="All elements of a joint random variable"):
        im.estimator(
            source,
            dest,
            measure="cte",
            approach="discrete",
            cond=(
                array([0, 1, 0, 1], dtype=int64),
                array([0, 1, 0], dtype=int64),
            ),
        )


def test_discrete_cte_condition_property_setter_and_dtype_helpers():
    source = array([0, 1, 0, 1], dtype=int64)
    dest = array([0, 0, 1, 1], dtype=int64)
    estimator = im.estimator(
        source,
        dest,
        measure="cte",
        approach="discrete",
        cond=array([0, 0, 1, 1], dtype=int64),
    )
    estimator.cond = [1.0, 2.0, 1.0, 2.0]
    assert_allclose(estimator.cond, array([1.0, 2.0, 1.0, 2.0]))
    assert str(estimator._conditional_float_dtype()) == "float64"
    estimator.cond = [1, 2, 1, 2]
    assert estimator._native_cond_input() == [1, 2, 1, 2]
    assert estimator._conditional_float_dtype() is None
    te_estimator = im.estimator(source, dest, measure="te", approach="discrete")
    with pytest.raises(AttributeError, match="Conditional data is not available"):
        _ = te_estimator.cond


def test_prepare_and_validation_helper_edges():
    source, dest, cond = _data(n=24)
    estimator = SimpleNamespace(
        base="e",
        source=source,
        dest=dest,
        src_hist_len=2,
        dest_hist_len=1,
        cond_hist_len=1,
        step_size=1,
        permute_src=False,
        resample_src=False,
    )
    assert te_adapter._array_rows(None) == 0
    assert te_adapter._array_rows(()) == 0
    assert te_adapter._array_rows((source,)) == 24
    assert te_adapter._array_rows([1, 2, 3]) == 3
    assert te_adapter._raw_cond(SimpleNamespace(cond=cond)) is cond
    assert (
        te_adapter._raw_cond(SimpleNamespace(_native_cond_input=lambda: cond)) is cond
    )
    case = _outcome(lambda: te_adapter._prepare_transfer(estimator, kind="te"))
    assert case[0] == "value"
    prepared = case[1]
    assert prepared.local_length == 22
    assert prepared.cond_wire is None
    bad_base = SimpleNamespace(**{**estimator.__dict__, "base": 0})
    assert (
        te_adapter._prepare_transfer(bad_base, kind="te") is te_adapter.NOT_APPLICABLE
    )
    assert "logarithmic bases" in te_adapter._validate_transfer(bad_base, kind="te")

    resampling = SimpleNamespace(**{**estimator.__dict__, "permute_src": True})
    assert (
        te_adapter._prepare_transfer(resampling, kind="te") is te_adapter.NOT_APPLICABLE
    )
    assert "orchestrate" in te_adapter._validate_transfer(resampling, kind="te")

    huge = SimpleNamespace(**{**estimator.__dict__, "src_hist_len": 2**100})
    assert te_adapter._prepare_transfer(huge, kind="te") is te_adapter.NOT_APPLICABLE
    assert "64-bit" in te_adapter._validate_transfer(huge, kind="te")

    float_source = SimpleNamespace(
        **{**estimator.__dict__, "source": array([1.0, 2.0, 3.0])}
    )
    rejection = te_adapter._prepare_transfer(float_source, kind="te")
    assert isinstance(rejection, DescriptorRejection)
    assert "does not support label dtype" in rejection.reason

    cte_est = SimpleNamespace(
        **{**estimator.__dict__, "cond_hist_len": 2, "cond": cond}
    )
    cte_prepared = te_adapter._prepare_transfer(cte_est, kind="cte")
    assert cte_prepared.local_length == 22
    assert cte_prepared.cond_wire is not None
    no_cond = SimpleNamespace(**{**estimator.__dict__, "cond": None})
    assert (
        te_adapter._prepare_transfer(no_cond, kind="cte") is te_adapter.NOT_APPLICABLE
    )


def test_prepare_transfer_rejects_unequal_destination_rows():
    source, dest, cond = _data(n=24)
    estimator = SimpleNamespace(
        base="e",
        source=source,
        dest=dest[:12],
        src_hist_len=1,
        dest_hist_len=1,
        cond_hist_len=1,
        step_size=1,
        permute_src=False,
        resample_src=False,
    )
    rejection = te_adapter._prepare_transfer(estimator, kind="te")
    assert isinstance(rejection, DescriptorRejection)
    assert "equally sized arrays" in rejection.reason


def test_prepare_transfer_rejects_unequal_condition_rows():
    source, dest, cond = _data(n=24)
    estimator = SimpleNamespace(
        base="e",
        source=source,
        dest=dest,
        cond=cond[:12],
        src_hist_len=1,
        dest_hist_len=1,
        cond_hist_len=1,
        step_size=1,
        permute_src=False,
        resample_src=False,
    )
    rejection = te_adapter._prepare_transfer(estimator, kind="cte")
    assert isinstance(rejection, DescriptorRejection)
    assert "equally sized arrays" in rejection.reason


def test_prepare_bayes_helpers_cover_overflow_and_invalid_values():
    source, dest, cond = _data(n=24)
    base = {
        "base": "e",
        "source": source,
        "dest": dest,
        "cond": cond,
        "src_hist_len": 1,
        "dest_hist_len": 1,
        "cond_hist_len": 1,
        "step_size": 1,
        "permute_src": False,
        "resample_src": False,
        "alpha": "jeffrey",
        "K": None,
    }
    valid = SimpleNamespace(**base)
    params, reason = te_adapter._transfer_bayes_parameters(valid, "te")
    assert params == ("jeffrey", 0.0, None)
    assert reason is None
    invalid = SimpleNamespace(**{**base, "alpha": -1})
    params, reason = te_adapter._transfer_bayes_parameters(invalid, "te")
    assert params is None
    assert "finite non-negative numeric alpha" in reason
    overflow = SimpleNamespace(**{**base, "alpha": 10**400})
    params, reason = te_adapter._transfer_bayes_parameters(overflow, "te")
    assert params is None
    assert "cannot represent this alpha in f64" in reason
    assert "cannot represent" in te_adapter._validate_bayes_transfer(
        overflow, kind="te"
    )
    assert "integer K" in te_adapter._validate_bayes_transfer(
        SimpleNamespace(**{**base, "K": -1}), kind="te"
    )
    prepared = te_adapter._prepare_bayes_transfer(valid, kind="te")
    assert isinstance(prepared, te_adapter._PreparedBayesTransfer)
    assert prepared.alpha_kind == "jeffrey"
    invalid_prepared = te_adapter._prepare_bayes_transfer(invalid, kind="te")
    assert invalid_prepared is te_adapter.NOT_APPLICABLE


def _bayes_transfer_namespace(overrides):
    source, dest, cond = _data(n=24)
    values = {
        "base": "e",
        "source": source,
        "dest": dest,
        "cond": cond,
        "src_hist_len": 1,
        "dest_hist_len": 1,
        "cond_hist_len": 1,
        "step_size": 1,
        "permute_src": False,
        "resample_src": False,
        "alpha": "jeffrey",
        "K": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_prepare_bayes_transfer_defers_when_transfer_prepare_rejects():
    estimator = _bayes_transfer_namespace({"base": 0})
    assert (
        te_adapter._prepare_bayes_transfer(estimator, kind="te")
        is te_adapter.NOT_APPLICABLE
    )


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"base": 0}, "logarithmic bases"),
        ({"permute_src": True}, "orchestrate"),
        ({"resample_src": True}, "orchestrate"),
        ({"src_hist_len": 2**100}, "64-bit"),
    ],
)
def test_validate_bayes_transfer_preserves_transfer_rejections(overrides, expected):
    estimator = _bayes_transfer_namespace(overrides)
    assert expected in te_adapter._validate_bayes_transfer(estimator, kind="te")


def test_validate_bayes_transfer_preserves_history_error():
    estimator = _bayes_transfer_namespace(
        {"source": array([0, 1]), "dest": array([0, 1]), "src_hist_len": 2}
    )
    with pytest.raises(ValueError, match="history demanded"):
        te_adapter._validate_bayes_transfer(estimator, kind="te")


@pytest.mark.parametrize("measure", MEASURES)
def test_bayes_invalid_base_falls_back_and_rust_rejects(require_native, measure):
    arrays = _arrays(measure, n=24)
    cond = arrays[2] if measure == "cte" else None
    extra = _extra(measure, cond)
    kwargs = {"alpha": "jeffrey"}
    python = _outcome(
        lambda: im.estimator(
            *arrays[:2],
            measure=measure,
            approach="bayes",
            base=0,
            **extra,
            **kwargs,
        ).global_val()
    )
    auto = _outcome(
        lambda: _measure_with_backend(
            "auto",
            measure,
            "bayes",
            arrays,
            base=0,
            extra={**extra, **kwargs},
        )
    )
    _assert_outcomes_equal(auto, python)
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="logarithmic bases"),
    ):
        im.estimator(
            *arrays[:2],
            measure=measure,
            approach="bayes",
            base=0,
            **extra,
            **kwargs,
        ).global_val()


def test_validate_space_statistics_accepts_valid_statistics():
    valid = tuple((8, 4, 2, 1) for _ in range(4))
    assert te_adapter._validate_space_statistics(valid, "ANSB TE") == valid


@pytest.mark.parametrize(
    "value,match",
    [
        (((8, 4, 2, 1),), "compact statistics"),
        ("bad", "compact statistics"),
        (None, "compact statistics"),
        (((1, 2, 3),) * 4, "compact space statistics"),
    ],
)
def test_validate_space_statistics_rejects_malformed_values(value, match):
    with pytest.raises(RuntimeError, match=match):
        te_adapter._validate_space_statistics(value, "ANSB TE")


def test_positive_integer_and_step_warning_helpers():
    with pytest.raises(ValueError, match="positive integers"):
        te_adapter._positive_integers((1, 0, 2), "positive integers")
    assert te_adapter._positive_integers((1, np.int64(2), 3), "positive") == (1, 2, 3)
    assert te_adapter._history_message("te").startswith("The history demanded")
    assert "condition data" in te_adapter._history_message("cte")
    assert "step_size" in te_adapter._step_warning("te")
    assert "cond_hist_len" in te_adapter._step_warning("cte")


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "flow", ["global", "local", "local_first", "global_then_local"]
)
def test_step_warning_emitted_once_for_native_flows(
    require_native, caplog, measure, flow
):
    source, dest, cond = _data(n=32)
    extra = _extra(measure, cond)
    warning = (
        "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
        "having ``step_size`` > 1 does not impact the TE calculation."
        if measure == "te"
        else "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` "
        "are 1, having ``step_size`` > 1 does not impact the TE calculation."
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        estimator, global_value, local_values = _exercise_native_flow(
            measure, "discrete", _arrays(measure, n=32), flow, step_size=2
        )
    assert estimator.backend_used == "rust"
    assert np.isfinite(global_value)
    assert local_values is None if flow == "global" else local_values is not None
    assert _warning_messages(caplog, warning) == [warning]


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("request_kind", ["global", "local"])
@pytest.mark.parametrize("backend_name", ["auto", "rust"])
def test_too_short_history_emits_step_warning_once_for_local_and_global_requests(
    require_native, caplog, measure, request_kind, backend_name
):
    source = array([0, 1], dtype=int64)
    dest = array([0, 1], dtype=int64)
    cond = array([0, 1], dtype=int64)
    extra = _extra(measure, cond)
    warning = (
        "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
        "having ``step_size`` > 1 does not impact the TE calculation."
        if measure == "te"
        else "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` "
        "are 1, having ``step_size`` > 1 does not impact the TE calculation."
    )
    caplog.clear()
    estimator = _native_estimator(
        measure, "discrete", (source, dest), step_size=2, **extra
    )
    with (
        caplog.at_level(logging.WARNING),
        im.backend(backend_name),
        pytest.raises(ValueError, match=_history_error_message(measure)),
    ):
        _request_value(estimator, request_kind)
    assert _warning_messages(caplog, warning) == [warning]


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("backend_name", ["python", "auto", "rust"])
def test_empty_data_with_step_size_emits_step_warning_once(
    require_native, caplog, measure, backend_name
):
    empty = array([], dtype=int64)
    extra = {"cond": empty} if measure == "cte" else {}
    warning = (
        "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
        "having ``step_size`` > 1 does not impact the TE calculation."
        if measure == "te"
        else "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` "
        "are 1, having ``step_size`` > 1 does not impact the TE calculation."
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend(backend_name),
        pytest.raises(ValueError, match="history demanded"),
    ):
        im.estimator(
            empty,
            empty,
            measure=measure,
            approach="discrete",
            base=2,
            step_size=2,
            **extra,
        ).global_val()
    assert _warning_messages(caplog, warning) == [warning]


SKEWED_SOURCE = array([0] * 120 + [1] * 60 + [2] * 20, dtype=int64)
SKEWED_DEST = array([0] * 80 + [1] * 55 + [2] * 40 + [3] * 25, dtype=int64)
SKEWED_COND = array([0] * 140 + [1] * 40 + [2] * 20, dtype=int64)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_shrink_skewed_global_matches_python(require_native, measure, base):
    arrays = (
        (SKEWED_SOURCE, SKEWED_DEST, SKEWED_COND)
        if measure == "cte"
        else (SKEWED_SOURCE, SKEWED_DEST)
    )
    cond = SKEWED_COND if measure == "cte" else None
    python_global = _reference(measure, "shrink", arrays[:2], cond=cond, base=base)
    estimator, global_value, _ = _exercise_native_flow(
        measure, "shrink", arrays, "global", base=base
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(global_value, python_global, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize("flow", ["local", "local_first", "global_then_local"])
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_shrink_skewed_local_and_lazy_flows_match_python(
    require_native, measure, flow, base
):
    arrays = (
        (SKEWED_SOURCE, SKEWED_DEST, SKEWED_COND)
        if measure == "cte"
        else (SKEWED_SOURCE, SKEWED_DEST)
    )
    cond = SKEWED_COND if measure == "cte" else None
    python_global, python_local = _reference(
        measure, "shrink", arrays[:2], cond=cond, base=base, local=True
    )
    estimator, global_value, local_values = _exercise_native_flow(
        measure, "shrink", arrays, flow, base=base
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, python_global, rtol=1e-9, atol=1e-12)
    assert_allclose(local_values, python_local, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("measure", MEASURES)
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"src_hist_len": 2, "dest_hist_len": 2, "cond_hist_len": 2, "step_size": 2},
        {"src_hist_len": 3, "dest_hist_len": 1, "cond_hist_len": 2, "step_size": 3},
    ],
)
def test_direct_local_writes_exact_prefix_into_larger_buffer(
    require_native, measure, settings
):
    source, dest, cond = _data(n=24)
    source_wire = _descriptor_wire(source)
    dest_wire = _descriptor_wire(dest)
    cond_wire = _descriptor_wire(cond)
    src_hist = settings.get("src_hist_len", 1)
    dest_hist = settings.get("dest_hist_len", 1)
    cond_hist = settings.get("cond_hist_len", 1)
    step = settings.get("step_size", 1)
    max_hist = max(src_hist, dest_hist, cond_hist if measure == "cte" else 1)
    local_length = (len(source) - max_hist * step + step - 1) // step
    output = full(len(source), 424242.0, dtype=float64)
    method_name = (
        "te_discrete_mle_local" if measure == "te" else "cte_discrete_mle_local"
    )
    method = getattr(require_native, method_name)
    args = (
        (source_wire, dest_wire, src_hist, dest_hist, step)
        if measure == "te"
        else (
            source_wire,
            dest_wire,
            cond_wire,
            src_hist,
            dest_hist,
            cond_hist,
            step,
        )
    )
    global_nats = method(*args, int(output.ctypes.data), 1.0)
    expected_global, expected_local = _reference(
        measure,
        "discrete",
        (source, dest),
        cond=cond if measure == "cte" else None,
        base=np_e,
        local=True,
        **settings,
    )
    assert_allclose(global_nats, expected_global, rtol=1e-9, atol=1e-12)
    assert_allclose(output[:local_length], expected_local, rtol=1e-9, atol=1e-12)
    assert np.all(output[local_length:] == 424242.0)
