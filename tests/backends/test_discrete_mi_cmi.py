"""Integration tests for native discrete MI and CMI descriptor operations."""

import logging
from io import UnsupportedOperation
from math import isnan
import sys
from types import SimpleNamespace
import warnings

import pytest
from numpy import (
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
    nan,
    ndarray,
    uint8,
    uint16,
    uint32,
    uint64,
)
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import discrete_mi_cmi
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    NativeGroup,
    discrete_variable_descriptor,
)
from infomeasure.utils.exceptions import UnsupportedBackendOperationError
from tests.backends.fake_native import FakeLazyNative

MI_X = [1, 1, 2, 2, 1, 1, 2, 2]
MI_Y = [1, 2, 1, 2, 1, 2, 1, 2]
MI_Z = [0, 0, 1, 1, 0, 0, 1, 1]
MI_W = [3, 4, 3, 4, 3, 4, 3, 4]

MI_APPROACHES = [
    ("discrete", {}),
    ("miller_madow", {}),
    ("shrink", {}),
    ("grassberger", {}),
    ("zhang", {}),
    ("bonachela", {}),
    ("chao_shen", {}),
    ("chao_wang_jost", {}),
    ("ansb", {}),
    ("bayes", {"alpha": "jeffrey"}),
]
LOCAL_APPROACHES = {"discrete", "miller_madow", "shrink", "grassberger", "zhang"}
LOCAL_MI_APPROACHES = [
    (approach, kwargs)
    for approach, kwargs in MI_APPROACHES
    if approach in LOCAL_APPROACHES
]
CMI_2D_CONDITION_APPROACHES = [
    (approach, kwargs)
    for approach, kwargs in MI_APPROACHES
    if approach != "miller_madow"
]
CAPABILITY_APPROACH = {"discrete": "mle"}
ANSB_MESSAGES = (
    "Data is not sufficiently undersampled",
    "No coincidences in data - ANSB estimator is undefined",
)
CORE_WARNING_PREFIXES = (
    "Warning: Data is not sufficiently undersampled",
    "Warning: No coincidences in data - ANSB estimator is undefined",
)
FOREIGN_INT32 = np_dtype(">i4" if sys.byteorder == "little" else "<i4")


class _ComparableObjectLabel:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _ComparableObjectLabel) and self.value == other.value

    def __hash__(self):
        return hash(self.value)

    def __lt__(self, other):
        if isinstance(other, _ComparableObjectLabel):
            return self.value < other.value
        return NotImplemented


class _RaisingNeLabel(_ComparableObjectLabel):
    def __ne__(self, other):
        raise TypeError("object label comparison failure")


class _ArrayNeLabel(_ComparableObjectLabel):
    def __ne__(self, other):
        return array([False, True])


def assert_close(actual, expected):
    assert_allclose(actual, expected, atol=1e-12, equal_nan=True)


def _warning_messages(caplog, needle=None):
    messages = [record.getMessage() for record in caplog.records]
    if needle is None:
        return messages
    return [message for message in messages if needle in message]


def _reference(
    measure,
    approach,
    arrays,
    *,
    base="e",
    cond=None,
    local=False,
    **kwargs,
):
    extra = dict(kwargs)
    if cond is not None:
        extra["cond"] = cond
    with im.backend("python"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays, measure=measure, approach=approach, base=base, **extra
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _native_estimator(measure, approach, arrays, *, base="e", cond=None, **kwargs):
    extra = dict(kwargs)
    if cond is not None:
        extra["cond"] = cond
    return im.estimator(*arrays, measure=measure, approach=approach, base=base, **extra)


def _exercise_native_flow(
    measure, approach, arrays, flow, *, base="e", cond=None, **kwargs
):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure, approach, arrays, base=base, cond=cond, **kwargs
        )
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            locals_value = estimator.local_vals()
            return estimator, estimator.res_global, locals_value
        if flow == "local_first":
            locals_value = estimator.local_vals()
            return estimator, estimator.global_val(), locals_value
        if flow == "global_then_local":
            global_value = estimator.global_val()
            locals_value = estimator.local_vals()
            return estimator, global_value, locals_value
    raise ValueError(f"Unknown flow: {flow!r}")


def _descriptor_wire(values):
    group = discrete_variable_descriptor(values)
    assert isinstance(group, NativeGroup), group
    return group.wire


def _capacity_approach(approach):
    return CAPABILITY_APPROACH.get(approach, approach)


def test_capabilities_registered_and_old_abi_removed(require_native):
    capabilities = set(require_native.CAPABILITIES)
    for public, _ in MI_APPROACHES:
        approach = _capacity_approach(public)
        has_local = public in LOCAL_APPROACHES
        for family in ("mi", "cmi"):
            assert f"{family}.discrete.{approach}.global" in capabilities
            if has_local:
                assert f"{family}.discrete.{approach}.local" in capabilities
            else:
                assert f"{family}.discrete.{approach}.local" not in capabilities
            assert f"{family}.discrete.{approach}" not in capabilities
            assert not hasattr(require_native, f"{family}_discrete_{approach}")
            assert callable(
                getattr(require_native, f"{family}_discrete_{approach}_global")
            )
            local_method = getattr(
                require_native, f"{family}_discrete_{approach}_local", None
            )
            assert (local_method is not None) is has_local
            if local_method is not None:
                assert callable(local_method)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
@pytest.mark.parametrize("base", [2, "e", 10, 2.5])
def test_mi_operations_match_python(require_native, approach, kwargs, base):
    arrays = (MI_X, MI_Y)
    python_global = _reference("mi", approach, arrays, base=base, **kwargs)
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference("mi", approach, arrays, base=base, local=True, **kwargs)[1]
        if has_local
        else None
    )

    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = _native_estimator("mi", approach, arrays, base=base, **kwargs)
        r_global = rust.global_val()
        assert rust.backend_used == "rust"
        if has_local:
            r_local = rust.local_vals()
            assert isinstance(r_local, ndarray)
            assert r_local.dtype == float64
            assert r_local.shape == (len(MI_X),)
        else:
            with pytest.raises(UnsupportedOperation):
                rust.local_vals()

    assert_close(r_global, python_global)
    if has_local:
        assert_close(r_local, python_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
@pytest.mark.parametrize("base", [2, "e", 10])
def test_cmi_operations_match_python(require_native, approach, kwargs, base):
    arrays = (MI_X, MI_Y)
    python_global = _reference("cmi", approach, arrays, cond=MI_Z, base=base, **kwargs)
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference("cmi", approach, arrays, cond=MI_Z, base=base, local=True, **kwargs)[
            1
        ]
        if has_local
        else None
    )

    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = _native_estimator(
            "cmi", approach, arrays, cond=MI_Z, base=base, **kwargs
        )
        r_global = rust.global_val()
        assert rust.backend_used == "rust"
        if has_local:
            r_local = rust.local_vals()
            assert r_local.dtype == float64
            assert r_local.shape == (len(MI_X),)
        else:
            with pytest.raises(UnsupportedOperation):
                rust.local_vals()

    assert_close(r_global, python_global)
    if has_local:
        assert_close(r_local, python_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_mi_global_intent_matches_python(require_native, approach, kwargs):
    arrays = (MI_X, MI_Y)
    python_global = _reference("mi", approach, arrays, **kwargs)
    estimator, global_value, _ = _exercise_native_flow(
        "mi", approach, arrays, "global", **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_close(global_value, python_global)


@pytest.mark.parametrize("approach,kwargs", LOCAL_MI_APPROACHES)
@pytest.mark.parametrize("flow", ["local_first", "global_then_local"])
def test_mi_local_intents_match_python(require_native, approach, kwargs, flow):
    arrays = (MI_X, MI_Y)
    python_global = _reference("mi", approach, arrays, **kwargs)
    expected_local = _reference("mi", approach, arrays, local=True, **kwargs)[1]
    estimator, global_value, local_values = _exercise_native_flow(
        "mi", approach, arrays, flow, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_close(global_value, python_global)
    assert_close(local_values, expected_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_cmi_global_intent_matches_python(require_native, approach, kwargs):
    arrays = (MI_X, MI_Y)
    python_global = _reference("cmi", approach, arrays, cond=MI_Z, **kwargs)
    estimator, global_value, _ = _exercise_native_flow(
        "cmi", approach, arrays, "global", cond=MI_Z, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_close(global_value, python_global)


@pytest.mark.parametrize("approach,kwargs", LOCAL_MI_APPROACHES)
@pytest.mark.parametrize("flow", ["local_first", "global_then_local"])
def test_cmi_local_intents_match_python(require_native, approach, kwargs, flow):
    arrays = (MI_X, MI_Y)
    python_global = _reference("cmi", approach, arrays, cond=MI_Z, **kwargs)
    expected_local = _reference(
        "cmi", approach, arrays, cond=MI_Z, local=True, **kwargs
    )[1]
    estimator, global_value, local_values = _exercise_native_flow(
        "cmi", approach, arrays, flow, cond=MI_Z, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_close(global_value, python_global)
    assert_close(local_values, expected_local)


@pytest.mark.parametrize("approach,kwargs", LOCAL_MI_APPROACHES)
def test_local_first_derives_global_from_locals(require_native, approach, kwargs):
    arrays = (MI_X, MI_Y)
    estimator, global_value, local_values = _exercise_native_flow(
        "mi", approach, arrays, "local_first", **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_close(global_value, float(local_values.mean()))
    assert estimator.res_local is local_values


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_mi_multi_variable(require_native, approach, kwargs):
    arrays = (MI_X, MI_Y, MI_Z, MI_W)
    python_global = _reference("mi", approach, arrays, base=2, **kwargs)
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference("mi", approach, arrays, base=2, local=True, **kwargs)[1]
        if has_local
        else None
    )
    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = _native_estimator("mi", approach, arrays, base=2, **kwargs)
        assert_close(rust.global_val(), python_global)
        assert rust.backend_used == "rust"
        if has_local:
            assert_close(rust.local_vals(), python_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_cmi_multi_variable_falls_back(require_native, approach, kwargs):
    arrays = (MI_X, MI_Y, MI_W)
    python_global = _reference("cmi", approach, arrays, cond=MI_Z, base=2, **kwargs)
    with im.backend("auto"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        auto = _native_estimator("cmi", approach, arrays, cond=MI_Z, base=2, **kwargs)
        assert_close(auto.global_val(), python_global)
    assert auto.backend_used == "python"
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="exactly two data arrays plus the conditioning data",
        ),
    ):
        _native_estimator(
            "cmi", approach, arrays, cond=MI_Z, base=2, **kwargs
        ).global_val()


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
@pytest.mark.parametrize("offset", [1, 2, -1, 3])
def test_mi_offset(require_native, approach, kwargs, offset):
    arrays = (MI_X, MI_Y)
    python_global = _reference("mi", approach, arrays, base=2, offset=offset, **kwargs)
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference("mi", approach, arrays, base=2, offset=offset, local=True, **kwargs)[
            1
        ]
        if has_local
        else None
    )
    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = _native_estimator(
            "mi", approach, arrays, base=2, offset=offset, **kwargs
        )
        assert_close(rust.global_val(), python_global)
        assert rust.backend_used == "rust"
        if has_local:
            local_values = rust.local_vals()
            assert_close(local_values, python_local)
            assert local_values.shape == (len(MI_X) - abs(offset),)


def _base_outcome(measure, base, backend):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with errstate(all="ignore"):
        try:
            with im.backend(backend):
                estimator = im.estimator(
                    MI_X,
                    MI_Y,
                    measure=measure,
                    approach="discrete",
                    base=base,
                    **kwargs,
                )
                value = estimator.global_val()
        except Exception as exc:
            return ("error", type(exc), str(exc), None)
        return ("value", type(value), value, estimator.backend_used)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "base",
    [
        0,
        0.0,
        1,
        1.0,
        -2,
        -1.5,
        float("inf"),
        float("nan"),
        True,
        False,
        "bits",
        None,
        1 + 2j,
    ],
)
def test_unsupported_base_falls_back(require_native, measure, base):
    baseline = _base_outcome(measure, base, "python")
    auto = _base_outcome(measure, base, "auto")
    assert auto[0] == baseline[0]
    if baseline[0] == "error":
        assert auto[1] is baseline[1]
        assert auto[2] == baseline[2]
    else:
        assert auto[3] == "python"
        if isinstance(baseline[2], (int, float)) and isnan(baseline[2]):
            assert isnan(auto[2])
        else:
            assert_close(auto[2], baseline[2])

    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="discrete",
            base=base,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("approach", ["discrete", "miller_madow"])
def test_strided_one_dimensional_views_match_python(require_native, approach):
    storage_x = array([1, 99, 2, 99, 1, 99, 3, 99], dtype=int32)
    storage_y = array([1, 5, 2, 5, 1, 5, 1, 5], dtype=int64)
    x = storage_x[::2]
    y = storage_y[::2]
    python_global, python_local = _reference("mi", approach, (x, y), base=2, local=True)
    with im.backend("rust"):
        rust = _native_estimator("mi", approach, (x, y), base=2)
        assert_close(rust.global_val(), python_global)
        assert_close(rust.local_vals(), python_local)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize(
    "values",
    [
        array([-128, -1, 0, 127], dtype=int8),
        array([-32768, -1, 0, 32767], dtype=int16),
        array([-(2**31), -1, 0, 2**31 - 1], dtype=int32),
        array([-(2**63), -1, 0, 2**63 - 1], dtype=int64),
        array([0, 1, 255, 0], dtype=uint8),
        array([0, 1, 65535, 0], dtype=uint16),
        array([0, 2**31, 2**32 - 1, 0], dtype=uint32),
        array([0, 2**63, 2**64 - 1, 0], dtype=uint64),
        array([True, False, True, False], dtype=bool_),
    ],
)
@pytest.mark.parametrize("approach", ["discrete", "bayes"])
def test_mi_supported_dtypes_and_wide_labels(require_native, approach, values):
    y = array([0, 1, 0, 1], dtype=int64)
    kwargs = {"alpha": "jeffrey"} if approach == "bayes" else {}
    python_global = _reference("mi", approach, (values, y), base=2, **kwargs)
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference("mi", approach, (values, y), base=2, local=True, **kwargs)[1]
        if has_local
        else None
    )
    with im.backend("auto"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator("mi", approach, (values, y), base=2, **kwargs)
        assert_close(estimator.global_val(), python_global)
        assert estimator.backend_used == "rust"
        if has_local:
            assert_close(estimator.local_vals(), python_local)


def test_mi_mixed_integer_widths_and_variables_match_python(require_native):
    data = (
        array([-3, 0, 7, -3, 0, 7], dtype=int16),
        array([0, 2**63, 2**64 - 1, 0, 2**63, 1], dtype=uint64),
        array([True, False, True, False, True, False], dtype=bool_),
    )
    for approach, kwargs in (
        ("discrete", {}),
        ("shrink", {}),
        ("bayes", {"alpha": 0.5}),
    ):
        has_local = approach in LOCAL_APPROACHES
        python_global = _reference("mi", approach, data, base=2, **kwargs)
        python_local = (
            _reference("mi", approach, data, base=2, local=True, **kwargs)[1]
            if has_local
            else None
        )
        with im.backend("rust"):
            estimator = _native_estimator("mi", approach, data, base=2, **kwargs)
            assert_close(estimator.global_val(), python_global)
            if has_local:
                assert_close(estimator.local_vals(), python_local)
        assert estimator.backend_used == "rust"


def test_cmi_strided_and_mixed_widths_match_python(require_native):
    data_x = array([1, 99, 2, 99, 1, 99, 1, 99, 2, 99, 2, 99], dtype=int32)[::2]
    data_y = array([0, 2**63, 0, 1, 2**63, 1], dtype=uint64)
    cond = array([-5, 7, -5, 7, 7, -5], dtype=int16)
    for approach, kwargs in (
        ("discrete", {}),
        ("miller_madow", {}),
        ("shrink", {}),
        ("bayes", {"alpha": "jeffrey"}),
    ):
        has_local = approach in LOCAL_APPROACHES
        python_global = _reference(
            "cmi", approach, (data_x, data_y), cond=cond, base=2, **kwargs
        )
        python_local = (
            _reference(
                "cmi",
                approach,
                (data_x, data_y),
                cond=cond,
                base=2,
                local=True,
                **kwargs,
            )[1]
            if has_local
            else None
        )
        with im.backend("rust"):
            estimator = _native_estimator(
                "cmi", approach, (data_x, data_y), cond=cond, base=2, **kwargs
            )
            assert_close(estimator.global_val(), python_global)
            if has_local:
                assert_close(estimator.local_vals(), python_local)
        assert estimator.backend_used == "rust"


JOINT_COND = array(
    [[0, 0], [0, 0], [1, 1], [1, 1], [0, 0], [0, 0], [1, 1], [1, 1]],
    dtype=int64,
)


@pytest.mark.parametrize("approach,kwargs", CMI_2D_CONDITION_APPROACHES)
def test_cmi_2d_condition_native_parity(require_native, approach, kwargs):
    arrays = (MI_X, MI_Y)
    python_global = _reference(
        "cmi", approach, arrays, cond=JOINT_COND, base=2, **kwargs
    )
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference(
            "cmi", approach, arrays, cond=JOINT_COND, base=2, local=True, **kwargs
        )[1]
        if has_local
        else None
    )
    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = _native_estimator(
            "cmi", approach, arrays, cond=JOINT_COND, base=2, **kwargs
        )
        assert_close(rust.global_val(), python_global)
        assert rust.backend_used == "rust"
        if has_local:
            assert_close(rust.local_vals(), python_local)


def test_cmi_miller_madow_2d_condition_preserves_python_error(require_native):
    arrays = (MI_X, MI_Y)
    with (
        im.backend("python"),
        pytest.raises(
            ValueError, match="conditioning variable must be one-dimensional"
        ),
    ):
        _native_estimator(
            "cmi", "miller_madow", arrays, cond=JOINT_COND, base=2
        ).global_val()
    with (
        im.backend("auto"),
        pytest.raises(
            ValueError, match="conditioning variable must be one-dimensional"
        ),
    ):
        _native_estimator(
            "cmi", "miller_madow", arrays, cond=JOINT_COND, base=2
        ).global_val()
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="one-dimensional conditioning"
        ),
    ):
        _native_estimator(
            "cmi", "miller_madow", arrays, cond=JOINT_COND, base=2
        ).global_val()


def test_cmi_mle_joint_condition_tuple_native_parity(require_native):
    data_x = array([0, 1, 0, 1, 0, 1, 0, 1])
    data_y = array([0, 1, 0, 1, 1, 0, 1, 0])
    cond = (
        array([0, 0, 0, 0, 1, 1, 1, 1]),
        array([0, 0, 1, 1, 0, 0, 1, 1]),
    )
    python_global, python_local = _reference(
        "cmi", "discrete", (data_x, data_y), cond=cond, base=2, local=True
    )
    with im.backend("rust"):
        rust = _native_estimator("cmi", "discrete", (data_x, data_y), cond=cond, base=2)
        assert_close(rust.global_val(), python_global)
        assert_close(rust.local_vals(), python_local)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize(
    "cond",
    [
        (
            array([0, 0, 0, 0, 1, 1, 1, 1]),
            array([0, 0, 1, 1, 0, 0, 1, 1]),
        ),
        (
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 1, 1, 0, 0, 1, 1],
        ),
    ],
    ids=["tuple-arrays", "tuple-lists"],
)
def test_cmi_generic_tuple_condition_preserves_python_error(require_native, cond):
    data_x = array([0, 1, 0, 1, 0, 1, 0, 1])
    data_y = array([0, 1, 0, 1, 1, 0, 1, 0])
    with pytest.raises(ValueError, match="Data arrays must be of the same length"):
        im.estimator(data_x, data_y, measure="cmi", approach="shrink", cond=cond)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_cmi_2d_data_arrays_match_python(require_native, approach, kwargs):
    data_x = array(
        [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        dtype=int32,
    )
    data_y = array(
        [[0, 0], [1, 1], [0, 1], [1, 0], [0, 0], [1, 1]],
        dtype=int64,
    )
    cond = array([0, 0, 1, 1, 0, 1], dtype=int16)
    python_global = _reference(
        "cmi", approach, (data_x, data_y), cond=cond, base=2, **kwargs
    )
    has_local = approach in LOCAL_APPROACHES
    python_local = (
        _reference(
            "cmi", approach, (data_x, data_y), cond=cond, base=2, local=True, **kwargs
        )[1]
        if has_local
        else None
    )
    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            "cmi", approach, (data_x, data_y), cond=cond, base=2, **kwargs
        )
        assert_close(estimator.global_val(), python_global)
        assert estimator.backend_used == "rust"
        if has_local:
            assert_close(estimator.local_vals(), python_local)


@pytest.mark.parametrize("approach", ["discrete", "miller_madow"])
def test_mi_2d_data_arrays_match_python(require_native, approach):
    data_x = array(
        [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        dtype=int32,
    )
    data_y = array(
        [[0, 0], [1, 1], [0, 1], [1, 0], [0, 0], [1, 1]],
        dtype=int64,
    )
    python_global, python_local = _reference(
        "mi", approach, (data_x, data_y), base=2, local=True
    )
    with im.backend("rust"):
        estimator = _native_estimator("mi", approach, (data_x, data_y), base=2)
        assert_close(estimator.global_val(), python_global)
        assert_close(estimator.local_vals(), python_local)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("approach", ["discrete", "miller_madow"])
def test_mi_mixed_multidimensional_layout_falls_back(require_native, approach):
    data_x = array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], dtype=int32)
    data_y = array([0, 1, 0, 1, 0, 1], dtype=int64)
    with im.backend("python"), pytest.raises(TypeError):
        _native_estimator("mi", approach, (data_x, data_y), base=2).global_val()
    with im.backend("auto"), pytest.raises(TypeError):
        _native_estimator("mi", approach, (data_x, data_y), base=2).global_val()
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="mixed one-dimensional"),
    ):
        _native_estimator("mi", approach, (data_x, data_y), base=2).global_val()


@pytest.mark.parametrize("approach", ["shrink", "grassberger", "bayes"])
def test_mi_generic_mixed_multidimensional_layout_native(require_native, approach):
    data_x = array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], dtype=int32)
    data_y = array([0, 1, 0, 1, 0, 1], dtype=int64)
    kwargs = {"alpha": "jeffrey"} if approach == "bayes" else {}
    python_global = _reference("mi", approach, (data_x, data_y), base=2, **kwargs)
    with im.backend("rust"):
        estimator = _native_estimator(
            "mi", approach, (data_x, data_y), base=2, **kwargs
        )
        assert_close(estimator.global_val(), python_global)
    assert estimator.backend_used == "rust"


UNSUPPORTED_LABELS = (
    array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0], dtype=float64),
    array([1.0, nan, 2.0, nan, 1.0, nan, 2.0, nan], dtype=float64),
    array([1 + 0j, 2 + 0j] * 4, dtype=complex128),
    array([1 + 0j, complex(nan, 0), 2 + 0j] * 2 + [1 + 0j, 2 + 0j]),
    array(["1", "2"] * 4),
    array([1, 2] * 4, dtype=object),
)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("bad_labels", UNSUPPORTED_LABELS)
def test_unsupported_label_dtype_policy(require_native, caplog, measure, bad_labels):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    other = array(MI_Y, dtype=int64)
    arrays = (bad_labels, other)
    with warnings.catch_warnings(), errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend("python"):
                python_est = im.estimator(
                    *arrays, measure=measure, approach="discrete", base=2, **kwargs
                )
                python_value = python_est.global_val()
            python_error = None
        except Exception as exc:
            python_value = None
            python_error = exc

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        errstate(all="ignore"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            with im.backend("auto"):
                auto_est = im.estimator(
                    *arrays, measure=measure, approach="discrete", base=2, **kwargs
                )
                auto_value = auto_est.global_val()
            auto_error = None
        except Exception as exc:
            auto_value = None
            auto_error = exc
    descriptor_messages = _warning_messages(caplog, "does not support label dtype")
    assert len(descriptor_messages) == 1
    assert "using the Python backend instead" in descriptor_messages[0]
    assert "Encode categorical labels as integers" in descriptor_messages[0]
    assert "NaN" not in descriptor_messages[0]
    assert auto_est.backend_used == "python"
    if python_error is not None:
        assert type(auto_error) is type(python_error)
        assert str(auto_error) == str(python_error)
    else:
        assert auto_error is None
        assert_close(auto_value, python_value)

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        errstate(all="ignore"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        with im.backend("python"):
            python_est2 = im.estimator(
                *arrays, measure=measure, approach="discrete", base=2, **kwargs
            )
            if python_error is None:
                assert_close(python_est2.global_val(), python_value)
    assert _warning_messages(caplog, "does not support label dtype") == []

    with (
        im.backend("rust"),
        errstate(all="ignore"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.estimator(
            *arrays, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()


def test_unsupported_condition_dtype_policy(require_native, caplog):
    bad_cond = array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    with im.backend("python"):
        expected = im.estimator(
            MI_X, MI_Y, measure="cmi", approach="discrete", cond=bad_cond, base=2
        ).global_val()
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = im.estimator(
            MI_X, MI_Y, measure="cmi", approach="discrete", cond=bad_cond, base=2
        )
        assert_close(auto.global_val(), expected)
    assert auto.backend_used == "python"
    dtype_messages = _warning_messages(caplog, "does not support label dtype")
    assert len(dtype_messages) == 1
    assert "Encode categorical labels as integers" in dtype_messages[0]
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.estimator(
            MI_X, MI_Y, measure="cmi", approach="discrete", cond=bad_cond, base=2
        ).global_val()


@pytest.mark.parametrize(
    "label_type,error_type",
    [
        (_RaisingNeLabel, TypeError),
        (_ArrayNeLabel, ValueError),
    ],
)
def test_object_label_python_errors_preserved_after_dtype_fallback(
    require_native, caplog, label_type, error_type
):
    data_x = array([label_type(1), label_type(2)] * 3, dtype=object)
    data_y = array([1, 2] * 3)
    with pytest.raises(error_type) as python_error:
        im.estimator(
            data_x, data_y, measure="mi", approach="discrete", base=2
        ).global_val()
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(error_type) as auto_error:
        with im.backend("auto"):
            im.estimator(
                data_x, data_y, measure="mi", approach="discrete", base=2
            ).global_val()
    assert str(auto_error.value) == str(python_error.value)
    assert _warning_messages(caplog, "does not support label dtype")
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.estimator(
            data_x, data_y, measure="mi", approach="discrete", base=2
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_non_native_endianness_policy(require_native, caplog, measure):
    endian = array([1, 2, 1, 2, 1, 2, 1, 2], dtype=FOREIGN_INT32)
    other = array(MI_Y, dtype=int64)
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with im.backend("python"):
        expected = im.estimator(
            endian, other, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = im.estimator(
            endian, other, measure=measure, approach="discrete", base=2, **kwargs
        )
        assert_close(auto.global_val(), expected)
    assert auto.backend_used == "python"
    messages = _warning_messages(caplog, "non-native byte order")
    assert len(messages) == 1
    assert "using the Python backend instead" in messages[0]
    assert "native byte order" in messages[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("python"):
        im.estimator(
            endian, other, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()
    assert _warning_messages(caplog, "non-native byte order") == []
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-native byte order"),
    ):
        im.estimator(
            endian, other, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()


NON_CONTIGUOUS_2D = array(
    [
        [0, 1, 2, 3],
        [3, 4, 5, 6],
        [0, 1, 2, 3],
        [3, 4, 5, 6],
        [0, 1, 2, 3],
        [3, 4, 5, 6],
        [0, 1, 2, 3],
        [3, 4, 5, 6],
    ],
    dtype=int64,
)[:, ::2]


CONTIGUOUS_2D = array(
    [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
    dtype=int64,
)


@pytest.mark.parametrize(
    "measure,bad_side",
    [
        ("mi", "first"),
        ("mi", "second"),
        ("cmi", "first"),
        ("cmi", "second"),
        ("cmi", "cond"),
    ],
)
def test_noncontiguous_multidim_layout_rejected_pre_call(
    require_native, caplog, measure, bad_side
):
    data_x = array(MI_X, dtype=int64)
    data_y = array(MI_Y, dtype=int64)
    cond = array(MI_Z, dtype=int64)
    if bad_side == "first":
        data_x = NON_CONTIGUOUS_2D
        data_y = CONTIGUOUS_2D
    elif bad_side == "second":
        data_x = CONTIGUOUS_2D
        data_y = NON_CONTIGUOUS_2D
    else:
        cond = NON_CONTIGUOUS_2D
    kwargs = {"cond": cond} if measure == "cmi" else {}
    with im.backend("python"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.estimator(
            data_x, data_y, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend("auto"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        auto = im.estimator(
            data_x, data_y, measure=measure, approach="discrete", base=2, **kwargs
        )
        assert_close(auto.global_val(), expected)
    assert auto.backend_used == "python"
    layout_messages = _warning_messages(caplog, "multi-dimensional")
    assert len(layout_messages) == 1
    assert "materialize or reshape" in layout_messages[0]
    assert "tuple" in layout_messages[0]

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend("python"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            data_x, data_y, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()
    assert _warning_messages(caplog, "multi-dimensional") == []

    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="non-contiguous multi-dimensional"
        ),
    ):
        im.estimator(
            data_x, data_y, measure=measure, approach="discrete", base=2, **kwargs
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("undersampled", [None, 0.1, 2.0, 10.0])
def test_ansb_warnings_and_stderr_match_python(
    require_native, caplog, capfd, measure, undersampled
):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    extra = {} if undersampled is None else {"undersampled": undersampled}
    with caplog.at_level(logging.WARNING):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        p_global = python.global_val()
    p_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    caplog.clear()
    capfd.readouterr()

    with caplog.at_level(logging.WARNING), im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        r_global = rust.global_val()
    r_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    captured = capfd.readouterr()

    assert rust.backend_used == "rust"
    assert r_messages == p_messages
    assert_close(r_global, p_global)
    assert not any(prefix in captured.err for prefix in CORE_WARNING_PREFIXES)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("undersampled", [None, 0.1, 2.0, 10.0])
def test_ansb_no_coincidence_warnings_and_stderr_match_python(
    require_native, caplog, capfd, measure, undersampled
):
    unique_x = [1, 2, 3, 4, 5]
    unique_y = [1, 2, 3, 4, 5]
    unique_cond = [1, 2, 1, 2, 1]
    extra = {} if undersampled is None else {"undersampled": undersampled}
    kwargs = {"cond": unique_cond} if measure == "cmi" else {}
    with caplog.at_level(logging.WARNING):
        python = im.estimator(
            unique_x,
            unique_y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        p_global = python.global_val()
    p_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    caplog.clear()
    capfd.readouterr()

    with caplog.at_level(logging.WARNING), im.backend("rust"):
        rust = im.estimator(
            unique_x,
            unique_y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        r_global = rust.global_val()
    r_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    captured = capfd.readouterr()

    assert rust.backend_used == "rust"
    assert r_messages == p_messages
    assert isnan(p_global)
    assert isnan(r_global)
    assert not any(prefix in captured.err for prefix in CORE_WARNING_PREFIXES)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_chao_wang_jost_warning_matches_python(require_native, caplog, measure):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with caplog.at_level(logging.WARNING):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **kwargs,
        )
        p_global = python.global_val()
    p_messages = _warning_messages(caplog)
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **kwargs,
        )
        r_global = rust.global_val()
    r_messages = _warning_messages(caplog)
    assert rust.backend_used == "rust"
    assert r_messages == p_messages
    assert p_messages
    assert_close(r_global, p_global)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "alpha,K",
    [
        ("jeffrey", None),
        ("Jeffrey", None),
        ("JEFFREY", None),
        ("laplace", None),
        ("sch-grass", None),
        ("min-max", None),
        (0.5, None),
        (1, None),
        (2.0, None),
        (0, None),
        (0.25, None),
        (True, None),
        (False, None),
        ("jeffrey", 1),
        ("jeffrey", 2),
        ("min-max", 5),
        ("sch-grass", 10),
        (1.0, 30),
        ("jeffrey", 10**6),
    ],
)
def test_bayes_valid_parameters_route_to_rust(require_native, measure, alpha, K):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    python_global = _reference(
        measure,
        "bayes",
        (MI_X, MI_Y),
        cond=MI_Z if measure == "cmi" else None,
        base=2,
        alpha=alpha,
        K=K,
    )
    with im.backend("auto"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            K=K,
            **kwargs,
        )
        assert_close(auto.global_val(), python_global)
    assert auto.backend_used == "rust"
    with im.backend("rust"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            K=K,
            **kwargs,
        )
        assert_close(rust.global_val(), python_global)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("alpha", ["not-a-prior", "MIN-MAX"])
def test_bayes_invalid_alpha_preserves_python_error(require_native, measure, alpha):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with pytest.raises(ValueError) as python_error:
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()
    with pytest.raises(ValueError) as auto_error:
        with im.backend("auto"):
            im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            ).global_val()
    with pytest.raises(ValueError) as rust_error:
        with im.backend("rust"):
            im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            ).global_val()
    assert str(auto_error.value) == str(python_error.value)
    assert str(rust_error.value) == str(python_error.value)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_bayes_overflow_parameters_fall_back(require_native, measure):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    huge_alpha = 10**400
    with pytest.raises(OverflowError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=huge_alpha,
            **kwargs,
        ).global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=huge_alpha,
            **kwargs,
        )
        with pytest.raises(OverflowError):
            auto.global_val()
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=huge_alpha,
            **kwargs,
        ).global_val()

    huge_k = 10**30
    python_global = _reference(
        measure,
        "bayes",
        (MI_X, MI_Y),
        cond=MI_Z if measure == "cmi" else None,
        base=2,
        alpha="jeffrey",
        K=huge_k,
    )
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha="jeffrey",
            K=huge_k,
            **kwargs,
        )
        assert_close(auto.global_val(), python_global)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha="jeffrey",
            K=huge_k,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_bayes_max_int64_alpha_falls_back_nan(require_native, measure):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    alpha = 2**63 - 1
    with errstate(invalid="ignore", divide="ignore"):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        )
        p_global = python.global_val()
        assert isnan(p_global)
        with im.backend("auto"):
            auto = im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            )
            r_global = auto.global_val()
        assert isnan(r_global)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("alpha", [2**63, 10**30, 10**100])
def test_bayes_large_int_alpha_preserves_python_overflow(
    require_native, measure, alpha
):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with pytest.raises(OverflowError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        )
        with pytest.raises(OverflowError):
            auto.global_val()
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("alpha", [-1, nan, float("inf"), 1e308])
def test_bayes_nonfinite_or_negative_alpha_falls_back(require_native, measure, alpha):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with errstate(invalid="ignore", divide="ignore"):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        )
        p_global = python.global_val()
        with im.backend("auto"):
            auto = im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            )
            r_global = auto.global_val()
        assert auto.backend_used == "python"
        if isnan(p_global):
            assert isnan(r_global)
        else:
            assert_close(r_global, p_global)
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()


def test_nsb_remains_on_python(require_native):
    for measure in ("mi", "cmi"):
        kwargs = {"cond": MI_Z} if measure == "cmi" else {}
        python = im.estimator(
            MI_X, MI_Y, measure=measure, approach="nsb", base=2, **kwargs
        )
        p_global = python.global_val()
        with im.backend("auto"):
            auto = im.estimator(
                MI_X, MI_Y, measure=measure, approach="nsb", base=2, **kwargs
            )
            assert_close(auto.global_val(), p_global)
        assert auto.backend_used == "python"
        with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
            im.estimator(
                MI_X, MI_Y, measure=measure, approach="nsb", base=2, **kwargs
            ).global_val()


def test_direct_descriptor_abi_all_approaches(require_native):
    arrays = (array(MI_X, dtype=int64), array(MI_Y, dtype=int64))
    cond_values = array(MI_Z, dtype=int64)
    series_wire = tuple(_descriptor_wire(values) for values in arrays)
    cond_wire = _descriptor_wire(cond_values)
    for public, kwargs in MI_APPROACHES:
        approach = _capacity_approach(public)
        extra = ()
        if approach == "bayes":
            extra = ("jeffrey", 0.0, None)
        method = getattr(require_native, f"mi_discrete_{approach}_global")
        direct = method(series_wire, *extra)
        if isinstance(direct, tuple):
            direct = direct[0]
        expected = _reference("mi", public, arrays, base=np_e, **kwargs)
        assert_close(direct, expected)

        cmi_method = getattr(require_native, f"cmi_discrete_{approach}_global")
        direct_cmi = cmi_method(series_wire, cond_wire, *extra)
        if isinstance(direct_cmi, tuple):
            direct_cmi = direct_cmi[0]
        expected_cmi = _reference(
            "cmi", public, arrays, cond=cond_values, base=np_e, **kwargs
        )
        assert_close(direct_cmi, expected_cmi)

        if public in LOCAL_APPROACHES:
            local_method = getattr(require_native, f"mi_discrete_{approach}_local")
            out = full(len(MI_X), 424242.0, dtype=float64)
            scaled_global = local_method(series_wire, int(out.ctypes.data), 1.0)
            expected_local = _reference(
                "mi", public, arrays, base=np_e, local=True, **kwargs
            )[1]
            assert_close(out, expected_local)
            assert_close(scaled_global, expected)

            cmi_local = getattr(require_native, f"cmi_discrete_{approach}_local")
            cmi_out = full(len(MI_X), 424242.0, dtype=float64)
            cmi_global = cmi_local(
                series_wire, cond_wire, int(cmi_out.ctypes.data), 1.0
            )
            expected_cmi_local = _reference(
                "cmi",
                public,
                arrays,
                cond=cond_values,
                base=np_e,
                local=True,
                **kwargs,
            )[1]
            assert_close(cmi_out, expected_cmi_local)
            assert_close(cmi_global, expected_cmi)


def test_direct_metadata_contracts_and_descriptor_validation(require_native):
    arrays = (array(MI_X, dtype=int64), array(MI_Y, dtype=int64))
    cond_values = array(MI_Z, dtype=int64)
    short_values = array(MI_X[:4], dtype=int64)
    series_wire = tuple(_descriptor_wire(values) for values in arrays)
    cond_wire = _descriptor_wire(cond_values)

    mi_ansb = require_native.mi_discrete_ansb_global(series_wire)
    assert len(mi_ansb) == 2
    assert len(mi_ansb[1]) == len(arrays) + 1
    cmi_ansb = require_native.cmi_discrete_ansb_global(series_wire, cond_wire)
    assert len(cmi_ansb) == 2
    assert len(cmi_ansb[1]) == 4
    mi_cwj = require_native.mi_discrete_chao_wang_jost_global(series_wire)
    assert len(mi_cwj) == 2
    assert len(mi_cwj[1]) == len(arrays) + 1
    cmi_cwj = require_native.cmi_discrete_chao_wang_jost_global(series_wire, cond_wire)
    assert len(cmi_cwj) == 2
    assert len(cmi_cwj[1]) == 4

    short_wire = _descriptor_wire(short_values)
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.mi_discrete_mle_global((series_wire[0], short_wire))
    with pytest.raises(ValueError, match="exactly two data arrays"):
        require_native.cmi_discrete_mle_global(
            (series_wire[0], series_wire[1], cond_wire), cond_wire
        )


def test_mi_runtime_error_does_not_fall_back(monkeypatch):
    class BrokenNative(FakeLazyNative):
        CAPABILITIES = ("mi.discrete.mle.global", "mi.discrete.mle.local")

        def mi_discrete_mle_global(self, series_args):
            raise RuntimeError("mi native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with im.backend("auto"):
        estimator = im.estimator(MI_X, MI_Y, measure="mi", approach="discrete")
        with pytest.raises(RuntimeError, match="mi native failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


def test_prepare_mi_series_helper_edges():
    cmi_bad = SimpleNamespace(
        data=(array([1, 2]), array([1, 2]), array([1, 2])),
        cond=array([1, 2]),
        base="e",
    )
    assert (
        discrete_mi_cmi._prepare_mi_series(cmi_bad, True)
        is discrete_mi_cmi.NOT_APPLICABLE
    )

    empty = SimpleNamespace(data=(), base="e")
    assert (
        discrete_mi_cmi._prepare_mi_series(empty, False)
        is discrete_mi_cmi.NOT_APPLICABLE
    )

    bad_base = SimpleNamespace(
        data=(array([1, 2], dtype=int64), array([1, 2], dtype=int64)),
        base=0,
    )
    assert (
        discrete_mi_cmi._prepare_mi_series(bad_base, False)
        is discrete_mi_cmi.NOT_APPLICABLE
    )

    mismatched = SimpleNamespace(
        data=(array([1, 2], dtype=int64), array([1, 2, 3], dtype=int64)),
        base="e",
    )
    rejection = discrete_mi_cmi._prepare_mi_series(mismatched, False)
    assert isinstance(rejection, discrete_mi_cmi.DescriptorRejection)
    assert "equally sized" in rejection.reason

    prepared_bad = SimpleNamespace(
        data=(array([1.0, 2.0]), array([1.0, 2.0])),
        base="e",
        alpha="jeffrey",
        K=None,
    )
    rejection = discrete_mi_cmi._prepare_mi_series(prepared_bad, False)
    assert isinstance(rejection, discrete_mi_cmi.DescriptorRejection)
    assert "does not support label dtype" in rejection.reason

    params_bad = SimpleNamespace(
        data=(array([1, 2], dtype=int64), array([1, 2], dtype=int64)),
        base="e",
        alpha=-1,
        K=None,
    )
    assert (
        discrete_mi_cmi._prepare_bayes_mi(params_bad, False)
        is discrete_mi_cmi.NOT_APPLICABLE
    )


def test_descriptor_rejections_are_shared_types():
    rejection = discrete_variable_descriptor(array([1.0, 2.0]))
    assert isinstance(rejection, DescriptorRejection)
    descriptor = discrete_variable_descriptor(array([1, 2], dtype=int32))
    assert isinstance(descriptor, NativeGroup)
    assert isinstance(descriptor.arrays[0], NativeArray)


@pytest.mark.parametrize(
    "measure,approach,kwargs,arrays,cond",
    [
        (
            "mi",
            "ansb",
            {"undersampled": 0.1},
            (MI_X, MI_Y, MI_Z),
            None,
        ),
        (
            "cmi",
            "ansb",
            {"undersampled": 0.1},
            (MI_X, MI_Y),
            JOINT_COND,
        ),
        (
            "mi",
            "chao_wang_jost",
            {},
            (MI_X, MI_Y, MI_Z),
            None,
        ),
        (
            "cmi",
            "chao_wang_jost",
            {},
            (MI_X, MI_Y),
            JOINT_COND,
        ),
    ],
)
def test_warning_metadata_multi_variable_and_joint_condition_parity(
    require_native, caplog, measure, approach, kwargs, arrays, cond
):
    extra = {"cond": cond} if cond is not None else {}
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        python = im.estimator(
            *arrays,
            measure=measure,
            approach=approach,
            base=2,
            **extra,
            **kwargs,
        )
        python_value = python.global_val()
    if approach == "chao_wang_jost":
        python_messages = _warning_messages(caplog, "no singletons and doubletons")
    else:
        python_messages = [
            m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)
        ]
    caplog.clear()

    with (
        caplog.at_level(logging.WARNING),
        im.backend("rust"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        rust = im.estimator(
            *arrays,
            measure=measure,
            approach=approach,
            base=2,
            **extra,
            **kwargs,
        )
        rust_value = rust.global_val()
    if approach == "chao_wang_jost":
        rust_messages = _warning_messages(caplog, "no singletons and doubletons")
    else:
        rust_messages = [
            m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)
        ]
    assert rust.backend_used == "rust"
    assert rust_messages == python_messages
    assert_close(rust_value, python_value)


@pytest.mark.parametrize("base", [2, 10])
def test_direct_local_writes_scaled_locals_in_one_pass(require_native, base):
    arrays = (array(MI_X, dtype=int64), array(MI_Y, dtype=int64))
    cond_values = array(MI_Z, dtype=int64)
    series_wire = tuple(_descriptor_wire(values) for values in arrays)
    cond_wire = _descriptor_wire(cond_values)
    scale = common.entropy_scale(base)
    expected_mi_global, expected_mi_local = _reference(
        "mi", "discrete", arrays, base=base, local=True
    )
    expected_cmi_global, expected_cmi_local = _reference(
        "cmi", "discrete", arrays, cond=cond_values, base=base, local=True
    )
    mi_output = full(len(MI_X), 424242.0, dtype=float64)
    mi_global = require_native.mi_discrete_mle_local(
        series_wire, int(mi_output.ctypes.data), scale
    )
    cmi_output = full(len(MI_X), 424242.0, dtype=float64)
    cmi_global = require_native.cmi_discrete_mle_local(
        series_wire, cond_wire, int(cmi_output.ctypes.data), scale
    )
    assert_close(mi_output, expected_mi_local)
    assert_close(mi_global, expected_mi_global)
    assert_close(cmi_output, expected_cmi_local)
    assert_close(cmi_global, expected_cmi_global)


SKEWED_X = array([0] * 120 + [1] * 60 + [2] * 20, dtype=int64)
SKEWED_Y = array([0] * 80 + [1] * 55 + [2] * 40 + [3] * 25, dtype=int64)
SKEWED_Z = array([0] * 140 + [1] * 40 + [2] * 20, dtype=int64)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("base", ["e", 2])
def test_shrink_skewed_global_matches_python(require_native, measure, base):
    arrays = (SKEWED_X, SKEWED_Y)
    python_global = _reference(
        measure,
        "shrink",
        arrays,
        cond=SKEWED_Z if measure == "cmi" else None,
        base=base,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure,
            "shrink",
            arrays,
            cond=SKEWED_Z if measure == "cmi" else None,
            base=base,
        )
        assert_close(estimator.global_val(), python_global)
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("flow", ["local", "local_first", "global_then_local"])
@pytest.mark.parametrize("base", ["e", 2])
def test_shrink_skewed_local_and_lazy_flows_match_python(
    require_native, measure, flow, base
):
    arrays = (SKEWED_X, SKEWED_Y)
    cond = SKEWED_Z if measure == "cmi" else None
    python_global, python_local = _reference(
        measure, "shrink", arrays, cond=cond, base=base, local=True
    )
    estimator, global_value, local_values = _exercise_native_flow(
        measure, "shrink", arrays, flow, base=base, cond=cond
    )
    assert estimator.backend_used == "rust"
    assert_close(global_value, python_global)
    assert_close(local_values, python_local)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_nonuniform_all_approaches_global_parity(
    require_native, measure, approach, kwargs
):
    arrays = (SKEWED_X, SKEWED_Y)
    cond = SKEWED_Z if measure == "cmi" else None
    python_global = _reference(measure, approach, arrays, cond=cond, base=2, **kwargs)
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _native_estimator(
            measure, approach, arrays, cond=cond, base=2, **kwargs
        )
        assert_close(estimator.global_val(), python_global)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "cond",
    [
        [0, 0, 0, 0, 1, 1, 1, 1],
        (
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 1, 1, 0, 1, 1, 0],
        ),
    ],
    ids=["list", "tuple-of-lists"],
)
def test_cmi_mle_list_and_tuple_list_conditions_native_parity(require_native, cond):
    arrays = (MI_X, MI_Y)
    python_global, python_local = _reference(
        "cmi", "discrete", arrays, cond=cond, base=2, local=True
    )
    with im.backend("rust"):
        rust = _native_estimator("cmi", "discrete", arrays, cond=cond, base=2)
        assert_close(rust.global_val(), python_global)
        assert_close(rust.local_vals(), python_local)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize("approach,kwargs", [("miller_madow", {}), ("shrink", {})])
def test_cmi_local_approaches_list_condition_native_parity(
    require_native, approach, kwargs
):
    arrays = (MI_X, MI_Y)
    cond = [0, 0, 0, 0, 1, 1, 1, 1]
    python_global, python_local = _reference(
        "cmi", approach, arrays, cond=cond, base=2, local=True, **kwargs
    )
    with im.backend("rust"):
        rust = _native_estimator("cmi", approach, arrays, cond=cond, base=2, **kwargs)
        assert_close(rust.global_val(), python_global)
        assert_close(rust.local_vals(), python_local)
    assert rust.backend_used == "rust"


def test_cmi_bayes_list_condition_native_parity(require_native):
    arrays = (MI_X, MI_Y)
    cond = [0, 0, 0, 0, 1, 1, 1, 1]
    python_global = _reference(
        "cmi",
        "bayes",
        arrays,
        cond=cond,
        base=2,
        alpha="jeffrey",
    )
    with im.backend("rust"):
        rust = _native_estimator(
            "cmi",
            "bayes",
            arrays,
            cond=cond,
            base=2,
            alpha="jeffrey",
        )
        assert_close(rust.global_val(), python_global)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize(
    "approach,kwargs", [("shrink", {}), ("bayes", {"alpha": "jeffrey"})]
)
def test_cmi_generic_list_of_lists_condition_native_parity(
    require_native, approach, kwargs
):
    arrays = (MI_X, MI_Y)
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
    python_global = _reference("cmi", approach, arrays, cond=cond, base=2, **kwargs)
    with im.backend("rust"):
        rust = _native_estimator("cmi", approach, arrays, cond=cond, base=2, **kwargs)
        assert_close(rust.global_val(), python_global)
    assert rust.backend_used == "rust"


def test_cmi_mle_list_of_lists_condition_preserves_python_error(require_native):
    arrays = (MI_X, MI_Y)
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
    with (
        im.backend("python"),
        pytest.raises(
            ValueError, match="conditioning variable must be one-dimensional"
        ),
    ):
        _native_estimator("cmi", "discrete", arrays, cond=cond, base=2).global_val()
    with (
        im.backend("auto"),
        pytest.raises(
            ValueError, match="conditioning variable must be one-dimensional"
        ),
    ):
        _native_estimator("cmi", "discrete", arrays, cond=cond, base=2).global_val()
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="one-dimensional conditioning"
        ),
    ):
        _native_estimator("cmi", "discrete", arrays, cond=cond, base=2).global_val()


def test_raw_data_and_condition_helper_edges():
    assert discrete_mi_cmi._raw_data_arrays(SimpleNamespace()) is None
    assert discrete_mi_cmi._raw_data_arrays(SimpleNamespace(data=[1, 2])) == (1, 2)
    raw = (array([1, 2], dtype=int64),)
    assert (
        discrete_mi_cmi._raw_data_arrays(
            SimpleNamespace(_native_raw_inputs=lambda: raw)
        )
        is raw
    )
    cond = array([0, 1], dtype=int64)
    assert discrete_mi_cmi._raw_cond(SimpleNamespace(cond=cond)) is cond
    assert (
        discrete_mi_cmi._raw_cond(SimpleNamespace(_native_cond_input=lambda: cond))
        is cond
    )
    assert discrete_mi_cmi._array_rows(()) == 0
    assert discrete_mi_cmi._array_rows((array([1, 2, 3]),)) == 3
    assert discrete_mi_cmi._array_rows(array([1, 2])) == 2
    assert discrete_mi_cmi._condition_ndim((array([1]),)) is None
    assert discrete_mi_cmi._condition_ndim(array([[1, 2]])) == 2
    assert discrete_mi_cmi._condition_ndim([1, 2]) is None


def test_missing_observations_reason_helper_edges():
    class RawNone:
        @staticmethod
        def _native_raw_inputs():
            return None

    expected = (
        "Native discrete estimator requires observations, not counts or probabilities."
    )
    assert discrete_mi_cmi._missing_observations_reason(RawNone()) == expected
    assert discrete_mi_cmi._missing_observations_reason(SimpleNamespace()) == expected


def test_validate_mi_and_cmi_helper_rejections():
    raw_pair = (array([1, 2], dtype=int64), array([1, 2], dtype=int64))
    raw_one = (array([1, 2], dtype=int64),)

    bad_base = SimpleNamespace(base=0, _native_raw_inputs=lambda: raw_pair)
    assert discrete_mi_cmi._validate_mi(bad_base) == (
        "Native discrete mutual information requires a positive base other than 1."
    )
    one_array = SimpleNamespace(base="e", _native_raw_inputs=lambda: raw_one)
    assert discrete_mi_cmi._validate_mi(one_array) == (
        "Native discrete mutual information requires at least two data arrays."
    )
    missing = SimpleNamespace(base="e", _native_raw_inputs=lambda: None)
    assert discrete_mi_cmi._validate_mi(missing) == (
        "Native discrete estimator requires observations, not counts or probabilities."
    )
    assert discrete_mi_cmi._validate_dedicated_mi(bad_base) == (
        "Native discrete mutual information requires a positive base other than 1."
    )
    mixed = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: (
            array([1, 2], dtype=int64),
            array([[1, 2], [3, 4]], dtype=int64),
        ),
    )
    assert "mixed one-dimensional" in discrete_mi_cmi._validate_dedicated_mi(mixed)

    assert discrete_mi_cmi._validate_cmi(bad_base) == (
        "Native discrete conditional mutual information requires a positive base "
        "other than 1."
    )
    cmi_missing = SimpleNamespace(base="e", _native_raw_inputs=lambda: None)
    assert discrete_mi_cmi._validate_cmi(cmi_missing) == (
        "Native discrete estimator requires observations, not counts or probabilities."
    )
    cmi_one = SimpleNamespace(base="e", _native_raw_inputs=lambda: raw_one)
    assert discrete_mi_cmi._validate_cmi(cmi_one) == (
        "Native discrete conditional mutual information requires exactly two "
        "data arrays plus the conditioning data."
    )
    cmi_no_cond = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        _native_cond_input=lambda: None,
    )
    assert discrete_mi_cmi._validate_cmi(cmi_no_cond) == (
        "Native discrete conditional mutual information requires conditioning data."
    )
    cmi_list_2d = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        _cond_joint_supported=False,
        _native_cond_input=lambda: array([[0, 0], [1, 1]], dtype=int64),
    )
    assert discrete_mi_cmi._validate_cmi(cmi_list_2d) == (
        "Native discrete conditional mutual information requires a "
        "one-dimensional conditioning variable."
    )


def test_validate_miller_madow_cmi_helper_edges():
    raw_pair = (array([1, 2], dtype=int64), array([1, 2], dtype=int64))
    valid = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        _native_cond_input=lambda: array([0, 1], dtype=int64),
    )
    assert discrete_mi_cmi._validate_miller_madow_cmi(valid) is None
    bad_base = SimpleNamespace(
        base=0,
        _native_raw_inputs=lambda: raw_pair,
        _native_cond_input=lambda: array([0, 1], dtype=int64),
    )
    assert discrete_mi_cmi._validate_miller_madow_cmi(bad_base) == (
        "Native discrete conditional mutual information requires a positive base "
        "other than 1."
    )
    cond_2d = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        _native_cond_input=lambda: array([[0, 0], [1, 1]], dtype=int64),
    )
    assert discrete_mi_cmi._validate_miller_madow_cmi(cond_2d) == (
        "Native discrete Miller-Madow conditional mutual information requires a "
        "one-dimensional conditioning variable."
    )
    cond_tuple = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        _native_cond_input=lambda: (array([0, 1], dtype=int64),),
    )
    assert discrete_mi_cmi._validate_miller_madow_cmi(cond_tuple) == (
        "Native discrete Miller-Madow conditional mutual information requires a "
        "one-dimensional conditioning variable."
    )


def test_bayes_validation_helper_edges():
    raw_pair = (array([1, 2], dtype=int64), array([1, 2], dtype=int64))
    cond = array([0, 1], dtype=int64)

    def make(**attrs):
        base = {
            "base": "e",
            "_native_raw_inputs": lambda: raw_pair,
            "_native_cond_input": lambda: cond,
            "alpha": "jeffrey",
            "K": None,
        }
        base.update(attrs)
        return SimpleNamespace(**base)

    params, reason = discrete_mi_cmi._bayes_parameters(make(), True)
    assert params is not None
    assert reason is None
    no_cond = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        alpha="jeffrey",
        K=None,
        _native_cond_input=lambda: None,
    )
    params, reason = discrete_mi_cmi._bayes_parameters(no_cond, True)
    assert params is not None
    assert reason is None
    huge_alpha = SimpleNamespace(
        base="e",
        _native_raw_inputs=lambda: raw_pair,
        alpha=10**400,
        K=None,
    )
    params, reason = discrete_mi_cmi._bayes_parameters(huge_alpha, False)
    assert params is None
    assert "cannot represent this alpha in f64" in reason

    bad_base = make(base=0)
    assert "positive base" in discrete_mi_cmi._validate_bayes_mi(bad_base)
    assert "positive base" in discrete_mi_cmi._validate_bayes_cmi(bad_base)
    negative_alpha = make(alpha=-1)
    assert "finite non-negative numeric alpha" in (
        discrete_mi_cmi._validate_bayes_mi(negative_alpha)
    )
    assert "finite non-negative numeric alpha" in (
        discrete_mi_cmi._validate_bayes_cmi(negative_alpha)
    )


def test_prepare_mi_series_condition_and_bayes_edges():
    raw_pair = (array([1, 2], dtype=int64), array([1, 2], dtype=int64))
    raw_none = SimpleNamespace(base="e", _native_raw_inputs=lambda: None)
    assert (
        discrete_mi_cmi._prepare_mi_series(raw_none, False)
        is discrete_mi_cmi.NOT_APPLICABLE
    )
    cmi_no_cond = SimpleNamespace(
        base="e",
        data=raw_pair,
        _native_cond_input=lambda: None,
    )
    assert (
        discrete_mi_cmi._prepare_mi_series(cmi_no_cond, True)
        is discrete_mi_cmi.NOT_APPLICABLE
    )
    cmi_bad_data = SimpleNamespace(
        base="e",
        data=(array([1.0, 2.0]), array([1, 2], dtype=int64)),
        cond=array([0, 1], dtype=int64),
    )
    rejection = discrete_mi_cmi._prepare_mi_series(cmi_bad_data, True)
    assert isinstance(rejection, DescriptorRejection)
    assert "does not support label dtype" in rejection.reason
    cmi_bad_cond = SimpleNamespace(
        base="e",
        data=raw_pair,
        cond=array([0.0, 1.0]),
    )
    rejection = discrete_mi_cmi._prepare_mi_series(cmi_bad_cond, True)
    assert isinstance(rejection, DescriptorRejection)
    assert "does not support label dtype" in rejection.reason
    cmi_mismatch = SimpleNamespace(
        base="e",
        data=raw_pair,
        cond=array([0, 1, 2], dtype=int64),
    )
    rejection = discrete_mi_cmi._prepare_mi_series(cmi_mismatch, True)
    assert isinstance(rejection, DescriptorRejection)
    assert "equally sized arrays" in rejection.reason

    bayes_not_prepared = SimpleNamespace(
        base="e",
        data=(array([1, 2], dtype=int64),),
        alpha="jeffrey",
        K=None,
    )
    assert (
        discrete_mi_cmi._prepare_bayes_mi(bayes_not_prepared, False)
        is discrete_mi_cmi.NOT_APPLICABLE
    )


def test_discrete_cmi_condition_validation_errors():
    data_x = array([0, 1, 0, 1], dtype=int64)
    data_y = array([0, 1, 1, 0], dtype=int64)
    cond_3d = array([[[0], [0]], [[1], [1]], [[0], [0]], [[1], [1]]], dtype=int64)
    with pytest.raises(ValueError, match="numpy array or tuple of arrays"):
        im.estimator(data_x, data_y, measure="cmi", approach="discrete", cond=())
    with pytest.raises(ValueError, match="1D or 2D"):
        im.estimator(
            data_x,
            data_y,
            measure="cmi",
            approach="discrete",
            cond=(array([0, 1, 0, 1], dtype=int64), cond_3d),
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        im.estimator(data_x, data_y, measure="cmi", approach="discrete", cond=cond_3d)
    with pytest.raises(ValueError, match="All elements of a joint random variable"):
        im.estimator(
            data_x,
            data_y,
            measure="cmi",
            approach="discrete",
            cond=(
                array([0, 1, 0, 1], dtype=int64),
                array([0, 1, 0], dtype=int64),
            ),
        )


def test_discrete_cmi_condition_property_setter_and_dtype_helpers():
    data_x = array([0, 1, 0, 1], dtype=int64)
    data_y = array([0, 1, 1, 0], dtype=int64)
    estimator = im.estimator(
        data_x,
        data_y,
        measure="cmi",
        approach="discrete",
        cond=array([0, 0, 1, 1], dtype=int64),
    )
    estimator.cond = [1.0, 2.0, 1.0, 2.0]
    assert_close(estimator.cond, array([1.0, 2.0, 1.0, 2.0]))
    assert str(estimator._conditional_float_dtype()) == "float64"
    estimator.cond = [1, 2, 1, 2]
    assert estimator._native_cond_input() == [1, 2, 1, 2]
    assert estimator._conditional_float_dtype() is None

    mi_estimator = im.estimator(data_x, data_y, measure="mi", approach="discrete")
    with pytest.raises(AttributeError, match="Conditional data is not available"):
        _ = mi_estimator.cond
    assert not hasattr(mi_estimator, "cond")


@pytest.mark.parametrize("approach", ["discrete", "miller_madow"])
def test_discrete_mi_float_array_warnings_pure(caplog, approach):
    data_x = array([1.0, 2.0, 1.0, 2.0], dtype=float64)
    data_y = array([1, 2, 1, 2], dtype=int64)
    with caplog.at_level(logging.WARNING):
        im.estimator(data_x, data_y, measure="mi", approach=approach)
    assert any(
        "The data looks like a float array" in message
        for message in _warning_messages(caplog)
    )
    caplog.clear()
    cond = array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0], dtype=float64)
    with caplog.at_level(logging.WARNING):
        im.estimator(MI_X, MI_Y, measure="cmi", approach=approach, cond=cond)
    assert any(
        "The conditional data looks like a float array" in message
        for message in _warning_messages(caplog)
    )


@pytest.mark.parametrize("group_stats", [[(1, 2, 3)], [1]])
def test_mi_chao_wang_jost_invalid_native_metadata(monkeypatch, group_stats):
    class BadCwjNative(FakeLazyNative):
        CAPABILITIES = ("mi.discrete.chao_wang_jost.global",)

        def mi_discrete_chao_wang_jost_global(self, series_args):
            return 1.0, group_stats

    monkeypatch.setattr(common, "load_native", lambda: BadCwjNative())
    with (
        im.backend("rust"),
        pytest.raises(RuntimeError, match=r"\(f1, f2\) pairs"),
    ):
        im.estimator(MI_X, MI_Y, measure="mi", approach="chao_wang_jost").global_val()


def test_direct_series_container_validation(require_native):
    x = array(MI_X, dtype=int64)
    y = array(MI_Y, dtype=int64)
    group_x = _descriptor_wire(x)
    group_y = _descriptor_wire(y)
    expected = _reference("mi", "discrete", (x, y), base=np_e)
    assert_close(
        require_native.mi_discrete_mle_global([group_x, group_y]),
        expected,
    )
    with pytest.raises(ValueError, match="At least one data buffer"):
        require_native.mi_discrete_mle_global(())
    with pytest.raises(ValueError, match="At least one data buffer"):
        require_native.mi_discrete_mle_global([])
    with pytest.raises(ValueError, match="tuple or list of variable groups"):
        require_native.mi_discrete_mle_global(123)
    with pytest.raises(ValueError, match="descriptor"):
        require_native.mi_discrete_mle_global([123])
