"""Real-extension integration tests for migrated discrete entropy/cross ABI."""

import sys

import pytest
from numpy import (
    array,
    bool_,
    dtype as np_dtype,
    frombuffer,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends.descriptors import (
    DTypeCode,
    discrete_array_descriptor,
    typed_array_descriptor,
)
from infomeasure.utils.exceptions import UnsupportedBackendOperationError
from tests.backends.fake_native import FakeLazyNative


DATA = array([1, 1, 2, 3, 3, 4, 5], dtype=int64)
P_CROSS = array([1, 1, 2, 2, 3, 3, 3, 4], dtype=int64)
Q_CROSS = array([2, 3, 3, 5, 6], dtype=int64)
NON_CONTIGUOUS_2D = array([[0, 1, 2], [3, 4, 5], [3, 4, 5], [0, 1, 2]], dtype=int64)[
    :, ::2
]
SUPPORTED_DTYPES = (
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    bool_,
)


def _python_reference(data, *, base="e", local=False):
    with im.backend("python"):
        estimator = im.estimator(data, measure="h", approach="discrete", base=base)
        if local:
            return estimator.local_vals()
        return estimator.global_val()


def _python_cross_reference(p, q, *, base="e"):
    with im.backend("python"):
        return im.cross_entropy(p, q, approach="discrete", base=base)


def test_native_mle_capabilities_and_direct_abi(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "entropy.discrete.mle.global",
        "entropy.discrete.mle.local",
        "cross_entropy.discrete.mle.global",
    } <= capabilities
    assert "entropy.discrete.mle" not in capabilities
    assert "cross_entropy.discrete.mle" not in capabilities
    assert not hasattr(require_native, "discrete_entropy_mle")
    assert not hasattr(require_native, "discrete_cross_entropy_mle")

    p = array([1, 2, 1], dtype=int64)
    q = array([3, 4], dtype=int64)
    p_descriptor = (discrete_array_descriptor(p).wire,)
    q_descriptor = (discrete_array_descriptor(q).wire,)
    assert discrete_array_descriptor(p).dtype_code == DTypeCode.INT64
    value, common_support = require_native.discrete_cross_entropy_mle_global(
        p_descriptor,
        q_descriptor,
    )
    assert isinstance(value, float)
    assert common_support is False

    same_q = array([1, 2], dtype=int64)
    value, common_support = require_native.discrete_cross_entropy_mle_global(
        p_descriptor,
        (discrete_array_descriptor(same_q).wire,),
    )
    assert common_support is True
    assert value >= 0.0

    float_descriptor = (typed_array_descriptor(array([1.0, 2.0])).wire,)
    with pytest.raises(ValueError, match="Unsupported discrete label dtype"):
        require_native.discrete_entropy_mle_global(float_descriptor)
    with pytest.raises(ValueError, match="must not be empty"):
        require_native.discrete_entropy_mle_global(
            ((int(p.ctypes.data), 0, 1, 5, 8, 0),)
        )
    with pytest.raises(ValueError, match="must not be null"):
        require_native.discrete_entropy_mle_global(((0, 1, 1, 5, 8, 0),))


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("flow", ["global_first", "local_first"])
def test_native_mle_entropy_dtype_flows(require_native, prep_guard, dtype, flow):
    if dtype is bool_:
        data = array([True, False, True, True, False, True], dtype=dtype)
    elif dtype(0).dtype.kind == "i" and dtype(0).dtype.itemsize < 8:
        data = array([0, 1, 2, -1, 1, 0, 2], dtype=dtype)
    else:
        data = array([0, 1, 2, 1, 0, 2, 2], dtype=dtype)

    expected_global = _python_reference(data)
    expected_local = _python_reference(data, local=True)
    prep_guard()

    with im.backend("auto"):
        estimator = im.estimator(data, measure="h", approach="discrete")
        if flow == "global_first":
            assert_allclose(estimator.global_val(), expected_global)
            assert estimator.res_local is None
            assert_allclose(estimator.local_vals(), expected_local)
        else:
            assert_allclose(estimator.local_vals(), expected_local)
            assert_allclose(estimator.global_val(), expected_global)

    assert estimator.backend_used == "rust"
    assert_allclose(estimator.global_val(), expected_global)
    assert_allclose(estimator.local_vals(), expected_local)


@pytest.mark.parametrize("base", ["e", 2, 10, 0])
@pytest.mark.parametrize("flow", ["global_first", "local_first"])
def test_native_mle_entropy_base_semantics(require_native, prep_guard, base, flow):
    expected_global = _python_reference(DATA, base=base)
    expected_local = _python_reference(DATA, base=base, local=True)
    prep_guard()

    with im.backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach="discrete", base=base)
        if flow == "global_first":
            global_value = estimator.global_val()
        else:
            local_values = estimator.local_vals()
            global_value = estimator.global_val()

    assert estimator.backend_used == "rust"
    if flow == "global_first":
        assert_allclose(global_value, expected_global)
        local_values = estimator.local_vals()
    assert_allclose(local_values, expected_local)
    assert_allclose(global_value, expected_global)
    if base == 0:
        assert global_value == 0.0
        assert_allclose(local_values, zeros(len(DATA)))


@pytest.mark.parametrize(
    "p_dtype,q_dtype",
    [
        (int64, int64),
        (int8, uint64),
        (uint8, uint16),
        (bool_, int64),
        (int32, uint32),
    ],
)
def test_native_cross_entropy_mle_supported_dtypes(
    require_native, prep_guard, p_dtype, q_dtype
):
    if p_dtype is bool_:
        p = array([True, False, True, True], dtype=p_dtype)
    else:
        p = array([1, 1, 2, 3], dtype=p_dtype)
    q = array([1, 2, 2, 4], dtype=q_dtype)
    expected = _python_cross_reference(p, q)
    prep_guard()

    with im.backend("auto"):
        estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = estimator.global_val()

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)


def test_native_cross_entropy_support_status_and_warnings(
    require_native, prep_guard, caplog
):
    prep_guard()
    disjoint_p = array([1, 2], dtype=int64)
    disjoint_q = array([3, 4], dtype=int64)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("rust"):
        disjoint = im.estimator(
            disjoint_p,
            disjoint_q,
            measure="cross_entropy",
            approach="discrete",
        )
        value = disjoint.global_val()
    assert value == 0.0
    assert disjoint.backend_used == "rust"
    assert any(
        "No common support between the two distributions." in record.message
        for record in caplog.records
    )

    constant = array([2, 2], dtype=int64)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("rust"):
        shared = im.estimator(
            constant, constant, measure="cross_entropy", approach="discrete"
        )
        shared_value = shared.global_val()
    assert shared_value == 0.0
    assert shared.backend_used == "rust"
    assert not [
        record for record in caplog.records if "No common support" in record.message
    ]


def test_native_mle_unsupported_inputs_fall_back_to_python(require_native):
    cases = [
        array(["b", "a", "b", "c"], dtype=object),
        array([1.0, 2.0, 1.0, 3.0]),
        NON_CONTIGUOUS_2D,
        array([1, 2, 1], dtype=np_dtype(">i4" if sys.byteorder == "little" else "<i4")),
        (
            array([1, 2, 1, 2], dtype=int64),
            NON_CONTIGUOUS_2D,
        ),
    ]
    for data in cases:
        with im.backend("python"):
            expected = im.entropy(data, approach="discrete")
        with im.backend("auto"):
            estimator = im.estimator(data, measure="h", approach="discrete")
            value = estimator.global_val()
        assert_allclose(value, expected)
        assert estimator.backend_used == "python"
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.estimator(data, measure="h", approach="discrete").global_val()

    cross_cases = [
        (array([1.0, 2.0, 1.0]), array([2.0, 1.0, 1.0])),
        (NON_CONTIGUOUS_2D, array([1, 2, 2, 1], dtype=int64)),
        (
            array(
                [1, 2, 1], dtype=np_dtype(">i4" if sys.byteorder == "little" else "<i4")
            ),
            array([1, 2], dtype=int64),
        ),
    ]
    for p, q in cross_cases:
        expected = _python_cross_reference(p, q)
        with im.backend("auto"):
            estimator = im.estimator(p, q, measure="cross_entropy", approach="discrete")
            value = estimator.global_val()
        assert_allclose(value, expected)
        assert estimator.backend_used == "python"
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.estimator(
                p, q, measure="cross_entropy", approach="discrete"
            ).global_val()


def test_native_mle_unaligned_input_falls_back_to_python(require_native):
    raw = bytearray(64)
    base = frombuffer(raw, dtype=uint8).ctypes.data
    offset = next(i for i in (1, 2, 3) if (base + i) % 4 != 0)
    data = frombuffer(raw, dtype=int32, offset=offset, count=4)
    data[:] = [1, 2, 1, 2]
    assert not data.flags.aligned

    with im.backend("python"):
        expected = im.entropy(data, approach="discrete")
    with im.backend("auto"):
        estimator = im.estimator(data, measure="h", approach="discrete")
        value = estimator.global_val()
    assert_allclose(value, expected)
    assert estimator.backend_used == "python"
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(data, measure="h", approach="discrete").global_val()


def test_native_migrated_approaches_do_not_advertise_old_flat_abi(
    require_native,
):
    capabilities = set(require_native.CAPABILITIES)
    local_entropy = ("miller_madow", "shrink", "grassberger", "zhang")
    global_entropy = (
        "bonachela",
        "chao_shen",
        "chao_wang_jost",
        "bayes",
        "ansb",
    )
    for approach in local_entropy:
        assert f"entropy.discrete.{approach}" not in capabilities
        assert f"entropy.discrete.{approach}.global" in capabilities
        assert f"entropy.discrete.{approach}.local" in capabilities
        assert not hasattr(require_native, f"discrete_entropy_{approach}")
        assert callable(getattr(require_native, f"discrete_entropy_{approach}_global"))
        assert callable(getattr(require_native, f"discrete_entropy_{approach}_local"))
    for approach in global_entropy:
        assert f"entropy.discrete.{approach}" not in capabilities
        assert f"entropy.discrete.{approach}.global" in capabilities
        assert f"entropy.discrete.{approach}.local" not in capabilities
        assert not hasattr(require_native, f"discrete_entropy_{approach}")
        assert callable(getattr(require_native, f"discrete_entropy_{approach}_global"))
    for approach in ("miller_madow", "bayes"):
        assert f"cross_entropy.discrete.{approach}" not in capabilities
        assert f"cross_entropy.discrete.{approach}.global" in capabilities
        assert not hasattr(require_native, f"discrete_cross_entropy_{approach}")
        assert callable(
            getattr(require_native, f"discrete_cross_entropy_{approach}_global")
        )


def test_native_runtime_error_does_not_trigger_hidden_python_fallback(
    monkeypatch,
):
    class BrokenNative(FakeLazyNative):
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

        def discrete_entropy_mle_global(self, data):
            raise RuntimeError("native global failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with im.backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach="discrete")
        with pytest.raises(RuntimeError, match="native global failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


def test_mle_specific_unsupported_reasons_under_explicit_rust(require_native):
    from infomeasure.estimators.entropy.discrete import DiscreteEntropyEstimator

    with im.backend("auto"):
        value = DiscreteEntropyEstimator.from_counts(
            uniq=[0, 1], counts=[2, 1]
        ).global_val()
    assert_allclose(value, im.entropy([0, 0, 1], approach="discrete"))
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="requires observations"),
    ):
        DiscreteEntropyEstimator.from_counts(uniq=[0, 1], counts=[2, 1]).global_val()

    with im.backend("auto"):
        cross_value = im.cross_entropy(
            [1, 1, 2], [1, 2, 2], approach="discrete", base=0
        )
    assert cross_value == 0.0
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.cross_entropy([1, 1, 2], [1, 2, 2], approach="discrete", base=0)


def test_native_mle_direct_protocol_preparation_is_zero_copy_for_bool(require_native):
    values = array([True, False, True, False], dtype=bool_)
    descriptor = discrete_array_descriptor(values)
    assert descriptor is not None
    assert descriptor.address == int(values.ctypes.data)
    assert descriptor.rows == len(values)
    assert descriptor.cols == 1
    assert descriptor.dtype_code == DTypeCode.BOOL
    assert descriptor.wire == (
        int(values.ctypes.data),
        len(values),
        1,
        int(DTypeCode.BOOL),
        values.strides[0],
        0,
    )
    assert descriptor.owner is values
