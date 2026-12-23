"""Tests for the lazy-result and native-preparation protocol."""

from dataclasses import dataclass
from io import UnsupportedOperation
import math
from types import SimpleNamespace
import warnings

import pytest
from numpy import array, int64, isnan, mean, ndarray, zeros
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import discrete_cross_entropy as ce_adapter
from infomeasure.backends import discrete_entropy as entropy_adapter
from infomeasure.backends import discrete_mi_cmi as mi_adapter
from infomeasure.backends import protocol as protocol_module
from infomeasure.backends import registry
from infomeasure.backends.models import (
    NOT_APPLICABLE,
    BackendResult,
    LocalResult,
    ResultRequest,
)
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    discrete_array_descriptor,
)
from infomeasure.backends.validation import bayes_alpha_kind
from infomeasure.backends.protocol import (
    NativeOperation,
    _scale_global,
    register_operation,
)
from infomeasure.estimators.base import DiscreteHEstimator, Estimator
from infomeasure.estimators.entropy.discrete import DiscreteEntropyEstimator
from infomeasure.utils.data import DiscreteData, LazyDiscreteData
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    TheoreticalInconsistencyError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

# Patch targets inside production modules that bind numpy.unique directly.
import infomeasure.utils.data as data_module


DATA = array([1, 1, 2, 3, 3, 4, 5], dtype=int64)
P_CROSS = array([1, 1, 2, 2, 3, 3, 3, 4], dtype=int64)
Q_CROSS = array([2, 3, 3, 5, 6], dtype=int64)
MI_X = array([1, 1, 2, 2, 1, 1, 2, 2], dtype=int64)
MI_Y = array([1, 2, 1, 2, 1, 2, 1, 2], dtype=int64)
MI_Z = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)
HUGE_ALPHA = 10**400


@pytest.fixture(autouse=True)
def isolate_registry():
    """Restore registry mutations made by synthetic-operation tests."""
    registry.load_adapters()
    adapters = list(registry._ADAPTERS)
    loaded = registry._LOADED
    yield
    registry._ADAPTERS[:] = adapters
    registry._LOADED = loaded


@pytest.fixture
def native(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    return native


def _python_reference(data=DATA, **kwargs):
    with im.backend("python"):
        est = im.estimator(data, measure="h", approach="discrete", **kwargs)
        return est.global_val(), est.local_vals()


class PrepSpy:
    """Count O(n) preparation work that must be zero on native global calls."""

    def __init__(self, monkeypatch):
        self.discrete_from_data = 0
        self.lazy_resolve = 0
        self.factorize = 0
        self.unique = 0

        original_from_data = DiscreteData.from_data

        def counted_from_data(cls, data):
            self.discrete_from_data += 1
            return original_from_data(data)

        monkeypatch.setattr(DiscreteData, "from_data", classmethod(counted_from_data))

        original_resolve = LazyDiscreteData.resolve

        def counted_resolve(holder):
            self.lazy_resolve += 1
            return original_resolve(holder)

        monkeypatch.setattr(LazyDiscreteData, "resolve", counted_resolve)

        original_factorize = common.factorize_discrete

        def counted_factorize(*args, **kwargs):
            self.factorize += 1
            return original_factorize(*args, **kwargs)

        monkeypatch.setattr(common, "factorize_discrete", counted_factorize)

        original_unique = data_module.unique

        def counted_unique(*args, **kwargs):
            self.unique += 1
            return original_unique(*args, **kwargs)

        monkeypatch.setattr(data_module, "unique", counted_unique)

    def assert_clean(self):
        assert self.discrete_from_data == 0
        assert self.lazy_resolve == 0
        assert self.factorize == 0
        assert self.unique == 0


def test_global_only_skips_discrete_data_and_locals(monkeypatch, native):
    expected_global, _ = _python_reference()

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        # Construction is lazy too: no DiscreteData materialization yet.
        assert est.backend_used is None
        value = est.global_val()

    assert_allclose(value, expected_global)
    assert est.backend_used == "rust"
    assert est.res_global == value
    assert est.res_local is None
    assert native.global_calls == 1
    assert native.local_calls == 0
    spy.assert_clean()

    # Repeat global call: no new native call, no materialization.
    assert est.global_val() == value
    assert native.global_calls == 1
    spy.assert_clean()


def test_public_calculate_defaults_to_global_only(native):
    expected_global, expected_local = _python_reference()

    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        est.calculate()
        assert est.backend_used == "rust"
        assert_allclose(est.res_global, expected_global)
        assert est.res_local is None
        assert native.global_calls == 1
        assert native.local_calls == 0
        local_values = est.local_vals()
    assert_allclose(local_values, expected_local)
    assert native.global_calls == 1
    assert native.local_calls == 1


def test_direct_raw_data_assignment_materializes_on_demand():
    est = im.estimator(array([1, 2, 1], dtype=int64), measure="h", approach="discrete")
    est.data = (array([3, 3, 4], dtype=int64),)
    discrete = est.data
    assert len(discrete) == 1
    assert_allclose(discrete[0].counts, array([2, 1]))


def test_lazy_discrete_snapshot_semantics_are_documented_and_lazy():
    source = array([1, 1, 2], dtype=int64)
    est = im.estimator(source, measure="h", approach="discrete")
    # Borrowed input: mutation before first materialization is observed, which
    # is the O(1) zero-copy tradeoff documented on LazyDiscreteData.
    source[:] = [1, 2, 2]
    discrete = est.data
    assert_allclose(discrete[0].counts, array([1, 2]))
    # Once materialized, the DiscreteData snapshot is stable.
    source[0] = 3
    assert_allclose(discrete[0].counts, array([1, 2]))


@pytest.mark.parametrize("base", ["e", 2, 10, 0])
def test_local_first_computes_locals_once_and_derives_global(monkeypatch, native, base):
    expected_global, expected_local = _python_reference(base=base)

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete", base=base)
        locals_result = est.local_vals()

    assert_allclose(locals_result, expected_local)
    assert native.local_calls == 1
    assert native.global_calls == 0
    assert est.backend_used == "rust"
    assert est.res_local is locals_result
    assert_allclose(est.res_global, mean(locals_result))
    assert_allclose(est.global_val(), expected_global, atol=1e-12)
    if base == 0:
        assert_allclose(locals_result, zeros(len(DATA)))
        assert est.res_global == 0.0
    spy.assert_clean()

    # Repeated calls are cache hits with no extra native/local work.
    assert est.local_vals() is locals_result
    assert est.global_val() == est.res_global
    assert native.local_calls == 1
    assert native.global_calls == 0
    spy.assert_clean()


def test_global_then_local_uses_lazy_loader_once(monkeypatch, native):
    expected_global, expected_local = _python_reference()

    spy = PrepSpy(monkeypatch)
    with im.backend("rust"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        first_global = est.global_val()
        assert first_global == pytest.approx(expected_global)
        assert native.global_calls == 1
        assert native.local_calls == 0
        assert est.res_local is None

        local_values = est.local_vals()

    assert_allclose(local_values, expected_local)
    assert native.global_calls == 1  # existing global value not recomputed
    assert native.local_calls == 1  # lazy loader computed locals once
    assert est.res_global == first_global  # returned value never perturbed
    assert est.res_local is local_values
    assert est.backend_used == "rust"
    spy.assert_clean()

    est.local_vals()
    est.global_val()
    assert native.global_calls == 1
    assert native.local_calls == 1


def test_python_backend_behavior_remains_exactly_reference(monkeypatch, native):
    expected_global, expected_local = _python_reference()

    spy = PrepSpy(monkeypatch)
    with im.backend("python"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        assert est.backend_used is None
        global_value = est.global_val()
        local_values = est.local_vals()

    assert_allclose(global_value, expected_global)
    assert_allclose(local_values, expected_local)
    assert est.backend_used == "python"
    assert native.global_calls == 0
    assert native.local_calls == 0
    # Python path materializes exactly once on calculation.
    assert spy.discrete_from_data == 1
    assert spy.lazy_resolve == 1
    assert spy.factorize == 0


def test_mle_entropy_unsupported_inputs_fall_back_to_python(native):
    non_contiguous_2d = array(
        [[0, 1, 2], [3, 4, 5], [3, 4, 5], [0, 1, 2]], dtype=int64
    )[:, ::2]
    cases = [
        array(["b", "a", "b", "c"], dtype=object),
        array(["b", "a", "b", "c"]),
        array([1.0, 2.0, 1.0, 3.0]),
        array([1.0, float("nan"), 2.0, float("nan"), 1.0]),
        array([1 + 1j, 2 + 0j, 1 + 1j]),
        non_contiguous_2d,
        (
            array([1, 2, 1, 2], dtype=int64),
            non_contiguous_2d,
        ),
    ]
    for data in cases:
        with im.backend("python"):
            expected = im.entropy(data, approach="discrete")
        native.reset_calls()
        with im.backend("auto"):
            est = im.estimator(data, measure="h", approach="discrete")
            value = est.global_val()
        assert value == pytest.approx(expected), data
        assert est.backend_used == "python"
        assert native.global_calls == 0
        assert native.local_calls == 0
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.estimator(data, measure="h", approach="discrete").global_val()
        assert native.global_calls == 0
        assert native.local_calls == 0


def test_mle_cross_entropy_unsupported_inputs_fall_back_to_python(native):
    non_contiguous_2d = array([[1, 2, 3, 4], [2, 1, 2, 1], [1, 2, 1, 2]], dtype=int64)[
        :, ::2
    ]
    cases = [
        (
            array(["a", "b", "a"], dtype=object),
            array(["b", "a", "a"], dtype=object),
        ),
        (array(["a", "b", "a"]), array(["b", "a", "a"])),
        (array([1.0, 2.0, 1.0]), array([2.0, 1.0, 1.0])),
        (non_contiguous_2d, array([1, 2, 1], dtype=int64)),
    ]
    for p, q in cases:
        with im.backend("python"):
            expected = im.cross_entropy(p, q, approach="discrete")
        native.reset_calls()
        with im.backend("auto"):
            est = im.estimator(p, q, measure="cross_entropy", approach="discrete")
            value = est.global_val()
        assert value == pytest.approx(expected), (p, q)
        assert est.backend_used == "python"
        assert native.cross_global_calls == 0
        with (
            im.backend("rust"),
            pytest.raises(UnsupportedBackendOperationError),
        ):
            im.estimator(
                p, q, measure="cross_entropy", approach="discrete"
            ).global_val()
        assert native.cross_global_calls == 0


def test_missing_native_falls_back_in_auto_and_raises_in_rust(monkeypatch):
    monkeypatch.setattr(common, "load_native", lambda: None)
    expected_global, _ = _python_reference()
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        assert_allclose(est.global_val(), expected_global)
    assert est.backend_used == "python"

    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.estimator(DATA, measure="h", approach="discrete").global_val()


def test_protocol_missing_native_does_not_prepare_before_extension_check(
    monkeypatch,
):
    calls = {"prepare": 0}

    class FreshDiscrete(DiscreteHEstimator):
        def _simple_entropy(self):
            return 0.0

    def prepare(estimator):
        calls["prepare"] += 1
        return "prepared"

    register_operation(
        NativeOperation(
            estimator_type=FreshDiscrete,
            capability="test.fresh",
            prepare=prepare,
            invoke_global=lambda native, prepared, estimator: 1.0,
            global_capability="test.fresh.global",
        )
    )
    monkeypatch.setattr(common, "load_native", lambda: None)

    with im.backend("auto"):
        est = FreshDiscrete(DATA)
        assert est.global_val() == 0.0
    assert est.backend_used == "python"
    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        FreshDiscrete(DATA).global_val()
    assert calls["prepare"] == 0


def test_flat_mle_native_api_is_not_used(monkeypatch):
    class FlatMleNative:
        CAPABILITIES = ("entropy.discrete.mle", "cross_entropy.discrete.mle")

        @staticmethod
        def discrete_entropy_mle(*_args, **_kwargs):
            raise AssertionError("unexpected flat MLE entropy call")

        @staticmethod
        def discrete_cross_entropy_mle(*_args, **_kwargs):
            raise AssertionError("unexpected flat MLE cross-entropy call")

    monkeypatch.setattr(common, "load_native", lambda: FlatMleNative())
    expected_global, expected_local = _python_reference()
    expected_cross = im.cross_entropy(P_CROSS, Q_CROSS, approach="discrete")

    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        assert_allclose(est.global_val(), expected_global)
        assert_allclose(est.local_vals(), expected_local)
        cross = im.estimator(
            P_CROSS, Q_CROSS, measure="cross_entropy", approach="discrete"
        )
        assert cross.global_val() == pytest.approx(expected_cross)
    assert est.backend_used == cross.backend_used == "python"

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(DATA, measure="h", approach="discrete").global_val()
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(
            P_CROSS, Q_CROSS, measure="cross_entropy", approach="discrete"
        ).global_val()


def test_new_binding_missing_cross_capability_auto_vs_rust(monkeypatch):
    class EntropyOnlyNative(FakeLazyNative):
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

    native = EntropyOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("python"):
        expected = im.cross_entropy(P_CROSS, Q_CROSS, approach="discrete")

    with im.backend("auto"):
        auto = im.estimator(
            P_CROSS, Q_CROSS, measure="cross_entropy", approach="discrete"
        )
        value = auto.global_val()
    assert auto.backend_used == "python"
    assert value == pytest.approx(expected)
    assert native.cross_global_calls == 0

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.estimator(
            P_CROSS, Q_CROSS, measure="cross_entropy", approach="discrete"
        ).global_val()
    assert native.cross_global_calls == 0


def test_new_binding_missing_local_capability_auto_vs_rust(monkeypatch):
    class GlobalOnlyNative(FakeLazyNative):
        CAPABILITIES = ("entropy.discrete.mle.global",)

    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, expected_local = _python_reference()

    # Global-only request uses the new global entry and does not need locals.
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        assert est.global_val() == pytest.approx(expected_global)
    assert est.backend_used == "rust"
    assert native.global_calls == 1
    assert native.local_calls == 0
    with pytest.raises(UnsupportedOperation, match="from the Rust backend"):
        est.local_vals()

    # Local-first auto falls back to Python before any Rust call.
    native.reset_calls()
    with im.backend("auto"):
        auto_local = im.estimator(DATA, measure="h", approach="discrete")
        local_values = auto_local.local_vals()
    assert auto_local.backend_used == "python"
    assert_allclose(local_values, expected_local)
    assert native.global_calls == 0
    assert native.local_calls == 0

    # Explicit rust raises before any Rust local call starts.
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(DATA, measure="h", approach="discrete").local_vals()
    assert native.global_calls == 0
    assert native.local_calls == 0


def test_mi_cmi_new_protocol_global_and_local(monkeypatch, native):
    with im.backend("python"):
        mi_ref = im.estimator(MI_X, MI_Y, measure="mi", approach="discrete")
        mi_global_ref = mi_ref.global_val()
        mi_local_ref = mi_ref.local_vals()
        cmi_ref = im.estimator(
            MI_X, MI_Y, cond=MI_Z, measure="cmi", approach="discrete"
        )
        cmi_global_ref = cmi_ref.global_val()
        cmi_local_ref = cmi_ref.local_vals()

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        mi_global = im.estimator(MI_X, MI_Y, measure="mi", approach="discrete")
        mi_global_value = mi_global.global_val()
        cmi_global = im.estimator(
            MI_X, MI_Y, cond=MI_Z, measure="cmi", approach="discrete"
        )
        cmi_global_value = cmi_global.global_val()
    assert mi_global_value == pytest.approx(mi_global_ref)
    assert cmi_global_value == pytest.approx(cmi_global_ref)
    assert mi_global.backend_used == cmi_global.backend_used == "rust"
    assert native.mi_global_calls == 1
    assert native.mi_local_calls == 0
    assert native.cmi_global_calls == 1
    assert native.cmi_local_calls == 0
    assert mi_global.res_local is None
    assert cmi_global.res_local is None
    spy.assert_clean()

    native.reset_calls()
    with im.backend("auto"):
        mi_local = im.estimator(MI_X, MI_Y, measure="mi", approach="discrete")
        mi_locals = mi_local.local_vals()
        cmi_local = im.estimator(
            MI_X, MI_Y, cond=MI_Z, measure="cmi", approach="discrete"
        )
        cmi_locals = cmi_local.local_vals()
    assert_allclose(mi_locals, mi_local_ref)
    assert_allclose(cmi_locals, cmi_local_ref)
    assert mi_local.backend_used == cmi_local.backend_used == "rust"
    assert native.mi_global_calls == 0
    assert native.mi_local_calls == 1
    assert native.cmi_global_calls == 0
    assert native.cmi_local_calls == 1
    assert mi_local.res_global == pytest.approx(mean(mi_locals))
    assert cmi_local.res_global == pytest.approx(mean(cmi_locals))
    spy.assert_clean()

    native.reset_calls()
    with im.backend("rust"):
        mi_both = im.estimator(MI_X, MI_Y, measure="mi", approach="discrete")
        first = mi_both.global_val()
        assert first == pytest.approx(mi_global_ref)
        assert native.mi_global_calls == 1
        assert native.mi_local_calls == 0
        assert_allclose(mi_both.local_vals(), mi_local_ref)
    assert native.mi_global_calls == 1
    assert native.mi_local_calls == 1
    assert mi_both.res_global == first


def test_mi_unsupported_label_dtypes_fall_back_with_descriptor_warning(native, caplog):
    x = array([1.0, float("nan"), 2.0, 1.0])
    y = array([1.0, 2.0, 2.0, 1.0])
    with im.backend("python"), caplog.at_level("WARNING"):
        expected = im.mutual_information(x, y, approach="discrete")
    caplog.clear()
    with im.backend("auto"), caplog.at_level("WARNING"):
        auto = im.estimator(x, y, measure="mi", approach="discrete")
        value = auto.global_val()
    assert_allclose(value, expected, equal_nan=True)
    assert auto.backend_used == "python"
    assert native.mi_global_calls == 0
    warnings_found = [
        record.getMessage()
        for record in caplog.records
        if "does not support label dtype" in record.getMessage()
    ]
    assert len(warnings_found) == 1
    assert "Encode categorical labels as integers" in warnings_found[0]
    assert "NaN" not in warnings_found[0]

    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.estimator(x, y, measure="mi", approach="discrete").global_val()

    object_x = array([1, 2, 1, 2], dtype=object)
    object_y = array([1, 1, 2, 2], dtype=object)
    with im.backend("python"):
        object_expected = im.mutual_information(object_x, object_y, approach="discrete")
    caplog.clear()
    with im.backend("auto"), caplog.at_level("WARNING"):
        object_est = im.estimator(object_x, object_y, measure="mi", approach="discrete")
        object_value = object_est.global_val()
    assert object_value == pytest.approx(object_expected)
    assert object_est.backend_used == "python"
    assert native.mi_global_calls == 0
    assert any(
        "does not support label dtype" in record.getMessage()
        for record in caplog.records
    )
    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.estimator(object_x, object_y, measure="mi", approach="discrete").global_val()


def _array_with_fake_dtype(kind, itemsize):
    class FakeDtypeArray(ndarray):
        @property
        def dtype(self):
            return SimpleNamespace(
                kind=kind,
                itemsize=itemsize,
                isnative=True,
                alignment=1,
                str=f"|{kind}{itemsize}",
            )

    return array([1, 2], dtype=int64).view(FakeDtypeArray)


def test_descriptor_scope_supports_strided_1d_and_c_contiguous_2d():
    assert isinstance(
        discrete_array_descriptor(array([1, 2, 3], dtype=int64)), NativeArray
    )
    assert isinstance(
        discrete_array_descriptor(array([True, False, True], dtype=bool)),
        NativeArray,
    )
    assert isinstance(discrete_array_descriptor(DATA[::2]), NativeArray)
    assert isinstance(discrete_array_descriptor(DATA[::-1]), NativeArray)
    assert isinstance(
        discrete_array_descriptor(array([[1, 2], [3, 4]], dtype=int64)),
        NativeArray,
    )
    rejected = [
        array([1.0, 2.0]),
        array([1.0, float("nan")]),
        array([1 + 1j, 2 + 0j]),
        array(["a", "b"]),
        array(["a", "b"], dtype=object),
        array([], dtype=int64),
        [1, 2, 3],
    ]
    assert all(
        isinstance(discrete_array_descriptor(values), DescriptorRejection)
        for values in rejected
    )


@pytest.mark.parametrize(
    "kind,itemsize",
    [("b", 2), ("i", 3), ("i", 16), ("u", 6)],
)
def test_descriptor_rejects_unsupported_dtype_width(kind, itemsize):
    values = _array_with_fake_dtype(kind, itemsize)
    assert isinstance(discrete_array_descriptor(values), DescriptorRejection)


def test_base_zero_nonfinite_scaling_preserved():
    assert math.isnan(_scale_global(float("nan"), 0.0))
    assert math.isinf(_scale_global(float("inf"), 0.0))
    assert _scale_global(float("-inf"), 0.0) == float("-inf")
    assert _scale_global(3.0, 0.0) == 0.0
    legacy_nan = common.convert_result(float("nan"), None, 0)
    assert isnan(legacy_nan.global_value)
    assert common.convert_result(3.0, None, 0).global_value == 0.0
    legacy_local = common.convert_result(float("nan"), array([1.0, float("nan")]), 0)
    assert isnan(legacy_local.global_value)
    assert legacy_local.local_values[0] == 0.0
    assert isnan(legacy_local.local_values[1])


def test_ansb_entropy_protocol_values_warnings_and_undefined_base_zero(
    monkeypatch, native, caplog
):
    defined = array([1, 1, 2, 3], dtype=int64)
    with im.backend("python"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.entropy(defined, approach="ansb", undersampled=10)

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(defined, measure="h", approach="ansb", undersampled=10)
        assert est.global_val() == pytest.approx(expected)
    assert est.backend_used == "rust"
    assert native.ansb_global_calls == 1
    spy.assert_clean()

    # Undefined (no coincidences) with base 0 must preserve NaN, not turn into 0.
    native.reset_calls()
    unique = array([1, 2, 3, 4, 5], dtype=int64)
    with im.backend("python"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        py_unique_base = im.entropy(unique, approach="ansb", base=0, undersampled=10)
    assert isnan(py_unique_base)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        est_unique = im.estimator(
            unique, measure="h", approach="ansb", base=0, undersampled=10
        )
        value = est_unique.global_val()
    assert isnan(value)
    assert est_unique.backend_used == "rust"
    assert native.ansb_global_calls == 1
    assert any(
        "No coincidences in data - ANSB estimator is undefined" in record.message
        for record in caplog.records
    )
    assert est_unique.res_local is None

    # Defined finite base-0 result retains Python's zero semantics.
    native.reset_calls()
    with im.backend("python"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        py_defined_base = im.entropy(defined, approach="ansb", base=0, undersampled=10)
    with im.backend("auto"):
        est_defined_base = im.estimator(
            defined, measure="h", approach="ansb", base=0, undersampled=10
        )
        assert est_defined_base.global_val() == pytest.approx(py_defined_base)
    assert est_defined_base.res_global == 0.0
    assert native.ansb_global_calls == 1

    # K override guards undefined cases before the native call.
    override_data = array([1, 2, 3], dtype=int64)
    for k_override, expect_no_coincidences in ((5, False), (3, True)):
        native.reset_calls()
        caplog.clear()
        with caplog.at_level("WARNING"), im.backend("rust"):
            override = im.estimator(
                override_data,
                measure="h",
                approach="ansb",
                K=k_override,
                undersampled=10,
            )
            assert isnan(override.global_val())
        assert override.backend_used == "rust"
        assert native.ansb_global_calls == 0
        assert override.res_local is None
        has_no_coincidences = any(
            "No coincidences in data - ANSB estimator is undefined" in record.message
            for record in caplog.records
        )
        assert has_no_coincidences is expect_no_coincidences

    # Native tuple contract violations are surfaced explicitly.
    class BadTupleNative(FakeLazyNative):
        CAPABILITIES = ("entropy.discrete.ansb.global",)

        def discrete_entropy_ansb_global(self, data, k_override):
            return 1.0

    monkeypatch.setattr(common, "load_native", lambda: BadTupleNative())
    with (
        im.backend("rust"),
        pytest.raises(RuntimeError, match="must return"),
    ):
        im.estimator(override_data, measure="h", approach="ansb").global_val()


@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("bonachela", {}),
        ("chao_wang_jost", {}),
        ("ansb", {}),
    ],
)
def test_protocol_unavailable_local_messages_match_python(native, approach, kwargs):
    with im.backend("python"):
        py_est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        with pytest.raises(Exception) as py_exc:
            py_est.local_vals()

    with im.backend("rust"):
        est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        est.global_val()
        assert est.backend_used == "rust"
        est._extract_local_values = lambda: pytest.fail("Python extraction")
        with pytest.raises(type(py_exc.value)) as rust_exc:
            est.local_vals()
    assert str(rust_exc.value) == str(py_exc.value)
    assert est.res_local is None
    calls = {
        "bonachela": "global_calls",
        "chao_wang_jost": "cwj_global_calls",
        "ansb": "ansb_global_calls",
    }
    assert getattr(native, calls[approach]) == 1


def test_cwj_entropy_and_mi_warning_metadata_results(monkeypatch, native, caplog):
    with im.backend("python"):
        expected = im.entropy(DATA, approach="chao_wang_jost")

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="chao_wang_jost")
        assert est.global_val() == pytest.approx(expected)
    assert est.backend_used == "rust"
    assert native.cwj_global_calls == 1
    spy.assert_clean()

    native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"):
        constant = im.estimator(
            array([1, 1, 1, 1], dtype=int64),
            measure="h",
            approach="chao_wang_jost",
        )
        constant_value = constant.global_val()
    assert constant_value == 0.0
    assert constant.backend_used == "rust"
    assert native.cwj_global_calls == 1
    assert any(
        "There are no singletons and doubletons in the data, "
        "the corrections becomes negible." in record.message
        for record in caplog.records
    )

    native.reset_calls()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("rust"):
        mi_cwj = im.estimator(MI_X, MI_Y, measure="mi", approach="chao_wang_jost")
        mi_value = mi_cwj.global_val()
    assert mi_value == pytest.approx(1.5)
    assert mi_cwj.backend_used == "rust"
    assert native.mi_cwj_calls == 1
    warnings_found = [
        record.message
        for record in caplog.records
        if "There are no singletons and doubletons" in record.message
    ]
    assert len(warnings_found) == 2
    spy.assert_clean()


def test_mi_and_cmi_ansb_warning_metadata_and_undefined(monkeypatch, native, caplog):
    spy = PrepSpy(monkeypatch)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("rust"):
        mi_ansb = im.estimator(
            MI_X, MI_Y, measure="mi", approach="ansb", undersampled=1.5
        )
        mi_value = mi_ansb.global_val()
    assert mi_value == pytest.approx(0.75)
    assert mi_ansb.backend_used == "rust"
    assert native.mi_ansb_calls == 1
    undersampled_messages = [
        record.message
        for record in caplog.records
        if "Data is not sufficiently undersampled" in record.message
    ]
    assert len(undersampled_messages) == 3
    assert any("N/K = 4.000" in message for message in undersampled_messages)
    assert any("N/K = 2.000" in message for message in undersampled_messages)
    assert not any("No coincidences" in record.message for record in caplog.records)

    native.reset_calls()
    unique = array([0, 1, 2, 3], dtype=int64)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("rust"):
        mi_undefined = im.estimator(
            unique, unique, measure="mi", approach="ansb", undersampled=10
        )
        undefined_value = mi_undefined.global_val()
    assert isnan(undefined_value)
    assert mi_undefined.backend_used == "rust"
    assert native.mi_ansb_calls == 1
    no_coincidence_messages = [
        record.message
        for record in caplog.records
        if "No coincidences in data - ANSB estimator is undefined" in record.message
    ]
    assert len(no_coincidence_messages) == 3

    with im.backend("rust"):
        cmi_ansb = im.estimator(
            MI_X, MI_Y, cond=MI_Z, measure="cmi", approach="ansb", undersampled=10
        )
        assert cmi_ansb.global_val() == pytest.approx(0.5)
    assert cmi_ansb.backend_used == "rust"
    assert native.cmi_ansb_calls == 1
    spy.assert_clean()

    class BadTupleNative(FakeLazyNative):
        CAPABILITIES = ("mi.discrete.ansb.global",)

        def mi_discrete_ansb_global(self, series_args):
            return 1.0

    monkeypatch.setattr(common, "load_native", lambda: BadTupleNative())
    with (
        im.backend("rust"),
        pytest.raises(RuntimeError, match="must return"),
    ):
        im.estimator(MI_X, MI_Y, measure="mi", approach="ansb").global_val()


def test_bayes_mi_and_cross_argument_plumbing(monkeypatch, native):
    spy = PrepSpy(monkeypatch)
    with im.backend("rust"):
        mi_bayes = im.estimator(
            MI_X,
            MI_Y,
            measure="mi",
            approach="bayes",
            alpha="laplace",
            K=4,
        )
        assert mi_bayes.global_val() == pytest.approx(2.25)
        assert native.mi_bayes_args == ("laplace", 0.0, 4)

        mi_numeric = im.estimator(
            MI_X, MI_Y, measure="mi", approach="bayes", alpha=0.5, K=None
        )
        assert mi_numeric.global_val() == pytest.approx(2.25)
        assert native.mi_bayes_args == ("value", 0.5, None)

        cmi_bayes = im.estimator(
            MI_X,
            MI_Y,
            cond=MI_Z,
            measure="cmi",
            approach="bayes",
            alpha="jeffrey",
            K=3,
        )
        assert cmi_bayes.global_val() == pytest.approx(2.5)
        assert native.cmi_bayes_args == ("jeffrey", 0.0, 3)

        cross_bayes = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="bayes",
            alpha="jeffrey",
            K=3,
        )
        assert cross_bayes.global_val() == pytest.approx(0.75)
        assert native.bayes_cross_args == ("jeffrey", 0.0, 3)

        cross_numeric = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="bayes",
            alpha=0.5,
            K=None,
        )
        assert cross_numeric.global_val() == pytest.approx(0.75)
        assert native.bayes_cross_args == ("value", 0.5, None)
    assert mi_bayes.backend_used == "rust"
    assert mi_numeric.backend_used == "rust"
    assert cmi_bayes.backend_used == "rust"
    assert cross_bayes.backend_used == "rust"
    assert cross_numeric.backend_used == "rust"
    assert native.mi_bayes_calls == 2
    assert native.cmi_bayes_calls == 1
    assert native.cross_bayes_global_calls == 2
    spy.assert_clean()


def test_global_only_entropy_and_mi_protocol_paths(native):
    with im.backend("rust"):
        entropy_est = im.estimator(DATA, measure="h", approach="bonachela")
        assert entropy_est.global_val() == pytest.approx(1.0)
        entropy_est._extract_local_values = lambda: pytest.fail("Python extraction")
        with pytest.raises(TheoreticalInconsistencyError):
            entropy_est.local_vals()

        mi_est = im.estimator(MI_X, MI_Y, measure="mi", approach="bonachela")
        assert mi_est.global_val() == pytest.approx(1.0)
        mi_est._extract_local_values = lambda: pytest.fail("Python extraction")
        with pytest.raises(
            UnsupportedOperation,
            match="Local values are not available for BonachelaMIEstimator.",
        ):
            mi_est.local_vals()
    assert entropy_est.backend_used == mi_est.backend_used == "rust"
    assert native.global_calls == 1
    assert native.mi_global_calls == 1


def test_cross_entropy_global_only_new_protocol(monkeypatch, native):
    p = array([1, 1, 2, 2, 3, 3, 3, 4], dtype=int64)
    q = array([2, 3, 3, 5, 6], dtype=int64)
    with im.backend("python"):
        expected = im.cross_entropy(p, q, approach="discrete")

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = est.global_val()

    assert_allclose(value, expected)
    assert est.backend_used == "rust"
    assert est.res_local is None
    assert native.cross_global_calls == 1
    assert native.global_calls == 0
    assert native.local_calls == 0
    spy.assert_clean()

    with pytest.raises(UnsupportedOperation):
        est.local_vals()
    assert native.cross_global_calls == 1
    spy.assert_clean()


def test_cross_entropy_no_common_support_warning_new_protocol(native, caplog):
    p = array([1, 2], dtype=int64)
    q = array([3, 4], dtype=int64)
    with caplog.at_level("WARNING"), im.backend("auto"):
        est = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = est.global_val()
    assert value == 0.0
    assert est.backend_used == "rust"
    assert native.cross_global_calls == 1
    assert any(
        "No common support between the two distributions." in record.message
        for record in caplog.records
    )


def test_other_entropy_and_cross_approaches_use_protocol(monkeypatch, native):
    with im.backend("python"):
        mm_ref = im.estimator(DATA, measure="h", approach="miller_madow")
        mm_global_ref = mm_ref.global_val()
        mm_local_ref = mm_ref.local_vals()
        cross_mm_ref = im.cross_entropy(P_CROSS, Q_CROSS, approach="miller_madow")

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        mm = im.estimator(DATA, measure="h", approach="miller_madow")
        assert mm.global_val() == pytest.approx(mm_global_ref)
        assert mm.backend_used == "rust"
        assert native.mm_global_calls == 1
        assert native.mm_local_calls == 0
        assert native.global_calls == 0

        native.reset_calls()
        mm_local = im.estimator(DATA, measure="h", approach="miller_madow")
        assert_allclose(mm_local.local_vals(), mm_local_ref)
        assert mm_local.backend_used == "rust"
        assert native.mm_global_calls == 0
        assert native.mm_local_calls == 1
        assert native.local_calls == 0

        native.reset_calls()
        cross_mm = im.estimator(
            P_CROSS, Q_CROSS, measure="cross_entropy", approach="miller_madow"
        )
        assert cross_mm.global_val() == pytest.approx(cross_mm_ref)
        assert cross_mm.backend_used == "rust"
        assert native.cross_mm_global_calls == 1
        assert native.cross_global_calls == 0
    spy.assert_clean()


LOCAL_ENTROPY_PROTOCOL_CASES = (
    ("miller_madow", {}, "mm_global_calls", "mm_local_calls"),
    ("shrink", {}, "shrink_global_calls", "shrink_local_calls"),
    ("grassberger", {}, "grassberger_global_calls", "grassberger_local_calls"),
    ("zhang", {}, "zhang_global_calls", "zhang_local_calls"),
)


def _local_entropy_protocol_reference(approach, kwargs):
    with im.backend("python"):
        ref = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        return ref.global_val(), ref.local_vals()


@pytest.mark.parametrize(
    "approach,kwargs,global_counter,local_counter", LOCAL_ENTROPY_PROTOCOL_CASES
)
def test_local_entropy_approaches_protocol_global_then_local(
    monkeypatch,
    native,
    approach,
    kwargs,
    global_counter,
    local_counter,
):
    expected_global, expected_local = _local_entropy_protocol_reference(
        approach, kwargs
    )
    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        assert est.global_val() == pytest.approx(expected_global)
        assert est.res_local is None
        assert_allclose(est.local_vals(), expected_local)

    assert est.backend_used == "rust"
    assert getattr(native, global_counter) == 1
    assert getattr(native, local_counter) == 1
    spy.assert_clean()


@pytest.mark.parametrize(
    "approach,kwargs,global_counter,local_counter", LOCAL_ENTROPY_PROTOCOL_CASES
)
def test_local_entropy_approaches_protocol_local_first(
    monkeypatch,
    native,
    approach,
    kwargs,
    global_counter,
    local_counter,
):
    expected_global, expected_local = _local_entropy_protocol_reference(
        approach, kwargs
    )
    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        assert_allclose(est.local_vals(), expected_local)
        assert est.global_val() == pytest.approx(expected_global)

    assert est.backend_used == "rust"
    assert getattr(native, global_counter) == 0
    assert getattr(native, local_counter) == 1
    spy.assert_clean()


@pytest.mark.parametrize(
    "approach,kwargs,counter,expected_value",
    [
        ("bonachela", {}, "global_calls", 1.0),
        ("bayes", {"alpha": "jeffrey"}, "bayes_entropy_calls", 1.25),
    ],
)
def test_global_only_entropy_approaches_protocol_fake_values(
    monkeypatch, native, approach, kwargs, counter, expected_value
):
    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        value = est.global_val()
    assert value == pytest.approx(expected_value)
    assert est.backend_used == "rust"
    assert est.res_local is None
    assert getattr(native, counter) == 1
    spy.assert_clean()


@pytest.mark.parametrize(
    "approach,kwargs,counter",
    [
        ("chao_shen", {}, "chao_shen_global_calls"),
        ("chao_wang_jost", {}, "cwj_global_calls"),
        ("ansb", {"undersampled": 10}, "ansb_global_calls"),
    ],
)
def test_global_only_entropy_approaches_protocol_matches_python(
    monkeypatch, native, approach, kwargs, counter
):
    with im.backend("python"):
        expected = im.entropy(DATA, approach=approach, **kwargs)

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach=approach, **kwargs)
        value = est.global_val()
    assert value == pytest.approx(expected)
    assert est.backend_used == "rust"
    assert est.res_local is None
    assert getattr(native, counter) == 1
    spy.assert_clean()


def test_new_binding_cross_entropy_invalid_base_auto_vs_rust(native):
    with im.backend("python"):
        expected = im.cross_entropy(P_CROSS, Q_CROSS, approach="discrete", base=0)
    with im.backend("auto"):
        auto = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="discrete",
            base=0,
        )
        value = auto.global_val()
    assert value == pytest.approx(expected)
    assert auto.backend_used == "python"
    assert native.cross_global_calls == 0

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="discrete",
            base=0,
        ).global_val()
    assert native.cross_global_calls == 0


def test_native_runtime_error_is_not_retried_and_does_not_mutate_cache(
    monkeypatch,
):
    class BrokenNative:
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

        @staticmethod
        def discrete_entropy_mle_global(descriptor):
            raise RuntimeError("native global failure")

        @staticmethod
        def discrete_entropy_mle_local(descriptor, local_address, scale):
            raise RuntimeError("native local failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        with pytest.raises(RuntimeError, match="native global failure"):
            est.global_val()
    assert est.backend_used is None
    assert est.res_global is None
    assert est.res_local is None

    # Local loader failure after a successful global call keeps caches and
    # never retries Python.
    class LocalBrokenNative(BrokenNative):
        @staticmethod
        def discrete_entropy_mle_global(descriptor):
            return 0.5

    monkeypatch.setattr(common, "load_native", lambda: LocalBrokenNative())
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        assert est.global_val() == 0.5
        assert est.backend_used == "rust"
        with pytest.raises(RuntimeError, match="native local failure"):
            est.local_vals()
    assert est.res_global == 0.5
    assert est.res_local is None
    assert est.backend_used == "rust"
    with pytest.raises(RuntimeError, match="native local failure"):
        est.local_vals()
    assert est.res_local is None


def test_local_first_native_failure_leaves_caches_unset(monkeypatch):
    class BrokenLocalFirst(FakeLazyNative):
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

        def discrete_entropy_mle_global(self, data):
            self.global_calls += 1
            return 0.5

        def discrete_entropy_mle_local(self, data, local_address, scale):
            self.local_calls += 1
            raise RuntimeError("local-first native failure")

    native = BrokenLocalFirst()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        with pytest.raises(RuntimeError, match="local-first native failure"):
            est.local_vals()
    assert est.backend_used is None
    assert est.res_global is None
    assert est.res_local is None
    assert native.global_calls == 0
    assert native.local_calls == 1


def test_global_only_operation_preserves_estimator_local_error(monkeypatch):
    calls = {"global": 0, "extract": 0}

    class GlobalOnlyDiscrete(DiscreteHEstimator):
        def _simple_entropy(self):
            return 0.0

        def _extract_local_values(self):
            calls["extract"] += 1
            raise AssertionError("must not run Python extraction after Rust")

    def prepare(estimator):
        return "prepared"

    def invoke_global(native, prepared, estimator):
        calls["global"] += 1
        return 2.0

    register_operation(
        NativeOperation(
            estimator_type=GlobalOnlyDiscrete,
            capability="test.global_only",
            prepare=prepare,
            invoke_global=invoke_global,
            global_capability="test.global_only.global",
            local_unavailable_error=lambda: TheoreticalInconsistencyError(
                "theoretically inconsistent"
            ),
        )
    )

    class Native:
        CAPABILITIES = ("test.global_only.global",)

    monkeypatch.setattr(common, "load_native", lambda: Native())
    data = array([1, 2, 1], dtype=int64)

    with im.backend("rust"):
        est = GlobalOnlyDiscrete(data)
        assert est.global_val() == 2.0
        assert calls["global"] == 1
        with pytest.raises(
            TheoreticalInconsistencyError, match="theoretically inconsistent"
        ):
            est.local_vals()
    assert est.backend_used == "rust"
    assert est.res_global == 2.0
    assert est.res_local is None

    with im.backend("rust"):
        est2 = GlobalOnlyDiscrete(data)
        with pytest.raises(
            TheoreticalInconsistencyError, match="theoretically inconsistent"
        ):
            est2.local_vals()
    assert calls["global"] == 2
    assert calls["extract"] == 0
    assert est2.res_global == 2.0
    assert est2.res_local is None
    assert est2.backend_used == "rust"


def test_protocol_unavailable_local_never_calls_python_extraction(monkeypatch):
    calls = {"extract": 0}

    class UnavailableLocal(DiscreteHEstimator):
        def _simple_entropy(self):
            return 0.0

        def _extract_local_values(self):
            calls["extract"] += 1
            raise AssertionError("must not execute after native call")

    register_operation(
        NativeOperation(
            estimator_type=UnavailableLocal,
            capability="test.unavailable_local",
            prepare=lambda estimator: "prepared",
            invoke_global=lambda native, prepared, estimator: 1.5,
            global_capability="test.unavailable_local.global",
        )
    )

    class Native:
        CAPABILITIES = ("test.unavailable_local.global",)

    monkeypatch.setattr(common, "load_native", lambda: Native())
    with im.backend("rust"):
        est = UnavailableLocal(DATA)
        assert est.global_val() == 1.5
        with pytest.raises(
            UnsupportedOperation,
            match="Local values are not available for UnavailableLocal.",
        ):
            est.local_vals()
    assert calls["extract"] == 0
    assert est.res_global == 1.5
    assert est.res_local is None


def test_legacy_global_result_still_uses_python_local_extraction(monkeypatch):
    calls = {"extract": 0}
    local_values = array([0.25, 0.25])

    class LegacyLocalDiscrete(DiscreteHEstimator):
        def _simple_entropy(self):
            return 0.25

        def _extract_local_values(self):
            calls["extract"] += 1
            return local_values

    registry.register_adapter(
        LegacyLocalDiscrete,
        lambda estimator, selected_backend: BackendResult(0.25, None, "rust"),
    )

    class Native:
        CAPABILITIES = ()

    monkeypatch.setattr(common, "load_native", lambda: Native())
    with im.backend("rust"):
        est = LegacyLocalDiscrete(DATA)
        assert est.global_val() == 0.25
        assert est.local_vals() is local_values
    assert calls["extract"] == 1
    assert est.res_local is local_values


def test_protocol_adapter_is_not_shadowed_by_legacy_none(monkeypatch):
    class OrderedDiscrete(DiscreteHEstimator):
        def _simple_entropy(self):
            return 0.0

    # Registered first so a naive ordering would let None shadow the protocol.
    registry.register_adapter(OrderedDiscrete, lambda estimator, selected_backend: None)
    register_operation(
        NativeOperation(
            estimator_type=OrderedDiscrete,
            capability="test.ordered",
            prepare=lambda estimator: "prepared",
            invoke_global=lambda native, prepared, estimator: 3.0,
            global_capability="test.ordered.global",
        )
    )

    class Native:
        CAPABILITIES = ("test.ordered.global",)

    monkeypatch.setattr(common, "load_native", lambda: Native())
    with im.backend("rust"):
        est = OrderedDiscrete(DATA)
        assert est.global_val() == 3.0
    assert est.backend_used == "rust"


@dataclass(frozen=True)
class _PreparedMulti:
    source: object
    dest: object
    cond: object | None
    n: int


def test_multi_array_and_conditional_operation_protocol_pattern(monkeypatch):
    records = []

    class MultiInputEstimator(Estimator):
        def __init__(self, source, dest, cond=None):
            self.source = source
            self.dest = dest
            self.cond = cond
            super().__init__()

        def _calculate(self):
            return 0.0

    def prepare(estimator):
        arrays = [estimator.source, estimator.dest]
        if estimator.cond is not None:
            arrays.append(estimator.cond)
        descriptors = [discrete_array_descriptor(array) for array in arrays]
        if any(isinstance(item, DescriptorRejection) for item in descriptors):
            return NOT_APPLICABLE
        records.append(("prepare", len(descriptors)))
        return _PreparedMulti(
            descriptors[0],
            descriptors[1],
            descriptors[2] if estimator.cond is not None else None,
            descriptors[0].rows,
        )

    def invoke_global(native, prepared, estimator):
        records.append(("global", prepared.source.rows, prepared.cond.rows))
        return 2.5

    def invoke_local(native, prepared, estimator):
        records.append(("local", prepared.source.rows, prepared.cond.rows))
        return LocalResult(zeros(prepared.n), None)

    register_operation(
        NativeOperation(
            estimator_type=MultiInputEstimator,
            capability="test.multi",
            prepare=prepare,
            invoke_global=invoke_global,
            invoke_local=invoke_local,
            global_capability="test.multi.global",
            local_capability="test.multi.local",
        )
    )

    class Native:
        CAPABILITIES = ("test.multi.global", "test.multi.local")

    monkeypatch.setattr(common, "load_native", lambda: Native())
    source = array([1, 2, 1, 2], dtype=int64)
    dest = array([1, 1, 2, 2], dtype=int64)
    cond = array([0, 0, 1, 1], dtype=int64)

    records.clear()
    with im.backend("rust"):
        est = MultiInputEstimator(source, dest, cond=cond)
        assert est.global_val() == 2.5
    assert est.backend_used == "rust"
    assert records == [("prepare", 3), ("global", 4, 4)]
    assert est.res_local is None

    records.clear()
    with im.backend("rust"):
        est_local = MultiInputEstimator(source, dest, cond=cond)
        local_values = est_local.local_vals()
    assert_allclose(local_values, zeros(4))
    assert est_local.res_global == 0.0
    assert est_local.backend_used == "rust"
    assert records == [("prepare", 3), ("local", 4, 4)]


def test_local_capability_gap_after_global_never_retries_python(monkeypatch):
    class GapDiscrete(DiscreteHEstimator):
        def _simple_entropy(self):
            return 0.0

        def _extract_local_values(self):
            return zeros(len(self._native_raw_inputs()[0]))

    def prepare(estimator):
        return "prepared"

    def invoke_global(native, prepared, estimator):
        return 2.0

    def invoke_local(native, prepared, estimator):
        return None  # pragma: no cover - must never be reached

    register_operation(
        NativeOperation(
            estimator_type=GapDiscrete,
            capability="test.gap",
            prepare=prepare,
            invoke_global=invoke_global,
            invoke_local=invoke_local,
            global_capability="test.gap.global",
            local_capability="test.gap.local",
        )
    )

    class Native:
        CAPABILITIES = ("test.gap.global",)

    monkeypatch.setattr(common, "load_native", lambda: Native())
    data = array([1, 2, 1], dtype=int64)

    # Global-only path is still native; a later local request cannot retry
    # Python after a Rust call has already started.
    with im.backend("auto"):
        est = GapDiscrete(data)
        assert est.global_val() == 2.0
        assert est.backend_used == "rust"
        with pytest.raises(UnsupportedOperation, match="from the Rust backend"):
            est.local_vals()
    assert est.res_global == 2.0
    assert est.res_local is None
    assert est.backend_used == "rust"

    # Local-first under auto falls back before any Rust call starts.
    with im.backend("auto"):
        est_auto = GapDiscrete(data)
        local_values = est_auto.local_vals()
    assert est_auto.backend_used == "python"
    assert_allclose(local_values, zeros(3))
    assert est_auto.res_global == 0.0

    # Explicit rust raises before any Rust call for the unsupported local mode.
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        GapDiscrete(data).local_vals()


def test_base_derive_global_and_install_result_state():
    assert Estimator._derive_global(array([1.0, 3.0]), 5.0) == 5.0
    assert Estimator._derive_global(array([1.0, 3.0])) == 2.0

    est = DiscreteEntropyEstimator(DATA)
    est._install_backend_result(
        BackendResult(None, array([2.0, 4.0]), "rust", local_state="lazy")
    )
    assert est.res_global == 3.0
    assert_allclose(est.res_local, array([2.0, 4.0]))

    est._install_backend_result(
        BackendResult(None, None, "rust", local_state="unavailable_backend")
    )
    assert est.res_global is None
    assert est.res_local is None


def test_base_local_loader_and_fallback_edge_paths(caplog):
    est = DiscreteEntropyEstimator(DATA)
    est._local.loader = lambda: LocalResult(array([[1.0, 2.0]]), None)
    with pytest.raises(RuntimeError, match="Local values must be a 1D array"):
        est._load_local_values()

    est2 = DiscreteEntropyEstimator(DATA)
    est2.res_global = None
    est2.res_local = None
    est2._local.loader = lambda: LocalResult(array([1.0, 3.0]), None)
    est2._load_local_values()
    assert est2.res_global == 2.0
    assert_allclose(est2.res_local, array([1.0, 3.0]))

    est3 = DiscreteEntropyEstimator(DATA)
    est3.res_global = None
    est3.res_local = None
    est3._local.reset()
    est3._local.loader = lambda: LocalResult(array([2.0, 4.0]), None)
    est3.global_val = lambda: None
    est3._extract_local_values_fallback()
    assert est3.res_global == 3.0
    assert_allclose(est3.res_local, array([2.0, 4.0]))

    est4 = DiscreteEntropyEstimator(DATA)
    est4.res_global = None
    est4.res_local = None
    est4._local.reset()
    est4._calculate_requested = lambda request: None
    est4.global_val = lambda: None
    assert est4.local_vals() is None

    est5 = DiscreteEntropyEstimator(DATA)
    est5.res_global = None
    est5.res_local = None
    caplog.clear()
    est5._warn_on_local_mean_mismatch()
    assert est5.res_global is None
    assert est5.res_local is None
    assert not [record for record in caplog.records if record.levelname == "WARNING"]


def test_discrete_internal_lazy_validation_edges(caplog):
    counts_est = DiscreteEntropyEstimator.from_counts(uniq=[0, 1], counts=[1, 1])
    caplog.clear()
    counts_est._setup_lazy_holders()
    assert counts_est._needs_reduction is None
    assert counts_est._lazy_values is None
    counts_est._check_data()
    assert counts_est._raw_inputs is None
    assert counts_est.data[0].N == 2
    assert not [record for record in caplog.records if record.levelname == "WARNING"]
    counts_est._discrete_data = None
    counts_est._raw_inputs = None
    with pytest.raises(AttributeError, match="Discrete data is not available"):
        _ = counts_est.data

    est = DiscreteEntropyEstimator(DATA)
    est.data = (
        array([1, 2, 1], dtype=int64),
        array([[1, 2], [2, 1]], dtype=int64),
    )
    est._setup_lazy_holders()
    assert est._needs_reduction == (False, True)

    with pytest.raises(ValueError, match="1D or 2D"):
        DiscreteEntropyEstimator(array([[[1, 2]]], dtype=int64))
    with pytest.raises(ValueError, match="must not be empty"):
        DiscreteEntropyEstimator(array([], dtype=int64).reshape(0, 2))
    with pytest.raises(ValueError, match="must not be empty"):
        DiscreteEntropyEstimator((array([], dtype=int64), array([], dtype=int64)))
    assert est._validate_reducible((array([1, 2], dtype=int64),)) is None
    assert est._validate_reducible(123) is None


def test_protocol_helper_edges(monkeypatch):
    with pytest.raises(RuntimeError, match="one-dimensional array"):
        protocol_module._scale_local(array([[1.0, 2.0]]), None, 1.0)

    global_value, local_values = protocol_module._scale_local(
        array([1.0, 2.0]), 3.0, 0.0
    )
    assert global_value == 0.0
    assert_allclose(local_values, zeros(2))

    global_value, local_values = protocol_module._scale_local(
        array([1.0, float("nan")]), None, 0.0, derive_global=False
    )
    assert global_value is None
    assert local_values[0] == 0.0
    assert isnan(local_values[1])

    global_value, local_values = protocol_module._scale_local(
        array([1.0, 2.0]), 6.0, 2.0
    )
    assert global_value == 12.0
    assert_allclose(local_values, array([2.0, 4.0]))

    bad_local_op = NativeOperation(
        estimator_type=object,
        capability="test.bad_local",
        prepare=lambda estimator: None,
        invoke_global=lambda native, prepared, estimator: 1.0,
        invoke_local=lambda native, prepared, estimator: "not a LocalResult",
        global_capability="test.bad_local.global",
        local_capability="test.bad_local.local",
    )
    with pytest.raises(RuntimeError, match="must return a LocalResult"):
        protocol_module._invoke_local(bad_local_op, None, None, None)

    scaled_op = NativeOperation(
        estimator_type=object,
        capability="test.scaled",
        prepare=lambda estimator: None,
        invoke_global=lambda native, prepared, estimator: 1.0,
        invoke_local=lambda native, prepared, estimator, scale: LocalResult(
            array([2.0, 4.0]), 9.0
        ),
        scaled_locals=True,
    )
    scaled_values = array([2.0, 4.0])
    assert protocol_module._finish_local_result(
        scaled_op, LocalResult(scaled_values, 9.0), 1.0, derive_global=False
    ) == (None, scaled_values)
    assert protocol_module._finish_local_result(
        scaled_op, LocalResult(scaled_values, 9.0), 1.0, derive_global=True
    ) == (9.0, scaled_values)
    with pytest.raises(RuntimeError, match="must return the scaled global"):
        protocol_module._finish_local_result(
            scaled_op,
            LocalResult(scaled_values, None),
            1.0,
            derive_global=True,
        )

    no_global_op = NativeOperation(
        estimator_type=object,
        capability="test.no_global",
        prepare=lambda estimator: "prepared",
        invoke_global=None,
        global_capability="test.no_global.global",
    )

    class Native:
        CAPABILITIES = ("test.no_global.global",)

    monkeypatch.setattr(common, "load_native", lambda: Native())
    assert (
        protocol_module._run_operation(
            no_global_op,
            SimpleNamespace(base="e"),
            "auto",
            ResultRequest.GLOBAL,
        )
        is None
    )

    class MissingGlobal:
        CAPABILITIES = ()

    monkeypatch.setattr(common, "load_native", lambda: MissingGlobal())
    assert (
        protocol_module._run_operation(
            no_global_op,
            SimpleNamespace(base="e"),
            "auto",
            ResultRequest.LOCAL,
        )
        is NOT_APPLICABLE
    )


def test_entropy_protocol_helper_edges(native):
    counts_est = DiscreteEntropyEstimator.from_counts(uniq=[0, 1], counts=[1, 1])
    assert entropy_adapter._prepare_entropy_buffer(counts_est) is NOT_APPLICABLE
    multi_input = SimpleNamespace(
        _native_raw_inputs=lambda: (
            array([1, 2], dtype=int64),
            array([3, 4], dtype=int64),
        )
    )
    assert entropy_adapter._prepare_entropy_buffer(multi_input) is NOT_APPLICABLE

    invalid_k = im.estimator(DATA, measure="h", approach="bayes", alpha="jeffrey", K=-1)
    assert entropy_adapter._prepare_bayes_entropy(invalid_k) is NOT_APPLICABLE
    unsupported_bayes = im.estimator(
        array(["b", "a"]), measure="h", approach="bayes", alpha="jeffrey"
    )
    rejection = entropy_adapter._prepare_bayes_entropy(unsupported_bayes)
    assert isinstance(rejection, DescriptorRejection)
    assert "discrete descriptor does not support" in rejection.warning

    for kwargs in (
        {"K": 0},
        {"K": -1},
        {"undersampled": True},
        {"undersampled": "bad"},
    ):
        est = im.estimator(DATA, measure="h", approach="ansb", **kwargs)
        assert entropy_adapter._prepare_ansb_entropy(est) is NOT_APPLICABLE
    unsupported_ansb = im.estimator(
        array(["a", "b", "a"]), measure="h", approach="ansb"
    )
    rejection = entropy_adapter._prepare_ansb_entropy(unsupported_ansb)
    assert isinstance(rejection, DescriptorRejection)
    assert "discrete descriptor does not support" in rejection.warning


def test_bayes_entropy_argument_plumbing(native):
    with im.backend("rust"):
        laplace = im.estimator(
            DATA, measure="h", approach="bayes", alpha="laplace", K=4
        )
        assert laplace.global_val() == pytest.approx(1.25)
        assert native.bayes_entropy_args == ("laplace", 0.0, 4)

        numeric = im.estimator(DATA, measure="h", approach="bayes", alpha=0.5)
        assert numeric.global_val() == pytest.approx(1.25)
        assert native.bayes_entropy_args == ("value", 0.5, None)
    assert laplace.backend_used == numeric.backend_used == "rust"
    assert native.bayes_entropy_calls == 2


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"numeric_as_float": False}, ("value", HUGE_ALPHA)),
        ({"overflow_to_none": True}, None),
    ],
)
def test_bayes_alpha_kind_overflow_options(kwargs, expected):
    assert bayes_alpha_kind(HUGE_ALPHA, **kwargs) == expected


def test_bayes_alpha_kind_overflow_error_is_preserved(native):
    with pytest.raises(OverflowError):
        bayes_alpha_kind(HUGE_ALPHA)

    with im.backend("rust"):
        est = im.estimator(DATA, measure="h", approach="bayes", alpha=HUGE_ALPHA)
        with pytest.raises(OverflowError):
            est.global_val()
    assert est.backend_used is None
    assert est.res_global is None
    assert native.bayes_entropy_calls == 0


def test_ansb_entropy_k_override_defined_calls_native(native):
    data = array([1, 1, 2, 3], dtype=int64)
    with im.backend("python"):
        expected = im.estimator(
            data, measure="h", approach="ansb", K=2, undersampled=10
        ).global_val()
    with im.backend("rust"):
        est = im.estimator(data, measure="h", approach="ansb", K=2, undersampled=10)
        assert est.global_val() == pytest.approx(expected)
    assert est.backend_used == "rust"
    assert native.ansb_global_calls == 1


def test_mi_cmi_protocol_helper_edges():
    cmi_bad = SimpleNamespace(data=(MI_X, MI_Y, MI_Z), cond=MI_Z, base="e")
    assert mi_adapter._prepare_mi_series(cmi_bad, True) is NOT_APPLICABLE

    empty = SimpleNamespace(data=(), base="e")
    assert mi_adapter._prepare_mi_series(empty, False) is NOT_APPLICABLE
    nonarrays = SimpleNamespace(data=([1, 2], [3, 4]), base="e")
    rejection = mi_adapter._prepare_mi_series(nonarrays, False)
    assert isinstance(rejection, DescriptorRejection)

    bad_base = SimpleNamespace(
        data=(array([1, 2], dtype=int64), array([1, 2], dtype=int64)),
        base=0,
    )
    assert mi_adapter._prepare_mi_series(bad_base, False) is NOT_APPLICABLE

    mismatched = SimpleNamespace(
        data=(array([1, 2], dtype=int64), array([1, 2, 3], dtype=int64)),
        base="e",
    )
    rejection = mi_adapter._prepare_mi_series(mismatched, False)
    assert isinstance(rejection, DescriptorRejection)
    assert "equally sized arrays" in rejection.reason

    prepared_bad = SimpleNamespace(
        data=(array([1.0, 2.0]), array([1.0, 2.0])),
        base="e",
        alpha="jeffrey",
        K=None,
    )
    rejection = mi_adapter._prepare_mi_series(prepared_bad, False)
    assert isinstance(rejection, DescriptorRejection)
    assert "does not support label dtype" in rejection.reason

    params_bad = SimpleNamespace(
        data=(array([1, 2], dtype=int64), array([1, 2], dtype=int64)),
        base="e",
        alpha=-1,
        K=None,
    )
    assert mi_adapter._prepare_bayes_mi(params_bad, False) is NOT_APPLICABLE


@pytest.mark.parametrize("n_arrays", [1, 3])
def test_cross_entropy_validate_requires_two_data_arrays(n_arrays):
    arrays = tuple(array([1, 2], dtype=int64) for _ in range(n_arrays))
    estimator = SimpleNamespace(base="e", _native_raw_inputs=lambda: arrays)
    assert ce_adapter._validate_cross_entropy(estimator) == (
        "Native discrete cross-entropy requires two data arrays."
    )


def test_cross_entropy_protocol_helper_edges():
    error = ce_adapter._cross_local_error()
    assert isinstance(error, UnsupportedOperation)
    assert "only be calculated" in str(error)

    counts_est = DiscreteEntropyEstimator.from_counts(uniq=[0, 1], counts=[1, 1])
    assert ce_adapter._prepare_cross_descriptors(counts_est) is NOT_APPLICABLE
    one_input = SimpleNamespace(
        _native_raw_inputs=lambda: (array([1, 2], dtype=int64),),
        base="e",
    )
    assert ce_adapter._prepare_cross_descriptors(one_input) is NOT_APPLICABLE

    bad_base = im.estimator(
        P_CROSS,
        Q_CROSS,
        measure="cross_entropy",
        approach="bayes",
        alpha="jeffrey",
        base=0,
    )
    assert ce_adapter._prepare_bayes_cross_entropy(bad_base) is NOT_APPLICABLE

    bad_params = im.estimator(
        P_CROSS,
        Q_CROSS,
        measure="cross_entropy",
        approach="bayes",
        alpha=-1,
    )
    assert ce_adapter._prepare_bayes_cross_entropy(bad_params) is NOT_APPLICABLE


def test_lazy_discrete_data_direct_helpers_and_registry_lookup():
    raw = array([1, 2, 1], dtype=int64)
    lazy = LazyDiscreteData(raw)
    assert lazy.data is raw
    assert lazy.N == 3
    assert_allclose(lazy.counts, array([2, 1]))
    assert list(lazy.uniq) == [1, 2]
    assert lazy.resolve() is lazy.resolve()

    with pytest.raises(ValueError, match="must not be empty"):
        LazyDiscreteData(array([], dtype=int64))

    assert registry.adapter_for(object()) is None
