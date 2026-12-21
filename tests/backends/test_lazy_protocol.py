"""Tests for the lazy-result and native-preparation protocol."""

from dataclasses import dataclass
from io import UnsupportedOperation
import math
import warnings

import pytest
from numpy import array, int64, isnan, mean, zeros
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import discrete_cross_entropy as ce_adapter
from infomeasure.backends import discrete_entropy as entropy_adapter
from infomeasure.backends import discrete_mi_cmi as mi_adapter
from infomeasure.backends import registry
from infomeasure.backends.models import NOT_APPLICABLE, BackendResult
from infomeasure.backends.protocol import (
    LocalNats,
    NativeArray,
    NativeOperation,
    _scale_global,
    native_array,
    native_arrays,
    register_operation,
)
from infomeasure.estimators.base import DiscreteHEstimator, Estimator
from infomeasure.utils.data import DiscreteData, LazyDiscreteData
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    TheoreticalInconsistencyError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative, LegacyFakeNative

# Patch targets inside production modules that bind numpy.unique directly.
import infomeasure.utils.data as data_module


DATA = array([1, 1, 2, 3, 3, 4, 5], dtype=int64)
P_CROSS = array([1, 1, 2, 2, 3, 3, 3, 4], dtype=int64)
Q_CROSS = array([2, 3, 3, 5, 6], dtype=int64)
MI_X = array([1, 1, 2, 2, 1, 1, 2, 2], dtype=int64)
MI_Y = array([1, 2, 1, 2, 1, 2, 1, 2], dtype=int64)
MI_Z = array([0, 0, 1, 1, 0, 0, 1, 1], dtype=int64)


@pytest.fixture(autouse=True)
def isolate_registry():
    """Restore registry mutations made by synthetic-operation tests."""
    registry.load_adapters()
    adapters = list(registry._ADAPTERS)
    loaded = registry._LOADED
    yield
    registry._ADAPTERS[:] = adapters
    registry._LOADED = loaded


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
        monkeypatch.setattr(entropy_adapter, "factorize_discrete", counted_factorize)
        monkeypatch.setattr(ce_adapter, "factorize_discrete", counted_factorize)
        monkeypatch.setattr(mi_adapter, "factorize_discrete", counted_factorize)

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


def test_global_only_skips_discrete_data_and_locals(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, _ = _python_reference()

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        # Construction is lazy too: no DiscreteData materialization yet.
        assert est.backend_used is None
        assert est._discrete_data is None
        assert est._lazy_values[0]._resolved is None
        value = est.global_val()

    assert_allclose(value, expected_global)
    assert est.backend_used == "rust"
    assert est.res_global == value
    assert est.res_local is None
    assert native.global_calls == 1
    assert native.local_calls == 0
    assert est._discrete_data is None
    assert est._lazy_values[0]._resolved is None
    assert est._local_state == "lazy"
    assert est._local_loader is not None
    spy.assert_clean()

    # Repeat global call: no new native call, no materialization.
    assert est.global_val() == value
    assert native.global_calls == 1
    spy.assert_clean()


def test_public_calculate_defaults_to_global_only(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
    assert est._discrete_data is None
    est.data = (array([3, 3, 4], dtype=int64),)
    assert est._raw_inputs is not None
    assert est._discrete_data is None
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
def test_local_first_computes_locals_once_and_derives_global(monkeypatch, base):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, expected_local = _python_reference(base=base)

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="discrete", base=base)
        locals_result = est.local_vals()

    assert_allclose(locals_result, expected_local)
    assert native.local_calls == 1
    assert native.global_calls == 0
    assert est.backend_used == "rust"
    assert est._local_state == "loaded"
    assert est._local_loader is None
    assert est.res_local is locals_result
    assert_allclose(est.res_global, mean(locals_result))
    assert_allclose(est.global_val(), expected_global, atol=1e-12)
    if base == 0:
        assert_allclose(locals_result, zeros(len(DATA)))
        assert est.res_global == 0.0
    assert est._discrete_data is None
    spy.assert_clean()

    # Repeated calls are cache hits with no extra native/local work.
    assert est.local_vals() is locals_result
    assert est.global_val() == est.res_global
    assert native.local_calls == 1
    assert native.global_calls == 0
    spy.assert_clean()


def test_global_then_local_uses_lazy_loader_once(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
    assert est._local_state == "loaded"
    assert est._local_loader is None
    assert est.backend_used == "rust"
    spy.assert_clean()

    est.local_vals()
    est.global_val()
    assert native.global_calls == 1
    assert native.local_calls == 1


def test_python_backend_behavior_remains_exactly_reference(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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


def test_new_binding_unsupported_entropy_inputs_defer_to_legacy(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    cases = [
        array(["b", "a", "b", "c"], dtype=object),
        array(["b", "a", "b", "c"]),
        array([1.0, 2.0, 1.0, 3.0]),
        array([1.0, float("nan"), 2.0, float("nan"), 1.0]),
        array([1 + 1j, 2 + 0j, 1 + 1j]),
        DATA[::2],
        (
            array([1, 2, 1, 2], dtype=int64),
            array([4, 4, 5, 5], dtype=int64),
        ),
        array([[0, 3], [4, 4], [4, 4], [0, 3]], dtype=int64),
    ]
    for data in cases:
        with im.backend("python"):
            expected = im.entropy(data, approach="discrete")
        for backend in ("auto", "rust"):
            native.legacy_entropy_calls = 0
            native.global_calls = 0
            native.local_calls = 0
            with im.backend(backend):
                est = im.estimator(data, measure="h", approach="discrete")
                value = est.global_val()
            assert value == pytest.approx(expected), (backend, data)
            assert est.backend_used == "rust"
            assert native.legacy_entropy_calls == 1
            assert native.global_calls == 0
            assert native.local_calls == 0


def test_new_binding_unsupported_cross_entropy_inputs_defer_to_legacy(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    cases = [
        (
            array(["a", "b", "a"], dtype=object),
            array(["b", "a", "a"], dtype=object),
        ),
        (array(["a", "b", "a"]), array(["b", "a", "a"])),
        (array([1.0, 2.0, 1.0]), array([2.0, 1.0, 1.0])),
        (P_CROSS[::2], Q_CROSS[::2]),
    ]
    for p, q in cases:
        with im.backend("python"):
            expected = im.cross_entropy(p, q, approach="discrete")
        for backend in ("auto", "rust"):
            native.legacy_cross_calls = 0
            native.cross_global_calls = 0
            with im.backend(backend):
                est = im.estimator(p, q, measure="cross_entropy", approach="discrete")
                value = est.global_val()
            assert value == pytest.approx(expected), (backend, p, q)
            assert est.backend_used == "rust"
            assert native.legacy_cross_calls == 1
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


def test_legacy_adapter_remains_active_for_old_binding(monkeypatch):
    legacy = LegacyFakeNative()
    monkeypatch.setattr(common, "load_native", lambda: legacy)
    expected_global, expected_local = _python_reference()

    with im.backend("rust"):
        est = im.estimator(DATA, measure="h", approach="discrete")
        value = est.global_val()
        local_values = est.local_vals()

    assert_allclose(value, expected_global)
    assert_allclose(local_values, expected_local)
    assert est.backend_used == "rust"
    assert legacy.calls == 1
    # Old adapter behavior is unchanged (legacy adapter factorizes/materializes).
    assert est._discrete_data is not None


def test_legacy_cross_entropy_fallback_for_old_binding(monkeypatch):
    legacy = LegacyFakeNative()
    monkeypatch.setattr(common, "load_native", lambda: legacy)
    with im.backend("python"):
        expected = im.cross_entropy(P_CROSS, Q_CROSS, approach="discrete")

    for backend in ("auto", "rust"):
        legacy.cross_calls = 0
        with im.backend(backend):
            est = im.estimator(
                P_CROSS, Q_CROSS, measure="cross_entropy", approach="discrete"
            )
            value = est.global_val()
        assert value == pytest.approx(expected)
        assert est.backend_used == "rust"
        assert legacy.cross_calls == 1
    with pytest.raises(UnsupportedOperation):
        est.local_vals()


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
        pytest.raises(UnsupportedBackendOperationError, match="does not provide"),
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
    assert est._local_state == "unavailable_backend"
    with pytest.raises(UnsupportedOperation, match="from the Rust backend"):
        est.local_vals()

    # Local-first auto falls back to Python before any Rust call.
    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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


def test_mi_cmi_new_protocol_global_and_local(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("python"):
        mi_ref = im.estimator(MI_X, MI_Y, measure="mi", approach="discrete")
        mi_global_ref = mi_ref.global_val()
        mi_local_ref = mi_ref.local_vals()
        cmi_ref = im.estimator(
            MI_X, MI_Y, cond=MI_Z, measure="cmi", approach="discrete"
        )
        cmi_global_ref = cmi_ref.global_val()
        cmi_local_ref = cmi_ref.local_vals()

    monkeypatch.setattr(
        mi_adapter,
        "_contains_nan",
        lambda *args, **kwargs: pytest.fail("legacy _contains_nan called"),
    )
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

    native = FakeLazyNative()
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

    native = FakeLazyNative()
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


def test_mi_float_nan_and_unsupported_inputs_preserve_legacy_path(monkeypatch, caplog):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
    assert any(
        "NaN labels are not supported" in record.message for record in caplog.records
    )

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(x, y, measure="mi", approach="discrete").global_val()

    object_x = array([1, 2, 1, 2], dtype=object)
    object_y = array([1, 1, 2, 2], dtype=object)
    with im.backend("python"):
        object_expected = im.mutual_information(object_x, object_y, approach="discrete")
    with im.backend("rust"):
        object_est = im.estimator(object_x, object_y, measure="mi", approach="discrete")
        object_value = object_est.global_val()
    assert object_value == pytest.approx(object_expected)
    assert object_est.backend_used == "rust"
    assert native.mi_global_calls == 0
    assert native.legacy_mi_calls == 1


def test_native_array_scope_integer_contiguous_only():
    assert isinstance(native_array(array([1, 2, 3], dtype=int64)), NativeArray)
    assert isinstance(native_array(array([True, False, True], dtype=bool)), NativeArray)
    rejected = [
        array([1.0, 2.0]),
        array([1.0, float("nan")]),
        array([1 + 1j, 2 + 0j]),
        array(["a", "b"]),
        array(["a", "b"], dtype=object),
        DATA[::2],
        array([[1, 2], [3, 4]], dtype=int64),
        array([], dtype=int64),
        [1, 2, 3],
    ]
    assert all(native_array(values) is None for values in rejected)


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
    monkeypatch, caplog
):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
    assert est._discrete_data is None
    spy.assert_clean()

    # Undefined (no coincidences) with base 0 must preserve NaN, not turn into 0.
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
    assert native.ansb_global_calls == 2
    assert any(
        "No coincidences in data - ANSB estimator is undefined" in record.message
        for record in caplog.records
    )
    assert est_unique.res_local is None

    # Defined finite base-0 result retains Python's zero semantics.
    with im.backend("python"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        py_defined_base = im.entropy(defined, approach="ansb", base=0, undersampled=10)
    with im.backend("auto"):
        est_defined_base = im.estimator(
            defined, measure="h", approach="ansb", base=0, undersampled=10
        )
        assert est_defined_base.global_val() == pytest.approx(py_defined_base)
    assert est_defined_base.res_global == 0.0
    assert native.ansb_global_calls == 3

    # K override guards undefined cases before the native call.
    override_data = array([1, 2, 3], dtype=int64)
    for k_override, expect_no_coincidences in ((5, False), (3, True)):
        native.ansb_global_calls = 0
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

        def discrete_entropy_ansb_global(self, address, n, dtype, k_override):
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
def test_protocol_unavailable_local_messages_match_python(
    monkeypatch, approach, kwargs
):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
    assert est._local_state == "unavailable_estimator"


def test_cwj_entropy_and_mi_warning_metadata_results(monkeypatch, caplog):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("python"):
        expected = im.entropy(DATA, approach="chao_wang_jost")

    spy = PrepSpy(monkeypatch)
    with im.backend("auto"):
        est = im.estimator(DATA, measure="h", approach="chao_wang_jost")
        assert est.global_val() == pytest.approx(expected)
    assert est.backend_used == "rust"
    assert native.cwj_global_calls == 1
    assert est._discrete_data is None
    spy.assert_clean()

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
    assert native.cwj_global_calls == 2
    assert any(
        "There are no singletons and doubletons in the data, "
        "the corrections becomes negible." in record.message
        for record in caplog.records
    )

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


def test_mi_and_cmi_ansb_warning_metadata_and_undefined(monkeypatch, caplog):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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

    unique = array([0, 1, 2, 3], dtype=int64)
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("rust"):
        mi_undefined = im.estimator(
            unique, unique, measure="mi", approach="ansb", undersampled=10
        )
        undefined_value = mi_undefined.global_val()
    assert isnan(undefined_value)
    assert mi_undefined.backend_used == "rust"
    assert native.mi_ansb_calls == 2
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

        def mi_discrete_ansb_global(self, series_args, n):
            return 1.0

    monkeypatch.setattr(common, "load_native", lambda: BadTupleNative())
    with (
        im.backend("rust"),
        pytest.raises(RuntimeError, match="must return"),
    ):
        im.estimator(MI_X, MI_Y, measure="mi", approach="ansb").global_val()


def test_bayes_mi_and_cross_argument_plumbing(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    monkeypatch.setattr(
        mi_adapter,
        "_contains_nan",
        lambda *args, **kwargs: pytest.fail("legacy _contains_nan called"),
    )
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
    assert cross_bayes._discrete_data is None
    assert cross_numeric._discrete_data is None
    spy.assert_clean()


def test_global_only_entropy_and_mi_protocol_paths(monkeypatch):
    class GlobalOnlyNative(FakeLazyNative):
        CAPABILITIES = FakeLazyNative.CAPABILITIES + (
            "entropy.discrete.bonachela.global",
            "mi.discrete.bonachela.global",
        )

        def discrete_entropy_bonachela_global(self, address, n, dtype):
            self.global_calls += 1
            return 1.0

        def mi_discrete_bonachela_global(self, series_args, n):
            self.mi_global_calls += 1
            return 1.0

    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("rust"):
        entropy_est = im.estimator(DATA, measure="h", approach="bonachela")
        assert entropy_est.global_val() == pytest.approx(1.0)
        entropy_est._extract_local_values = lambda: pytest.fail("Python extraction")
        with pytest.raises(TheoreticalInconsistencyError):
            entropy_est.local_vals()

        mi_est = im.estimator(MI_X, MI_Y, measure="mi", approach="bonachela")
        assert mi_est.global_val() == pytest.approx(1.0)
        mi_est._extract_local_values = lambda: pytest.fail("Python extraction")
        with pytest.raises(UnsupportedOperation):
            mi_est.local_vals()
    assert entropy_est.backend_used == mi_est.backend_used == "rust"
    assert native.global_calls == 1
    assert native.mi_global_calls == 1


def test_cross_entropy_global_only_new_protocol(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
    assert est._discrete_data is None
    spy.assert_clean()

    with pytest.raises(UnsupportedOperation):
        est.local_vals()
    assert native.cross_global_calls == 1
    spy.assert_clean()


def test_cross_entropy_no_common_support_warning_new_protocol(monkeypatch, caplog):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    p = array([1, 2], dtype=int64)
    q = array([3, 4], dtype=int64)
    with caplog.at_level("WARNING"), im.backend("auto"):
        est = im.estimator(p, q, measure="cross_entropy", approach="discrete")
        value = est.global_val()
    assert value == 0.0
    assert est.backend_used == "rust"
    assert any(
        "No common support between the two distributions." in record.message
        for record in caplog.records
    )


def test_other_entropy_and_cross_approaches_use_protocol(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
        assert mm._discrete_data is None
        assert native.mm_global_calls == 1
        assert native.mm_local_calls == 0
        assert native.global_calls == 0

        mm_local = im.estimator(DATA, measure="h", approach="miller_madow")
        assert_allclose(mm_local.local_vals(), mm_local_ref)
        assert mm_local.backend_used == "rust"
        assert native.mm_global_calls == 1
        assert native.mm_local_calls == 1
        assert native.local_calls == 0

        cross_mm = im.estimator(
            P_CROSS, Q_CROSS, measure="cross_entropy", approach="miller_madow"
        )
        assert cross_mm.global_val() == pytest.approx(cross_mm_ref)
        assert cross_mm.backend_used == "rust"
        assert cross_mm._discrete_data is None
        assert native.cross_mm_global_calls == 1
        assert native.cross_global_calls == 0
    spy.assert_clean()


def test_new_binding_cross_entropy_invalid_base_auto_vs_rust(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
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
        def discrete_entropy_mle_global(address, n, dtype):
            raise RuntimeError("native global failure")

        @staticmethod
        def discrete_entropy_mle_local(address, local_address, n, dtype):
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
        def discrete_entropy_mle_global(address, n, dtype):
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
    assert est._local_loader is not None


def test_local_first_native_failure_leaves_caches_unset(monkeypatch):
    class BrokenLocalFirst(FakeLazyNative):
        CAPABILITIES = (
            "entropy.discrete.mle.global",
            "entropy.discrete.mle.local",
        )

        def discrete_entropy_mle_global(self, address, n, dtype):
            self.global_calls += 1
            return 0.5

        def discrete_entropy_mle_local(self, address, local_address, n, dtype):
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
    assert est._discrete_data is None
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
    assert est._discrete_data is None
    assert est._local_state == "unavailable_estimator"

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
    assert est2._discrete_data is None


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
        descriptors = native_arrays(arrays)
        if descriptors is None:
            return NOT_APPLICABLE
        records.append(("prepare", len(descriptors)))
        return _PreparedMulti(
            descriptors[0],
            descriptors[1],
            descriptors[2] if estimator.cond is not None else None,
            descriptors[0].length,
        )

    def invoke_global(native, prepared, estimator):
        records.append(("global", prepared.source.length, prepared.cond.length))
        return 2.5

    def invoke_local(native, prepared, estimator):
        records.append(("local", prepared.source.length, prepared.cond.length))
        return LocalNats(zeros(prepared.n), None)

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
    assert est._discrete_data is None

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
