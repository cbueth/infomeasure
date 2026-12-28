"""Native backend tests for Kullback-Leibler divergence orchestration."""

from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from numpy import array, float64, int64
from numpy.testing import assert_allclose, assert_array_equal

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import registry
from infomeasure.backends.descriptors import DescriptorRejection
from infomeasure.backends.protocol import NativeOperation, register_operation
from infomeasure.composite_measures import kld as kld_module
from infomeasure.estimators.base import Estimator
from infomeasure.estimators.entropy.discrete import DiscreteEntropyEstimator
from infomeasure.estimators.entropy.ordinal import OrdinalEntropyEstimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    TheoreticalInconsistencyError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

DISCRETE_P = array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=int64)
DISCRETE_Q = array([0, 1, 1, 1, 2, 2, 3], dtype=int64)
KERNEL_P = array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], dtype=float64)
KERNEL_Q = array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7], dtype=float64)
ORDINAL_P = array(
    [1.0, 3.0, 2.0, 4.0, 1.0, 3.0, 2.0, 5.0, 4.0, 2.0, 1.0, 3.0], dtype=float64
)
ORDINAL_Q = array(
    [2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0, 3.0, 1.0, 2.0], dtype=float64
)
EXPONENTIAL_P = array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0], dtype=float64)
EXPONENTIAL_Q = array([0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9], dtype=float64)

FAKE_PARITY_CASES = (
    (
        "discrete",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        "cross_global_calls",
        "global_calls",
    ),
    (
        "miller_madow",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        "cross_mm_global_calls",
        "mm_global_calls",
    ),
    (
        "kernel",
        {"bandwidth": 0.5, "kernel": "gaussian"},
        KERNEL_P,
        KERNEL_Q,
        "kernel_cross_global_calls",
        "kernel_global_calls",
    ),
    (
        "kernel",
        {"bandwidth": 0.5, "kernel": "box"},
        KERNEL_P,
        KERNEL_Q,
        "kernel_cross_global_calls",
        "kernel_global_calls",
    ),
    (
        "ordinal",
        {"embedding_dim": 2, "stable": True},
        ORDINAL_P,
        ORDINAL_Q,
        "ordinal_cross_global_calls",
        "ordinal_global_calls",
    ),
    (
        "symbolic",
        {"embedding_dim": 3, "step_size": 2},
        ORDINAL_P,
        ORDINAL_Q,
        "ordinal_cross_global_calls",
        "ordinal_global_calls",
    ),
    (
        "permutation",
        {"embedding_dim": 2, "stable": True},
        ORDINAL_P,
        ORDINAL_Q,
        "ordinal_cross_global_calls",
        "ordinal_global_calls",
    ),
    (
        "kl",
        {"k": 1, "noise_level": 0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "kl_cross_global_calls",
        "kl_global_calls",
    ),
    (
        "metric",
        {"k": 1, "noise_level": 0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "kl_cross_global_calls",
        "kl_global_calls",
    ),
    (
        "renyi",
        {"k": 2, "alpha": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "renyi_cross_global_calls",
        "renyi_global_calls",
    ),
    (
        "renyi",
        {"k": 1, "alpha": 1.0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "renyi_cross_global_calls",
        "renyi_global_calls",
    ),
    (
        "tsallis",
        {"k": 2, "q": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "tsallis_cross_global_calls",
        "tsallis_global_calls",
    ),
    (
        "tsallis",
        {"k": 1, "q": 1.0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "tsallis_cross_global_calls",
        "tsallis_global_calls",
    ),
)

BASE_CASES = (
    (
        "discrete",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        "cross_global_calls",
        "global_calls",
    ),
    (
        "kernel",
        {"bandwidth": 0.5, "kernel": "gaussian"},
        KERNEL_P,
        KERNEL_Q,
        "kernel_cross_global_calls",
        "kernel_global_calls",
    ),
    (
        "ordinal",
        {"embedding_dim": 2, "stable": True},
        ORDINAL_P,
        ORDINAL_Q,
        "ordinal_cross_global_calls",
        "ordinal_global_calls",
    ),
    (
        "kl",
        {"k": 1, "noise_level": 0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "kl_cross_global_calls",
        "kl_global_calls",
    ),
    (
        "renyi",
        {"k": 2, "alpha": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "renyi_cross_global_calls",
        "renyi_global_calls",
    ),
    (
        "tsallis",
        {"k": 2, "q": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "tsallis_cross_global_calls",
        "tsallis_global_calls",
    ),
)

BASE_ZERO_CASES = (
    BASE_CASES[0],
    BASE_CASES[2],
    (
        "renyi",
        {"k": 2, "alpha": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "renyi_cross_global_calls",
        "renyi_global_calls",
    ),
)

REAL_PARITY_CASES = (
    (
        "discrete",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        "e",
        "discrete_cross_entropy_mle_global",
        "discrete_entropy_mle_global",
    ),
    (
        "discrete",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        2,
        "discrete_cross_entropy_mle_global",
        "discrete_entropy_mle_global",
    ),
    (
        "discrete",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        10,
        "discrete_cross_entropy_mle_global",
        "discrete_entropy_mle_global",
    ),
    (
        "miller_madow",
        {},
        DISCRETE_P,
        DISCRETE_Q,
        2.5,
        "discrete_cross_entropy_miller_madow_global",
        "discrete_entropy_miller_madow_global",
    ),
    (
        "bayes",
        {"alpha": "jeffrey"},
        DISCRETE_P,
        DISCRETE_Q,
        "e",
        "discrete_cross_entropy_bayes_global",
        "discrete_entropy_bayes_global",
    ),
    (
        "bayes",
        {"alpha": 1.0, "K": 3},
        DISCRETE_P,
        DISCRETE_Q,
        2,
        "discrete_cross_entropy_bayes_global",
        "discrete_entropy_bayes_global",
    ),
    (
        "kernel",
        {"bandwidth": 0.5, "kernel": "gaussian"},
        KERNEL_P,
        KERNEL_Q,
        2,
        "kernel_cross_entropy_global",
        "kernel_entropy_global",
    ),
    (
        "kernel",
        {"bandwidth": 0.5, "kernel": "box"},
        KERNEL_P,
        KERNEL_Q,
        "e",
        "kernel_cross_entropy_global",
        "kernel_entropy_global",
    ),
    (
        "ordinal",
        {"embedding_dim": 2, "stable": True},
        ORDINAL_P,
        ORDINAL_Q,
        2,
        "ordinal_cross_entropy_global",
        "ordinal_entropy_global",
    ),
    (
        "ordinal",
        {"embedding_dim": 3, "step_size": 2, "stable": True},
        ORDINAL_P,
        ORDINAL_Q,
        "e",
        "ordinal_cross_entropy_global",
        "ordinal_entropy_global",
    ),
    (
        "kl",
        {"k": 1, "noise_level": 0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "e",
        "kl_cross_entropy_global",
        "kl_entropy_global",
    ),
    (
        "kl",
        {"k": 2, "noise_level": 0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        2,
        "kl_cross_entropy_global",
        "kl_entropy_global",
    ),
    (
        "metric",
        {"k": 1, "noise_level": 0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "e",
        "kl_cross_entropy_global",
        "kl_entropy_global",
    ),
    (
        "renyi",
        {"k": 2, "alpha": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        "e",
        "renyi_cross_entropy_global",
        "renyi_entropy_global",
    ),
    (
        "renyi",
        {"k": 2, "alpha": 1.0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        2,
        "renyi_cross_entropy_global",
        "renyi_entropy_global",
    ),
    (
        "tsallis",
        {"k": 2, "q": 1.5},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        2,
        "tsallis_cross_entropy_global",
        "tsallis_entropy_global",
    ),
    (
        "tsallis",
        {"k": 1, "q": 1.0},
        EXPONENTIAL_P,
        EXPONENTIAL_Q,
        10,
        "tsallis_cross_entropy_global",
        "tsallis_entropy_global",
    ),
)

THEORETICAL_ERROR_CASES = (
    ("shrink", {}),
    ("zhang", {}),
    ("bonachela", {}),
    ("chao_shen", {}),
    ("chao_wang_jost", {}),
    ("grassberger", {}),
    ("ansb", {}),
    ("nsb", {}),
)

CROSS_ONLY_CAPABILITIES = tuple(
    capability
    for capability in FakeLazyNative.CAPABILITIES
    if not capability.startswith("entropy.")
)
ENTROPY_ONLY_CAPABILITIES = tuple(
    capability
    for capability in FakeLazyNative.CAPABILITIES
    if not capability.startswith("cross_entropy.")
)


class _CrossOnlyNative(FakeLazyNative):
    CAPABILITIES = CROSS_ONLY_CAPABILITIES


class _EntropyOnlyNative(FakeLazyNative):
    CAPABILITIES = ENTROPY_ONLY_CAPABILITIES


class _BrokenCrossNative(FakeLazyNative):
    def discrete_cross_entropy_mle_global(self, p_data, q_data):
        self.cross_global_calls += 1
        raise RuntimeError("cross native runtime failure")


class _BrokenEntropyNative(FakeLazyNative):
    def discrete_entropy_mle_global(self, data):
        self.global_calls += 1
        raise RuntimeError("entropy native runtime failure")


class NativeCallSpy:
    """Recording proxy around the real native extension module."""

    def __init__(self, native):
        self._native = native
        self.calls = []

    def __getattr__(self, name):
        attribute = getattr(self._native, name)
        if not callable(attribute):
            return attribute

        def recorded(*args, **kwargs):
            self.calls.append(name)
            return attribute(*args, **kwargs)

        return recorded

    def reset(self):
        self.calls.clear()


class _FakeNative:
    def __init__(self, *capabilities):
        self.CAPABILITIES = tuple(capabilities)


@pytest.fixture(autouse=True)
def isolate_registry():
    """Restore registry mutations made by synthetic operation tests."""
    registry.load_adapters()
    adapters = list(registry._ADAPTERS)
    loaded = registry._LOADED
    yield
    registry._ADAPTERS[:] = adapters
    registry._LOADED = loaded


@pytest.fixture
def fake_native(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    return native


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


@pytest.fixture
def kld_prep_guard(monkeypatch, prep_guard):
    """Extend the shared preparation guard for KLD structural assertions."""

    def install():
        guard = prep_guard()

        def fail(name):
            def wrapped(*args, **kwargs):
                guard.calls.append(name)
                raise AssertionError(f"unexpected Python preparation call: {name}")

            return wrapped

        monkeypatch.setattr(np, "argsort", fail("np.argsort"))
        monkeypatch.setattr(np, "sort", fail("np.sort"))
        monkeypatch.setattr(
            Estimator,
            "_extract_local_values",
            fail("eager local computation"),
        )
        return guard

    yield install


@pytest.fixture
def captured_discrete_instances(monkeypatch):
    instances = []
    original_init = DiscreteEntropyEstimator.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(DiscreteEntropyEstimator, "__init__", recording_init)
    return instances


@pytest.fixture
def captured_ordinal_instances(monkeypatch):
    instances = []
    original_init = OrdinalEntropyEstimator.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(OrdinalEntropyEstimator, "__init__", recording_init)
    return instances


@pytest.fixture
def synthetic_kld(monkeypatch):
    records = []

    class SyntheticKLD(Estimator):
        def __init__(self, *data, base="e", **kwargs):
            self._raw = tuple(data)
            super().__init__(base=base)

        def _calculate(self):
            role = "cross" if len(self._raw) == 2 else "entropy"
            records.append(("python", role))
            return 3.0 if role == "cross" else 1.0

    monkeypatch.setattr(
        kld_module,
        "get_estimator_class",
        lambda measure, approach: SyntheticKLD,
    )
    return SimpleNamespace(records=records, estimator_cls=SyntheticKLD)


def _python_kld(data_p, data_q, approach, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.kld(data_p, data_q, approach=approach, **kwargs)


def _assert_discrete_instances_lazy(instances):
    assert len(instances) == 2
    for estimator in instances:
        assert estimator._discrete_data is None
        assert estimator._lazy_values is not None
        assert all(holder._resolved is None for holder in estimator._lazy_values)
        assert estimator.res_global is None
        assert estimator.res_local is None
        assert estimator.backend_used is None


def _assert_ordinal_instances_lazy(instances):
    assert len(instances) == 2
    for estimator in instances:
        assert estimator.res_global is None
        assert estimator.res_local is None
        assert estimator.backend_used is None
        assert estimator._patterns is None
        assert estimator._dist_dict is None
        assert estimator._metadata_computed is False


def _register_synthetic_kld_operations(
    records,
    estimator_cls,
    *,
    prepare_cross=None,
    prepare_entropy=None,
    invoke_cross=None,
    invoke_entropy=None,
):
    def default_prepare(role):
        def prepare(estimator):
            records.append(("prepare", role))
            return role

        return prepare

    def default_invoke(role, value):
        def invoke_global(native, prepared, estimator):
            records.append(("native", role, prepared))
            return value

        return invoke_global

    register_operation(
        NativeOperation(
            estimator_type=estimator_cls,
            capability="test.kld.cross",
            prepare=prepare_cross or default_prepare("cross"),
            invoke_global=invoke_cross or default_invoke("cross", 3.0),
            global_capability="test.kld.cross.global",
            predicate=lambda estimator: len(estimator._raw) == 2,
        )
    )
    register_operation(
        NativeOperation(
            estimator_type=estimator_cls,
            capability="test.kld.entropy",
            prepare=prepare_entropy or default_prepare("entropy"),
            invoke_global=invoke_entropy or default_invoke("entropy", 1.0),
            global_capability="test.kld.entropy.global",
            predicate=lambda estimator: len(estimator._raw) == 1,
        )
    )


@pytest.mark.parametrize(
    "approach,kwargs,p,q,cross_counter,entropy_counter",
    FAKE_PARITY_CASES,
)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_fake_native_kld_matches_python_and_invokes_both_components(
    fake_native,
    selected_backend,
    approach,
    kwargs,
    p,
    q,
    cross_counter,
    entropy_counter,
):
    expected = _python_kld(p, q, approach, **kwargs)
    fake_native.reset_calls()

    with im.backend(selected_backend):
        value = im.kld(p, q, approach=approach, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert getattr(fake_native, cross_counter) == 1
    assert getattr(fake_native, entropy_counter) == 1


@pytest.mark.parametrize("base", ["e", 2, 10])
@pytest.mark.parametrize(
    "alpha,alpha_kind,alpha_value",
    [(1.0, "value", 1.0), ("jeffrey", "jeffrey", 0.0)],
)
def test_fake_native_kld_bayes_scale_and_parameter_forwarding(
    fake_native, base, alpha, alpha_kind, alpha_value
):
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="bayes", alpha=alpha, base=base)

    expected_scale = common.entropy_scale(base)
    assert_allclose(value, (0.75 - 1.25) * expected_scale)
    assert fake_native.cross_bayes_global_calls == 1
    assert fake_native.bayes_entropy_calls == 1
    assert fake_native.bayes_cross_args == (alpha_kind, alpha_value, None)
    assert fake_native.bayes_entropy_args == (alpha_kind, alpha_value, None)


@pytest.mark.parametrize(
    "approach,kwargs,p,q,cross_counter,entropy_counter", BASE_CASES
)
@pytest.mark.parametrize("base", ["e", 2, 10, 2.5])
def test_fake_native_kld_base_matches_python(
    fake_native,
    approach,
    kwargs,
    p,
    q,
    cross_counter,
    entropy_counter,
    base,
):
    expected = _python_kld(p, q, approach, base=base, **kwargs)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.kld(p, q, approach=approach, base=base, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert getattr(fake_native, cross_counter) == 1
    assert getattr(fake_native, entropy_counter) == 1


@pytest.mark.parametrize(
    "approach,kwargs,p,q,cross_counter,entropy_counter", BASE_ZERO_CASES
)
def test_fake_native_kld_unsupported_base_zero_falls_back_whole_python(
    fake_native, approach, kwargs, p, q, cross_counter, entropy_counter
):
    expected = _python_kld(p, q, approach, base=0, **kwargs)
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.kld(p, q, approach=approach, base=0, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert getattr(fake_native, cross_counter) == 0
    assert getattr(fake_native, entropy_counter) == 0


def test_fake_native_kld_kernel_base_zero_preserves_python_error_and_falls_back(
    fake_native,
):
    kwargs = {"bandwidth": 0.5, "kernel": "gaussian", "base": 0}
    with (
        im.backend("python"),
        pytest.raises(TypeError, match="'int' object does not support item assignment"),
    ):
        im.kld(KERNEL_P, KERNEL_Q, approach="kernel", **kwargs)
    fake_native.reset_calls()

    with (
        im.backend("auto"),
        pytest.raises(TypeError, match="'int' object does not support item assignment"),
    ):
        im.kld(KERNEL_P, KERNEL_Q, approach="kernel", **kwargs)

    assert fake_native.kernel_cross_global_calls == 0
    assert fake_native.kernel_global_calls == 0


@pytest.mark.parametrize(
    "approach,kwargs,p,q,base,cross_method,entropy_method", REAL_PARITY_CASES
)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_real_native_kld_matches_python_and_invokes_cross_then_entropy(
    require_native,
    native_spy,
    kld_prep_guard,
    selected_backend,
    approach,
    kwargs,
    p,
    q,
    base,
    cross_method,
    entropy_method,
):
    expected = _python_kld(p, q, approach, base=base, **kwargs)
    guard = kld_prep_guard()
    native_spy.reset()

    with im.backend(selected_backend):
        value = im.kld(p, q, approach=approach, base=base, **kwargs)

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == [cross_method, entropy_method]
    assert guard.calls == []


@pytest.mark.parametrize(
    "approach,kwargs,p,q",
    [
        (
            "discrete",
            {},
            array([1, 1, 2, 2, 2], dtype=int64),
            array([3, 3, 4, 4], dtype=int64),
        ),
        (
            "ordinal",
            {"embedding_dim": 2},
            array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=float64),
            array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=float64),
        ),
    ],
    ids=["discrete", "ordinal"],
)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_real_native_kld_no_common_support_warns_once(
    require_native,
    native_spy,
    caplog,
    selected_backend,
    approach,
    kwargs,
    p,
    q,
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        caplog.clear()
        with caplog.at_level("WARNING"):
            expected = im.kld(p, q, approach=approach, **kwargs)
    python_warnings = [
        record.getMessage()
        for record in caplog.records
        if "No common support" in record.getMessage()
    ]
    assert len(python_warnings) == 1

    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"), im.backend(selected_backend):
        value = im.kld(p, q, approach=approach, **kwargs)

    native_warnings = [
        record.getMessage()
        for record in caplog.records
        if "No common support" in record.getMessage()
    ]
    assert native_warnings == ["No common support between the two distributions."]
    assert_allclose(value, expected, equal_nan=True)
    assert len(native_spy.calls) == 2


@pytest.mark.parametrize(
    "approach,kwargs",
    [("renyi", {"alpha": 1.5}), ("tsallis", {"q": 1.0})],
)
def test_unsupported_base_fallback_whole_python_without_native_calls(
    fake_native, approach, kwargs
):
    expected = _python_kld(EXPONENTIAL_P, EXPONENTIAL_Q, approach, base=1, **kwargs)
    fake_native.reset_calls()

    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.kld(
            EXPONENTIAL_P, EXPONENTIAL_Q, approach=approach, base=1, **kwargs
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.renyi_cross_global_calls == 0
    assert fake_native.renyi_global_calls == 0
    assert fake_native.tsallis_cross_global_calls == 0
    assert fake_native.tsallis_global_calls == 0

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.kld(EXPONENTIAL_P, EXPONENTIAL_Q, approach=approach, base=1, **kwargs)


@pytest.mark.parametrize("base", [0, 1, float("nan"), float("inf")])
def test_renyi_invalid_base_falls_back_whole_python_in_kld(fake_native, base):
    kwargs = {"k": 2, "alpha": 1.5}
    expected = _python_kld(EXPONENTIAL_P, EXPONENTIAL_Q, "renyi", base=base, **kwargs)
    fake_native.reset_calls()

    with (
        warnings.catch_warnings(),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.kld(
            EXPONENTIAL_P, EXPONENTIAL_Q, approach="renyi", base=base, **kwargs
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.renyi_cross_global_calls == 0
    assert fake_native.renyi_global_calls == 0


def test_renyi_negative_base_error_falls_back_whole_python_in_kld(fake_native):
    kwargs = {"k": 2, "alpha": 1.5}
    with (
        im.backend("python"),
        warnings.catch_warnings(),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.kld(EXPONENTIAL_P, EXPONENTIAL_Q, approach="renyi", base=-2, **kwargs)
    fake_native.reset_calls()

    with (
        im.backend("auto"),
        warnings.catch_warnings(),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.kld(EXPONENTIAL_P, EXPONENTIAL_Q, approach="renyi", base=-2, **kwargs)
    assert fake_native.renyi_cross_global_calls == 0
    assert fake_native.renyi_global_calls == 0

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.kld(EXPONENTIAL_P, EXPONENTIAL_Q, approach="renyi", base=-2, **kwargs)


@pytest.mark.parametrize("base", [0, 1, -2, float("nan"), float("inf")])
def test_tsallis_q_not_one_ignores_invalid_base_in_kld(fake_native, base):
    kwargs = {"k": 2, "q": 1.5}
    expected = _python_kld(EXPONENTIAL_P, EXPONENTIAL_Q, "tsallis", base=base, **kwargs)
    fake_native.reset_calls()

    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.kld(
            EXPONENTIAL_P, EXPONENTIAL_Q, approach="tsallis", base=base, **kwargs
        )

    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.tsallis_cross_global_calls == 1
    assert fake_native.tsallis_global_calls == 1


@pytest.mark.parametrize("approach,kwargs", THEORETICAL_ERROR_CASES)
def test_cross_entropy_inconsistency_preserved_without_loading_native(
    monkeypatch, approach, kwargs
):
    with (
        im.backend("python"),
        pytest.raises(TheoreticalInconsistencyError) as python_error,
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("unsupported cross-entropy must not load native"),
    )

    with (
        im.backend("auto"),
        pytest.raises(TheoreticalInconsistencyError) as auto_error,
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)
    assert str(auto_error.value) == str(python_error.value)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach=approach, **kwargs)


def test_missing_native_extension_auto_fallback_and_rust_error(monkeypatch):
    expected = _python_kld(DISCRETE_P, DISCRETE_Q, "discrete")
    monkeypatch.setattr(common, "load_native", lambda: None)

    with im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")
    assert_allclose(value, expected)

    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_invalid_approach_error_precedes_prepare_and_native_load(
    monkeypatch, selected_backend
):
    monkeypatch.setattr(
        kld_module,
        "prepare_native_composite",
        lambda *args, **kwargs: pytest.fail("invalid approach must not prepare"),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("invalid approach must not load native"),
    )

    with im.backend(selected_backend):
        with pytest.raises(ValueError, match="The approach must be specified"):
            im.kld([1, 2], [1, 2], approach=None)
        with pytest.raises(ValueError, match="Unknown estimator"):
            im.kld([1, 2], [1, 2], approach="unknown")


def test_invalid_base_precedence_precedes_native_load(monkeypatch):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("validation must precede native loading"),
    )

    with (
        im.backend("auto"),
        warnings.catch_warnings(),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete", base=-2)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete", base=-2)


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_invalid_bayes_alpha_value_error_precedes_native_load(
    monkeypatch, selected_backend
):
    with im.backend("python"), pytest.raises(ValueError) as python_error:
        im.kld(
            DISCRETE_P,
            DISCRETE_Q,
            approach="bayes",
            alpha="bogus",
        )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("invalid alpha validation must precede native loading"),
    )

    with im.backend(selected_backend), pytest.raises(ValueError) as native_error:
        im.kld(
            DISCRETE_P,
            DISCRETE_Q,
            approach="bayes",
            alpha="bogus",
        )
    assert str(native_error.value) == str(python_error.value)


@pytest.mark.parametrize(
    "native_cls",
    [_CrossOnlyNative, _EntropyOnlyNative],
    ids=["missing-entropy", "missing-cross"],
)
def test_missing_component_capability_auto_falls_back_without_native_calls(
    monkeypatch, native_cls
):
    native = native_cls()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected = _python_kld(DISCRETE_P, DISCRETE_Q, "discrete")
    native.reset_calls()

    with im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")

    assert_allclose(value, expected)
    assert native.cross_global_calls == 0
    assert native.global_calls == 0
    assert native.local_calls == 0


@pytest.mark.parametrize(
    "native_cls",
    [_CrossOnlyNative, _EntropyOnlyNative],
    ids=["missing-entropy", "missing-cross"],
)
def test_missing_component_capability_rust_raises_without_native_calls(
    monkeypatch, native_cls
):
    native = native_cls()
    monkeypatch.setattr(common, "load_native", lambda: native)
    native.reset_calls()

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support"),
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")

    assert native.cross_global_calls == 0
    assert native.global_calls == 0
    assert native.local_calls == 0


def test_cross_descriptor_rejection_auto_falls_back_without_native_calls(
    fake_native, caplog
):
    q = array([0.0, 1.0, 1.0, 2.0, 2.5], dtype=float64)
    expected = _python_kld(DISCRETE_P, q, "discrete")
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.kld(DISCRETE_P, q, approach="discrete")

    assert_allclose(value, expected)
    assert fake_native.cross_global_calls == 0
    assert fake_native.global_calls == 0
    assert any(
        "does not support label dtype" in record.getMessage()
        for record in caplog.records
    )


def test_cross_descriptor_rejection_auto_preserves_constructor_warning_order(
    fake_native, caplog
):
    float_warning = (
        "The data looks like a float array (float64). Make sure it is properly "
        "symbolized or discretized for the entropy estimation."
    )
    no_support = "No common support between the two distributions."
    p = array([1.0, 1.0, 2.0, 2.0], dtype=float64)
    q = array([3.0, 3.0, 4.0, 4.0], dtype=float64)
    expected = _python_kld(p, q, "discrete")
    fake_native.reset_calls()
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.kld(p, q, approach="discrete")

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    constructor_and_calculation = [
        message
        for message in warning_messages
        if "looks like a float array" in message or "No common support" in message
    ]
    assert constructor_and_calculation == [
        float_warning,
        float_warning,
        no_support,
        float_warning,
    ]
    assert any(
        "does not support label dtype" in message for message in warning_messages
    )
    assert_allclose(value, expected)
    assert fake_native.cross_global_calls == 0
    assert fake_native.global_calls == 0


def test_cross_descriptor_rejection_rust_raises_without_native_calls(fake_native):
    q = array([0.0, 1.0, 1.0, 2.0, 2.5], dtype=float64)
    fake_native.reset_calls()

    with (
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support label dtype"
        ),
    ):
        im.kld(DISCRETE_P, q, approach="discrete")

    assert fake_native.cross_global_calls == 0
    assert fake_native.global_calls == 0


@pytest.mark.parametrize(
    "broken_cls,expected_cross_calls,expected_entropy_calls,match",
    [
        (_BrokenCrossNative, 1, 0, "cross native runtime failure"),
        (_BrokenEntropyNative, 1, 1, "entropy native runtime failure"),
    ],
    ids=["cross", "entropy"],
)
@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_native_runtime_error_propagates_without_fallback(
    monkeypatch,
    selected_backend,
    broken_cls,
    expected_cross_calls,
    expected_entropy_calls,
    match,
):
    native = broken_cls()
    monkeypatch.setattr(common, "load_native", lambda: native)
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native runtime error must not fall back to Python"),
    )

    with im.backend(selected_backend), pytest.raises(RuntimeError, match=match):
        im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")

    assert native.cross_global_calls == expected_cross_calls
    assert native.global_calls == expected_entropy_calls


def test_kld_prepares_both_synthetic_components_before_any_invoke(
    monkeypatch, synthetic_kld
):
    _register_synthetic_kld_operations(
        synthetic_kld.records, synthetic_kld.estimator_cls
    )
    native = _FakeNative("test.kld.cross.global", "test.kld.entropy.global")
    monkeypatch.setattr(common, "load_native", lambda: native)

    with im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="synthetic")

    assert value == pytest.approx(2.0)
    assert synthetic_kld.records == [
        ("prepare", "cross"),
        ("prepare", "entropy"),
        ("native", "cross", "cross"),
        ("native", "entropy", "entropy"),
    ]


def test_second_synthetic_component_rejection_auto_falls_back_whole_python(
    monkeypatch, synthetic_kld, caplog
):
    def prepare_cross(estimator):
        synthetic_kld.records.append(("prepare", "cross"))
        return "cross"

    def prepare_entropy(estimator):
        synthetic_kld.records.append(("prepare", "entropy"))
        return DescriptorRejection(
            "synthetic entropy rejection",
            "synthetic entropy fallback warning",
        )

    _register_synthetic_kld_operations(
        synthetic_kld.records,
        synthetic_kld.estimator_cls,
        prepare_cross=prepare_cross,
        prepare_entropy=prepare_entropy,
    )
    native = _FakeNative("test.kld.cross.global", "test.kld.entropy.global")
    monkeypatch.setattr(common, "load_native", lambda: native)
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="synthetic")

    assert value == pytest.approx(2.0)
    assert synthetic_kld.records == [
        ("prepare", "cross"),
        ("prepare", "entropy"),
        ("python", "cross"),
        ("python", "entropy"),
    ]
    assert any(
        "synthetic entropy fallback warning" in record.getMessage()
        for record in caplog.records
    )


def test_second_synthetic_component_rejection_rust_raises_without_invoke(
    monkeypatch, synthetic_kld, caplog
):
    def prepare_cross(estimator):
        synthetic_kld.records.append(("prepare", "cross"))
        return "cross"

    def prepare_entropy(estimator):
        synthetic_kld.records.append(("prepare", "entropy"))
        return DescriptorRejection(
            "synthetic entropy rejection",
            "synthetic entropy fallback warning",
        )

    _register_synthetic_kld_operations(
        synthetic_kld.records,
        synthetic_kld.estimator_cls,
        prepare_cross=prepare_cross,
        prepare_entropy=prepare_entropy,
    )
    native = _FakeNative("test.kld.cross.global", "test.kld.entropy.global")
    monkeypatch.setattr(common, "load_native", lambda: native)
    caplog.clear()

    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="synthetic entropy rejection"
        ),
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach="synthetic")

    assert synthetic_kld.records == [
        ("prepare", "cross"),
        ("prepare", "entropy"),
    ]
    assert not any(
        "synthetic entropy fallback warning" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_synthetic_native_runtime_error_propagates_without_python_fallback(
    monkeypatch, synthetic_kld, selected_backend
):
    def failing_entropy(native, prepared, estimator):
        synthetic_kld.records.append(("native", "entropy", prepared))
        raise RuntimeError("synthetic entropy native failure")

    _register_synthetic_kld_operations(
        synthetic_kld.records,
        synthetic_kld.estimator_cls,
        invoke_entropy=failing_entropy,
    )
    native = _FakeNative("test.kld.cross.global", "test.kld.entropy.global")
    monkeypatch.setattr(common, "load_native", lambda: native)

    with (
        im.backend(selected_backend),
        pytest.raises(RuntimeError, match="synthetic entropy native failure"),
    ):
        im.kld(DISCRETE_P, DISCRETE_Q, approach="synthetic")

    assert synthetic_kld.records == [
        ("prepare", "cross"),
        ("prepare", "entropy"),
        ("native", "cross", "cross"),
        ("native", "entropy", "entropy"),
    ]


def test_native_kld_does_not_call_estimator_global_val_or_calculate(
    monkeypatch, fake_native
):
    expected = _python_kld(DISCRETE_P, DISCRETE_Q, "discrete", base=2)
    fake_native.reset_calls()
    monkeypatch.setattr(
        Estimator,
        "global_val",
        lambda self: pytest.fail("native KLD must not call global_val"),
    )
    monkeypatch.setattr(
        Estimator,
        "calculate",
        lambda self: pytest.fail("native KLD must not call calculate"),
    )

    with im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete", base=2)

    assert_allclose(value, expected)
    assert fake_native.cross_global_calls == 1
    assert fake_native.global_calls == 1


def test_native_kld_leaves_discrete_components_lazy_and_inputs_unchanged(
    fake_native,
    captured_discrete_instances,
    prep_guard,
):
    expected = _python_kld(DISCRETE_P, DISCRETE_Q, "discrete")
    captured_discrete_instances.clear()
    p_snapshot = DISCRETE_P.copy()
    q_snapshot = DISCRETE_Q.copy()
    guard = prep_guard()
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")

    assert_allclose(value, expected)
    assert_array_equal(DISCRETE_P, p_snapshot)
    assert_array_equal(DISCRETE_Q, q_snapshot)
    _assert_discrete_instances_lazy(captured_discrete_instances)
    assert fake_native.cross_global_calls == 1
    assert fake_native.global_calls == 1
    assert guard.calls == []


def test_native_kld_leaves_ordinal_metadata_unmaterialized(
    fake_native,
    captured_ordinal_instances,
    prep_guard,
):
    expected = _python_kld(
        ORDINAL_P,
        ORDINAL_Q,
        "ordinal",
        embedding_dim=2,
        stable=True,
    )
    captured_ordinal_instances.clear()
    guard = prep_guard()
    fake_native.reset_calls()

    with im.backend("auto"):
        value = im.kld(
            ORDINAL_P,
            ORDINAL_Q,
            approach="ordinal",
            embedding_dim=2,
            stable=True,
        )

    assert_allclose(value, expected)
    _assert_ordinal_instances_lazy(captured_ordinal_instances)
    assert fake_native.ordinal_cross_global_calls == 1
    assert fake_native.ordinal_global_calls == 1
    assert guard.calls == []


def test_python_backend_kld_does_not_prepare_or_load_native(monkeypatch):
    expected = _python_kld(DISCRETE_P, DISCRETE_Q, "discrete")
    monkeypatch.setattr(
        kld_module,
        "prepare_native_composite",
        lambda *args, **kwargs: pytest.fail(
            "Python backend KLD must not prepare native composite"
        ),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("Python backend KLD must not load native"),
    )

    with im.backend("python"):
        value = im.kld(DISCRETE_P, DISCRETE_Q, approach="discrete")

    assert_allclose(value, expected)
