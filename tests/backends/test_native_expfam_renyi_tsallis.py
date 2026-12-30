"""Real-extension and protocol tests for native Rényi/Tsallis entropy/cross-entropy."""

from contextlib import contextmanager
from io import UnsupportedOperation
import math
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from numpy import (
    array,
    bool_,
    empty,
    float32,
    float64,
    full,
    inf,
    int8,
    int16,
    int32,
    int64,
    nan,
    ndarray,
    ones,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.testing import assert_allclose, assert_array_equal

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import expfam_renyi_tsallis as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import NOT_APPLICABLE, ResultRequest
from infomeasure.estimators.entropy import renyi as renyi_estimator_module
from infomeasure.estimators.entropy import tsallis as tsallis_estimator_module
from infomeasure.estimators.entropy.renyi import RenyiEntropyEstimator
from infomeasure.estimators.entropy.tsallis import TsallisEntropyEstimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    CROSS_ENTROPY_LOCAL_VALUES_ERROR,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

RNG = np.random.default_rng(20261228)
DATA = RNG.normal(size=24)
OTHER = 0.5 * DATA + RNG.normal(scale=0.8, size=24)
THIRD = 0.25 * DATA - 0.4 * OTHER
MATRIX_2 = RNG.normal(size=(24, 2))
MATRIX_3 = RNG.normal(size=(16, 3))
P_CROSS = RNG.normal(size=11)
Q_CROSS = RNG.normal(size=17)
MATRIX_2_P = RNG.normal(size=(9, 2))
MATRIX_2_Q = RNG.normal(size=(14, 2))
NON_CONTIGUOUS_2D = np.asarray(MATRIX_2, dtype=float64)[:, ::2]
FOREIGN_FLOAT64 = np.dtype(">f8" if sys.byteorder == "little" else "<f8")
SUPPORTED_DTYPES = (
    bool_,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    float32,
    float64,
)
FAMILIES = ("renyi", "tsallis")
FAMILY_CASES = (
    ("renyi", "alpha", 1.5, RenyiEntropyEstimator),
    ("tsallis", "q", 1.5, TsallisEntropyEstimator),
)
RENYI_ESTIMATOR = RenyiEntropyEstimator
TSALLIS_ESTIMATOR = TsallisEntropyEstimator
FAMILY_ESTIMATORS = (RENYI_ESTIMATOR, TSALLIS_ESTIMATOR)


@contextmanager
def _backend(name):
    with warnings.catch_warnings(), im.backend(name):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


_PARAM_NAMES = {"renyi": "alpha", "tsallis": "q"}
_ESTIMATOR_CLASSES = {
    "renyi": RenyiEntropyEstimator,
    "tsallis": TsallisEntropyEstimator,
}
_MODULES = {
    "renyi": renyi_estimator_module,
    "tsallis": tsallis_estimator_module,
}


def _numeric_base(base):
    return math.e if base == "e" else float(base)


_PREPARERS = {
    ("renyi", "entropy"): adapter._prepare_renyi_entropy,
    ("renyi", "cross"): adapter._prepare_renyi_cross_entropy,
    ("tsallis", "entropy"): adapter._prepare_tsallis_entropy,
    ("tsallis", "cross"): adapter._prepare_tsallis_cross_entropy,
}


def _adapter_estimator(role, family="renyi", **overrides):
    attrs = dict(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        minkowski_p=2,
        _requested_workers=1,
        _native_raw_inputs=(
            (lambda: (DATA,)) if role == "entropy" else (lambda: (P_CROSS, Q_CROSS))
        ),
    )
    attrs.update(overrides)
    attrs[_PARAM_NAMES[family]] = overrides.get(
        _PARAM_NAMES[family], attrs[_PARAM_NAMES[family]]
    )
    return SimpleNamespace(**attrs)


def _make_estimator(role, family, parameter=1.5, **kwargs):
    param_name = _PARAM_NAMES[family]
    data = (DATA,) if role == "entropy" else (P_CROSS, Q_CROSS)
    measure = "h" if role == "entropy" else "cross_entropy"
    return im.estimator(
        *data,
        measure=measure,
        approach=family,
        k=kwargs.pop("k", 2),
        **{param_name: parameter},
        **kwargs,
    )


def _expected_reference(role, family, parameter=1.5, base="e"):
    if role == "entropy":
        return _python_entropy(
            DATA, approach=family, base=base, parameter=parameter, k=2
        )
    return _python_cross(
        P_CROSS, Q_CROSS, approach=family, base=base, parameter=parameter, k=2
    )


def _make_direct_args(method, parameter, base):
    if method.endswith("cross_entropy_global"):
        return _wire(P_CROSS), _wire(Q_CROSS), 2, parameter, base, 2.0
    return _wire(DATA), 2, parameter, base, 2.0


def _soft_rejection_estimator(role, fragment):
    values = {
        "empty": (array([], dtype=float64), array([], dtype=float64)),
        "0-dimensional": (array(1.0), array(1.0)),
        "zero-column": (zeros((3, 0)), zeros((4, 0))),
        "at most 32 dimensions": (zeros((4, 33)), zeros((3, 33))),
        "self-queries require k < number of samples": (DATA[:4], Q_CROSS),
        "requires k <= reference sample count": (P_CROSS[:2], Q_CROSS[:3]),
        "does not support dtype": (array(["a", "b"]), Q_CROSS),
        "worker request": (DATA, Q_CROSS),
    }
    first, second = values[fragment]
    if role == "entropy":
        raw = lambda: (first,)
    else:
        raw = lambda: (first, second)
    overrides = dict(_native_raw_inputs=raw)
    if fragment in (
        "self-queries require k < number of samples",
        "requires k <= reference sample count",
    ):
        overrides["k"] = 4
    elif fragment == "worker request":
        overrides["_requested_workers"] = 1.5
    return _adapter_estimator(role, "renyi", **overrides)


def _python_entropy(
    data, *, approach, base="e", parameter=1.5, minkowski_p=2, **kwargs
):
    param_name = _PARAM_NAMES[approach.lower()]
    with _backend("python"):
        return im.estimator(
            data,
            measure="h",
            approach=approach,
            base=base,
            minkowski_p=minkowski_p,
            **{param_name: parameter},
            **kwargs,
        ).global_val()


def _native_entropy(
    data,
    *,
    approach,
    backend="rust",
    base="e",
    parameter=1.5,
    minkowski_p=2,
    **kwargs,
):
    param_name = _PARAM_NAMES[approach.lower()]
    with _backend(backend):
        estimator = im.estimator(
            data,
            measure="h",
            approach=approach,
            base=base,
            minkowski_p=minkowski_p,
            **{param_name: parameter},
            **kwargs,
        )
        return estimator.global_val(), estimator


def _python_cross(p, q, *, approach, base="e", parameter=1.5, minkowski_p=2, **kwargs):
    param_name = _PARAM_NAMES[approach.lower()]
    with _backend("python"):
        return im.cross_entropy(
            p,
            q,
            approach=approach,
            base=base,
            minkowski_p=minkowski_p,
            **{param_name: parameter},
            **kwargs,
        )


def _native_cross(
    p,
    q,
    *,
    approach,
    backend="rust",
    base="e",
    parameter=1.5,
    minkowski_p=2,
    **kwargs,
):
    param_name = _PARAM_NAMES[approach.lower()]
    with _backend(backend):
        estimator = im.estimator(
            p,
            q,
            measure="cross_entropy",
            approach=approach,
            base=base,
            minkowski_p=minkowski_p,
            **{param_name: parameter},
            **kwargs,
        )
        return estimator.global_val(), estimator


def _outcome(backend, func):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            return ("ok", func())
        except Exception as error:  # noqa: BLE001 - preserving reference outcome
            return (type(error), str(error))


def _assert_outcome_matches(actual, expected):
    if expected[0] == "ok":
        assert actual[0] == "ok"
        assert_allclose(actual[1], expected[1], rtol=1e-9, atol=1e-10, equal_nan=True)
        return
    assert actual == expected


class NativeCallSpy:
    """Recording proxy around the real native extension module."""

    def __init__(self, native):
        self._native = native
        self.calls = []
        self.arguments = []

    def __getattr__(self, name):
        attribute = getattr(self._native, name)
        if not callable(attribute):
            return attribute

        def recorded(*args, **kwargs):
            self.calls.append(name)
            self.arguments.append((name, args, kwargs))
            return attribute(*args, **kwargs)

        return recorded

    def reset(self):
        self.calls.clear()
        self.arguments.clear()

    def count(self, name):
        return sum(1 for call in self.calls if call == name)


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


@pytest.fixture
def fake_native(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    return native


# --- Adapter validation and preparation -----------------------------------


def test_adapter_helper_validation_preparation_and_worker_mapping():
    estimator = SimpleNamespace(
        base="e",
        k=3,
        alpha=1.5,
        minkowski_p=2,
        _native_raw_inputs=lambda: (DATA,),
        _requested_workers=1,
        force_cpu=True,
    )
    assert adapter._validate_renyi_entropy(estimator) is None
    assert adapter._validate_renyi_cross_entropy(estimator) is None
    assert adapter._validate_renyi_entropy(SimpleNamespace(base=0)) is not None
    assert adapter._validate_renyi_cross_entropy(SimpleNamespace(base=1)) is not None
    assert adapter._is_entropy(estimator)
    assert not adapter._is_cross_entropy(estimator)
    assert adapter._parse_k(estimator) == 3
    assert adapter._parse_alpha(estimator, "Renyi entropy") == (1.5, None)
    assert adapter._parse_minkowski_p(estimator, "Renyi entropy") == (2.0, None)

    prepared = adapter._prepare_renyi_entropy(estimator)
    assert isinstance(prepared, adapter._PreparedRenyiEntropy)
    assert prepared.rows == len(DATA)
    assert prepared.k == 3
    assert prepared.alpha == 1.5
    assert prepared.minkowski_p == 2.0
    assert prepared.workers == 1
    assert prepared.force_cpu is True
    assert prepared.wire == _wire(DATA)

    cross_est = SimpleNamespace(
        base="e",
        k=2,
        alpha=1.5,
        minkowski_p=inf,
        _native_raw_inputs=lambda: (P_CROSS, Q_CROSS),
        _requested_workers=-1,
    )
    assert adapter._is_cross_entropy(cross_est)
    assert not adapter._is_entropy(cross_est)
    prepared_cross = adapter._prepare_renyi_cross_entropy(cross_est)
    assert isinstance(prepared_cross, adapter._PreparedRenyiCross)
    assert prepared_cross.p_rows == len(P_CROSS)
    assert prepared_cross.q_rows == len(Q_CROSS)
    assert prepared_cross.workers is None
    assert prepared_cross.p_wire == _wire(P_CROSS)
    assert prepared_cross.q_wire == _wire(Q_CROSS)

    tsallis_est = SimpleNamespace(
        base=-2,
        k=2,
        q=1.5,
        minkowski_p=2,
        _native_raw_inputs=lambda: (DATA,),
        _requested_workers=2,
    )
    assert adapter._validate_tsallis_entropy(tsallis_est) is None
    assert adapter._validate_tsallis_cross_entropy(tsallis_est) is None
    assert adapter._tsallis_scale(tsallis_est) == 1.0
    prepared_tsallis = adapter._prepare_tsallis_entropy(tsallis_est)
    assert isinstance(prepared_tsallis, adapter._PreparedTsallisEntropy)
    assert prepared_tsallis.q == 1.5
    assert prepared_tsallis.workers == 2

    tsallis_cross = SimpleNamespace(
        base="e",
        k=2,
        q=1.0,
        minkowski_p=2,
        _native_raw_inputs=lambda: (P_CROSS, Q_CROSS),
        _requested_workers=1,
    )
    assert adapter._validate_tsallis_cross_entropy(tsallis_cross) is None
    assert (
        adapter._validate_tsallis_cross_entropy(SimpleNamespace(q=1.0, base=0))
        is not None
    )
    assert adapter._tsallis_scale(tsallis_cross) == common.entropy_scale("e")
    prepared_tsallis_cross = adapter._prepare_tsallis_cross_entropy(tsallis_cross)
    assert isinstance(prepared_tsallis_cross, adapter._PreparedTsallisCross)
    assert prepared_tsallis_cross.q == 1.0
    assert prepared_tsallis_cross.p_wire == _wire(P_CROSS)
    assert prepared_tsallis_cross.q_wire == _wire(Q_CROSS)

    missing = SimpleNamespace(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        minkowski_p=2,
        _native_raw_inputs=lambda: None,
    )
    assert adapter._prepare_renyi_entropy(missing) is NOT_APPLICABLE
    assert adapter._prepare_renyi_cross_entropy(missing) is NOT_APPLICABLE
    assert adapter._prepare_tsallis_entropy(missing) is NOT_APPLICABLE
    assert adapter._prepare_tsallis_cross_entropy(missing) is NOT_APPLICABLE
    wrong_arity = SimpleNamespace(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        minkowski_p=2,
        _native_raw_inputs=lambda: (DATA, OTHER),
    )
    assert adapter._prepare_renyi_entropy(wrong_arity) is NOT_APPLICABLE
    assert adapter._prepare_tsallis_entropy(wrong_arity) is NOT_APPLICABLE
    wrong_arity._native_raw_inputs = lambda: (DATA,)
    assert adapter._prepare_renyi_cross_entropy(wrong_arity) is NOT_APPLICABLE
    assert adapter._prepare_tsallis_cross_entropy(wrong_arity) is NOT_APPLICABLE

    raw_fallback = SimpleNamespace(data=(DATA,))
    assert adapter._raw_data(raw_fallback) is raw_fallback.data
    assert adapter._worker_request(SimpleNamespace(_requested_workers=2)) == 2
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        adapter._worker_request(SimpleNamespace(_requested_workers=0))


@pytest.mark.parametrize(
    "value,match",
    [
        (0, "number of nearest neighbors"),
        (-1, "number of nearest neighbors"),
        (2.0, "number of nearest neighbors"),
        (True, "number of nearest neighbors"),
    ],
)
@pytest.mark.parametrize("role", ["entropy", "cross"])
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_invalid_k_errors(family, role, value, match):
    estimator = _adapter_estimator(role, family, k=value)
    with pytest.raises(ValueError, match=match):
        _PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize(
    "family,value,match",
    [
        ("renyi", 0, "Renyi parameter"),
        ("renyi", -1, "Renyi parameter"),
        ("renyi", None, "Renyi parameter"),
        ("tsallis", 0, "Tsallis parameter"),
        ("tsallis", -1, "Tsallis parameter"),
        ("tsallis", None, "Tsallis parameter"),
    ],
)
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_invalid_alpha_q_errors(family, role, value, match):
    estimator = _adapter_estimator(role, family, **{_PARAM_NAMES[family]: value})
    with pytest.raises(ValueError, match=match):
        _PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize(
    "value",
    [0.999, 0, -inf, nan],
)
@pytest.mark.parametrize("role", ["entropy", "cross"])
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_invalid_minkowski_errors(family, role, value):
    estimator = _adapter_estimator(role, family, minkowski_p=value)
    with pytest.raises(ValueError, match="Minkowski power parameter must be positive"):
        _PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize(
    "value,fragment",
    [
        (nan, "non-finite alpha"),
        (inf, "non-finite alpha"),
    ],
)
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_renyi_nonfinite_alpha_is_soft_rejection(role, value, fragment):
    estimator = _adapter_estimator(role, "renyi", alpha=value)
    issue = _PREPARERS[("renyi", role)](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert fragment in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize(
    "value,fragment",
    [
        (nan, "non-finite q"),
        (inf, "non-finite q"),
    ],
)
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_tsallis_nonfinite_q_is_soft_rejection(role, value, fragment):
    estimator = _adapter_estimator(role, "tsallis", q=value)
    issue = _PREPARERS[("tsallis", role)](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert fragment in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize(
    "family,attribute,value,fragment",
    [
        ("renyi", "alpha", 10**400, "cannot represent this alpha in f64"),
        ("tsallis", "q", 10**400, "cannot represent this q in f64"),
        ("renyi", "minkowski_p", 10**400, "cannot represent this minkowski_p in f64"),
        ("tsallis", "minkowski_p", 10**400, "cannot represent this minkowski_p in f64"),
    ],
)
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_overflow_parameter_soft_rejections(
    family, attribute, value, fragment, role
):
    estimator = _adapter_estimator(role, family, **{attribute: value})
    issue = _PREPARERS[(family, role)](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert fragment in issue.reason


@pytest.mark.parametrize(
    "role,fragment",
    [
        ("entropy", "empty"),
        ("cross", "empty"),
        ("entropy", "0-dimensional"),
        ("cross", "0-dimensional"),
        ("entropy", "zero-column"),
        ("cross", "zero-column"),
        ("entropy", "at most 32 dimensions"),
        ("cross", "at most 32 dimensions"),
        ("entropy", "self-queries require k < number of samples"),
        ("cross", "requires k <= reference sample count"),
        ("entropy", "does not support dtype"),
        ("cross", "does not support dtype"),
        ("entropy", "worker request"),
        ("cross", "worker request"),
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_prepare_soft_policy_rejections(family, role, fragment):
    estimator = _soft_rejection_estimator(role, fragment)
    issue = _PREPARERS[(family, role)](estimator)
    assert isinstance(issue, DescriptorRejection), (family, role, fragment, issue)
    assert issue.hard is False
    assert fragment in issue.reason
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


def _adapter_raw_estimator(raw):
    return SimpleNamespace(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        minkowski_p=2,
        _requested_workers=1,
        _native_raw_inputs=lambda: raw,
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "raw",
    [
        (NON_CONTIGUOUS_2D,),
        (zeros((2, 2, 2)),),
        (array([1.0, 2.0], dtype=FOREIGN_FLOAT64),),
    ],
    ids=["non-contiguous", "3d", "foreign-endian"],
)
def test_adapter_hard_layout_rejections(family, raw):
    issue = _PREPARERS[(family, "entropy")](_adapter_raw_estimator(raw))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_cross_dimension_precedence(family):
    prepare_cross = _PREPARERS[(family, "cross")]
    with pytest.raises(ValueError, match="same dimensionality"):
        prepare_cross(_adapter_raw_estimator((ones((3, 1)), ones((4, 2)))))
    with pytest.raises(ValueError, match="same dimensionality"):
        prepare_cross(
            _adapter_raw_estimator(
                (
                    array([1.0, nan, 2.0]),
                    ones((4, 2)),
                )
            )
        )
    assert isinstance(
        prepare_cross(_adapter_raw_estimator((zeros((2, 2, 2)), zeros((3, 2))))),
        DescriptorRejection,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_nonfinite_minkowski_stub_rejection(family):
    class NanComparable:
        @staticmethod
        def __ge__(other):
            return True

        @staticmethod
        def __le__(other):
            return True

        @staticmethod
        def __float__():
            return nan

    estimator = _adapter_estimator("entropy", family, minkowski_p=NanComparable())
    issue = _PREPARERS[(family, "entropy")](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "non-finite minkowski_p" in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_prepare_empty_joint_tuple_rejection(family):
    estimator = _adapter_estimator("entropy", family, _native_raw_inputs=lambda: ((),))
    issue = _PREPARERS[(family, "entropy")](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "empty data" in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
def test_native_empty_joint_tuple_falls_back_or_raises(fake_native, family):
    kwargs = {_PARAM_NAMES[family]: 1.5}
    with _backend("auto"):
        estimator = im.estimator((), measure="h", approach=family, k=2, **kwargs)
        with pytest.raises(ValueError, match="at least one array"):
            estimator.global_val()
    assert estimator.backend_used == "python"
    assert getattr(fake_native, f"{family}_global_calls") == 0
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="empty data"),
    ):
        im.estimator((), measure="h", approach=family, k=2, **kwargs).global_val()
    assert getattr(fake_native, f"{family}_global_calls") == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_cross_descriptor_column_mismatch_direct(family):
    estimator = _adapter_estimator(
        "cross",
        family,
        _native_raw_inputs=lambda: ((P_CROSS, P_CROSS[::-1]), P_CROSS),
    )
    with pytest.raises(ValueError, match="same dimensionality"):
        _PREPARERS[(family, "cross")](estimator)


def test_adapter_cross_local_error_helper():
    error = adapter._cross_local_error()
    assert isinstance(error, UnsupportedOperation)
    assert str(error) == CROSS_ENTROPY_LOCAL_VALUES_ERROR


def test_adapter_tsallis_q_not_one_does_not_touch_base():
    class ExplodingBase:
        def __eq__(self, other):
            raise AssertionError("base must not be inspected")

        def __lt__(self, other):
            raise AssertionError("base must not be inspected")

    estimator = SimpleNamespace(
        base=ExplodingBase(),
        k=2,
        q=1.5,
        minkowski_p=2,
        _native_raw_inputs=lambda: (DATA,),
    )
    assert adapter._validate_tsallis_entropy(estimator) is None
    assert adapter._validate_tsallis_cross_entropy(estimator) is None
    assert adapter._tsallis_scale(estimator) == 1.0
    assert isinstance(
        adapter._prepare_tsallis_entropy(estimator),
        adapter._PreparedTsallisEntropy,
    )


# --- Fake native protocol and snapshot safety -----------------------------


@pytest.mark.parametrize(
    "family,parameter_value,estimator_cls",
    [
        ("renyi", 1.5, RenyiEntropyEstimator),
        ("renyi", 1.0, RenyiEntropyEstimator),
        ("tsallis", 1.5, TsallisEntropyEstimator),
        ("tsallis", 1.0, TsallisEntropyEstimator),
    ],
)
def test_fake_native_protocol_entropy_flow(
    fake_native, family, parameter_value, estimator_cls
):
    expected = _python_entropy(
        (DATA, OTHER),
        approach=family,
        base=2,
        parameter=parameter_value,
        k=2,
    )
    with _backend("rust"):
        estimator = im.estimator(
            (DATA, OTHER),
            measure="h",
            approach=family,
            k=2,
            base=2,
            **{_PARAM_NAMES[family]: parameter_value},
        )
        value = estimator.global_val()
    assert isinstance(estimator, estimator_cls)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert getattr(fake_native, f"{family}_global_calls") == 1


def test_fake_native_protocol_cross_flow_renyi(fake_native):
    expected = _python_cross(
        P_CROSS, Q_CROSS, approach="renyi", base=2, parameter=1.5, k=2
    )
    with _backend("rust"):
        value, estimator = _native_cross(
            P_CROSS,
            Q_CROSS,
            approach="renyi",
            base=2,
            parameter=1.5,
            k=2,
        )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.renyi_cross_global_calls == 1
    assert fake_native.renyi_global_calls == 0
    assert fake_native.renyi_args == (2, 1.5, math.e, 2.0, None, False)


def test_fake_native_protocol_cross_flow_tsallis_invalid_base(fake_native):
    expected = _python_cross(
        P_CROSS, Q_CROSS, approach="tsallis", base=-2, parameter=1.5, k=2
    )
    with _backend("rust"):
        value, estimator = _native_cross(
            P_CROSS,
            Q_CROSS,
            approach="tsallis",
            base=-2,
            parameter=1.5,
            k=2,
        )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert fake_native.tsallis_cross_global_calls == 1
    assert fake_native.tsallis_args == (2, 1.5, math.e, 2.0, None, False)


@pytest.mark.parametrize("family", FAMILIES)
def test_native_joint_path_does_not_mutate_data_and_python_path_does(
    require_native, native_spy, family
):
    raw = (DATA, OTHER)
    with _backend("rust"):
        estimator = im.estimator(
            raw,
            measure="h",
            approach=family,
            k=2,
            **{_PARAM_NAMES[family]: 1.5},
        )
        value = estimator.global_val()
        data_after = estimator.data
    expected = _python_entropy(raw, approach=family, parameter=1.5, k=2)
    assert value == pytest.approx(expected)
    assert len(data_after) == 1
    assert isinstance(data_after[0], tuple)
    assert len(data_after[0]) == 2
    assert data_after[0][0].shape == (len(DATA), 1)
    assert data_after[0][1].shape == (len(OTHER), 1)

    with _backend("python"):
        python_estimator = im.estimator(
            raw,
            measure="h",
            approach=family,
            k=2,
            **{_PARAM_NAMES[family]: 1.5},
        )
        python_estimator.global_val()
        assert python_estimator.data[0].shape == (len(DATA), 2)


@pytest.mark.parametrize("family", FAMILIES)
def test_native_snapshot_reassignment_reorder_and_stale_free(fake_native, family):
    estimator_cls = _ESTIMATOR_CLASSES[family]
    kwargs = {_PARAM_NAMES[family]: 1.5}
    estimator = estimator_cls(DATA, k=2, base=2, **kwargs)
    first_expected = _python_entropy(DATA, approach=family, base=2, parameter=1.5, k=2)
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(first_expected)
    assert estimator.backend_used == "rust"

    estimator.res_global = None
    estimator.data = (OTHER[:, None],)
    second_expected = _python_entropy(
        OTHER, approach=family, base=2, parameter=1.5, k=2
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(second_expected)
    assert estimator.backend_used == "rust"

    cross = estimator_cls(P_CROSS, Q_CROSS, k=2, base=2, **kwargs)
    swapped_expected = _python_cross(
        Q_CROSS, P_CROSS, approach=family, base=2, parameter=1.5, k=2
    )
    cross.data = (cross.data[1], cross.data[0])
    with _backend("rust"):
        assert cross.global_val() == pytest.approx(swapped_expected)
    assert cross.backend_used == "rust"

    cross.res_global = None
    new_p = P_CROSS[:5].copy()[:, None]
    new_q = Q_CROSS[:7].copy()[:, None]
    cross.data = (new_p, new_q)
    reassigned_expected = _python_cross(
        new_p, new_q, approach=family, base=2, parameter=1.5, k=2
    )
    with _backend("rust"):
        assert cross.global_val() == pytest.approx(reassigned_expected)
    assert cross.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
def test_native_raw_inputs_direct_fallback_and_snapshot_branches(family):
    module = _MODULES[family]
    estimator_cls = _ESTIMATOR_CLASSES[family]
    kwargs = {_PARAM_NAMES[family]: 1.5}
    estimator = estimator_cls(DATA.copy(), k=2, **kwargs)
    del estimator.data
    assert estimator._native_raw_inputs() is None
    estimator.data = None
    assert estimator._native_raw_inputs() is None
    estimator.data = DATA.copy()
    assert estimator._native_raw_inputs() is None
    estimator.data = (array([[1.0], [2.0]]),) * 3
    assert estimator._native_raw_inputs() is None
    estimator.data = ()
    assert estimator._native_raw_inputs() is None

    new_1d = DATA[:6].copy()
    estimator.data = (new_1d,)
    assert estimator._native_raw_inputs() is None
    estimator.data = ((),)
    assert estimator._native_raw_inputs() == ((),)
    estimator.data = ([array([[0.1], [0.2]])],)
    assert estimator._native_raw_inputs() is None
    new_2d = DATA[:6].copy()[:, None]
    estimator.data = ((new_2d,),)
    mapped = estimator._native_raw_inputs()
    assert mapped is not None
    assert mapped[0][0] is new_2d
    new_1d_component = DATA[:6].copy()
    estimator.data = ((new_1d_component,),)
    assert estimator._native_raw_inputs() is None
    estimator.data = ((new_2d, [1, 2, 3]),)
    assert estimator._native_raw_inputs() is None

    cross = estimator_cls(P_CROSS.copy(), Q_CROSS.copy(), k=2, **kwargs)
    cross.data = ([1, 2, 3], P_CROSS[:4].copy())
    assert cross._native_raw_inputs() is None
    new_p = P_CROSS[:4].copy()[:, None]
    new_q = Q_CROSS[:5].copy()[:, None]
    cross.data = (new_p, new_q)
    mapped_cross = cross._native_raw_inputs()
    assert mapped_cross[0] is new_p
    assert mapped_cross[1] is new_q
    new_1d_q = Q_CROSS[:5].copy()
    cross.data = (new_p, new_1d_q)
    assert cross._native_raw_inputs() is None

    assert module._snapshot_raw_lookup(None, None) == {}
    assert module._snapshot_raw_lookup((object(),), (object(),)) == {}


@pytest.mark.parametrize("family", FAMILIES)
def test_renyi_tsallis_snapshot_lookup_defensive_shape_branches(family):
    module = _MODULES[family]
    view_first = array([[1.0], [2.0]], dtype=float64)
    view_second = array([[3.0], [4.0]], dtype=float64)
    raw_first = array([1.0, 2.0], dtype=float64)
    lookup = module._snapshot_raw_lookup((view_first,), (raw_first,))
    assert lookup[module._ndarray_metadata_key(view_first)] is raw_first
    assert module._snapshot_raw_lookup((view_first,), (object(),)) == {}
    assert module._snapshot_raw_lookup((object(),), (object(),)) == {}
    lookup = module._snapshot_raw_lookup(((view_first, view_second),), ((raw_first,),))
    assert lookup[module._ndarray_metadata_key(view_first)] is raw_first
    assert module._snapshot_raw_lookup(((view_first, view_second),), (None,)) == {}
    lookup = module._snapshot_raw_lookup((view_first, view_second), (raw_first,))
    assert lookup[module._ndarray_metadata_key(view_first)] is raw_first
    assert module._snapshot_raw_lookup((view_first, view_second), None) == {}
    assert module._snapshot_raw_lookup(None, None) == {}


def _deleted_data_outcome(backend, family):
    with _backend(backend):
        try:
            estimator = im.estimator(
                DATA,
                measure="h",
                approach=family,
                k=2,
                **{_PARAM_NAMES[family]: 1.5},
            )
            del estimator.data
            return estimator.global_val(), None
        except Exception as error:  # noqa: BLE001 - preserving reference
            return None, (type(error), str(error))


@pytest.mark.parametrize("family", FAMILIES)
def test_native_deleted_data_fallback_and_restore(require_native, family):
    kwargs = {_PARAM_NAMES[family]: 1.5}
    python_outcome = _deleted_data_outcome("python", family)
    auto_outcome = _deleted_data_outcome("auto", family)
    assert python_outcome[1] == auto_outcome[1]
    assert python_outcome[1][0] is AttributeError
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(DATA, measure="h", approach=family, k=2, **kwargs)
        del estimator.data
        estimator.global_val()

    restored = im.estimator(DATA, measure="h", approach=family, k=2, **kwargs)
    saved = restored.data
    del restored.data
    restored.data = saved
    expected = _python_entropy(DATA, approach=family, parameter=1.5, k=2)
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


# --- Real native capabilities and direct ABI ------------------------------


def test_native_renyi_tsallis_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "entropy.renyi.global",
        "cross_entropy.renyi.global",
        "entropy.tsallis.global",
        "cross_entropy.tsallis.global",
    } <= capabilities
    assert all(
        callable(getattr(require_native, name))
        for name in (
            "renyi_entropy_global",
            "renyi_cross_entropy_global",
            "tsallis_entropy_global",
            "tsallis_cross_entropy_global",
        )
    )


@pytest.mark.parametrize(
    "approach,method_entropy,method_cross,alpha_or_q",
    [
        ("renyi", "renyi_entropy_global", "renyi_cross_entropy_global", 1.5),
        ("tsallis", "tsallis_entropy_global", "tsallis_cross_entropy_global", 1.5),
    ],
)
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
def test_native_direct_abi_values_base_metric_workers_and_force_cpu(
    require_native,
    approach,
    method_entropy,
    method_cross,
    alpha_or_q,
    base,
    minkowski_p,
):
    entropy_fn = getattr(require_native, method_entropy)
    cross_fn = getattr(require_native, method_cross)
    numeric_base = _numeric_base(base)
    expected_entropy = _python_entropy(
        MATRIX_3,
        approach=approach,
        base=base,
        parameter=alpha_or_q,
        minkowski_p=minkowski_p,
        k=3,
    )
    expected_cross = _python_cross(
        MATRIX_2_P,
        MATRIX_2_Q,
        approach=approach,
        base=base,
        parameter=alpha_or_q,
        minkowski_p=minkowski_p,
        k=2,
    )
    assert entropy_fn(
        _wire(MATRIX_3),
        3,
        alpha_or_q,
        numeric_base,
        float(minkowski_p),
        None,
        True,
    ) == pytest.approx(expected_entropy, rel=1e-9, abs=1e-10)
    assert entropy_fn(
        _wire(MATRIX_3),
        3,
        alpha_or_q,
        numeric_base,
        float(minkowski_p),
        1,
        False,
    ) == pytest.approx(expected_entropy, rel=1e-9, abs=1e-10)
    assert cross_fn(
        _wire(MATRIX_2_P),
        _wire(MATRIX_2_Q),
        2,
        alpha_or_q,
        numeric_base,
        float(minkowski_p),
        2,
        True,
    ) == pytest.approx(expected_cross, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize(
    "method,role",
    [
        ("tsallis_entropy_global", "entropy"),
        ("tsallis_cross_entropy_global", "cross"),
    ],
)
@pytest.mark.parametrize("invalid_base", [0.0, 1.0, -2.0, float("nan"), float("inf")])
def test_native_direct_tsallis_ignores_invalid_base(
    require_native, method, role, invalid_base
):
    fn = getattr(require_native, method)
    expected = _expected_reference(role, "tsallis", 1.5)
    args = _make_direct_args(method, 1.5, invalid_base)
    assert fn(*args) == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize(
    "method",
    ["renyi_entropy_global", "renyi_cross_entropy_global"],
)
def test_native_direct_renyi_rejects_invalid_base(require_native, method):
    fn = getattr(require_native, method)
    with pytest.raises(ValueError, match="Logarithm base must be finite"):
        fn(*_make_direct_args(method, 1.5, 0.0))


@pytest.mark.parametrize(
    "method,parameter",
    [
        ("renyi_entropy_global", 1.5),
        ("tsallis_entropy_global", 1.0),
        ("renyi_cross_entropy_global", 1.5),
        ("tsallis_cross_entropy_global", 1.0),
    ],
)
@pytest.mark.parametrize("base", [0.0, 1.0])
def test_native_direct_base_validation(require_native, method, parameter, base):
    fn = getattr(require_native, method)
    with pytest.raises(ValueError, match="Logarithm base must be finite"):
        fn(*_make_direct_args(method, parameter, base))


@pytest.mark.parametrize("family", FAMILIES)
def test_native_direct_abi_validation_errors(require_native, family):
    entropy_name = f"{family}_entropy_global"
    cross_name = f"{family}_cross_entropy_global"
    entropy_fn = getattr(require_native, entropy_name)
    cross_fn = getattr(require_native, cross_name)
    param = 1.5
    wire = _wire(DATA)
    with pytest.raises(ValueError, match="number of nearest neighbors"):
        entropy_fn(wire, 0, param, math.e, 2.0)
    with pytest.raises(ValueError, match="positive"):
        entropy_fn(wire, 2, 0.0, math.e, 2.0)
    with pytest.raises(ValueError, match="Minkowski power parameter"):
        entropy_fn(wire, 2, param, math.e, 0.5)
    with pytest.raises(ValueError, match="Invalid number of workers"):
        entropy_fn(wire, 2, param, math.e, 2.0, 0)
    with pytest.raises(ValueError, match="smaller than the number of data points"):
        entropy_fn(_wire(array([1.0])), 1, param, math.e, 2.0)
    with pytest.raises(ValueError, match="data must be finite"):
        entropy_fn(_wire(array([1.0, nan, 2.0])), 1, param, math.e, 2.0)
    with pytest.raises(ValueError, match="data must be finite"):
        entropy_fn(_wire(array([1.0, inf, 2.0])), 1, param, math.e, 2.0)
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        entropy_fn(_wire(zeros((4, 33))), 1, param, math.e, 2.0)
    with pytest.raises(ValueError, match="requires non-empty data"):
        entropy_fn((((0, 0, 1, 11, 8, 0),)), 1, param, math.e, 2.0)

    with pytest.raises(ValueError, match="same dimensionality"):
        cross_fn(_wire(P_CROSS), _wire(MATRIX_2), 1, param, math.e, 2.0)
    with pytest.raises(ValueError, match="smaller than the number of data points"):
        cross_fn(_wire(P_CROSS), _wire(Q_CROSS[:2]), 3, param, math.e, 2.0)
    with pytest.raises(ValueError, match="'x' must be finite"):
        cross_fn(
            _wire(array([1.0, nan, 2.0])),
            _wire(Q_CROSS),
            1,
            param,
            math.e,
            2.0,
        )
    with pytest.raises(ValueError, match="data must be finite"):
        cross_fn(
            _wire(P_CROSS),
            _wire(array([1.0, nan, 2.0])),
            1,
            param,
            math.e,
            2.0,
        )
    with pytest.raises(ValueError, match="data must be finite"):
        cross_fn(
            _wire(array([1.0, nan, 2.0])),
            _wire(array([1.0, nan, 2.0])),
            1,
            param,
            math.e,
            2.0,
        )


# --- Public API parity ----------------------------------------------------


ENTROPY_DATA_CASES = (
    ("1d", DATA),
    ("2d", MATRIX_2),
    ("3d", MATRIX_3),
    ("joint-1d", (DATA, OTHER)),
    ("joint-mixed", (DATA, MATRIX_2)),
    ("joint-3var", (DATA, OTHER, THIRD)),
    ("joint-single", (DATA,)),
)


@pytest.mark.parametrize(
    "label,data", ENTROPY_DATA_CASES, ids=[case[0] for case in ENTROPY_DATA_CASES]
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_native_entropy_parity_simple_joint_and_bases(
    require_native, native_spy, prep_guard, label, data, family, k, base
):
    expected = _python_entropy(data, approach=family, base=base, parameter=1.5, k=k)
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_entropy(
        data, approach=family, base=base, parameter=1.5, k=k
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count(f"{family}_entropy_global") == 1
    assert guard.calls == []
    cached = estimator.global_val()
    assert cached == pytest.approx(value)
    assert native_spy.count(f"{family}_entropy_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.5])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_native_entropy_alpha_q_edges_and_zero_branch(
    require_native, prep_guard, family, parameter, k
):
    data = array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0])
    expected = _python_entropy(data, approach=family, base=2, parameter=parameter, k=k)
    guard = prep_guard()
    value, estimator = _native_entropy(
        data, approach=family, base=2, parameter=parameter, k=k
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", [1, 2, 4])
def test_native_entropy_exact_k_plus_one_zero_branch(require_native, family, k):
    data = array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0])
    value, estimator = _native_entropy(
        data, approach=family, base=2, parameter=float(k + 1), k=k
    )
    assert estimator.backend_used == "rust"
    assert value == 0.0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("role", ["entropy", "cross"])
@pytest.mark.parametrize("parameter", [4.0, 7.0])
def test_native_integer_parameter_pole_falls_back_or_raises(
    monkeypatch, family, role, parameter
):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())

    def run():
        return _make_estimator(role, family, parameter, k=2).global_val()

    _assert_outcome_matches(_outcome("auto", run), _outcome("python", run))
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="gamma pole"),
    ):
        run()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, 3.7, inf])
@pytest.mark.parametrize(
    "data", [DATA, MATRIX_2, (DATA, OTHER)], ids=["1d", "2d", "joint"]
)
def test_native_entropy_minkowski_metric_parity(
    require_native, family, minkowski_p, data
):
    expected = _python_entropy(
        data,
        approach=family,
        parameter=1.5,
        k=3,
        minkowski_p=minkowski_p,
    )
    value, estimator = _native_entropy(
        data,
        approach=family,
        parameter=1.5,
        k=3,
        minkowski_p=minkowski_p,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("base", [0, 1, -2, float("nan"), float("inf"), True])
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_native_tsallis_q_not_one_ignores_invalid_base_public(
    require_native, role, base
):
    expected = _expected_reference(role, "tsallis", 1.5, base=base)
    with _backend("rust"):
        estimator = _make_estimator(role, "tsallis", 1.5, base=base)
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("base", [0, 1, -2, float("nan"), float("inf"), True])
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_native_tsallis_q_one_invalid_base_falls_back_or_raises(
    monkeypatch, role, base
):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())

    def run():
        return _make_estimator(role, "tsallis", 1.0, base=base).global_val()

    _assert_outcome_matches(
        _outcome("auto", run),
        _outcome("python", run),
    )
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        run()


@pytest.mark.parametrize("base", [0, 1, -2, float("nan"), float("inf"), True])
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_native_renyi_invalid_base_falls_back_or_raises(monkeypatch, role, base):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())

    def run():
        return _make_estimator(role, "renyi", 1.5, base=base).global_val()

    _assert_outcome_matches(
        _outcome("auto", run),
        _outcome("python", run),
    )
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        run()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dimension", [1, 2, 8, 31, 32])
def test_native_entropy_runtime_dimensions_up_to_32(
    require_native, prep_guard, family, dimension
):
    data = RNG.normal(size=(12, dimension))
    expected = _python_entropy(data, approach=family, parameter=1.5, k=2)
    guard = prep_guard()
    value, estimator = _native_entropy(data, approach=family, parameter=1.5, k=2)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_native_entropy_supported_dtypes_parity(
    require_native, prep_guard, family, dtype
):
    values = [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0]
    data = array(values, dtype=dtype)
    expected = _python_entropy(data, approach=family, parameter=1.5, k=2)
    guard = prep_guard()
    value, estimator = _native_entropy(data, approach=family, parameter=1.5, k=2)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "data",
    [
        array([0.1, 9.0, 0.6, 9.0, -0.2, 9.0, 0.9, 9.0, 0.4, 9.0, 0.7])[::2],
        array([0.1, 0.6, -0.2, 0.9, 0.4, 0.7])[::-1],
        array([True, False, False, True, True, False, True, False])[::2],
        array([1, 9, 2, 9, 1, 9, 3, 9, 2, 9, 1], dtype=int32)[::2],
    ],
    ids=["strided-f64", "reversed-f64", "strided-bool", "strided-i32"],
)
def test_native_entropy_strided_views_parity(require_native, prep_guard, family, data):
    expected = _python_entropy(data, approach=family, parameter=1.5, k=2)
    guard = prep_guard()
    value, estimator = _native_entropy(data, approach=family, parameter=1.5, k=2)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize(
    "family,approach_name",
    [
        ("renyi", "renyi"),
        ("renyi", "Renyi"),
        ("tsallis", "tsallis"),
        ("tsallis", "TSALLIS"),
    ],
)
def test_native_approach_case_aliases_route_same_estimator(
    require_native, native_spy, family, approach_name
):
    expected = _python_entropy(DATA, approach=family, parameter=1.5, k=2)
    native_spy.reset()
    value, estimator = _native_entropy(DATA, approach=approach_name, parameter=1.5, k=2)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count(f"{family}_entropy_global") == 1


CROSS_PARITY_CASES = (
    (P_CROSS, Q_CROSS, 3, "e"),
    (P_CROSS, Q_CROSS, 3, 2),
    (P_CROSS, Q_CROSS, 3, 10),
    (P_CROSS[:2], Q_CROSS, 4, 2),
    (P_CROSS[:5], Q_CROSS[:5], 1, "e"),
    (MATRIX_2_P, MATRIX_2_Q, 2, "e"),
    (MATRIX_2_P, MATRIX_2_Q, 2, 2),
    (array([0.0, 1.0, 2.0, 10.0]), array([0.0, 1.0, 2.0]), 1, "e"),
    (
        array([0.0, 1.0, 10.0]),
        array([0.0, 0.0, 1.0, 1.0]),
        2,
        "e",
    ),
    (array([1.0, 1.0, 1.0]), array([1.0, 1.0, 1.0]), 1, "e"),
)


@pytest.mark.parametrize("p,q,k,base", CROSS_PARITY_CASES)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [1.0, 1.5])
@pytest.mark.parametrize("minkowski_p", [2, 1, 3.7, inf])
def test_native_cross_entropy_parity(
    require_native,
    native_spy,
    prep_guard,
    p,
    q,
    k,
    base,
    family,
    parameter,
    minkowski_p,
):
    expected = _python_cross(
        p,
        q,
        approach=family,
        base=base,
        parameter=parameter,
        k=k,
        minkowski_p=minkowski_p,
    )
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_cross(
        p,
        q,
        approach=family,
        base=base,
        parameter=parameter,
        k=k,
        minkowski_p=minkowski_p,
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert native_spy.count(f"{family}_cross_entropy_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
def test_native_cross_local_unavailable_paths(require_native, native_spy, family):
    parameter = 1.5
    param_name = _PARAM_NAMES[family]
    expected = _python_cross(
        P_CROSS, Q_CROSS, approach=family, parameter=parameter, k=3
    )
    with _backend("rust"):
        estimator = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach=family,
            k=3,
            **{param_name: parameter},
        )
        assert_allclose(estimator.global_val(), expected)
        with pytest.raises(UnsupportedOperation) as error:
            estimator.local_vals()
        assert str(error.value) == CROSS_ENTROPY_LOCAL_VALUES_ERROR
        assert estimator.res_local is None
        assert estimator.res_global == pytest.approx(expected)

    with _backend("rust"):
        local_request = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach=family,
            k=3,
            **{param_name: parameter},
        )
        local_request._calculate_requested(ResultRequest.LOCAL)
        assert local_request.backend_used == "rust"
        assert local_request.res_local is None
        assert local_request.res_global == pytest.approx(expected)
        assert local_request._local.state == "unavailable_estimator"
        with pytest.raises(UnsupportedOperation) as error:
            raise local_request._local.unavailable_error()
        assert str(error.value) == CROSS_ENTROPY_LOCAL_VALUES_ERROR


@pytest.mark.parametrize("family", FAMILIES)
def test_native_entropy_local_unavailable_paths(require_native, native_spy, family):
    parameter = 1.5
    param_name = _PARAM_NAMES[family]
    expected = _python_entropy(DATA, approach=family, parameter=parameter, k=3)
    with _backend("rust"):
        estimator = im.estimator(
            DATA,
            measure="h",
            approach=family,
            k=3,
            **{param_name: parameter},
        )
        assert_allclose(estimator.global_val(), expected)
        with pytest.raises(UnsupportedOperation) as error:
            estimator.local_vals()
        assert "Local values are not available" in str(error.value)
        assert estimator.res_local is None
        assert estimator.res_global == pytest.approx(expected)

    with _backend("rust"):
        local_first = im.estimator(
            DATA,
            measure="h",
            approach=family,
            k=3,
            **{param_name: parameter},
        )
        with pytest.raises(UnsupportedOperation):
            local_first.local_vals()
        assert local_first.backend_used == "rust"
        assert local_first.res_local is None
        assert local_first.res_global == pytest.approx(expected)
        assert local_first._local.state == "unavailable_estimator"


@pytest.mark.parametrize("family", FAMILIES)
def test_native_entropy_global_path_avoids_locals_and_prep(
    require_native, native_spy, prep_guard, monkeypatch, family
):
    parameter = 1.5
    param_name = _PARAM_NAMES[family]
    expected = _python_entropy((DATA, OTHER), approach=family, parameter=parameter, k=3)
    guard = prep_guard()
    estimator_cls = _ESTIMATOR_CLASSES[family]

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python calculation path")

    monkeypatch.setattr(estimator_cls, "_simple_entropy", fail)
    monkeypatch.setattr(estimator_cls, "_joint_entropy", fail)
    native_spy.reset()
    with _backend("rust"):
        estimator = im.estimator(
            (DATA, OTHER),
            measure="h",
            approach=family,
            k=3,
            **{param_name: parameter},
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count(f"{family}_entropy_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "data,k,label",
    [
        (array([], dtype=float64), 1, "empty"),
        (zeros((0, 1)), 1, "empty-2d"),
        (zeros((3, 0)), 1, "zero-column"),
        (DATA[:3], 3, "k-equals-n"),
        (DATA[:3], 4, "k-greater-n"),
        (array([1.0, nan, 2.0, 3.0]), 1, "nan"),
        (array([1.0, inf, 2.0, 3.0]), 1, "inf"),
    ],
)
def test_native_entropy_error_outcomes_match_python(
    require_native, family, data, k, label
):
    param_name = _PARAM_NAMES[family]

    def run():
        return im.estimator(
            data,
            measure="h",
            approach=family,
            k=k,
            base=2,
            **{param_name: 1.5},
        ).global_val()

    _assert_outcome_matches(_outcome("auto", run), _outcome("python", run))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "p,q,k,label",
    [
        (P_CROSS, Q_CROSS, 5, "k-equals-reference"),
        (P_CROSS, Q_CROSS, 6, "k-greater-reference"),
        (array([], dtype=float64), Q_CROSS, 1, "p-empty"),
        (Q_CROSS, array([], dtype=float64), 1, "q-empty"),
        (array([1.0, nan, 2.0]), Q_CROSS, 1, "p-nan"),
        (Q_CROSS, array([1.0, nan, 2.0]), 1, "q-nan"),
        (array([1.0, nan, 2.0]), array([1.0, nan, 2.0]), 1, "both-nan"),
        (ones((3, 2)), Q_CROSS, 1, "dimension-mismatch"),
        (array([1.0, nan, 2.0]), ones((5, 2)), 1, "p-nan-dimension"),
        (ones((3, 2)), array([1.0, nan, 2.0]), 1, "q-nan-dimension"),
        (array([], dtype=float64), ones((5, 2)), 1, "p-empty-dimension"),
        (array([1.0, nan, 2.0]), array([1.0, 2.0]), 3, "p-nan-k-bounds"),
    ],
)
def test_native_cross_error_outcomes_match_python(
    require_native, family, p, q, k, label
):
    param_name = _PARAM_NAMES[family]

    def run():
        return im.estimator(
            p,
            q,
            measure="cross_entropy",
            approach=family,
            k=k,
            base=2,
            **{param_name: 1.5},
        ).global_val()

    _assert_outcome_matches(_outcome("auto", run), _outcome("python", run))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [nan, inf])
def test_native_nonfinite_parameter_falls_back_or_raises(
    monkeypatch, family, parameter
):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())

    def run():
        return _make_estimator("entropy", family, parameter).global_val()

    _assert_outcome_matches(_outcome("auto", run), _outcome("python", run))
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite"),
    ):
        run()


@pytest.mark.parametrize("family", FAMILIES)
def test_native_missing_extension_falls_back_or_raises(monkeypatch, family):
    monkeypatch.setattr(common, "load_native", lambda: None)
    param_name = _PARAM_NAMES[family]
    expected = _python_entropy(DATA, approach=family, parameter=1.5, k=2)
    with _backend("auto"):
        estimator = im.estimator(
            DATA, measure="h", approach=family, k=2, **{param_name: 1.5}
        )
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(BackendUnavailableError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            DATA, measure="h", approach=family, k=2, **{param_name: 1.5}
        ).global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_native_missing_capability_falls_back_or_raises(monkeypatch, family, role):
    family_prefix = {"entropy": "entropy", "cross": "cross_entropy"}[role]

    class MissingCapabilityNative(FakeLazyNative):
        CAPABILITIES = tuple(
            capability
            for capability in FakeLazyNative.CAPABILITIES
            if capability != f"{family_prefix}.{family}.global"
        )

    native = MissingCapabilityNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected = _expected_reference(role, family)
    with _backend("auto"):
        estimator = _make_estimator(role, family)
        assert estimator.global_val() == pytest.approx(expected)
        assert estimator.backend_used == "python"
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        _make_estimator(role, family).global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_native_runtime_errors_not_retried_under_auto(monkeypatch, family, role):
    class BrokenNative(FakeLazyNative):
        @staticmethod
        def renyi_entropy_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

        @staticmethod
        def renyi_cross_entropy_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

        @staticmethod
        def tsallis_entropy_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

        @staticmethod
        def tsallis_cross_entropy_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with _backend("auto"):
        estimator = _make_estimator(role, family)
        with pytest.raises(RuntimeError, match="renyi tsallis native failure"):
            estimator.global_val()
        assert estimator.backend_used is None


# --- KLD native routing ---------------------------------------------------


@pytest.mark.parametrize(
    "approach,parameter_name,parameter_value",
    [
        ("renyi", "alpha", 1.0),
        ("renyi", "alpha", 1.5),
        ("tsallis", "q", 1.0),
        ("tsallis", "q", 1.5),
    ],
)
@pytest.mark.parametrize("base", ["e", 2])
def test_kld_routes_renyi_tsallis_natively(
    require_native,
    native_spy,
    prep_guard,
    approach,
    parameter_name,
    parameter_value,
    base,
):
    with _backend("python"):
        expected = im.kld(
            P_CROSS,
            Q_CROSS,
            approach=approach,
            base=base,
            **{parameter_name: parameter_value},
        )
    guard = prep_guard()
    native_spy.reset()
    with _backend("auto"):
        value = im.kld(
            P_CROSS,
            Q_CROSS,
            approach=approach,
            base=base,
            **{parameter_name: parameter_value},
        )
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == [
        f"{approach}_cross_entropy_global",
        f"{approach}_entropy_global",
    ]
    assert guard.calls == []


def test_kld_renyi_invalid_base_falls_back_whole_python(require_native, native_spy):
    with _backend("python"):
        expected = im.kld(P_CROSS, Q_CROSS, approach="renyi", base=0, alpha=1.5)
    native_spy.reset()
    with _backend("auto"):
        value = im.kld(P_CROSS, Q_CROSS, approach="renyi", base=0, alpha=1.5)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == []


@pytest.mark.parametrize("base", [0, 1, -2, float("nan"), float("inf")])
def test_kld_tsallis_q_not_one_invalid_base_routes_native(
    require_native, native_spy, prep_guard, base
):
    with _backend("python"):
        expected = im.kld(P_CROSS, Q_CROSS, approach="tsallis", base=base, q=1.5)
    guard = prep_guard()
    native_spy.reset()
    with _backend("auto"):
        value = im.kld(P_CROSS, Q_CROSS, approach="tsallis", base=base, q=1.5)
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.calls == [
        "tsallis_cross_entropy_global",
        "tsallis_entropy_global",
    ]
    assert guard.calls == []
