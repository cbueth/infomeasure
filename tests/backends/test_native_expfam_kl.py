"""Real-extension and protocol tests for native KL entropy/cross-entropy."""

from contextlib import contextmanager
from io import UnsupportedOperation
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from numpy import (
    array,
    bool_,
    complex128,
    dtype as np_dtype,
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
from numpy.random import default_rng
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import expfam_kl as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import LocalResult, NOT_APPLICABLE, ResultRequest
from infomeasure.estimators.entropy import kozachenko_leonenko as kl_estimator_module
from infomeasure.estimators.entropy.kozachenko_leonenko import (
    KozachenkoLeonenkoEntropyEstimator,
)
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
FOREIGN_FLOAT64 = np_dtype(">f8" if sys.byteorder == "little" else "<f8")
FOREIGN_INT32 = np_dtype(">i4" if sys.byteorder == "little" else "<i4")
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


@contextmanager
def _backend(name):
    with warnings.catch_warnings(), im.backend(name):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _python_entropy(
    data, *, base="e", local=False, noise_level=0, approach="kl", **kwargs
):
    with _backend("python"):
        estimator = im.estimator(
            data,
            measure="h",
            approach=approach,
            base=base,
            noise_level=noise_level,
            **kwargs,
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _native_entropy(
    data, *, base="e", local=False, backend="rust", noise_level=0, **kwargs
):
    with _backend(backend):
        estimator = im.estimator(
            data,
            measure="h",
            approach="kl",
            base=base,
            noise_level=noise_level,
            **kwargs,
        )
        if local:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return global_value, local_values, estimator
        return estimator.global_val(), estimator


def _python_cross(p, q, *, base="e", noise_level=0, **kwargs):
    with _backend("python"):
        return im.cross_entropy(
            p, q, approach="kl", base=base, noise_level=noise_level, **kwargs
        )


def _native_cross(p, q, *, base="e", backend="rust", noise_level=0, **kwargs):
    with _backend(backend):
        estimator = im.estimator(
            p,
            q,
            measure="cross_entropy",
            approach="kl",
            base=base,
            noise_level=noise_level,
            **kwargs,
        )
        return estimator.global_val(), estimator


def _outcome(backend, func):
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            return func(), None
        except Exception as error:  # noqa: BLE001 - preserving reference outcome
            return None, (type(error), str(error))


def _assert_outcome_matches(auto_outcome, python_outcome):
    auto_value, auto_error = auto_outcome
    python_value, python_error = python_outcome
    if python_error is not None:
        assert auto_error == python_error
        return
    assert auto_error is None
    assert_allclose(auto_value, python_value, rtol=1e-9, atol=1e-10, equal_nan=True)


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

    def count_suffix(self, suffix):
        return sum(1 for name in self.calls if name.endswith(suffix))


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


# --- Descriptor layer and validation helpers ------------------------------


def test_adapter_helper_validation_preparation_and_worker_mapping():
    estimator = SimpleNamespace(
        base="e",
        k=3,
        ksg_id=2,
        noise_level=0,
        minkowski_p=inf,
        rng=default_rng(42),
        _native_raw_inputs=lambda: (DATA,),
        _requested_workers=1,
    )
    assert adapter._validate_kl_entropy(estimator) is None
    assert adapter._validate_kl_cross_entropy(estimator) is None
    assert adapter._validate_kl_entropy(SimpleNamespace(base=0)) is not None
    assert adapter._validate_kl_cross_entropy(SimpleNamespace(base=1)) is not None
    assert adapter._is_entropy(estimator)
    assert not adapter._is_cross_entropy(estimator)
    assert adapter._parse_k(estimator) == 3
    assert adapter._parse_ksg_id(estimator) == 2
    assert adapter._parse_minkowski_p(estimator, "KL entropy") == (inf, None)
    level, rejection = adapter._parse_noise_level(estimator, "KL entropy")
    assert level == 0.0 and rejection is None

    prepared = adapter._prepare_kl_entropy(estimator)
    assert isinstance(prepared, adapter._PreparedKLEntropy)
    assert prepared.rows == len(DATA)
    assert prepared.k == 3
    assert prepared.ksg_id == 2
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None
    assert prepared.minkowski_p == inf
    assert prepared.workers == 1

    cross_est = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=2,
        rng=default_rng(42),
        _native_raw_inputs=lambda: (P_CROSS, Q_CROSS),
        _requested_workers=-1,
    )
    assert adapter._is_cross_entropy(cross_est)
    assert not adapter._is_entropy(cross_est)
    prepared_cross = adapter._prepare_kl_cross_entropy(cross_est)
    assert isinstance(prepared_cross, adapter._PreparedKLCross)
    assert prepared_cross.p_rows == len(P_CROSS)
    assert prepared_cross.q_rows == len(Q_CROSS)
    assert prepared_cross.workers is None
    assert prepared_cross.p_wire == _wire(P_CROSS)
    assert prepared_cross.q_wire == _wire(Q_CROSS)

    missing = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        _native_raw_inputs=lambda: None,
    )
    assert adapter._prepare_kl_entropy(missing) is NOT_APPLICABLE
    assert adapter._prepare_kl_cross_entropy(missing) is NOT_APPLICABLE
    wrong_arity = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        _native_raw_inputs=lambda: (DATA, OTHER),
    )
    assert adapter._prepare_kl_entropy(wrong_arity) is NOT_APPLICABLE
    wrong_arity._native_raw_inputs = lambda: (DATA,)
    assert adapter._prepare_kl_cross_entropy(wrong_arity) is NOT_APPLICABLE

    assert adapter._worker_request(SimpleNamespace(_requested_workers=2)) == 2
    assert adapter._worker_request(SimpleNamespace(_requested_workers=-1)) is None
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        adapter._worker_request(SimpleNamespace(_requested_workers=0))
    for bad in [-2, True, 1.5, "2"]:
        with pytest.raises(ValueError, match="positive integer|Invalid number"):
            adapter._worker_request(SimpleNamespace(_requested_workers=bad))

    raw_fallback = SimpleNamespace(data=(DATA,))
    assert adapter._raw_data(raw_fallback) is raw_fallback.data


@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("k", 0, "number of nearest neighbors"),
        ("k", -1, "number of nearest neighbors"),
        ("k", 2.0, "number of nearest neighbors"),
        ("k", 0.5, "number of nearest neighbors"),
        ("k", True, "number of nearest neighbors"),
        ("ksg_id", 3, "ksg_id must be 1 or 2"),
        ("ksg_id", "1", "ksg_id must be 1 or 2"),
        ("minkowski_p", 0.999, "Minkowski power parameter must be positive"),
        ("minkowski_p", 0, "Minkowski power parameter must be positive"),
        ("minkowski_p", -inf, "Minkowski power parameter must be positive"),
        ("minkowski_p", nan, "Minkowski power parameter must be positive"),
        ("noise_level", -1, "noise level must be non-negative"),
        ("noise_level", -1e-4, "noise level must be non-negative"),
        ("noise_level", -inf, "noise level must be non-negative"),
    ],
)
@pytest.mark.parametrize("measure", ["entropy", "cross_entropy"])
def test_adapter_invalid_parameter_errors(attribute, value, match, measure):
    attrs = dict(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        rng=default_rng(42),
        _requested_workers=1,
        _native_raw_inputs=(
            (lambda: (DATA,)) if measure == "entropy" else (lambda: (P_CROSS, Q_CROSS))
        ),
    )
    attrs[attribute] = value
    estimator = SimpleNamespace(**attrs)
    prepare = (
        adapter._prepare_kl_entropy
        if measure == "entropy"
        else adapter._prepare_kl_cross_entropy
    )
    with pytest.raises(ValueError, match=match):
        prepare(estimator)


@pytest.mark.parametrize("noise_level", [nan, inf])
def test_adapter_nonfinite_noise_is_soft_rejection(noise_level):
    estimator = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=noise_level,
        minkowski_p=inf,
        rng=default_rng(42),
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA,),
    )
    issue = adapter._prepare_kl_entropy(estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "non-finite noise_level" in issue.reason
    assert "using the Python backend instead" in issue.warning


def test_adapter_noise_seed_derivation_is_deterministic_and_o1_compatible():
    estimator = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0.05,
        minkowski_p=inf,
        rng=default_rng(123),
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA,),
    )
    fresh = SimpleNamespace(**{**vars(estimator), "rng": default_rng(123)})
    first = adapter._prepare_kl_entropy(estimator)
    same_seed = adapter._prepare_kl_entropy(fresh)
    second = adapter._prepare_kl_entropy(estimator)
    assert first.noise_seed is not None
    assert first.noise_seed == same_seed.noise_seed
    assert second.noise_seed != first.noise_seed
    other = SimpleNamespace(**{**vars(estimator), "rng": default_rng(124)})
    assert adapter._prepare_kl_entropy(other).noise_seed != first.noise_seed
    zero = SimpleNamespace(**{**vars(estimator), "noise_level": 0})
    assert adapter._prepare_kl_entropy(zero).noise_seed is None
    negative_zero = SimpleNamespace(**{**vars(estimator), "noise_level": -0.0})
    assert adapter._prepare_kl_entropy(negative_zero).noise_level == 0.0
    assert adapter._prepare_kl_entropy(negative_zero).noise_seed is None


def test_adapter_seed_support_for_legacy_and_unsupported_rng():
    class IntegerOnly:
        @staticmethod
        def integers(*args, **kwargs):
            return 7

    assert adapter._noise_seed(IntegerOnly()) == 7

    class LegacyOnly:
        @staticmethod
        def randint(*args, **kwargs):
            return 9

    assert adapter._noise_seed(LegacyOnly()) == 9

    class Unsupported:
        pass

    assert adapter._noise_seed(Unsupported()) is None
    assert adapter._noise_seed(None) is None

    legacy = np.random.RandomState(42)
    first_seed = adapter._noise_seed(legacy)
    second_seed = adapter._noise_seed(legacy)
    assert isinstance(first_seed, int)
    assert first_seed != second_seed
    assert adapter._noise_seed(np.random.RandomState(42)) == first_seed

    class BadDraws:
        @staticmethod
        def integers(*args, **kwargs):
            raise ValueError("unsupported")

        @staticmethod
        def randint(*args, **kwargs):
            raise TypeError("unsupported")

    assert adapter._noise_seed(BadDraws()) is None


@pytest.mark.parametrize(
    "role,expected",
    [
        ("entropy", "KL entropy"),
        ("cross", "KL cross-entropy"),
    ],
)
def test_adapter_prepare_soft_policy_rejections(role, expected):
    def make(**overrides):
        attrs = dict(
            base="e",
            k=2,
            ksg_id=1,
            noise_level=0,
            minkowski_p=inf,
            rng=default_rng(42),
            _requested_workers=1,
            _native_raw_inputs=(
                (lambda: (DATA,)) if role == "entropy" else (lambda: (P_CROSS, Q_CROSS))
            ),
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    if role == "entropy":
        prepare = adapter._prepare_kl_entropy
        cases = [
            (make(_native_raw_inputs=lambda: (array([], dtype=float64),)), "empty"),
            (make(_native_raw_inputs=lambda: (array(1.0),)), "0-dimensional"),
            (make(_native_raw_inputs=lambda: (zeros((3, 0)),)), "zero-column"),
            (
                make(_native_raw_inputs=lambda: (zeros((4, 33), dtype=float64),)),
                "at most 32 dimensions",
            ),
            (
                make(_native_raw_inputs=lambda: (DATA[:4],), k=4),
                "self-queries require k < number of samples",
            ),
            (
                make(_native_raw_inputs=lambda: ((DATA, OTHER[:8]),)),
                "same number of rows",
            ),
            (
                make(_native_raw_inputs=lambda: (array(["a", "b"]),)),
                "does not support dtype",
            ),
            (
                make(
                    _native_raw_inputs=lambda: (DATA,),
                    _requested_workers=1.5,
                ),
                "worker request",
            ),
        ]
    else:
        prepare = adapter._prepare_kl_cross_entropy
        cases = [
            (
                make(_native_raw_inputs=lambda: (array([], dtype=float64), Q_CROSS)),
                "empty",
            ),
            (
                make(_native_raw_inputs=lambda: (P_CROSS, array([], dtype=float64))),
                "empty",
            ),
            (
                make(
                    _native_raw_inputs=lambda: (
                        array([], dtype=float64),
                        array([], dtype=float64),
                    )
                ),
                "empty",
            ),
            (
                make(_native_raw_inputs=lambda: (array(1.0), Q_CROSS)),
                "0-dimensional",
            ),
            (
                make(_native_raw_inputs=lambda: (P_CROSS, array(1.0))),
                "0-dimensional",
            ),
            (
                make(
                    _native_raw_inputs=lambda: (
                        zeros((3, 0), dtype=float64),
                        zeros((4, 0), dtype=float64),
                    )
                ),
                "zero-column",
            ),
            (
                make(
                    _native_raw_inputs=lambda: (
                        zeros((3, 33), dtype=float64),
                        zeros((4, 33), dtype=float64),
                    )
                ),
                "at most 32 dimensions",
            ),
            (
                make(_native_raw_inputs=lambda: (P_CROSS[:2], Q_CROSS[:3]), k=4),
                "requires k <= reference sample count",
            ),
            (
                make(
                    _native_raw_inputs=lambda: (
                        array(["a", "b"]),
                        Q_CROSS,
                    )
                ),
                "does not support dtype",
            ),
        ]
    for estimator, fragment in cases:
        issue = prepare(estimator)
        assert isinstance(issue, DescriptorRejection), (fragment, issue)
        assert issue.hard is False, fragment
        assert fragment in issue.reason, (fragment, issue.reason)
        if issue.warning is not None:
            assert "using the Python backend instead" in issue.warning


def test_adapter_hard_layout_rejections_and_cross_dimension_errors():
    def make(raw):
        return SimpleNamespace(
            base="e",
            k=2,
            ksg_id=1,
            noise_level=0,
            minkowski_p=inf,
            rng=default_rng(42),
            _requested_workers=1,
            _native_raw_inputs=lambda: raw,
        )

    for mode, raw in [
        ("entropy", (NON_CONTIGUOUS_2D,)),
        ("entropy", (zeros((2, 2, 2), dtype=float64),)),
        ("entropy", (array([1.0, 2.0], dtype=FOREIGN_FLOAT64),)),
    ]:
        prepare = (
            adapter._prepare_kl_entropy
            if mode == "entropy"
            else adapter._prepare_kl_cross_entropy
        )
        issue = prepare(make(raw))
        assert isinstance(issue, DescriptorRejection)
        assert issue.hard is True

    mismatched = adapter._prepare_kl_cross_entropy(
        make(
            (
                array([[0.0, 1.0], [1.0, 2.0]]),
                array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]),
            )
        )
    )
    assert isinstance(mismatched, adapter._PreparedKLCross)
    assert isinstance(
        adapter._prepare_kl_cross_entropy(
            make((zeros((2, 2, 2), dtype=float64), zeros((3, 2), dtype=float64)))
        ),
        DescriptorRejection,
    )
    error = adapter._cross_local_error()
    assert isinstance(error, UnsupportedOperation)
    assert str(error) == CROSS_ENTROPY_LOCAL_VALUES_ERROR


# --- Direct pure-compatible adapter and snapshot coverage ----------------


def _adapter_namespace(raw, **overrides):
    attrs = dict(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        rng=default_rng(42),
        _requested_workers=1,
        _native_raw_inputs=lambda: raw,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _adapter_prepare_case(role):
    if role == "entropy":
        return adapter._prepare_kl_entropy, (DATA,)
    return adapter._prepare_kl_cross_entropy, (P_CROSS, Q_CROSS)


def test_adapter_overflow_and_nonfinite_parameter_rejections():
    huge = 10**400
    estimator = _adapter_namespace((DATA,), minkowski_p=huge)
    value, rejection = adapter._parse_minkowski_p(estimator, "KL entropy")
    assert value is None
    assert isinstance(rejection, DescriptorRejection)
    assert "cannot represent this minkowski_p in f64" in rejection.reason
    assert "using the Python backend instead" in rejection.warning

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

    nan_estimator = _adapter_namespace((DATA,), minkowski_p=NanComparable())
    value, rejection = adapter._parse_minkowski_p(nan_estimator, "KL entropy")
    assert value is None
    assert isinstance(rejection, DescriptorRejection)
    assert "non-finite minkowski_p" in rejection.reason

    level, rejection = adapter._parse_noise_level(
        _adapter_namespace((DATA,), noise_level=huge), "KL entropy"
    )
    assert level is None
    assert isinstance(rejection, DescriptorRejection)
    assert "cannot represent this noise_level in f64" in rejection.reason


@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_prepare_metric_rejection_roles(role):
    prepare, raw = _adapter_prepare_case(role)
    issue = prepare(_adapter_namespace(raw, minkowski_p=10**400))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "cannot represent this minkowski_p" in issue.reason


@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_prepare_unsupported_rng_rejection_roles(role):
    prepare, raw = _adapter_prepare_case(role)
    issue = prepare(_adapter_namespace(raw, noise_level=0.05, rng=object()))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "does not support this RNG" in issue.reason
    assert "using the Python backend instead" in issue.warning


def test_adapter_prepare_cross_worker_rejection():
    issue = adapter._prepare_kl_cross_entropy(
        _adapter_namespace((P_CROSS, Q_CROSS), _requested_workers=1.5)
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "worker request" in issue.reason


@pytest.mark.parametrize("role", ["entropy", "cross"])
def test_adapter_prepare_nonfinite_noise_rejection_roles(role):
    prepare, raw = _adapter_prepare_case(role)
    issue = prepare(_adapter_namespace(raw, noise_level=nan))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "non-finite noise_level" in issue.reason


def test_adapter_prepare_empty_joint_tuple_rejection():
    issue = adapter._prepare_kl_entropy(_adapter_namespace(((),), noise_level=0))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "empty data" in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("bad_draw", [True, 3.5, -1, 1 << 64, "x"])
def test_adapter_noise_seed_invalid_draw_falls_through_to_randint(bad_draw):
    class BadThenGoodRng:
        @staticmethod
        def integers(*args, **kwargs):
            return bad_draw

        @staticmethod
        def randint(*args, **kwargs):
            return 42

    assert adapter._noise_seed(BadThenGoodRng()) == 42


def test_kl_snapshot_lookup_defensive_shape_branches():
    view_first = array([[1.0], [2.0]], dtype=float64)
    view_second = array([[3.0], [4.0]], dtype=float64)
    raw_first = array([1.0, 2.0], dtype=float64)
    lookup = kl_estimator_module._snapshot_raw_lookup((view_first,), (raw_first,))
    assert lookup[kl_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    assert kl_estimator_module._snapshot_raw_lookup((view_first,), (None,)) == {}
    assert kl_estimator_module._snapshot_raw_lookup((object(),), (object(),)) == {}
    lookup = kl_estimator_module._snapshot_raw_lookup(
        ((view_first, view_second),), ((raw_first,),)
    )
    assert lookup[kl_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    assert (
        kl_estimator_module._snapshot_raw_lookup(((view_first, view_second),), (None,))
        == {}
    )
    assert (
        kl_estimator_module._snapshot_raw_lookup(
            (view_first, view_second), (raw_first,)
        )[kl_estimator_module._ndarray_metadata_key(view_first)]
        is raw_first
    )
    assert (
        kl_estimator_module._snapshot_raw_lookup((view_first, view_second), None) == {}
    )
    assert kl_estimator_module._snapshot_raw_lookup(None, None) == {}


def test_kl_native_raw_inputs_direct_fallback_cases():
    estimator = KozachenkoLeonenkoEntropyEstimator(DATA.copy(), k=2, noise_level=0)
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


def test_kl_native_raw_inputs_direct_single_context_branches():
    estimator = KozachenkoLeonenkoEntropyEstimator(DATA.copy(), k=2, noise_level=0)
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


def test_kl_native_raw_inputs_direct_cross_context_branches():
    estimator = KozachenkoLeonenkoEntropyEstimator(
        P_CROSS.copy(), Q_CROSS.copy(), k=2, noise_level=0
    )
    estimator.data = ([1, 2, 3], P_CROSS[:4].copy())
    assert estimator._native_raw_inputs() is None
    new_p = P_CROSS[:4].copy()[:, None]
    new_q = Q_CROSS[:5].copy()[:, None]
    estimator.data = (new_p, new_q)
    mapped = estimator._native_raw_inputs()
    assert mapped is not None
    assert mapped[0] is new_p
    assert mapped[1] is new_q
    new_1d_q = Q_CROSS[:5].copy()
    estimator.data = (new_p, new_1d_q)
    assert estimator._native_raw_inputs() is None


# --- Real native capabilities and direct ABI ------------------------------


def test_native_kl_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "entropy.kl.global",
        "entropy.kl.local",
        "cross_entropy.kl.global",
    } <= capabilities
    for name in (
        "kl_entropy_global",
        "kl_entropy_local",
        "kl_cross_entropy_global",
    ):
        assert callable(getattr(require_native, name))


def test_native_kl_direct_abi_output_scaling_and_noise(require_native):
    data_wire = _wire(DATA)
    expected_global = _python_entropy(DATA, k=3)
    expected_local = _python_entropy(DATA, k=3, local=True)[1]
    assert require_native.kl_entropy_global(data_wire, 3, 1, 0.0, inf) == pytest.approx(
        expected_global
    )
    assert require_native.kl_entropy_global(
        data_wire, 3, 1, 0.0, inf, None, 1, True
    ) == pytest.approx(expected_global)

    output = full(len(DATA), 424242.0, dtype=float64)
    global_value = require_native.kl_entropy_local(
        data_wire,
        3,
        1,
        0.0,
        inf,
        None,
        int(output.ctypes.data),
        1.0,
    )
    assert_allclose(output, expected_local, rtol=1e-9, atol=1e-10)
    assert global_value == pytest.approx(expected_global)

    scaled = full(len(DATA), 424242.0, dtype=float64)
    scaled_global = require_native.kl_entropy_local(
        data_wire,
        3,
        1,
        0.0,
        inf,
        None,
        int(scaled.ctypes.data),
        2.0,
        1,
    )
    assert_allclose(scaled, expected_local * 2.0, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.0)

    expected_cross = _python_cross(P_CROSS, Q_CROSS, k=3)
    assert require_native.kl_cross_entropy_global(
        _wire(P_CROSS),
        _wire(Q_CROSS),
        3,
        1,
        0.0,
        inf,
        None,
        -1,
        True,
    ) == pytest.approx(expected_cross)

    first = require_native.kl_entropy_global(data_wire, 3, 1, 0.05, inf, 42)
    second = require_native.kl_entropy_global(data_wire, 3, 1, 0.05, inf, 42)
    other = require_native.kl_entropy_global(data_wire, 3, 1, 0.05, inf, 43)
    assert first == second
    assert first != other

    cross_first = require_native.kl_cross_entropy_global(
        _wire(P_CROSS), _wire(Q_CROSS), 3, 1, 0.05, inf, 42
    )
    cross_second = require_native.kl_cross_entropy_global(
        _wire(P_CROSS), _wire(Q_CROSS), 3, 1, 0.05, inf, 42
    )
    cross_other = require_native.kl_cross_entropy_global(
        _wire(P_CROSS), _wire(Q_CROSS), 3, 1, 0.05, inf, 43
    )
    assert cross_first == cross_second
    assert cross_first != cross_other


def test_native_kl_direct_output_pointer_and_error_validation(require_native):
    data_wire = _wire(DATA)
    output = zeros(len(DATA), dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.kl_entropy_local(data_wire, 3, 1, 0.0, inf, None, 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.kl_entropy_local(
            data_wire,
            3,
            1,
            0.0,
            inf,
            None,
            int(output.ctypes.data) + 1,
            1.0,
        )
    with pytest.raises(ValueError, match="number of nearest neighbors"):
        require_native.kl_entropy_global(data_wire, 0, 1, 0.0, inf)
    with pytest.raises(ValueError, match="ksg_id must be 1 or 2"):
        require_native.kl_entropy_global(data_wire, 2, 3, 0.0, inf)
    with pytest.raises(ValueError, match="Minkowski power parameter"):
        require_native.kl_entropy_global(data_wire, 2, 1, 0.0, 0.5)
    with pytest.raises(ValueError, match="noise level must be finite"):
        require_native.kl_entropy_global(data_wire, 2, 1, -0.1, inf)
    with pytest.raises(ValueError, match="Invalid number of workers"):
        require_native.kl_entropy_global(data_wire, 2, 1, 0.0, inf, None, 0)
    with pytest.raises(ValueError, match="self-queries require k < number of samples"):
        require_native.kl_entropy_global(
            _wire(array([1.0], dtype=float64)), 1, 1, 0.0, inf
        )
    with pytest.raises(ValueError, match="requires k <= reference sample count"):
        require_native.kl_cross_entropy_global(
            _wire(P_CROSS), _wire(Q_CROSS[:2]), 3, 1, 0.0, inf
        )
    with pytest.raises(ValueError, match="data must be finite"):
        require_native.kl_entropy_global(
            _wire(array([1.0, nan, 2.0], dtype=float64)), 1, 1, 0.0, inf
        )
    with pytest.raises(ValueError, match="'x' must be finite"):
        require_native.kl_cross_entropy_global(
            _wire(array([1.0, nan, 2.0], dtype=float64)),
            _wire(Q_CROSS),
            1,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        require_native.kl_entropy_global(
            _wire(zeros((4, 33), dtype=float64)), 1, 1, 0.0, inf
        )
    with pytest.raises(
        ValueError,
        match=r"x must consist of vectors of length 2 but has shape \(11, 1\)",
    ):
        require_native.kl_cross_entropy_global(
            _wire(P_CROSS),
            _wire(MATRIX_2),
            1,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="data must be finite"):
        require_native.kl_cross_entropy_global(
            _wire(array([1.0, 2.0, 3.0], dtype=float64)),
            _wire(array([[1.0, nan], [2.0, 2.0], [3.0, 3.0]], dtype=float64)),
            1,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="requires non-empty data"):
        require_native.kl_entropy_global((((0, 0, 1, 11, 8, 0),)), 1, 1, 0.0, inf)


def test_native_kl_direct_strided_2d_tuple_and_dtype_decoding(require_native):
    strided_storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0])
    strided = strided_storage[::2]
    assert require_native.kl_entropy_global(
        _wire(strided), 2, 1, 0.0, inf
    ) == pytest.approx(_python_entropy(strided, k=2))

    assert require_native.kl_entropy_global(
        _wire(MATRIX_2), 2, 1, 0.0, 2.0
    ) == pytest.approx(_python_entropy(MATRIX_2, k=2, minkowski_p=2.0))

    tuple_data = (DATA, OTHER)
    assert require_native.kl_entropy_global(
        _wire(tuple_data), 2, 1, 0.0, inf
    ) == pytest.approx(_python_entropy(tuple_data, k=2))

    mixed = (DATA, MATRIX_2)
    assert require_native.kl_entropy_global(
        _wire(mixed), 2, 2, 0.0, 2.0
    ) == pytest.approx(_python_entropy(mixed, k=2, ksg_id=2, minkowski_p=2.0))

    for dtype, values in [
        (bool_, [True, False, True, True, False, True]),
        (int16, [-3, 0, 5, 5, -3, 1]),
        (uint64, [0, 2**40, 2**40 + 1, 0, 2**40, 1]),
        (float32, [0.1, 0.7, -0.2, 0.7, 0.1, -0.5]),
    ]:
        native_data = array(values, dtype=dtype)
        assert require_native.kl_entropy_global(
            _wire(native_data), 2, 1, 0.0, inf
        ) == pytest.approx(_python_entropy(native_data, k=2), rel=1e-9, abs=1e-10)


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
    "label,data", ENTROPY_DATA_CASES, ids=[x[0] for x in ENTROPY_DATA_CASES]
)
@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("ksg_id", [1, 2])
def test_native_kl_entropy_global_local_parity(
    require_native, native_spy, prep_guard, label, data, k, ksg_id
):
    expected_global, expected_local = _python_entropy(
        data, k=k, ksg_id=ksg_id, local=True
    )
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_entropy(data, k=k, ksg_id=ksg_id)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert local_values.shape == (
        len(data) if not isinstance(data, tuple) else len(data[0]),
    )
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1


@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
@pytest.mark.parametrize(
    "data", [DATA, MATRIX_2, (DATA, OTHER)], ids=["1d", "2d", "joint"]
)
def test_native_kl_entropy_minkowski_metric_parity(require_native, minkowski_p, data):
    expected_global, expected_local = _python_entropy(
        data, k=3, minkowski_p=minkowski_p, local=True
    )
    value, local_values, estimator = _native_entropy(
        data, k=3, minkowski_p=minkowski_p, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
@pytest.mark.parametrize("data", [DATA, (DATA, OTHER)], ids=["1d", "joint"])
def test_native_kl_entropy_base_scaling_parity(require_native, base, data):
    expected_global, expected_local = _python_entropy(data, k=2, base=base, local=True)
    value, local_values, estimator = _native_entropy(data, k=2, base=base, local=True)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


KL_EXPLICIT_CASES = (
    ([1, 0, 1, 1, 1, 4, 23, 6, 1], inf, 4, 1.941190518),
    ([1, 0, 1, 0, 1, 0], inf, 3, 2.130111115363),
    ([1, 0, 1, 0, 1, 0], inf, 1, 0.0),
    ([1, 2, 3, 4, 5], inf, 2, 2.96291962762),
    ([1, 2, 3, 4, 5], inf, 3, 3.0755571074),
    ([1, 2, 3, 4, 5], 2, 2, 2.9629196276),
    ([1, 2, 3, 4, 5], 2, 3, 3.0755571074),
    (
        [
            [1, 4, 2],
            [3, 2, 1],
            [1, 2, 3],
            [2, 3, 1],
            [3, 1, 2],
            [2, 1, 3],
            [1, 3, 2],
            [2, 3, 1],
            [10, 20, 30],
            [30, 20, 10],
            [-7, 5, 1],
        ],
        inf,
        4,
        9.4310220245,
    ),
    (
        [
            [1, 4, 2],
            [3, 2, 1],
            [1, 2, 3],
            [2, 3, 1],
            [3, 1, 2],
            [2, 1, 3],
            [1, 3, 2],
            [2, 3, 1],
            [10, 20, 30],
            [30, 20, 10],
            [-7, 5, 1],
        ],
        2,
        4,
        9.5907392025,
    ),
)


@pytest.mark.parametrize("data,minkowski_p,k,expected", KL_EXPLICIT_CASES)
def test_native_kl_entropy_explicit_fixtures(
    require_native, data, minkowski_p, k, expected
):
    value, estimator = _native_entropy(
        array(data, dtype=float64),
        k=k,
        minkowski_p=minkowski_p,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert _python_entropy(
        array(data, dtype=float64), k=k, minkowski_p=minkowski_p, base=2
    ) == pytest.approx(value)


@pytest.mark.parametrize(
    "data,kwargs",
    [
        (array([1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 5.0]), {"k": 2, "minkowski_p": 2}),
        (array([1.0, 1.0, 1.0, 1.0, 1.0]), {"k": 2}),
        (zeros((6, 2), dtype=float64), {"k": 2, "ksg_id": 2}),
    ],
    ids=["duplicates", "constant", "constant-2d"],
)
def test_native_kl_entropy_degenerate_and_zero_distance_parity(
    require_native, data, kwargs
):
    expected_global, expected_local = _python_entropy(data, local=True, **kwargs)
    value, local_values, estimator = _native_entropy(data, local=True, **kwargs)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("approach", ["kl", "metric"])
def test_native_kl_approach_aliases_use_same_estimator(
    require_native, native_spy, approach
):
    expected = _python_entropy(DATA, k=3, approach=approach)
    native_spy.reset()
    with _backend("rust"):
        estimator = im.estimator(
            DATA, measure="h", approach=approach, k=3, noise_level=0
        )
        value = estimator.global_val()
    assert isinstance(estimator, KozachenkoLeonenkoEntropyEstimator)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count("kl_entropy_global") == 1


@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_kl_entropy_lazy_local_intents_are_cached(
    require_native,
    native_spy,
    prep_guard,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global, expected_local = _python_entropy(
        (DATA, OTHER), k=3, base=2, local=True
    )
    guard = prep_guard()
    native_spy.reset()
    with _backend("rust"):
        estimator = im.estimator(
            (DATA, OTHER),
            measure="h",
            approach="kl",
            k=3,
            base=2,
            noise_level=0,
        )
        if intent == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
        else:
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert cached_global == pytest.approx(global_value)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


def test_native_kl_entropy_global_path_avoids_locals_and_prep(
    require_native, native_spy, prep_guard, monkeypatch
):
    expected = _python_entropy((DATA, OTHER), k=3)
    guard = prep_guard()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected local output allocation")

    monkeypatch.setattr(adapter, "empty", fail)
    monkeypatch.setattr(
        KozachenkoLeonenkoEntropyEstimator,
        "_simple_entropy",
        lambda self: (_ for _ in ()).throw(AssertionError("python entropy")),
    )
    monkeypatch.setattr(
        KozachenkoLeonenkoEntropyEstimator,
        "_joint_entropy",
        lambda self: (_ for _ in ()).throw(AssertionError("python joint entropy")),
    )
    native_spy.reset()
    with _backend("rust"):
        estimator = im.estimator(
            (DATA, OTHER),
            measure="h",
            approach="kl",
            k=3,
            noise_level=0,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    assert estimator.global_val() == value
    assert native_spy.count_suffix("_global") == 1
    assert guard.calls == []


CROSS_PARITY_CASES = (
    (P_CROSS, Q_CROSS, 3, 1, inf, "e"),
    (P_CROSS, Q_CROSS, 3, 2, inf, "e"),
    (P_CROSS, Q_CROSS, 3, 1, 1, "e"),
    (P_CROSS, Q_CROSS, 3, 1, 1.5, "e"),
    (P_CROSS, Q_CROSS, 3, 1, 2, "e"),
    (P_CROSS, Q_CROSS, 3, 1, 3, "e"),
    (P_CROSS, Q_CROSS, 3, 2, 2, 2),
    (P_CROSS, Q_CROSS, 3, 1, inf, 10),
    (P_CROSS, Q_CROSS, 3, 1, inf, 3.7),
    (P_CROSS[:2], Q_CROSS, 4, 1, 2, "e"),
    (P_CROSS[:5], Q_CROSS[:5], 1, 1, inf, "e"),
    (MATRIX_2_P, MATRIX_2_Q, 2, 1, 2, "e"),
    (MATRIX_2_P, MATRIX_2_Q, 2, 2, inf, 2),
    (array([0.0, 1.0, 2.0, 10.0]), array([0.0, 1.0, 2.0]), 1, 1, inf, "e"),
    (
        array([0.0, 1.0, 10.0]),
        array([0.0, 0.0, 1.0, 1.0]),
        2,
        1,
        inf,
        "e",
    ),
    (array([1.0, 1.0, 1.0]), array([1.0, 1.0, 1.0]), 1, 1, inf, "e"),
)


@pytest.mark.parametrize("p,q,k,ksg_id,minkowski_p,base", CROSS_PARITY_CASES)
def test_native_kl_cross_entropy_parity(
    require_native,
    native_spy,
    prep_guard,
    p,
    q,
    k,
    ksg_id,
    minkowski_p,
    base,
):
    expected = _python_cross(
        p, q, k=k, ksg_id=ksg_id, minkowski_p=minkowski_p, base=base
    )
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_cross(
        p, q, k=k, ksg_id=ksg_id, minkowski_p=minkowski_p, base=base
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_native_kl_cross_local_unavailable_paths(require_native, native_spy):
    expected = _python_cross(P_CROSS, Q_CROSS, k=3)
    with _backend("rust"):
        estimator = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kl",
            k=3,
            noise_level=0,
        )
        assert_allclose(estimator.global_val(), expected)
        with pytest.raises(UnsupportedOperation) as error:
            estimator.local_vals()
        assert str(error.value) == CROSS_ENTROPY_LOCAL_VALUES_ERROR
        assert estimator.res_local is None
        assert estimator.res_global == pytest.approx(expected)

    with _backend("rust"):
        local_first = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kl",
            k=3,
            noise_level=0,
        )
        with pytest.raises(UnsupportedOperation):
            local_first.local_vals()
        assert local_first.backend_used is None
        assert local_first.res_local is None
        assert local_first.res_global is None

        local_request = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kl",
            k=3,
            noise_level=0,
        )
        local_request._calculate_requested(ResultRequest.LOCAL)
        assert local_request.backend_used == "rust"
        assert local_request.res_local is None
        assert local_request.res_global == pytest.approx(expected)
        assert local_request._local.state == "unavailable_estimator"
        with pytest.raises(UnsupportedOperation) as error:
            raise local_request._local.unavailable_error()
        assert str(error.value) == CROSS_ENTROPY_LOCAL_VALUES_ERROR


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_native_kl_supported_dtypes_parity(require_native, prep_guard, dtype):
    values = [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0]
    data = array(values, dtype=dtype)
    expected_global, expected_local = _python_entropy(data, k=2, local=True)
    guard = prep_guard()
    global_value, local_values, estimator = _native_entropy(data, k=2, local=True)
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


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
def test_native_kl_strided_views_parity(require_native, prep_guard, data):
    expected_global, expected_local = _python_entropy(data, k=2, local=True)
    guard = prep_guard()
    global_value, local_values, estimator = _native_entropy(data, k=2, local=True)
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("dimension", [1, 2, 8, 31, 32])
def test_native_kl_runtime_dimensions_up_to_32(require_native, dimension):
    data = RNG.normal(size=(12, dimension))
    expected_global, expected_local = _python_entropy(data, k=2, local=True)
    value, local_values, estimator = _native_entropy(data, k=2, local=True)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


def test_native_kl_data_attribute_not_mutated_by_joint_native_path(require_native):
    raw = (DATA, OTHER)
    with _backend("rust"):
        estimator = im.estimator(raw, measure="h", approach="kl", k=2, noise_level=0)
        value = estimator.global_val()
        data_after = estimator.data
    expected = _python_entropy(raw, k=2)
    assert value == pytest.approx(expected)
    assert len(data_after) == 1
    assert isinstance(data_after[0], tuple)
    assert len(data_after[0]) == 2
    assert data_after[0][0].shape == (len(DATA), 1)
    assert data_after[0][1].shape == (len(OTHER), 1)

    with _backend("python"):
        python_estimator = im.estimator(
            raw, measure="h", approach="kl", k=2, noise_level=0
        )
        python_estimator.global_val()
        assert python_estimator.data[0].shape == (len(DATA), 2)


# --- Noise policy ---------------------------------------------------------


def test_native_kl_zero_noise_ignores_seed_and_passes_no_seed(
    require_native, native_spy
):
    expected_global, expected_local = _python_entropy(
        DATA, k=3, noise_level=0, local=True
    )
    native_spy.reset()
    with _backend("rust"):
        estimator = im.estimator(DATA, measure="h", approach="kl", k=3, noise_level=0)
        estimator.rng = default_rng(999)
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    global_call = next(
        args for name, args, _ in native_spy.arguments if name == "kl_entropy_global"
    )
    local_call = next(
        args for name, args, _ in native_spy.arguments if name == "kl_entropy_local"
    )
    assert global_call[3] == 0.0 and global_call[5] is None
    assert local_call[3] == 0.0 and local_call[5] is None


@pytest.mark.parametrize(
    "local_first", [False, True], ids=["global-first", "local-first"]
)
def test_native_kl_nonzero_noise_seeded_is_deterministic(require_native, local_first):
    no_noise_global, no_noise_local = _python_entropy(
        DATA, k=3, noise_level=0, local=True
    )

    def estimate(seed):
        with _backend("rust"):
            estimator = im.estimator(
                DATA, measure="h", approach="kl", k=3, noise_level=0.05
            )
            estimator.rng = default_rng(seed)
            if local_first:
                local_values = estimator.local_vals()
                global_value = estimator.global_val()
            else:
                global_value = estimator.global_val()
                local_values = estimator.local_vals()
        return global_value, local_values, estimator

    first_global, first_local, first_estimator = estimate(42)
    second_global, second_local, second_estimator = estimate(42)
    other_global, other_local, other_estimator = estimate(43)
    assert first_estimator.backend_used == "rust"
    assert second_estimator.backend_used == "rust"
    assert other_estimator.backend_used == "rust"
    assert first_global == second_global
    assert_allclose(first_local, second_local, rtol=0, atol=0)
    assert first_global != other_global
    assert_allclose(first_global, float(np.mean(first_local)), rtol=1e-12, atol=1e-12)
    assert first_global != pytest.approx(no_noise_global)
    assert first_local.shape == no_noise_local.shape
    assert not np.array_equal(first_local, other_local)


def test_native_kl_nonzero_noise_does_not_use_python_normal_stream(require_native):
    class ForbiddenNormalRng:
        def __init__(self, rng):
            self._rng = rng

        def integers(self, *args, **kwargs):
            return self._rng.integers(*args, **kwargs)

        @staticmethod
        def normal(*args, **kwargs):
            raise AssertionError("Python RNG normal must not be used natively")

    with _backend("rust"):
        estimator = im.estimator(
            DATA, measure="h", approach="kl", k=3, noise_level=0.05
        )
        estimator.rng = ForbiddenNormalRng(default_rng(42))
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(value)


def test_native_kl_cross_nonzero_noise_seeded_is_deterministic(
    require_native, native_spy
):
    def estimate(seed):
        with _backend("rust"):
            estimator = im.estimator(
                P_CROSS,
                Q_CROSS,
                measure="cross_entropy",
                approach="kl",
                k=3,
                noise_level=0.05,
            )
            estimator.rng = default_rng(seed)
            return estimator.global_val(), estimator

    native_spy.reset()
    first, first_estimator = estimate(42)
    second, _ = estimate(42)
    other, _ = estimate(43)
    zero, _ = _native_cross(P_CROSS, Q_CROSS, k=3, noise_level=0, base="e")
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == "kl_cross_entropy_global"
    ]
    assert calls
    assert calls[0][4] == 0.05
    assert isinstance(calls[0][6], int)
    assert first_estimator.backend_used == "rust"
    assert first == second
    assert first != other
    assert first != pytest.approx(zero)


def test_native_kl_noise_same_seed_tracks_rng_state_changes(require_native):
    with _backend("rust"):
        first = im.estimator(DATA, measure="h", approach="kl", k=3, noise_level=0.05)
        first.rng = default_rng(42)
        value_first = first.global_val()
        first.res_global = None
        first.rng = default_rng(43)
        value_changed = first.global_val()
    assert value_first != value_changed


def test_native_kl_legacy_randomstate_noise_advances_and_reproduces(require_native):
    def estimate(seed):
        with _backend("rust"):
            estimator = im.estimator(
                DATA, measure="h", approach="kl", k=3, noise_level=0.05
            )
            estimator.rng = np.random.RandomState(seed)
            return estimator.global_val(), estimator

    first, first_estimator = estimate(42)
    second, _ = estimate(42)
    other, _ = estimate(43)
    assert first_estimator.backend_used == "rust"
    assert first == second
    assert first != other

    with _backend("rust"):
        estimator = im.estimator(
            DATA, measure="h", approach="kl", k=3, noise_level=0.05
        )
        estimator.rng = np.random.RandomState(42)
        first_call = estimator.global_val()
        state_after_first = estimator.rng.get_state()
        estimator.res_global = None
        estimator.res_local = None
        second_call = estimator.global_val()
        state_after_second = estimator.rng.get_state()
    assert first_call != second_call
    assert not (
        state_after_first[2] == state_after_second[2]
        and np.array_equal(state_after_first[1], state_after_second[1])
    )


def test_native_kl_unsupported_rng_soft_fallback_and_rust_error(require_native, caplog):
    class NormalOnlyRng:
        def normal(self, loc, scale, size):
            return np.zeros(size, dtype=float)

    def estimate(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            estimator = im.estimator(
                DATA, measure="h", approach="kl", k=3, noise_level=0.05
            )
            estimator.rng = NormalOnlyRng()
            return estimator.global_val(), estimator

    python_value, python_estimator = estimate("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_value, auto_estimator = estimate("auto")
    assert_allclose(auto_value, python_value, rtol=1e-9, atol=1e-10)
    assert auto_estimator.backend_used == "python"
    assert python_estimator.backend_used == "python"
    assert any(
        "does not support this RNG" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support this RNG"
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            DATA, measure="h", approach="kl", k=3, noise_level=0.05
        )
        estimator.rng = NormalOnlyRng()
        estimator.global_val()


@pytest.mark.parametrize("measure", ["entropy", "cross_entropy"])
def test_native_kl_soft_fallback_with_noise_preserves_rng_stream(
    require_native, caplog, measure
):
    data = RNG.normal(size=(6, 33))

    def args_for_measure():
        if measure == "entropy":
            return (data,), "h"
        return (data, data), "cross_entropy"

    def run(backend):
        args, measure_name = args_for_measure()
        with _backend(backend):
            estimator = im.estimator(
                *args,
                measure=measure_name,
                approach="kl",
                k=2,
                noise_level=0.05,
            )
            estimator.rng = default_rng(2026)
            value = estimator.global_val()
            return value, estimator.rng.bit_generator.state, estimator

    python_value, python_state, _ = run("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_value, auto_state, auto_estimator = run("auto")
    assert_allclose(auto_value, python_value, rtol=1e-9, atol=1e-10)
    assert auto_state == python_state
    assert auto_estimator.backend_used == "python"
    assert any(
        "at most 32 dimensions" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )


def test_native_kl_lazy_locals_after_inplace_mutation_is_documented_limitation(
    require_native,
):
    original = DATA.copy()
    mutated_values = DATA * 3.0 + 10.0
    expected_original_global, expected_original_local = _python_entropy(
        original, k=3, local=True
    )
    expected_mutated_global, expected_mutated_local = _python_entropy(
        mutated_values, k=3, local=True
    )

    with _backend("rust"):
        native_data = original.copy()
        estimator = im.estimator(
            native_data, measure="h", approach="kl", k=3, noise_level=0
        )
        native_global = estimator.global_val()
        native_data[:] = mutated_values
        native_local = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert native_global == pytest.approx(expected_original_global)
    assert_allclose(native_local, expected_mutated_local, rtol=1e-9, atol=1e-10)
    assert native_global != pytest.approx(expected_mutated_global)

    with _backend("python"):
        python_data = original.copy()
        python_estimator = im.estimator(
            python_data, measure="h", approach="kl", k=3, noise_level=0
        )
        python_global = python_estimator.global_val()
        python_data[:] = mutated_values
        python_cached_local = python_estimator.local_vals()
    assert python_global == pytest.approx(expected_original_global)
    assert_allclose(python_cached_local, expected_original_local, rtol=1e-9, atol=1e-10)


# --- Validation, policy, errors and fallback ------------------------------


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"k": 0}, "The number of nearest neighbors"),
        ({"k": 0.5}, "The number of nearest neighbors"),
        ({"k": -1}, "The number of nearest neighbors"),
        ({"k": 1.0}, "The number of nearest neighbors"),
        ({"k": True}, "The number of nearest neighbors"),
        ({"ksg_id": 3}, "ksg_id must be 1 or 2"),
        ({"ksg_id": "1"}, "ksg_id must be 1 or 2"),
        ({"minkowski_p": 0.999}, "Minkowski power parameter must be positive"),
        ({"minkowski_p": 0}, "Minkowski power parameter must be positive"),
        ({"minkowski_p": -inf}, "Minkowski power parameter must be positive"),
        ({"minkowski_p": nan}, "Minkowski power parameter must be positive"),
        ({"noise_level": -1}, "The noise level must be non-negative"),
        ({"noise_level": -1e-4}, "The noise level must be non-negative"),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kl_invalid_constructor_parameters(kwargs, match, backend):
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match=match),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        KozachenkoLeonenkoEntropyEstimator(DATA, **kwargs)
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match=match),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        KozachenkoLeonenkoEntropyEstimator(P_CROSS, Q_CROSS, **kwargs)


BASE_CASES = (
    (
        "entropy",
        lambda base: im.entropy(DATA, approach="kl", k=2, noise_level=0, base=base),
    ),
    (
        "cross_entropy",
        lambda base: im.cross_entropy(
            P_CROSS, Q_CROSS, approach="kl", k=2, noise_level=0, base=base
        ),
    ),
)


@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
@pytest.mark.parametrize("label,call", BASE_CASES, ids=[case[0] for case in BASE_CASES])
def test_native_kl_invalid_base_policy(require_native, base, label, call):
    python_outcome = _outcome("python", lambda: call(base))
    auto_outcome = _outcome("auto", lambda: call(base))
    _assert_outcome_matches(auto_outcome, python_outcome)
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        call(base)


PYTHON_EDGE_CASES = (
    ("entropy-empty", lambda: im.entropy([], approach="kl", k=1, noise_level=0)),
    (
        "entropy-empty-2d",
        lambda: im.entropy(
            zeros((0, 2), dtype=float64), approach="kl", k=1, noise_level=0
        ),
    ),
    ("entropy-n1", lambda: im.entropy([1.0], approach="kl", k=1, noise_level=0)),
    (
        "entropy-n2-k2",
        lambda: im.entropy([1.0, 2.0], approach="kl", k=2, noise_level=0),
    ),
    (
        "cross-empty-p",
        lambda: im.cross_entropy([], Q_CROSS, approach="kl", k=1, noise_level=0),
    ),
    (
        "cross-empty-q",
        lambda: im.cross_entropy(P_CROSS, [], approach="kl", k=1, noise_level=0),
    ),
    (
        "cross-empty-both",
        lambda: im.cross_entropy([], [], approach="kl", k=1, noise_level=0),
    ),
    (
        "cross-k-gt-m",
        lambda: im.cross_entropy(
            P_CROSS[:2], Q_CROSS[:2], approach="kl", k=4, noise_level=0
        ),
    ),
    (
        "entropy-zero-column",
        lambda: im.entropy(
            zeros((3, 0), dtype=float64), approach="kl", k=1, noise_level=0
        ),
    ),
    (
        "cross-zero-column",
        lambda: im.cross_entropy(
            zeros((3, 0), dtype=float64),
            zeros((4, 0), dtype=float64),
            approach="kl",
            k=1,
            noise_level=0,
        ),
    ),
    (
        "cross-p-zero-column-mismatch",
        lambda: im.cross_entropy(
            zeros((3, 0), dtype=float64),
            ones((4, 1), dtype=float64),
            approach="kl",
            k=1,
            noise_level=0,
        ),
    ),
    (
        "cross-q-zero-column-mismatch",
        lambda: im.cross_entropy(
            ones((3, 1), dtype=float64),
            zeros((4, 0), dtype=float64),
            approach="kl",
            k=1,
            noise_level=0,
        ),
    ),
    (
        "entropy-0d",
        lambda: im.entropy(array(1.0), approach="kl", k=1, noise_level=0),
    ),
    (
        "cross-q-0d",
        lambda: im.cross_entropy(
            P_CROSS, array(1.0), approach="kl", k=1, noise_level=0
        ),
    ),
    (
        "entropy-joint-empty-tuple",
        lambda: im.entropy((), approach="kl", k=1, noise_level=0),
    ),
)


@pytest.mark.parametrize(
    "label,call", PYTHON_EDGE_CASES, ids=[x[0] for x in PYTHON_EDGE_CASES]
)
def test_native_kl_python_numeric_edges_soft_fallback(
    require_native, native_spy, caplog, label, call
):
    python_value, python_error = _outcome("python", call)
    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"):
        auto_value, auto_error = _outcome("auto", call)
    assert native_spy.count_suffix("_global") == 0
    assert any(
        "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    if python_error is not None:
        assert auto_error == python_error
        assert auto_value is None
    else:
        assert auto_error is None
        assert_allclose(auto_value, python_value, equal_nan=True)
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        call()


@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_kl_cross_dimension_mismatch_matches_python_message(
    require_native, backend
):
    p = array([[0.0, 1.0], [1.0, 2.0]], dtype=float64)
    q = array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], dtype=float64)
    message = r"x must consist of vectors of length 3 but has shape \(2, 2\)"
    with _backend(backend), pytest.raises(ValueError, match=message):
        im.estimator(
            p,
            q,
            measure="cross_entropy",
            approach="kl",
            k=1,
            noise_level=0,
        ).global_val()


NONFINITE_CASES = (
    ("entropy", "global", "data must be finite"),
    ("entropy", "local", "data must be finite"),
    ("joint", "global", "data must be finite"),
    ("cross-p", "global", "'x' must be finite"),
    ("cross-q", "global", "data must be finite"),
)


@pytest.mark.parametrize(
    "location,call_kind,message",
    NONFINITE_CASES,
    ids=[f"{case[0]}-{case[1]}" for case in NONFINITE_CASES],
)
@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kl_nonfinite_values_rejected_without_fallback(
    require_native, native_spy, location, call_kind, message, bad_value, backend
):
    data_bad = array(DATA, dtype=float64)
    data_bad[3] = bad_value
    other_bad = array(OTHER, dtype=float64)
    other_bad[2] = bad_value
    p_bad = array(P_CROSS, dtype=float64)
    p_bad[1] = bad_value
    q_bad = array(Q_CROSS, dtype=float64)
    q_bad[4] = bad_value
    cases = {
        "entropy": ((data_bad,), "h"),
        "joint": ((DATA, other_bad), "h"),
        "cross-p": ((p_bad, Q_CROSS), "cross_entropy"),
        "cross-q": ((P_CROSS, q_bad), "cross_entropy"),
    }
    args, measure = cases[location]
    native_spy.reset()
    with _backend(backend):
        estimator = im.estimator(
            *args,
            measure=measure,
            approach="kl",
            k=2,
            noise_level=0,
        )
        with pytest.raises(ValueError, match=message):
            if call_kind == "local":
                estimator.local_vals()
            else:
                estimator.global_val()
        assert estimator.backend_used is None
    assert native_spy.count_suffix("_global") + native_spy.count_suffix("_local") >= 1


@pytest.mark.parametrize(
    "p,q,expected_match",
    [
        (
            array([1.0, nan, 2.0]),
            array([1.0, nan, 2.0]),
            "data must be finite",
        ),
        (array([1.0, inf, 2.0]), array([1.0, 2.0, 3.0]), "'x' must be finite"),
        (array([1.0, 2.0, 3.0]), array([1.0, -inf, 3.0]), "data must be finite"),
        (
            array([1.0, 2.0, 3.0]),
            array([[1.0, nan], [2.0, 2.0], [3.0, 3.0]]),
            "data must be finite",
        ),
        (
            array([[1.0, nan], [2.0, 2.0]]),
            array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            r"x must consist of vectors of length 3 but has shape \(2, 2\)",
        ),
    ],
    ids=[
        "both",
        "query",
        "reference",
        "q-before-dimension",
        "dimension-before-p-finite",
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kl_cross_nonfinite_error_precedence(
    require_native, p, q, expected_match, backend
):
    with _backend(backend):
        estimator = im.estimator(
            p, q, measure="cross_entropy", approach="kl", k=1, noise_level=0
        )
        with pytest.raises(ValueError, match=expected_match):
            estimator.global_val()
        assert estimator.backend_used is None


@pytest.mark.parametrize(
    "bad_data",
    [
        NON_CONTIGUOUS_2D,
        zeros((2, 2, 2), dtype=float64),
        array([1.0, 2.0, 1.0], dtype=FOREIGN_FLOAT64),
        array([1, 2, 1, 2], dtype=FOREIGN_INT32),
    ],
    ids=["column-sliced", "3d", "foreign-f64", "foreign-i32"],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kl_hard_layout_errors(require_native, native_spy, bad_data, backend):
    native_spy.reset()
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            bad_data, measure="h", approach="kl", k=1, noise_level=0
        ).global_val()
    assert native_spy.calls == []


@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b", "a"], dtype="<U1"),
        array(["a", "b", "a"], dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j], dtype=complex128),
    ],
    ids=["unicode", "object", "complex"],
)
def test_native_kl_non_numeric_dtype_soft_fallback(require_native, caplog, bad_value):
    python_value, python_error = _outcome(
        "python",
        lambda: im.entropy(bad_value, approach="kl", k=1, noise_level=0),
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_value, auto_error = _outcome(
            "auto",
            lambda: im.entropy(bad_value, approach="kl", k=1, noise_level=0),
        )
    if python_error is not None:
        assert auto_error == python_error
    else:
        assert auto_error is None
        assert_allclose(auto_value, python_value, equal_nan=True)
    assert any(
        "does not support dtype" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.entropy(bad_value, approach="kl", k=1, noise_level=0)


DIMENSION_ABOVE_32_CASES = (
    (
        "entropy-2d",
        lambda: im.entropy(
            zeros((4, 33), dtype=float64), approach="kl", k=1, noise_level=0
        ),
    ),
    (
        "entropy-joint",
        lambda: im.entropy(
            (zeros((4, 16), dtype=float64), zeros((4, 17), dtype=float64)),
            approach="kl",
            k=1,
            noise_level=0,
        ),
    ),
    (
        "cross",
        lambda: im.cross_entropy(
            zeros((4, 33), dtype=float64),
            zeros((5, 33), dtype=float64),
            approach="kl",
            k=1,
            noise_level=0,
        ),
    ),
)


@pytest.mark.parametrize(
    "label,call",
    DIMENSION_ABOVE_32_CASES,
    ids=[case[0] for case in DIMENSION_ABOVE_32_CASES],
)
def test_native_kl_dimensions_above_32_soft_fallback(
    require_native, native_spy, caplog, label, call
):
    python_outcome = _outcome("python", call)
    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert native_spy.calls == []
    assert any(
        "at most 32 dimensions" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        call()


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"noise_level": -1}, "noise level must be non-negative"),
        ({"minkowski_p": 0.5}, "Minkowski power parameter must be positive"),
        ({"ksg_id": 3}, "ksg_id must be 1 or 2"),
        ({"k": 0}, "number of nearest neighbors"),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kl_mutated_invalid_parameter_policy(
    require_native, kwargs, match, backend
):
    estimator = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
    for key, value in kwargs.items():
        setattr(estimator, key, value)
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match=match),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator.global_val()


def test_native_kl_cross_mutated_nonfinite_noise_policy(require_native, caplog):
    python_estimator = im.estimator(
        P_CROSS, Q_CROSS, measure="cross_entropy", approach="kl", k=2, noise_level=0
    )
    python_estimator.noise_level = nan
    python_outcome = _outcome("python", python_estimator.global_val)
    auto_estimator = im.estimator(
        P_CROSS, Q_CROSS, measure="cross_entropy", approach="kl", k=2, noise_level=0
    )
    auto_estimator.noise_level = nan
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome("auto", auto_estimator.global_val)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert any(
        "non-finite noise_level" in record.getMessage() for record in caplog.records
    )
    rust_estimator = im.estimator(
        P_CROSS, Q_CROSS, measure="cross_entropy", approach="kl", k=2, noise_level=0
    )
    rust_estimator.noise_level = nan
    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite noise_level"),
    ):
        rust_estimator.global_val()


# --- Snapshot safety, reassignment and input immutability ------------------


def test_native_kl_input_immutability(require_native):
    data = array(DATA, dtype=float64)
    other = array(OTHER, dtype=float64)
    p = array(P_CROSS, dtype=float64)
    q = array(Q_CROSS, dtype=float64)
    data_before = data.copy()
    other_before = other.copy()
    p_before = p.copy()
    q_before = q.copy()
    with _backend("rust"):
        joint = im.estimator(
            (data, other), measure="h", approach="kl", k=2, noise_level=0
        )
        joint.global_val()
        joint.local_vals()
        cross = im.estimator(
            p, q, measure="cross_entropy", approach="kl", k=2, noise_level=0
        )
        cross.global_val()
    assert np.array_equal(data, data_before)
    assert np.array_equal(other, other_before)
    assert np.array_equal(p, p_before)
    assert np.array_equal(q, q_before)


def test_native_kl_strided_snapshot_reassignment_and_storage_updates(require_native):
    rng = default_rng(77)
    storage = array([99.0] * 32, dtype=float64)
    storage[::2] = rng.normal(size=16)
    raw = storage[::2]
    new = rng.normal(size=(16, 1))
    estimator = im.estimator(raw, measure="h", approach="kl", k=2, noise_level=0)
    estimator.data = (new,)
    expected = _python_entropy(new, k=2)
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage[::2] = rng.normal(size=16)
    assert _python_entropy(raw, k=2) != pytest.approx(expected)
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    snapshot_estimator = im.estimator(
        raw, measure="h", approach="kl", k=2, noise_level=0
    )
    snapshot_estimator.data = (snapshot_estimator.data[0][:],)
    updated_expected = _python_entropy(raw, k=2)
    with _backend("rust"):
        assert snapshot_estimator.global_val() == pytest.approx(updated_expected)
    assert snapshot_estimator.backend_used == "rust"

    storage[::2] = rng.normal(size=16)
    updated_expected = _python_entropy(raw, k=2)
    snapshot_estimator.res_global = None
    snapshot_estimator.res_local = None
    with _backend("rust"):
        snapshot_estimator.calculate()
        assert snapshot_estimator.global_val() == pytest.approx(updated_expected)
    assert snapshot_estimator.backend_used == "rust"


@pytest.mark.parametrize("mode", ["swap", "duplicate"])
def test_native_kl_cross_snapshot_reorder_and_duplicate(require_native, mode):
    rng = default_rng(88)
    storage_p = array([99.0] * 32, dtype=float64)
    storage_p[::2] = rng.normal(size=16)
    storage_q = array([88.0] * 32, dtype=float64)
    storage_q[::2] = rng.normal(size=16)
    raw_p = storage_p[::2]
    raw_q = storage_q[::2]
    estimator = im.estimator(
        raw_p, raw_q, measure="cross_entropy", approach="kl", k=2, noise_level=0
    )
    if mode == "swap":
        estimator.data = (estimator.data[1], estimator.data[0])
        expected = _python_cross(raw_q, raw_p, k=2)
    else:
        estimator.data = (estimator.data[0], estimator.data[0])
        expected = _python_cross(raw_p, raw_p, k=2)
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_p[::2] = rng.normal(size=16)
    storage_q[::2] = rng.normal(size=16)
    updated = (
        _python_cross(raw_q, raw_p, k=2)
        if mode == "swap"
        else _python_cross(raw_p, raw_p, k=2)
    )
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("mode", ["reorder", "duplicate", "arity-change"])
def test_native_kl_joint_snapshot_reorder_duplicate_and_arity(require_native, mode):
    rng = default_rng(99)
    storage_first = array([99.0] * 32, dtype=float64)
    storage_first[::2] = rng.normal(size=16)
    storage_second = array([88.0] * 32, dtype=float64)
    storage_second[::2] = rng.normal(size=16)
    raw_first = storage_first[::2]
    raw_second = storage_second[::2]
    estimator = im.estimator(
        (raw_first, raw_second), measure="h", approach="kl", k=2, noise_level=0
    )
    if mode == "reorder":
        estimator.data = ((estimator.data[0][1], estimator.data[0][0]),)
        expected = _python_entropy((raw_second, raw_first), k=2)
    elif mode == "duplicate":
        estimator.data = ((estimator.data[0][0], estimator.data[0][0]),)
        expected = _python_entropy((raw_first, raw_first), k=2)
    else:
        estimator.data = (estimator.data[0][0], estimator.data[0][1])
        expected = _python_cross(raw_first, raw_second, k=2)
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_first[::2] = rng.normal(size=16)
    storage_second[::2] = rng.normal(size=16)
    if mode == "reorder":
        updated = _python_entropy((raw_second, raw_first), k=2)
    elif mode == "duplicate":
        updated = _python_entropy((raw_first, raw_first), k=2)
    else:
        updated = _python_cross(raw_first, raw_second, k=2)
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


def test_native_kl_new_array_with_equal_values_is_not_snapshot_mapped(require_native):
    rng = default_rng(111)
    storage = array([99.0] * 32, dtype=float64)
    storage[::2] = rng.normal(size=16)
    raw = storage[::2]
    new_2d = raw.copy()[:, None]
    estimator = im.estimator(raw, measure="h", approach="kl", k=2, noise_level=0)
    estimator.data = (new_2d,)
    expected = _python_entropy(new_2d, k=2)
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage[::2] = rng.normal(size=16)
    assert _python_entropy(raw, k=2) != pytest.approx(expected)
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "assign",
    [
        lambda estimator: setattr(
            estimator,
            "data",
            (
                array([[0.1], [0.5], [0.2], [0.7]], dtype=float64),
                array([[0.2], [0.6], [0.1], [0.8]], dtype=float64),
                array([[0.3], [0.4], [0.5], [0.6]], dtype=float64),
            ),
        ),
        lambda estimator: setattr(estimator, "data", ((),)),
        lambda estimator: setattr(
            estimator, "data", ([array([[0.1], [0.5], [0.2], [0.7]])],)
        ),
        lambda estimator: setattr(
            estimator,
            "data",
            (
                (
                    array([[0.1], [0.5], [0.2], [0.7]]),
                    array([0.2, 0.6, 0.1]),
                ),
            ),
        ),
        lambda estimator: setattr(
            estimator,
            "data",
            (
                (
                    array([[0.1], [0.5], [0.2], [0.7]]),
                    [0.2, 0.6, 0.1, 0.8],
                ),
            ),
        ),
    ],
    ids=[
        "three-variables",
        "empty-tuple-joint",
        "non-tuple-variable",
        "joint-1d-component",
        "joint-list-component",
    ],
)
def test_native_kl_context_invalid_assignments_fall_back(require_native, assign):
    def outcome(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    DATA, measure="h", approach="kl", k=2, noise_level=0
                )
                assign(estimator)
                return estimator, estimator.global_val(), None
            except Exception as error:  # noqa: BLE001 - preserving reference outcome
                return estimator, None, (type(error), str(error))

    python_estimator, python_value, python_error = outcome("python")
    auto_estimator, auto_value, auto_error = outcome("auto")
    if python_error is not None:
        assert auto_error == python_error
    else:
        assert auto_error is None
        assert auto_estimator.backend_used == "python"
        assert auto_value == pytest.approx(python_value)
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
        assign(estimator)
        estimator.global_val()
    assert python_estimator is not None


def test_native_kl_deleted_data_fallback_and_restore(require_native):
    def outcome(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    DATA, measure="h", approach="kl", k=2, noise_level=0
                )
                del estimator.data
                return estimator, estimator.global_val(), None
            except Exception as error:  # noqa: BLE001 - preserving reference outcome
                return estimator, None, (type(error), str(error))

    python_outcome = outcome("python")
    auto_outcome = outcome("auto")
    assert python_outcome[2] == auto_outcome[2]
    assert python_outcome[2][0] is AttributeError
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
        del estimator.data
        estimator.global_val()

    restored = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
    saved = restored.data
    del restored.data
    restored.data = saved
    expected = _python_entropy(DATA, k=2)
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


# --- Missing extension, fake native protocol and runtime failures ---------


def test_native_kl_missing_extension_falls_back_or_raises(monkeypatch):
    monkeypatch.setattr(common, "load_native", lambda: None)
    expected = _python_entropy(DATA, k=2)
    with _backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(BackendUnavailableError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0).global_val()


def test_fake_native_kl_protocol_flow(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, expected_local = _python_entropy(
        (DATA, OTHER), k=2, base=2, local=True
    )
    with _backend("rust"):
        estimator = im.estimator(
            (DATA, OTHER),
            measure="h",
            approach="kl",
            k=2,
            base=2,
            noise_level=0,
        )
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.backend_used == "rust"
        local_values = estimator.local_vals()
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert native.kl_global_calls == 1
    assert native.kl_local_calls == 1

    native.reset_calls()
    expected_cross = _python_cross(P_CROSS, Q_CROSS, k=2, base=2)
    with _backend("rust"):
        cross = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach="kl",
            k=2,
            base=2,
            noise_level=0,
        )
        assert cross.global_val() == pytest.approx(expected_cross)
    assert cross.backend_used == "rust"
    assert native.kl_cross_global_calls == 1


def test_native_kl_missing_local_capability_falls_back_or_raises(
    monkeypatch, require_native
):
    class GlobalOnlyNative(FakeLazyNative):
        CAPABILITIES = tuple(
            capability
            for capability in FakeLazyNative.CAPABILITIES
            if capability != "entropy.kl.local"
        )

    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, expected_local = _python_entropy(DATA, k=2, local=True)
    with _backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
        local_values = estimator.local_vals()
    assert estimator.backend_used == "python"
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    with _backend("auto"):
        estimator = im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0)
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.backend_used == "rust"
        with pytest.raises(UnsupportedOperation, match="from the Rust backend"):
            estimator.local_vals()
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(DATA, measure="h", approach="kl", k=2, noise_level=0).local_vals()


@pytest.mark.parametrize("measure", ["entropy", "cross_entropy"])
def test_native_kl_runtime_errors_not_retried_under_auto(monkeypatch, measure):
    class BrokenNative(FakeLazyNative):
        @staticmethod
        def kl_entropy_global(*args, **kwargs):
            raise RuntimeError("kl native failure")

        @staticmethod
        def kl_cross_entropy_global(*args, **kwargs):
            raise RuntimeError("kl native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with _backend("auto"):
        if measure == "entropy":
            estimator = im.estimator(
                DATA, measure="h", approach="kl", k=2, noise_level=0
            )
        else:
            estimator = im.estimator(
                P_CROSS,
                Q_CROSS,
                measure="cross_entropy",
                approach="kl",
                k=2,
                noise_level=0,
            )
        with pytest.raises(RuntimeError, match="kl native failure"):
            estimator.global_val()
        assert estimator.backend_used is None
