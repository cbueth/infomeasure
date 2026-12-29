"""Real-extension and protocol tests for native KSG MI/CMI operations."""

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
from numpy.random import default_rng, RandomState
from numpy.testing import assert_allclose, assert_array_equal

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import expfam_ksg as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import NOT_APPLICABLE
from infomeasure.estimators.mutual_information import (
    kraskov_stoegbauer_grassberger as ksg_estimator_module,
)
from infomeasure.estimators.mutual_information.kraskov_stoegbauer_grassberger import (
    KSGCMIEstimator,
    KSGMIEstimator,
)
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

RNG = np.random.default_rng(20261230)
DATA = RNG.normal(size=24)
OTHER = 0.6 * DATA + RNG.normal(scale=0.7, size=24)
THIRD = -0.4 * DATA + RNG.normal(scale=0.8, size=24)
FOURTH = 0.25 * DATA - 0.3 * OTHER + RNG.normal(scale=0.5, size=24)
MATRIX_X = RNG.normal(size=(24, 2))
MATRIX_Y = 0.5 * MATRIX_X + RNG.normal(scale=0.7, size=(24, 2))
MATRIX_Z = RNG.normal(size=(24, 3))
NON_CONTIGUOUS_2D = RNG.normal(size=(24, 4))[:, ::2]
FOREIGN_FLOAT64 = np.dtype(">f8" if sys.byteorder == "little" else "<f8")
FOREIGN_INT32 = np.dtype(">i4" if sys.byteorder == "little" else "<i4")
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
MI_CASES = (
    ("two-1d", (DATA, OTHER)),
    ("three-1d", (DATA, OTHER, THIRD)),
    ("four-1d", (DATA, OTHER, THIRD, FOURTH)),
    ("two-2d", (MATRIX_X, MATRIX_Y)),
    ("mixed", (DATA, MATRIX_Y)),
    ("three-mixed", (MATRIX_X, OTHER, THIRD)),
)
CMI_CASES = (
    ("two-1d", (DATA, OTHER), THIRD),
    ("two-2d", (MATRIX_X, MATRIX_Y), MATRIX_Z),
    ("mixed", (DATA, MATRIX_Y), THIRD),
    ("2d-cond", (DATA, OTHER), MATRIX_Z),
)
PREPARERS = {
    "mi": adapter._prepare_ksg_mi,
    "cmi": adapter._prepare_ksg_cmi,
}


@contextmanager
def _backend(name):
    with warnings.catch_warnings(), im.backend(name):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _variables_wire(values):
    return tuple(_wire(value) for value in values)


def _estimate(
    measure,
    data,
    *,
    cond=None,
    base="e",
    local=False,
    backend="rust",
    **kwargs,
):
    kwargs.setdefault("noise_level", 0)
    extra = {"cond": cond} if measure == "cmi" else {}
    with _backend(backend):
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="ksg",
            base=base,
            **extra,
            **kwargs,
        )
        if local:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return global_value, local_values, estimator
        return estimator.global_val(), estimator


def _python_estimate(measure, data, **kwargs):
    return _estimate(measure, data, backend="python", **kwargs)


def _native_estimate(measure, data, **kwargs):
    return _estimate(measure, data, backend="rust", **kwargs)


def _outcome(backend, func):
    with _backend(backend):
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

    def count_suffix(self, suffix):
        return sum(1 for name in self.calls if name.endswith(suffix))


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


def _adapter_estimator(role, **overrides):
    attrs = dict(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        rng=default_rng(42),
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA, OTHER),
        _native_cond_input=lambda: THIRD,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _measure_kwargs(measure, cond):
    return {"cond": cond} if measure == "cmi" else {}


def _cond_or_none(measure, cond):
    return cond if measure == "cmi" else None


def _estimator_cls(measure):
    return KSGMIEstimator if measure == "mi" else KSGCMIEstimator


def _make_estimator(measure, data, cond, **kwargs):
    return _estimator_cls(measure)(*data, **_measure_kwargs(measure, cond), **kwargs)


def _copy_optional_cond(cond):
    return cond.copy() if cond is not None else None


def _fake_native_args(fake_native, measure):
    return fake_native.ksg_mi_args if measure == "mi" else fake_native.ksg_cmi_args


def _noise_call_metadata(measure):
    return f"ksg_{measure}", (3 if measure == "mi" else 4)


def _direct_ksg_call(native, measure, seed, *, local=False):
    groups = _variables_wire((DATA, OTHER))
    cond_wire = _wire(THIRD)
    if measure == "mi":
        if local:
            output = full(len(DATA), 0.0, dtype=float64)
            value = native.ksg_mi_local(
                groups,
                3,
                1,
                0.05,
                2.0,
                seed,
                int(output.ctypes.data),
                1.0,
            )
            return value, output
        return native.ksg_mi_global(groups, 3, 1, 0.05, 2.0, seed)
    if local:
        output = full(len(DATA), 0.0, dtype=float64)
        value = native.ksg_cmi_local(
            groups,
            cond_wire,
            3,
            1,
            0.05,
            2.0,
            seed,
            int(output.ctypes.data),
            1.0,
        )
        return value, output
    return native.ksg_cmi_global(groups, cond_wire, 3, 1, 0.05, 2.0, seed)


def _apply_snapshot_mode(estimator, mode, new_third, raw_first, raw_second):
    if mode == "reorder":
        estimator.data = (estimator.data[1], estimator.data[0])
        return (raw_second, raw_first)
    if mode == "duplicate":
        estimator.data = (
            estimator.data[0],
            estimator.data[0],
            estimator.data[1],
        )
        return (raw_first, raw_first, raw_second)
    estimator.data = (estimator.data[0], estimator.data[1], new_third)
    return (raw_first, raw_second, new_third)


def _assert_raw_data_branches(estimator):
    del estimator.data
    assert estimator._native_raw_inputs() is None
    estimator.data = None
    assert estimator._native_raw_inputs() is None
    estimator.data = DATA.copy()
    assert estimator._native_raw_inputs() is None
    estimator.data = (DATA[:, None],)
    assert estimator._native_raw_inputs() is None
    estimator.data = ([array([[0.1], [0.2]])], OTHER[:, None])
    assert estimator._native_raw_inputs() is None
    estimator.data = (DATA[:6], OTHER[:6])
    assert estimator._native_raw_inputs() is None
    new_2d = DATA[:6].copy()[:, None]
    estimator.data = (new_2d, OTHER[:6].copy()[:, None])
    mapped = estimator._native_raw_inputs()
    assert mapped is not None
    assert mapped[0] is new_2d
    estimator.data = ((new_2d,), OTHER[:6].copy()[:, None])
    assert estimator._native_raw_inputs() is None


def _dtype_payload(measure, dtype):
    values = [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0] * 2
    data = (array(values, dtype=dtype), array(values[::-1], dtype=dtype))
    cond = array(values[2:] + values[:2], dtype=dtype) if measure == "cmi" else None
    return data, cond


def _nonfinite_payload(measure, location, bad_value):
    values = [array(DATA, dtype=float64), array(OTHER, dtype=float64)]
    cond_value = array(THIRD, dtype=float64) if measure == "cmi" else None
    if location == "data-0":
        values[0][2] = bad_value
    elif location == "data-1":
        values[1][3] = bad_value
    else:
        cond_value[4] = bad_value
    return values, cond_value, _measure_kwargs(measure, cond_value)


def _request_estimator(estimator, call_kind):
    if call_kind == "local":
        return estimator.local_vals()
    return estimator.global_val()


def _non_numeric_payload(measure, bad_value):
    data = (bad_value, OTHER) if measure == "mi" else (DATA, OTHER)
    return data, _measure_kwargs(measure, bad_value)


def _base_call(measure, data, cond, base):
    extra = _measure_kwargs(measure, cond)
    return lambda: im.estimator(
        *data,
        measure=measure,
        approach="ksg",
        base=base,
        k=2,
        noise_level=0,
        **extra,
    ).global_val()


def _missing_capability_native(measure, scope):
    capability = f"{measure}.ksg.{scope}"

    class MissingCapabilityNative(FakeLazyNative):
        CAPABILITIES = tuple(
            item for item in FakeLazyNative.CAPABILITIES if item != capability
        )

    return MissingCapabilityNative()


def _assert_cond_attribute(estimator, measure, cond):
    assert estimator.cond is cond
    if measure == "cmi":
        assert estimator.cond.shape == (len(THIRD), 1)


def _assert_cond_unchanged(cond_value, cond_before):
    if cond_value is not None:
        assert_array_equal(cond_value, cond_before)


def _run_seeded_noise_estimate(measure, data, cond, seed, local_first):
    estimator_cls = _estimator_cls(measure)
    kwargs = _measure_kwargs(measure, cond)
    with _backend("rust"):
        estimator = estimator_cls(*data, k=3, noise_level=0.05, **kwargs)
        estimator.rng = default_rng(seed)
        if local_first:
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
        else:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
    return global_value, local_values, estimator


def _float_payload(measure, data, cond):
    values = [array(value, dtype=float64) for value in data]
    cond_value = array(cond, dtype=float64) if cond is not None else None
    return values, cond_value


# --- Adapter validation and preparation -----------------------------------


def test_adapter_helper_validation_preparation_and_worker_mapping():
    estimator = _adapter_estimator(
        "mi",
        k=3,
        ksg_id=2,
        _requested_workers=1,
        force_cpu=True,
    )
    assert adapter._validate_ksg_mi(estimator) is None
    assert adapter._validate_ksg_cmi(estimator) is None
    assert adapter._validate_ksg_mi(SimpleNamespace(base=0)) is not None
    assert adapter._validate_ksg_cmi(SimpleNamespace(base=1)) is not None
    assert adapter._parse_k(estimator) == 3
    assert adapter._parse_ksg_id(estimator) == 2
    minkowski_value, minkowski_rejection = adapter._parse_minkowski_p(estimator, "KSG")
    assert minkowski_value == inf
    assert minkowski_rejection is None
    assert adapter._parse_noise_level(estimator, "KSG") == (0.0, None)
    assert adapter._force_cpu(estimator) is True
    assert adapter._force_cpu(SimpleNamespace()) is False

    prepared = adapter._prepare_ksg_mi(estimator)
    assert isinstance(prepared, adapter._PreparedKsgMI)
    assert prepared.rows == len(DATA)
    assert prepared.k == 3
    assert prepared.ksg_id == 2
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None
    assert prepared.minkowski_p == inf
    assert prepared.workers == 1
    assert prepared.force_cpu is True
    assert prepared.series_wire == _variables_wire((DATA, OTHER))

    prepared_cmi = adapter._prepare_ksg_cmi(estimator)
    assert isinstance(prepared_cmi, adapter._PreparedKsgCMI)
    assert prepared_cmi.rows == len(DATA)
    assert prepared_cmi.data_wire == _variables_wire((DATA, OTHER))
    assert prepared_cmi.cond_wire == _wire(THIRD)
    assert prepared_cmi.force_cpu is True

    missing = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        _native_raw_inputs=lambda: None,
        _native_cond_input=lambda: None,
    )
    assert adapter._prepare_ksg_mi(missing) is NOT_APPLICABLE
    assert adapter._prepare_ksg_cmi(missing) is NOT_APPLICABLE

    one_var = _adapter_estimator("mi", _native_raw_inputs=lambda: (DATA,))
    assert adapter._prepare_ksg_mi(one_var) is NOT_APPLICABLE
    assert adapter._prepare_ksg_cmi(one_var) is NOT_APPLICABLE

    no_cond = _adapter_estimator("cmi", _native_cond_input=lambda: None)
    assert adapter._prepare_ksg_cmi(no_cond) is NOT_APPLICABLE

    raw_fallback = SimpleNamespace(data=(DATA, OTHER), cond=THIRD)
    assert adapter._raw_data(raw_fallback) is raw_fallback.data
    assert adapter._raw_cond(raw_fallback) is raw_fallback.cond

    assert adapter._worker_request(SimpleNamespace(_requested_workers=2)) == 2
    assert adapter._worker_request(SimpleNamespace(_requested_workers=-1)) is None
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        adapter._worker_request(SimpleNamespace(_requested_workers=0))
    for bad in [-2, True, 1.5, "2"]:
        with pytest.raises(ValueError, match="positive integer|Invalid number"):
            adapter._worker_request(SimpleNamespace(_requested_workers=bad))


@pytest.mark.parametrize("role", ["mi", "cmi"])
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
        ("ksg_id", 0, "ksg_id must be 1 or 2"),
        ("minkowski_p", 0.999, "Minkowski power parameter must be positive"),
        ("minkowski_p", 0, "Minkowski power parameter must be positive"),
        ("minkowski_p", -inf, "Minkowski power parameter must be positive"),
        ("minkowski_p", nan, "Minkowski power parameter must be positive"),
        ("noise_level", -1, "noise level must be non-negative"),
        ("noise_level", -1e-4, "noise level must be non-negative"),
        ("noise_level", -inf, "noise level must be non-negative"),
    ],
)
def test_adapter_invalid_parameter_errors(role, attribute, value, match):
    estimator = _adapter_estimator(role, **{attribute: value})
    with pytest.raises(ValueError, match=match):
        PREPARERS[role](estimator)


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("noise_level", [nan, inf])
def test_adapter_nonfinite_noise_is_soft_rejection(role, noise_level):
    estimator = _adapter_estimator(role, noise_level=noise_level)
    issue = PREPARERS[role](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "non-finite noise_level" in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("role", ["mi", "cmi"])
def test_adapter_overflow_and_nonfinite_parameter_rejections(role):
    huge = 10**400
    estimator = _adapter_estimator(role, minkowski_p=huge)
    value, rejection = adapter._parse_minkowski_p(estimator, "KSG")
    assert value is None
    assert isinstance(rejection, DescriptorRejection)
    assert "cannot represent this minkowski_p in f64" in rejection.reason
    assert "using the Python backend instead" in rejection.warning

    level, rejection = adapter._parse_noise_level(
        _adapter_estimator(role, noise_level=huge), "KSG"
    )
    assert level is None
    assert isinstance(rejection, DescriptorRejection)
    assert "cannot represent this noise_level in f64" in rejection.reason

    metric_issue = PREPARERS[role](
        _adapter_estimator(role, minkowski_p=huge, noise_level=0)
    )
    assert isinstance(metric_issue, DescriptorRejection)
    assert metric_issue.hard is False
    assert "cannot represent this minkowski_p" in metric_issue.reason

    noise_issue = PREPARERS[role](_adapter_estimator(role, noise_level=huge))
    assert isinstance(noise_issue, DescriptorRejection)
    assert noise_issue.hard is False
    assert "cannot represent this noise_level" in noise_issue.reason


@pytest.mark.parametrize("role", ["mi", "cmi"])
def test_adapter_nonfinite_minkowski_stub_rejection(role):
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

    issue = PREPARERS[role](
        _adapter_estimator(role, minkowski_p=NanComparable(), noise_level=0)
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "non-finite minkowski_p" in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("role", ["mi", "cmi"])
def test_adapter_unsupported_rng_rejection_and_zero_noise_skip(role):
    issue = PREPARERS[role](_adapter_estimator(role, noise_level=0.05, rng=object()))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "does not support this RNG" in issue.reason
    assert "using the Python backend instead" in issue.warning

    prepared = PREPARERS[role](_adapter_estimator(role, noise_level=0, rng=object()))
    assert isinstance(prepared, (adapter._PreparedKsgMI, adapter._PreparedKsgCMI))
    assert prepared.noise_seed is None


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"_native_raw_inputs": lambda: (zeros((4, 33)), zeros((4, 1)))},
        {"_native_raw_inputs": lambda: (DATA, OTHER[:5])},
        {"_requested_workers": 1.5},
        {"minkowski_p": 10**400},
        {"noise_level": nan},
    ],
)
def test_adapter_seed_derivation_runs_after_all_non_rng_checks(role, overrides):
    class ExplodingRng:
        @staticmethod
        def integers(*args, **kwargs):
            raise AssertionError("RNG must not be touched before pre-call checks")

        @staticmethod
        def randint(*args, **kwargs):
            raise AssertionError("RNG must not be touched before pre-call checks")

    attrs = dict(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0.05,
        minkowski_p=inf,
        rng=ExplodingRng(),
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA, OTHER),
        _native_cond_input=lambda: THIRD,
    )
    attrs.update(overrides)
    estimator = SimpleNamespace(**attrs)
    issue = PREPARERS[role](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False


def test_adapter_noise_seed_derivation_is_deterministic_and_o1_compatible():
    estimator = _adapter_estimator(role="mi", noise_level=0.05, rng=default_rng(123))
    fresh = _adapter_estimator(role="mi", noise_level=0.05, rng=default_rng(123))
    first = adapter._prepare_ksg_mi(estimator)
    same_seed = adapter._prepare_ksg_mi(fresh)
    second = adapter._prepare_ksg_mi(estimator)
    assert first.noise_seed is not None
    assert first.noise_seed == same_seed.noise_seed
    assert second.noise_seed != first.noise_seed
    other = _adapter_estimator(role="mi", noise_level=0.05, rng=default_rng(124))
    assert adapter._prepare_ksg_mi(other).noise_seed != first.noise_seed
    zero = _adapter_estimator(role="mi", noise_level=0)
    assert adapter._prepare_ksg_mi(zero).noise_seed is None
    negative_zero = _adapter_estimator(role="mi", noise_level=-0.0)
    prepared = adapter._prepare_ksg_mi(negative_zero)
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None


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

    legacy = RandomState(42)
    first_seed = adapter._noise_seed(legacy)
    second_seed = adapter._noise_seed(legacy)
    assert isinstance(first_seed, int)
    assert first_seed != second_seed
    assert adapter._noise_seed(RandomState(42)) == first_seed

    class BadDraws:
        @staticmethod
        def integers(*args, **kwargs):
            raise ValueError("unsupported")

        @staticmethod
        def randint(*args, **kwargs):
            raise TypeError("unsupported")

    assert adapter._noise_seed(BadDraws()) is None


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


@pytest.mark.parametrize(
    "role,overrides,fragment",
    [
        ("mi", {"_native_raw_inputs": lambda: (array([]), array([]))}, "empty"),
        (
            "mi",
            {"_native_raw_inputs": lambda: (zeros((0, 1)), zeros((0, 1)))},
            "empty",
        ),
        ("mi", {"_native_raw_inputs": lambda: (array(1.0), OTHER)}, "0-dimensional"),
        (
            "mi",
            {"_native_raw_inputs": lambda: (zeros((3, 0)), zeros((3, 1)))},
            "zero-column",
        ),
        (
            "mi",
            {
                "_native_raw_inputs": lambda: (
                    zeros((4, 32), dtype=float64),
                    zeros((4, 1), dtype=float64),
                )
            },
            "at most 32 dimensions",
        ),
        (
            "mi",
            {"_native_raw_inputs": lambda: (DATA[:4], OTHER[:4]), "k": 4},
            "self-queries require k < number of samples",
        ),
        (
            "mi",
            {"_native_raw_inputs": lambda: (DATA, OTHER[:5])},
            "same number of rows",
        ),
        (
            "mi",
            {"_native_raw_inputs": lambda: (array(["a", "b"]), OTHER[:2])},
            "does not support dtype",
        ),
        ("mi", {"_requested_workers": 1.5}, "worker request"),
        ("cmi", {"_native_cond_input": lambda: array([])}, "empty"),
        (
            "cmi",
            {"_native_cond_input": lambda: zeros((0, 1))},
            "empty",
        ),
        (
            "cmi",
            {"_native_cond_input": lambda: array(1.0)},
            "0-dimensional",
        ),
        (
            "cmi",
            {"_native_cond_input": lambda: zeros((24, 0))},
            "zero-column",
        ),
        (
            "cmi",
            {
                "_native_raw_inputs": lambda: (
                    zeros((4, 31), dtype=float64),
                    zeros((4, 1), dtype=float64),
                ),
                "_native_cond_input": lambda: zeros((4, 1), dtype=float64),
            },
            "at most 32 dimensions",
        ),
        (
            "cmi",
            {
                "_native_raw_inputs": lambda: (DATA[:4], OTHER[:4]),
                "_native_cond_input": lambda: THIRD[:4],
                "k": 4,
            },
            "self-queries require k < number of samples",
        ),
        (
            "cmi",
            {"_native_cond_input": lambda: THIRD[:23]},
            "same number of rows",
        ),
        (
            "cmi",
            {"_native_cond_input": lambda: array(["a"] * len(DATA))},
            "does not support dtype",
        ),
        ("cmi", {"_requested_workers": 1.5}, "worker request"),
        (
            "cmi",
            {
                "_native_raw_inputs": lambda: (DATA, OTHER, THIRD),
                "_native_cond_input": lambda: FOURTH,
            },
            "exactly two data variables",
        ),
    ],
)
def test_adapter_prepare_soft_policy_rejections(role, overrides, fragment):
    estimator = _adapter_estimator(role, **overrides)
    issue = PREPARERS[role](estimator)
    assert isinstance(issue, DescriptorRejection), (role, fragment, issue)
    assert issue.hard is False
    assert fragment in issue.reason, (role, fragment, issue.reason)
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize(
    "role,raw,cond",
    [
        ("mi", (NON_CONTIGUOUS_2D, MATRIX_Y), THIRD),
        ("mi", (zeros((4, 2, 2), dtype=float64), zeros((4, 2))), THIRD),
        ("mi", (array([1.0, 2.0], dtype=FOREIGN_FLOAT64), OTHER[:2]), THIRD),
        ("mi", (array([1, 2, 1, 2], dtype=FOREIGN_INT32), OTHER[:4]), THIRD),
        ("cmi", (DATA, OTHER), NON_CONTIGUOUS_2D),
        ("cmi", (DATA, OTHER), zeros((len(DATA), 2, 2), dtype=float64)),
        ("cmi", (DATA, OTHER), array([1.0] * len(DATA), dtype=FOREIGN_FLOAT64)),
        ("cmi", (DATA, OTHER), array([1] * len(DATA), dtype=FOREIGN_INT32)),
    ],
    ids=[
        "mi-non-contiguous-2d",
        "mi-3d",
        "mi-foreign-f64",
        "mi-foreign-i32",
        "cmi-non-contiguous-2d",
        "cmi-3d",
        "cmi-foreign-f64",
        "cmi-foreign-i32",
    ],
)
def test_adapter_hard_layout_rejections(role, raw, cond):
    estimator = _adapter_estimator(
        role,
        _native_raw_inputs=lambda: raw,
        _native_cond_input=lambda: cond,
    )
    issue = PREPARERS[role](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True


def test_adapter_prepare_empty_joint_and_tuple_cond_rejections():
    issue = adapter._prepare_ksg_mi(
        _adapter_estimator("mi", _native_raw_inputs=lambda: ((), OTHER))
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False

    issue = adapter._prepare_ksg_cmi(
        _adapter_estimator("cmi", _native_cond_input=lambda: ())
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False


# --- Fake native protocol and snapshot safety -----------------------------


@pytest.mark.parametrize("label,data", MI_CASES)
def test_fake_native_protocol_mi_flow(fake_native, label, data):
    expected_global, expected_local, _ = _python_estimate(
        "mi", data, k=3, ksg_id=2, minkowski_p=2, base=2, local=True
    )
    fake_native.reset_calls()
    global_value, local_values, estimator = _estimate(
        "mi",
        data,
        k=3,
        ksg_id=2,
        minkowski_p=2,
        base=2,
        local=True,
    )
    assert isinstance(estimator, KSGMIEstimator)
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert fake_native.ksg_mi_global_calls == 1
    assert fake_native.ksg_mi_local_calls == 1
    assert fake_native.ksg_mi_args == (3, 2, 0, 2.0, None, None, False)


@pytest.mark.parametrize("label,data,cond", CMI_CASES)
def test_fake_native_protocol_cmi_flow(fake_native, label, data, cond):
    expected_global, expected_local, _ = _python_estimate(
        "cmi",
        data,
        cond=cond,
        k=3,
        ksg_id=1,
        minkowski_p=inf,
        base=2,
        local=True,
    )
    fake_native.reset_calls()
    global_value, local_values, estimator = _estimate(
        "cmi",
        data,
        cond=cond,
        k=3,
        ksg_id=1,
        minkowski_p=inf,
        base=2,
        local=True,
    )
    assert isinstance(estimator, KSGCMIEstimator)
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert fake_native.ksg_cmi_global_calls == 1
    assert fake_native.ksg_cmi_local_calls == 1
    assert fake_native.ksg_cmi_args == (3, 1, 0, inf, None, None, False)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_fake_native_protocol_noise_seed_forwarding(fake_native, measure, data, cond):
    global_zero, _ = _estimate(measure, data, cond=cond, k=3, noise_level=0, seed=7)
    first_global, first_local, _ = _estimate(
        measure,
        data,
        cond=cond,
        k=3,
        noise_level=0.05,
        seed=7,
        local=True,
    )
    second_global, second_local, _ = _estimate(
        measure, data, cond=cond, k=3, noise_level=0.05, seed=7, local=True
    )
    fake_native.reset_calls()
    args_global, local_result, _ = _estimate(
        measure,
        data,
        cond=cond,
        k=3,
        noise_level=0.05,
        seed=8,
        local=True,
    )
    args = _fake_native_args(fake_native, measure)
    assert isinstance(args[4], int)
    assert args[4] != 0
    assert_allclose(first_global, second_global, rtol=0, atol=0)
    assert_allclose(first_local, second_local, rtol=0, atol=0)
    assert first_global != pytest.approx(global_zero)
    assert args_global != first_global
    assert local_result.shape == (len(DATA),)
    assert args_global == pytest.approx(
        float(np.mean(local_result)), rel=1e-12, abs=1e-12
    )


def test_fake_native_protocol_zero_noise_passes_no_seed(fake_native):
    first, _ = _python_estimate("mi", (DATA, OTHER), k=3, noise_level=0)
    value, estimator = _estimate("mi", (DATA, OTHER), k=3, noise_level=0)
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(first)
    assert fake_native.ksg_mi_args[2] == 0.0
    assert fake_native.ksg_mi_args[4] is None


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_worker_and_force_cpu_forwarding(fake_native, measure, data, cond):
    expected = _python_estimate(measure, data, cond=cond, k=2)[0]
    estimator = _make_estimator(measure, data, cond, k=2, noise_level=0)
    estimator._requested_workers = 2
    estimator.force_cpu = True
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    args = _fake_native_args(fake_native, measure)
    assert args[-2] == 2
    assert args[-1] is True

    estimator.res_global = None
    estimator.res_local = None
    fake_native.reset_calls()
    with _backend("rust"):
        local_values = estimator.local_vals()
    assert local_values.shape == (len(DATA),)
    assert fake_native.ksg_mi_local_calls + fake_native.ksg_cmi_local_calls == 1
    args = _fake_native_args(fake_native, measure)
    assert args[-2] == 2
    assert args[-1] is True


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_worker_and_force_cpu_reach_real_native_binding(
    require_native, native_spy, measure, data, cond
):
    expected = _python_estimate(measure, data, cond=cond, k=2)[0]
    estimator = _make_estimator(measure, data, cond, k=2, noise_level=0)
    estimator._requested_workers = 2
    estimator.force_cpu = True
    native_spy.reset()
    with _backend("rust"):
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert global_value == pytest.approx(expected)
    assert local_values.shape == (len(DATA),)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name.startswith(f"ksg_{measure}_")
    ]
    assert len(calls) == 2
    assert all(args[-2] == 2 and args[-1] is True for args in calls)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_snapshot_reassignment_stale_free_with_fake_native(
    fake_native, measure, data, cond
):
    estimator_cls = _estimator_cls(measure)
    kwargs = _measure_kwargs(measure, cond)
    estimator = estimator_cls(*data, k=3, base=2, noise_level=0, **kwargs)
    expected = _python_estimate(measure, data, cond=cond, k=3, base=2)[0]
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    estimator.res_global = None
    estimator.data = (OTHER[:, None], DATA[:, None])
    swapped_data = (OTHER, DATA)
    swapped_cond = _cond_or_none(measure, THIRD)
    swapped_expected = _python_estimate(
        measure, swapped_data, cond=swapped_cond, k=3, base=2
    )[0]
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(swapped_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_snapshot_storage_updates_with_strided_raw_views(
    fake_native, measure, data, cond
):
    storage_x = array([99.0] * 48, dtype=float64)
    storage_y = array([88.0] * 48, dtype=float64)
    storage_x[::2] = RNG.normal(size=24)
    storage_y[::2] = RNG.normal(size=24)
    raw_x = storage_x[::2]
    raw_y = storage_y[::2]
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    estimator = estimator_cls(raw_x, raw_y, k=2, base=2, noise_level=0, **kwargs)
    estimator.data = (estimator.data[1], estimator.data[0])
    swapped_data = (raw_y, raw_x)
    expected = _python_estimate(measure, swapped_data, cond=cond, k=2, base=2)[0]
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_x[::2] = RNG.normal(size=24)
    storage_y[::2] = RNG.normal(size=24)
    updated = _python_estimate(measure, swapped_data, cond=cond, k=2, base=2)[0]
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("mode", ["reorder", "duplicate", "arity-change"])
def test_native_mi_snapshot_reorder_duplicate_and_arity(fake_native, mode):
    storage_first = array([99.0] * 48, dtype=float64)
    storage_second = array([88.0] * 48, dtype=float64)
    storage_first[::2] = RNG.normal(size=24)
    storage_second[::2] = RNG.normal(size=24)
    raw_first = storage_first[::2]
    raw_second = storage_second[::2]
    estimator = KSGMIEstimator(raw_first, raw_second, k=2, base=2, noise_level=0)
    new_third = RNG.normal(size=(24, 1))
    expected_data = _apply_snapshot_mode(
        estimator, mode, new_third, raw_first, raw_second
    )
    expected = _python_estimate("mi", expected_data, k=2, base=2)[0]
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


def test_native_cmi_snapshot_cond_reassignment_and_storage_updates(fake_native):
    storage_cond = array([77.0] * 48, dtype=float64)
    storage_cond[::2] = RNG.normal(size=24)
    raw_cond = storage_cond[::2]
    estimator = KSGCMIEstimator(DATA, OTHER, cond=raw_cond, k=2, base=2, noise_level=0)
    estimator.cond = estimator.cond[:]
    expected = _python_estimate("cmi", (DATA, OTHER), cond=raw_cond, k=2, base=2)[0]
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_cond[::2] = RNG.normal(size=24)
    updated = _python_estimate("cmi", (DATA, OTHER), cond=raw_cond, k=2, base=2)[0]
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"

    new_cond = RNG.normal(size=(24, 2))
    estimator.cond = new_cond
    estimator.res_global = None
    estimator.res_local = None
    new_expected = _python_estimate("cmi", (DATA, OTHER), cond=new_cond, k=2, base=2)[0]
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(new_expected)
    assert estimator.backend_used == "rust"


def test_native_mi_raw_inputs_direct_fallback_and_snapshot_branches():
    estimator = KSGMIEstimator(DATA.copy(), OTHER.copy(), k=2, noise_level=0)
    _assert_raw_data_branches(estimator)


def test_native_cmi_raw_inputs_and_cond_direct_fallback_and_snapshot_branches():
    estimator = KSGCMIEstimator(
        DATA.copy(), OTHER.copy(), cond=THIRD.copy(), k=2, noise_level=0
    )
    _assert_raw_data_branches(estimator)
    estimator.cond = None
    assert estimator._native_cond_input() is None
    estimator.cond = DATA.copy()
    assert estimator._native_cond_input() is None
    estimator.cond = [1.0, 2.0, 3.0]
    assert estimator._native_cond_input() is None
    new_cond_2d = THIRD[:6].copy()[:, None]
    estimator.cond = new_cond_2d
    assert estimator._native_cond_input() is new_cond_2d
    estimator.cond = THIRD[:6].copy()
    assert estimator._native_cond_input() is None
    estimator.cond = estimator._native_cond_snapshot
    assert estimator._native_cond_input() is not None


def test_ksg_snapshot_lookup_defensive_shape_branches():
    view_first = array([[1.0], [2.0]], dtype=float64)
    view_second = array([[3.0], [4.0]], dtype=float64)
    raw_first = array([1.0, 2.0], dtype=float64)
    raw_second = array([3.0, 4.0], dtype=float64)
    lookup = ksg_estimator_module._snapshot_raw_lookup((view_first,), (raw_first,))
    assert lookup[ksg_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    assert ksg_estimator_module._snapshot_raw_lookup((view_first,), None) == {}
    assert ksg_estimator_module._snapshot_raw_lookup((view_first,), (None,)) == {}
    lookup = ksg_estimator_module._snapshot_raw_lookup(
        ((view_first, view_second),),
        ((raw_first, raw_second),),
    )
    assert lookup[ksg_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    assert (
        ksg_estimator_module._snapshot_raw_lookup(((view_first, view_second),), (None,))
        == {}
    )
    lookup = ksg_estimator_module._snapshot_raw_lookup(view_first, raw_first)
    assert lookup[ksg_estimator_module._ndarray_metadata_key(view_first)] is raw_first
    assert ksg_estimator_module._snapshot_raw_lookup(view_first, None) == {}
    assert ksg_estimator_module._snapshot_raw_lookup(None, None) == {}
    assert ksg_estimator_module._snapshot_raw_lookup((object(),), (object(),)) == {}


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_fake_native_statistical_test_is_python_owned(fake_native, measure, data, cond):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    native_estimator = estimator_cls(
        *data, k=3, base=2, noise_level=0, seed=8, **kwargs
    )
    with _backend("rust"):
        native_value = native_estimator.global_val()
    assert native_estimator.backend_used == "rust"
    calls_before = fake_native.ksg_mi_global_calls + fake_native.ksg_cmi_global_calls
    data_object = native_estimator.data
    result = native_estimator.statistical_test(method="permutation_test", n_tests=5)
    assert native_estimator.data is data_object
    assert native_estimator.global_val() == pytest.approx(native_value)
    assert (
        fake_native.ksg_mi_global_calls + fake_native.ksg_cmi_global_calls
        == calls_before
    )
    reference = estimator_cls(*data, k=3, base=2, noise_level=0, seed=8, **kwargs)
    with _backend("python"):
        reference_result = reference.statistical_test(
            method="permutation_test", n_tests=5
        )
    assert result.observed_value == pytest.approx(native_value)
    assert result.p_value == pytest.approx(reference_result.p_value)
    assert_allclose(result.test_values, reference_result.test_values)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_fake_native_stochastic_statistical_test_reuses_cached_global(
    fake_native, monkeypatch, measure, data, cond
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    native_estimator = estimator_cls(
        *data, k=3, base=2, noise_level=0.05, seed=8, **kwargs
    )
    with _backend("rust"):
        native_value = native_estimator.global_val()
    assert native_estimator.backend_used == "rust"
    assert native_estimator.res_local is None
    fake_native.reset_calls()
    monkeypatch.setattr(
        native_estimator,
        "calculate",
        lambda: (_ for _ in ()).throw(
            AssertionError("cached statistical_test recomputed observed value")
        ),
    )
    with _backend("auto"):
        result = native_estimator.statistical_test(method="permutation_test", n_tests=5)
    assert fake_native.ksg_mi_global_calls == 0
    assert fake_native.ksg_mi_local_calls == 0
    assert fake_native.ksg_cmi_global_calls == 0
    assert fake_native.ksg_cmi_local_calls == 0
    assert result.observed_value == native_value
    assert native_estimator.backend_used == "rust"
    assert native_estimator.res_global == native_value
    assert native_estimator.res_local is None


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_fake_native_uncached_stochastic_statistical_test_stays_python(
    fake_native, measure, data, cond
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    native_estimator = estimator_cls(
        *data, k=3, base=2, noise_level=0.05, seed=13, **kwargs
    )
    reference = estimator_cls(*data, k=3, base=2, noise_level=0.05, seed=13, **kwargs)
    fake_native.reset_calls()
    with _backend("auto"):
        result = native_estimator.statistical_test(method="permutation_test", n_tests=5)
    with _backend("python"):
        reference_result = reference.statistical_test(
            method="permutation_test", n_tests=5
        )
    assert fake_native.ksg_mi_global_calls == 0
    assert fake_native.ksg_mi_local_calls == 0
    assert fake_native.ksg_cmi_global_calls == 0
    assert fake_native.ksg_cmi_local_calls == 0
    assert native_estimator.backend_used is None
    assert native_estimator.res_global is None
    assert native_estimator.res_local is None
    assert result.observed_value == pytest.approx(reference_result.observed_value)
    assert result.p_value == pytest.approx(reference_result.p_value)
    assert_allclose(result.test_values, reference_result.test_values)


@pytest.mark.parametrize("cached_local", [False, True], ids=["global", "global-local"])
@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_cached_stochastic_statistical_test_reuses_cached_global(
    require_native, native_spy, monkeypatch, measure, data, cond, cached_local
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    with _backend("rust"):
        estimator = estimator_cls(
            *data, k=3, base=2, noise_level=0.05, seed=11, **kwargs
        )
        native_global = estimator.global_val()
        cached_locals = estimator.local_vals() if cached_local else None
    assert estimator.backend_used == "rust"
    assert estimator.res_global == native_global
    assert estimator.res_local is cached_locals
    local_snapshot = estimator._local.snapshot()
    original_data = estimator.data
    original_cond = estimator.cond if measure == "cmi" else None
    native_spy.reset()
    monkeypatch.setattr(
        estimator,
        "calculate",
        lambda: (_ for _ in ()).throw(
            AssertionError("cached statistical_test recomputed observed value")
        ),
    )
    result = estimator.statistical_test(method="permutation_test", n_tests=5)
    assert native_spy.calls == []
    assert result.observed_value == native_global
    assert estimator.backend_used == "rust"
    assert estimator.res_global == native_global
    assert estimator.res_local is cached_locals
    assert estimator._local.snapshot() == local_snapshot
    assert estimator.data is original_data
    if measure == "cmi":
        assert estimator.cond is original_cond


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_uncached_stochastic_statistical_test_stays_python(
    require_native, native_spy, measure, data, cond
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    with _backend("python"):
        reference = estimator_cls(
            *data, k=3, base=2, noise_level=0.05, seed=13, **kwargs
        )
        reference_result = reference.statistical_test(
            method="permutation_test", n_tests=5
        )
    estimator = estimator_cls(*data, k=3, base=2, noise_level=0.05, seed=13, **kwargs)
    native_spy.reset()
    with _backend("auto"):
        result = estimator.statistical_test(method="permutation_test", n_tests=5)
    assert native_spy.calls == []
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None
    assert result.observed_value == pytest.approx(
        reference_result.observed_value, rel=1e-9, abs=1e-10
    )
    assert result.p_value == pytest.approx(reference_result.p_value)
    assert_allclose(result.test_values, reference_result.test_values)
    with _backend("auto"):
        assert np.isfinite(estimator.global_val())
    assert estimator.backend_used == "rust"
    assert native_spy.count_suffix("_global") == 1


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_invalid_reassigned_data_falls_back_or_raises(
    fake_native, measure, data, cond
):
    estimator_cls = _estimator_cls(measure)
    kwargs = _measure_kwargs(measure, cond)

    def run(backend):
        with _backend(backend):
            try:
                estimator = estimator_cls(*data, k=3, noise_level=0, **kwargs)
                estimator.data = (DATA[:10], OTHER[:10])
                return ("ok", estimator.global_val())
            except Exception as error:  # noqa: BLE001
                return (type(error), str(error))

    _assert_outcome_matches(run("auto"), run("python"))
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator = estimator_cls(*data, k=3, noise_level=0, **kwargs)
        estimator.data = (DATA[:10], OTHER[:10])
        estimator.global_val()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_deleted_data_fallback_and_restore(fake_native, measure, data, cond):
    estimator_cls = _estimator_cls(measure)
    kwargs = _measure_kwargs(measure, cond)
    with _backend("python"), pytest.raises(AttributeError):
        estimator = estimator_cls(*data, k=3, noise_level=0, **kwargs)
        del estimator.data
        estimator.global_val()
    with _backend("auto"), pytest.raises(AttributeError):
        estimator = estimator_cls(*data, k=3, noise_level=0, **kwargs)
        del estimator.data
        estimator.global_val()
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator = estimator_cls(*data, k=3, noise_level=0, **kwargs)
        del estimator.data
        estimator.global_val()

    restored = estimator_cls(*data, k=3, noise_level=0, **kwargs)
    saved = restored.data
    del restored.data
    restored.data = saved
    expected = _python_estimate(measure, data, cond=cond, k=3)[0]
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


def test_native_deleted_cond_fallback_and_restore(fake_native):
    with _backend("python"), pytest.raises(AttributeError):
        estimator = KSGCMIEstimator(DATA, OTHER, cond=THIRD, k=3, noise_level=0)
        del estimator.cond
        estimator.global_val()
    with _backend("auto"), pytest.raises(AttributeError):
        estimator = KSGCMIEstimator(DATA, OTHER, cond=THIRD, k=3, noise_level=0)
        del estimator.cond
        estimator.global_val()
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator = KSGCMIEstimator(DATA, OTHER, cond=THIRD, k=3, noise_level=0)
        del estimator.cond
        estimator.global_val()

    restored = KSGCMIEstimator(DATA, OTHER, cond=THIRD, k=3, noise_level=0)
    saved = restored.cond
    del restored.cond
    restored.cond = saved
    expected = _python_estimate("cmi", (DATA, OTHER), cond=THIRD, k=3)[0]
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


# --- Real native capabilities and direct ABI ------------------------------


def test_native_ksg_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "mi.ksg.global",
        "mi.ksg.local",
        "cmi.ksg.global",
        "cmi.ksg.local",
    } <= capabilities
    for name in (
        "ksg_mi_global",
        "ksg_mi_local",
        "ksg_cmi_global",
        "ksg_cmi_local",
    ):
        assert callable(getattr(require_native, name))


@pytest.mark.parametrize("ksg_id", [1, 2])
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
def test_native_direct_abi_mi_and_cmi_values_and_scaling(
    require_native, ksg_id, minkowski_p
):
    expected_global, expected_local, _ = _python_estimate(
        "mi",
        (DATA, OTHER, THIRD),
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        local=True,
    )
    mi_global = require_native.ksg_mi_global(
        _variables_wire((DATA, OTHER, THIRD)),
        3,
        ksg_id,
        0.0,
        float(minkowski_p),
        None,
        1,
        True,
    )
    assert mi_global == pytest.approx(expected_global, rel=1e-9, abs=1e-10)
    assert require_native.ksg_mi_global(
        _variables_wire((DATA, OTHER, THIRD)),
        3,
        ksg_id,
        0.0,
        float(minkowski_p),
        None,
        -1,
        False,
    ) == pytest.approx(expected_global, rel=1e-9, abs=1e-10)

    output = full(len(DATA), 424242.0, dtype=float64)
    mi_local_global = require_native.ksg_mi_local(
        _variables_wire((DATA, OTHER, THIRD)),
        3,
        ksg_id,
        0.0,
        float(minkowski_p),
        None,
        int(output.ctypes.data),
        1.0,
        2,
        True,
    )
    assert_allclose(output, expected_local, rtol=1e-9, atol=1e-10)
    assert mi_local_global == pytest.approx(expected_global, rel=1e-9, abs=1e-10)

    scaled = full(len(DATA), 424242.0, dtype=float64)
    scaled_global = require_native.ksg_mi_local(
        _variables_wire((DATA, OTHER, THIRD)),
        3,
        ksg_id,
        0.0,
        float(minkowski_p),
        None,
        int(scaled.ctypes.data),
        2.5,
    )
    assert_allclose(scaled, expected_local * 2.5, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.5, rel=1e-9, abs=1e-10)

    cmi_global_expected, cmi_local_expected, _ = _python_estimate(
        "cmi",
        (DATA, OTHER),
        cond=THIRD,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        local=True,
    )
    cmi_global = require_native.ksg_cmi_global(
        _variables_wire((DATA, OTHER)),
        _wire(THIRD),
        3,
        ksg_id,
        0.0,
        float(minkowski_p),
        None,
        1,
        True,
    )
    assert cmi_global == pytest.approx(cmi_global_expected, rel=1e-9, abs=1e-10)
    cmi_output = full(len(DATA), 424242.0, dtype=float64)
    cmi_local_global = require_native.ksg_cmi_local(
        _variables_wire((DATA, OTHER)),
        _wire(THIRD),
        3,
        ksg_id,
        0.0,
        float(minkowski_p),
        None,
        int(cmi_output.ctypes.data),
        1.0,
        1,
        False,
    )
    assert_allclose(cmi_output, cmi_local_expected, rtol=1e-9, atol=1e-10)
    assert cmi_local_global == pytest.approx(cmi_global_expected, rel=1e-9, abs=1e-10)


def test_native_direct_abi_strided_tuple_and_dtype_decoding(require_native):
    strided = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0, 0.4, 99.0])[::2]
    other = array([0.2, 0.8, -0.3, 0.5, 0.1])
    assert require_native.ksg_mi_global(
        _variables_wire((strided, other)), 2, 1, 0.0, inf
    ) == pytest.approx(
        _python_estimate("mi", (strided, other), k=2, minkowski_p=inf)[0]
    )
    assert require_native.ksg_mi_global(
        _variables_wire((MATRIX_X, MATRIX_Y)),
        2,
        2,
        0.0,
        2.0,
    ) == pytest.approx(
        _python_estimate("mi", (MATRIX_X, MATRIX_Y), k=2, ksg_id=2, minkowski_p=2)[0]
    )
    tuple_group = (DATA, OTHER)
    stack = np.column_stack(tuple_group)
    assert require_native.ksg_mi_global(
        _variables_wire((tuple_group, THIRD)), 2, 1, 0.0, inf
    ) == pytest.approx(_python_estimate("mi", (stack, THIRD), k=2)[0])
    for dtype, values in [
        (bool_, [True, False, True, True, False, True, False]),
        (int16, [-3, 0, 5, 5, -3, 1, 2]),
        (uint64, [0, 2**40, 2**40 + 1, 0, 2**40, 1, 3]),
        (float32, [0.1, 0.7, -0.2, 0.7, 0.1, -0.5, 0.4]),
    ]:
        native_data = array(values, dtype=dtype)
        other_data = native_data[::-1]
        assert require_native.ksg_mi_global(
            _variables_wire((native_data, other_data)),
            2,
            1,
            0.0,
            inf,
        ) == pytest.approx(
            _python_estimate("mi", (native_data, other_data), k=2)[0],
            rel=1e-9,
            abs=1e-10,
        )


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_direct_abi_noise_is_seeded_and_deterministic(require_native, measure):
    first = _direct_ksg_call(require_native, measure, 42)
    second = _direct_ksg_call(require_native, measure, 42)
    other = _direct_ksg_call(require_native, measure, 43)
    assert first == second
    assert first != other
    local_global, local_output = _direct_ksg_call(
        require_native, measure, 42, local=True
    )
    repeated_global, repeated_output = _direct_ksg_call(
        require_native, measure, 42, local=True
    )
    assert local_global == repeated_global
    assert_allclose(local_output, repeated_output, rtol=0, atol=0)
    assert local_output.shape == (len(DATA),)


def test_native_direct_abi_output_pointer_and_error_validation(require_native):
    groups = _variables_wire((DATA, OTHER))
    cond_wire = _wire(THIRD)
    output = zeros(len(DATA), dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.ksg_mi_local(groups, 2, 1, 0.0, inf, None, 0, 1.0)
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.ksg_mi_local(
            groups, 2, 1, 0.0, inf, None, int(output.ctypes.data) + 1, 1.0
        )
    with pytest.raises(ValueError, match="must not be null"):
        require_native.ksg_cmi_local(groups, cond_wire, 2, 1, 0.0, inf, None, 0, 1.0)
    with pytest.raises(ValueError, match="number of nearest neighbors"):
        require_native.ksg_mi_global(groups, 0, 1, 0.0, inf)
    with pytest.raises(ValueError, match="ksg_id must be 1 or 2"):
        require_native.ksg_mi_global(groups, 2, 3, 0.0, inf)
    with pytest.raises(ValueError, match="Minkowski power parameter"):
        require_native.ksg_mi_global(groups, 2, 1, 0.0, 0.5)
    with pytest.raises(ValueError, match="noise level must be finite"):
        require_native.ksg_mi_global(groups, 2, 1, -0.1, inf)
    with pytest.raises(ValueError, match="Invalid number of workers"):
        require_native.ksg_mi_global(groups, 2, 1, 0.0, inf, None, 0)
    with pytest.raises(ValueError, match="self-queries require k < number of samples"):
        require_native.ksg_mi_global(
            _variables_wire((array([1.0]), array([2.0]))),
            1,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.ksg_mi_global(_variables_wire((DATA, OTHER[:5])), 2, 1, 0.0, inf)
    with pytest.raises(ValueError, match="at least 2 data array"):
        require_native.ksg_mi_global((_wire(DATA),), 2, 1, 0.0, inf)
    with pytest.raises(ValueError, match="at most 2 data array"):
        require_native.ksg_cmi_global(
            _variables_wire((DATA, OTHER, THIRD)),
            cond_wire,
            2,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.ksg_cmi_global(
            _variables_wire((DATA, OTHER)),
            _wire(THIRD[:5]),
            2,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="data must be finite"):
        require_native.ksg_mi_global(
            _variables_wire((array([1.0, nan, 2.0]), array([1.0, 2.0, 3.0]))),
            1,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="data must be finite"):
        bad_cond = array(THIRD, dtype=float64)
        bad_cond[2] = inf
        require_native.ksg_cmi_global(groups, _wire(bad_cond), 2, 1, 0.0, inf)
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        require_native.ksg_mi_global(
            _variables_wire((zeros((4, 32)), zeros((4, 1)))),
            1,
            1,
            0.0,
            inf,
        )
    with pytest.raises(ValueError, match="requires non-empty data"):
        require_native.ksg_mi_global(
            (((0, 0, 1, 11, 8, 0),), ((0, 0, 1, 11, 8, 0),)),
            1,
            1,
            0.0,
            inf,
        )


# --- Public API parity ----------------------------------------------------


@pytest.mark.parametrize("label,data", MI_CASES, ids=[case[0] for case in MI_CASES])
@pytest.mark.parametrize("ksg_id", [1, 2])
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
def test_native_mi_parity_arbitrary_variables_ksg_and_metrics(
    require_native, native_spy, prep_guard, label, data, ksg_id, minkowski_p
):
    expected_global, expected_local, _ = _python_estimate(
        "mi",
        data,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        local=True,
    )
    guard = prep_guard()
    native_spy.reset()
    global_value, local_values, estimator = _native_estimate(
        "mi",
        data,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1


@pytest.mark.parametrize(
    "label,data,cond", CMI_CASES, ids=[case[0] for case in CMI_CASES]
)
@pytest.mark.parametrize("ksg_id", [1, 2])
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
def test_native_cmi_parity_multivariate_and_metrics(
    require_native, label, data, cond, ksg_id, minkowski_p
):
    expected_global, expected_local, _ = _python_estimate(
        "cmi",
        data,
        cond=cond,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        local=True,
    )
    global_value, local_values, estimator = _native_estimate(
        "cmi",
        data,
        cond=cond,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert global_value == pytest.approx(np.mean(local_values), abs=1e-12)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("mi", (MATRIX_X, MATRIX_Y), None),
        ("cmi", (DATA, OTHER), THIRD),
        ("cmi", (MATRIX_X, MATRIX_Y), MATRIX_Z),
    ],
)
@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_native_ksg_parity_k_and_bases(require_native, measure, data, cond, k, base):
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=k, base=base, local=True
    )
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, k=k, base=base, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "measure,kwargs,expected_length",
    [
        ("mi", {"offset": 3}, 21),
        ("mi", {"offset": -3}, 21),
        ("mi", {"normalize": True}, 24),
        ("mi", {"offset": 2, "normalize": True}, 22),
        ("cmi", {"normalize": True}, 24),
    ],
)
def test_native_ksg_offset_and_normalize_parity(
    require_native, measure, kwargs, expected_length
):
    data = (DATA, OTHER)
    cond = _cond_or_none(measure, THIRD)
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=2, base=2, local=True, **kwargs
    )
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, k=2, base=2, local=True, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (expected_length,)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_ksg_supported_dtypes_parity(require_native, dtype, measure):
    data, cond = _dtype_payload(measure, dtype)
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=2, local=True
    )
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, k=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-6, atol=1e-7)
    assert_allclose(local_values, expected_local, rtol=1e-6, atol=1e-7)


STRIDED_MI_DATA = array([0.1, 9.0, 0.6, 9.0, -0.2, 9.0, 0.9, 9.0, 0.4, 9.0, 0.7])[::2]
STRIDED_MI_OTHER = array([0.2, 9.0, 0.8, 9.0, -0.3, 9.0, 0.5, 9.0, 0.1, 9.0, 0.9])[::2]
STRIDED_I32 = array([1, 9, 2, 9, 1, 9, 3, 9, 2, 9, 1], dtype=int32)[::2]
STRIDED_I32_OTHER = array([3, 9, 2, 9, 3, 9, 1, 9, 2, 9, 3], dtype=int32)[::2]
STRIDED_CASES = (
    (
        "strided-f64",
        "mi",
        (STRIDED_MI_DATA, STRIDED_MI_OTHER),
        None,
    ),
    (
        "reversed-f64",
        "mi",
        (
            array([0.1, 0.6, -0.2, 0.9, 0.4, 0.7])[::-1],
            array([0.2, 0.8, -0.3, 0.5, 0.1, 0.9])[::-1],
        ),
        None,
    ),
    (
        "strided-bool",
        "mi",
        (
            array([True, False, False, True, True, False, True, False])[::2],
            array([False, True, True, False, False, True, False, True])[::2],
        ),
        None,
    ),
    (
        "strided-i32-cmi",
        "cmi",
        (STRIDED_I32, STRIDED_I32_OTHER),
        array([1, 9, 3, 9, 2, 9, 1, 9, 3, 9, 2], dtype=int32)[::2],
    ),
    (
        "strided-cond-f64",
        "cmi",
        (DATA, OTHER),
        array([0.3, 9.0, 0.8, 9.0, -0.4, 9.0, 0.5, 9.0, 0.1, 9.0, 0.6, 9.0] * 4)[::2],
    ),
    (
        "strided-2d-mi",
        "mi",
        (MATRIX_X, MATRIX_Y),
        None,
    ),
)


@pytest.mark.parametrize(
    "label,measure,data,cond",
    STRIDED_CASES,
    ids=[case[0] for case in STRIDED_CASES],
)
def test_native_ksg_strided_views_parity(
    require_native, prep_guard, label, measure, data, cond
):
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=2, local=True
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, k=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("total_dimension", [2, 8, 16, 31, 32])
def test_native_mi_runtime_dimensions_up_to_32(require_native, total_dimension):
    x_columns = max(1, total_dimension // 2)
    y_columns = total_dimension - x_columns
    x = RNG.normal(size=(12, x_columns))
    y = RNG.normal(size=(12, y_columns))
    expected_global, expected_local, _ = _python_estimate("mi", (x, y), k=2, local=True)
    global_value, local_values, estimator = _native_estimate(
        "mi", (x, y), k=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("total_dimension", [3, 8, 16, 31, 32])
def test_native_cmi_runtime_dimensions_up_to_32(require_native, total_dimension):
    x = RNG.normal(size=(12, max(1, total_dimension // 3)))
    y = RNG.normal(size=(12, max(1, total_dimension // 3)))
    z_columns = total_dimension - x.shape[1] - y.shape[1]
    z = RNG.normal(size=(12, z_columns))
    expected_global, expected_local, _ = _python_estimate(
        "cmi", (x, y), cond=z, k=2, local=True
    )
    global_value, local_values, estimator = _native_estimate(
        "cmi", (x, y), cond=z, k=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        (
            "mi",
            (
                array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]),
                array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]),
            ),
            None,
        ),
        ("mi", (zeros(6), zeros(6)), None),
        ("mi", (zeros((6, 2)), zeros((6, 2))), None),
        (
            "cmi",
            (
                array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]),
                array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]),
            ),
            array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]),
        ),
        ("cmi", (zeros(6), zeros(6)), zeros(6)),
    ],
)
@pytest.mark.parametrize("ksg_id", [1, 2])
def test_native_ksg_degenerate_zero_distance_parity(
    require_native, measure, data, cond, ksg_id
):
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=2, ksg_id=ksg_id, local=True
    )
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, k=2, ksg_id=ksg_id, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


DUP_X = array([-1.0, -1.0, 0.0, 1.0, 1.0, 2.0])
DUP_Y = array([0.0, 0.0, 1.0, 2.0, 2.0, 3.0])
DUP_Z = array([1.0, 1.0, 0.0, -1.0, -1.0, 2.0])


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DUP_X, DUP_Y), None),
        ("cmi", (DUP_X, DUP_Y), DUP_Z),
    ],
)
@pytest.mark.parametrize("minkowski_p", [2, 3, inf])
def test_native_ksg_duplicate_type1_finite_metric_parity(
    require_native, measure, data, cond, minkowski_p
):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        k=1,
        ksg_id=1,
        minkowski_p=minkowski_p,
        noise_level=0,
        local=True,
    )
    global_value, local_values, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        k=1,
        ksg_id=1,
        minkowski_p=minkowski_p,
        noise_level=0,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


TIE_GRID_X = array([0.9, 0.8, 1.4, 0.7])
TIE_GRID_Y = array([-0.4, 0.4, 0.5, -0.1])
TIE_GRID_Z = array([0.0, -0.4, -0.8, 0.9])


@pytest.mark.xfail(
    strict=False,
    reason=(
        "Documented core tie-boundary rounding limitation: with noise_level=0 "
        "on symmetric/equispaced decimal-grid data, Type I strict-boundary "
        "counting can differ from SciPy by one count at an exact 0.9-distance "
        "marginal tie even though the k-th joint radius is nonzero"
    ),
)
def test_native_ksg_documented_exact_tie_boundary_divergence(require_native):
    data = (TIE_GRID_X, TIE_GRID_Y, TIE_GRID_Z)
    expected_global, expected_local, _ = _python_estimate(
        "mi", data, k=1, ksg_id=1, minkowski_p=2, local=True
    )
    global_value, local_values, estimator = _native_estimate(
        "mi", data, k=1, ksg_id=1, minkowski_p=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


# --- Noise policy ---------------------------------------------------------


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_zero_noise_passes_no_seed_and_does_not_draw(
    require_native, native_spy, measure, data, cond
):
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=3, noise_level=0, local=True
    )
    native_spy.reset()
    estimator = _make_estimator(measure, data, cond, k=3, noise_level=0)
    rng = default_rng(999)
    estimator.rng = rng
    state_before = rng.bit_generator.state
    with _backend("rust"):
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert rng.bit_generator.state == state_before
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    suffix, noise_index = _noise_call_metadata(measure)
    seed_index = noise_index + 2
    calls = [
        (name, args)
        for name, args, _ in native_spy.arguments
        if name in (f"{suffix}_global", f"{suffix}_local")
    ]
    assert calls
    assert all(args[noise_index] == 0.0 for _, args in calls)
    assert all(args[seed_index] is None for _, args in calls)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
@pytest.mark.parametrize(
    "local_first", [False, True], ids=["global-first", "local-first"]
)
def test_native_ksg_nonzero_noise_seeded_is_deterministic(
    require_native, measure, data, cond, local_first
):
    no_noise_global, no_noise_local, _ = _python_estimate(
        measure, data, cond=cond, k=3, noise_level=0, local=True
    )

    first_global, first_local, first_estimator = _run_seeded_noise_estimate(
        measure, data, cond, 42, local_first
    )
    second_global, second_local, _ = _run_seeded_noise_estimate(
        measure, data, cond, 42, local_first
    )
    other_global, other_local, _ = _run_seeded_noise_estimate(
        measure, data, cond, 43, local_first
    )
    assert first_estimator.backend_used == "rust"
    assert first_global == second_global
    assert_allclose(first_local, second_local, rtol=0, atol=0)
    assert first_global != other_global
    assert not np.array_equal(first_local, other_local)
    assert first_global != pytest.approx(no_noise_global)
    assert first_local.shape == no_noise_local.shape
    assert_allclose(first_global, float(np.mean(first_local)), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_noise_does_not_use_python_normal_stream(
    require_native, measure, data, cond
):
    class ForbiddenNormalRng:
        def __init__(self, rng):
            self._rng = rng

        def integers(self, *args, **kwargs):
            return self._rng.integers(*args, **kwargs)

        @staticmethod
        def normal(*args, **kwargs):
            raise AssertionError("Python RNG normal must not be used natively")

    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    with _backend("rust"):
        estimator = estimator_cls(*data, k=3, noise_level=0.05, **kwargs)
        estimator.rng = ForbiddenNormalRng(default_rng(42))
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(value)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_legacy_randomstate_noise_advances_and_reproduces(
    require_native, measure, data, cond
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)

    def estimate(seed):
        with _backend("rust"):
            estimator = estimator_cls(*data, k=3, noise_level=0.05, **kwargs)
            estimator.rng = RandomState(seed)
            return estimator.global_val(), estimator

    first, first_estimator = estimate(42)
    second, _ = estimate(42)
    other, _ = estimate(43)
    assert first_estimator.backend_used == "rust"
    assert first == second
    assert first != other

    with _backend("rust"):
        estimator = estimator_cls(*data, k=3, noise_level=0.05, **kwargs)
        estimator.rng = RandomState(42)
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


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_unsupported_rng_soft_fallback_and_rust_error(
    require_native, caplog, measure, data, cond
):
    class NormalOnlyRng:
        def normal(self, loc, scale, size):
            return np.zeros(size, dtype=float)

    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)

    def estimate(backend):
        with _backend(backend):
            estimator = estimator_cls(*data, k=3, noise_level=0.05, **kwargs)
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
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support this RNG"
        ),
    ):
        estimator = estimator_cls(*data, k=3, noise_level=0.05, **kwargs)
        estimator.rng = NormalOnlyRng()
        estimator.global_val()


@pytest.mark.parametrize(
    "measure,kwargs,data",
    [
        ("mi", {}, (zeros((6, 33)), zeros((6, 1)))),
        ("cmi", {"cond": zeros((6, 1))}, (zeros((6, 33)), zeros((6, 1)))),
    ],
)
def test_native_ksg_soft_fallback_with_noise_preserves_rng_stream(
    require_native, caplog, measure, kwargs, data
):
    def run(backend):
        with _backend(backend):
            estimator = im.estimator(
                *data,
                measure=measure,
                approach="ksg",
                k=2,
                noise_level=0.05,
                **kwargs,
            )
            estimator.rng = default_rng(2026)
            value = estimator.global_val()
            return value, estimator.rng.bit_generator.state, estimator

    python_value, python_state, _ = run("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_value, auto_state, auto_estimator = run("auto")
    assert_allclose(auto_value, python_value, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert auto_state == python_state
    assert auto_estimator.backend_used == "python"
    assert any(
        "at most 32 dimensions" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_lazy_locals_after_inplace_mutation_is_documented_limitation(
    require_native, measure, data, cond
):
    original = DATA.copy()
    mutated = DATA * 3.0 + 10.0
    other = OTHER.copy()
    cond_values = _copy_optional_cond(cond)
    kwargs = _measure_kwargs(measure, cond_values)
    expected_original_global, expected_original_local, _ = _python_estimate(
        measure, (original, other), cond=cond_values, k=3, local=True
    )
    expected_mutated_global, expected_mutated_local, _ = _python_estimate(
        measure, (mutated, other), cond=cond_values, k=3, local=True
    )
    estimator_cls = _estimator_cls(measure)
    with _backend("rust"):
        native_first = original.copy()
        estimator = estimator_cls(native_first, other, k=3, noise_level=0, **kwargs)
        native_global = estimator.global_val()
        native_first[:] = mutated
        native_local = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert native_global == pytest.approx(expected_original_global)
    assert_allclose(native_local, expected_mutated_local, rtol=1e-9, atol=1e-10)
    assert native_global != pytest.approx(expected_mutated_global)

    with _backend("python"):
        python_first = original.copy()
        python_estimator = estimator_cls(
            python_first, other, k=3, noise_level=0, **kwargs
        )
        python_global = python_estimator.global_val()
        python_first[:] = mutated
        python_local = python_estimator.local_vals()
    assert python_global == pytest.approx(expected_original_global)
    assert_allclose(python_local, expected_original_local, rtol=1e-9, atol=1e-10)


# --- Validation, policy, errors and fallback ------------------------------


@pytest.mark.parametrize("measure", ["mi", "cmi"])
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
def test_native_ksg_invalid_constructor_parameters(measure, kwargs, match, backend):
    estimator_cls = _estimator_cls(measure)
    extra = _measure_kwargs(measure, THIRD)
    with _backend(backend), pytest.raises(ValueError, match=match):
        estimator_cls(DATA, OTHER, **extra, **kwargs)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
def test_native_ksg_invalid_base_policy(
    require_native, native_spy, measure, data, cond, base
):
    call = _base_call(measure, data, cond, base)

    python_outcome = _outcome("python", call)
    native_spy.reset()
    auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert native_spy.calls == []
    with (
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        call()


KSG_EDGE_CASES = (
    (
        "mi-empty-1d",
        "mi",
        lambda: im.estimator(
            array([], dtype=float64),
            array([], dtype=float64),
            measure="mi",
            approach="ksg",
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "mi-empty-2d",
        "mi",
        lambda: im.estimator(
            zeros((0, 2), dtype=float64),
            zeros((0, 2), dtype=float64),
            measure="mi",
            approach="ksg",
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "mi-n1",
        "mi",
        lambda: im.estimator(
            array([1.0]),
            array([1.0]),
            measure="mi",
            approach="ksg",
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "mi-k-ge-n",
        "mi",
        lambda: im.estimator(
            array([1.0, 2.0]),
            array([1.0, 2.0]),
            measure="mi",
            approach="ksg",
            k=2,
            noise_level=0,
        ),
        {},
    ),
    (
        "mi-zero-column",
        "mi",
        lambda: im.estimator(
            zeros((4, 0), dtype=float64),
            ones((4, 1), dtype=float64),
            measure="mi",
            approach="ksg",
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "cmi-empty",
        "cmi",
        lambda: im.estimator(
            array([], dtype=float64),
            array([], dtype=float64),
            measure="cmi",
            approach="ksg",
            cond=array([], dtype=float64),
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "cmi-n1",
        "cmi",
        lambda: im.estimator(
            array([1.0]),
            array([1.0]),
            measure="cmi",
            approach="ksg",
            cond=array([1.0]),
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "cmi-k-ge-n",
        "cmi",
        lambda: im.estimator(
            array([1.0, 2.0]),
            array([1.0, 2.0]),
            measure="cmi",
            approach="ksg",
            cond=array([1.0, 2.0]),
            k=2,
            noise_level=0,
        ),
        {},
    ),
    (
        "cmi-zero-column",
        "cmi",
        lambda: im.estimator(
            DATA,
            OTHER,
            measure="cmi",
            approach="ksg",
            cond=zeros((len(DATA), 0), dtype=float64),
            k=1,
            noise_level=0,
        ),
        {},
    ),
)


@pytest.mark.parametrize(
    "label,measure,call,kwargs",
    KSG_EDGE_CASES,
    ids=[case[0] for case in KSG_EDGE_CASES],
)
def test_native_ksg_python_numeric_edges_soft_fallback(
    require_native, native_spy, caplog, label, measure, call, kwargs
):
    def value_call():
        return call().global_val()

    python_outcome = _outcome("python", value_call)
    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome("auto", value_call)
    assert native_spy.calls == []
    assert any(
        "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    _assert_outcome_matches(auto_outcome, python_outcome)
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        value_call()


def test_native_ksg_cmi_more_than_two_variables_fallback_and_rust_error(
    fake_native, caplog
):
    expected = _python_estimate("cmi", (DATA, OTHER, THIRD), cond=FOURTH, k=3, base=2)[
        0
    ]
    caplog.clear()
    with caplog.at_level("WARNING"):
        value, estimator = _estimate(
            "cmi",
            (DATA, OTHER, THIRD),
            cond=FOURTH,
            k=3,
            base=2,
            backend="auto",
        )
    assert estimator.backend_used == "python"
    assert value == pytest.approx(expected)
    assert fake_native.ksg_cmi_global_calls == 0
    assert any(
        "exactly two data variables" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="exactly two data variables"
        ),
    ):
        _estimate(
            "cmi",
            (DATA, OTHER, THIRD),
            cond=FOURTH,
            k=3,
            base=2,
        )


@pytest.mark.parametrize(
    "data,cond,kwargs",
    [
        ((DATA, OTHER), THIRD, {"offset": 1}),
        ((MATRIX_X, MATRIX_Y), MATRIX_Z, {"normalize": True}),
    ],
    ids=["offset", "normalize-2d"],
)
def test_native_ksg_invalid_cmi_options_match_python(data, cond, kwargs):
    with (
        _backend("python"),
        pytest.raises(ValueError),
    ):
        KSGCMIEstimator(*data, cond=cond, k=2, **kwargs)
    with (
        _backend("auto"),
        pytest.raises(ValueError),
    ):
        KSGCMIEstimator(*data, cond=cond, k=2, **kwargs)
    with (
        _backend("rust"),
        pytest.raises(ValueError),
    ):
        KSGCMIEstimator(*data, cond=cond, k=2, **kwargs)


def test_native_ksg_invalid_mi_options_match_python():
    with _backend("python"), pytest.raises(ValueError):
        KSGMIEstimator(DATA, OTHER, THIRD, offset=1, k=2)
    with _backend("auto"), pytest.raises(ValueError):
        KSGMIEstimator(DATA, OTHER, THIRD, offset=1, k=2)
    with _backend("rust"), pytest.raises(ValueError):
        KSGMIEstimator(DATA, OTHER, THIRD, offset=1, k=2)
    with _backend("python"), pytest.raises(ValueError):
        KSGMIEstimator(MATRIX_X, OTHER, normalize=True, k=2)
    with _backend("auto"), pytest.raises(ValueError):
        KSGMIEstimator(MATRIX_X, OTHER, normalize=True, k=2)
    with _backend("rust"), pytest.raises(ValueError):
        KSGMIEstimator(MATRIX_X, OTHER, normalize=True, k=2)


def test_native_ksg_cond_tuple_length_error_matches_python():
    with _backend("python"), pytest.raises(ValueError, match="same length"):
        KSGCMIEstimator(DATA, OTHER, cond=(THIRD, FOURTH), k=2)
    with _backend("auto"), pytest.raises(ValueError, match="same length"):
        KSGCMIEstimator(DATA, OTHER, cond=(THIRD, FOURTH), k=2)
    with _backend("rust"), pytest.raises(ValueError, match="same length"):
        KSGCMIEstimator(DATA, OTHER, cond=(THIRD, FOURTH), k=2)


NONFINITE_LOCATION_CASES = (
    ("mi", "data-0"),
    ("mi", "data-1"),
    ("cmi", "data-0"),
    ("cmi", "data-1"),
    ("cmi", "cond"),
)


@pytest.mark.parametrize("measure,location", NONFINITE_LOCATION_CASES)
@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
@pytest.mark.parametrize("call_kind", ["global", "local"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_ksg_nonfinite_values_rejected_without_fallback(
    native_spy, measure, location, bad_value, call_kind, backend
):
    values, cond_values, kwargs = _nonfinite_payload(measure, location, bad_value)
    native_spy.reset()
    with _backend(backend):
        estimator = im.estimator(
            *values,
            measure=measure,
            approach="ksg",
            k=2,
            noise_level=0,
            **kwargs,
        )
        with pytest.raises(
            ValueError, match="data must be finite, check for nan or inf values"
        ):
            _request_estimator(estimator, call_kind)
        assert estimator.backend_used is None
    assert native_spy.count_suffix("_global") + native_spy.count_suffix("_local") >= 1


HARD_LAYOUT_CASES = (
    ("mi", (NON_CONTIGUOUS_2D, MATRIX_Y), None),
    ("cmi", (DATA, OTHER), NON_CONTIGUOUS_2D),
    ("mi", (zeros((4, 2, 2), dtype=float64), zeros((4, 2), dtype=float64)), None),
    ("cmi", (DATA, OTHER), zeros((len(DATA), 2, 2), dtype=float64)),
    (
        "mi",
        (
            array([1.0, 2.0, 1.0], dtype=FOREIGN_FLOAT64),
            array([1.0, 2.0, 1.0], dtype=float64),
        ),
        None,
    ),
    (
        "cmi",
        (DATA, OTHER),
        array([1.0] * len(DATA), dtype=FOREIGN_FLOAT64),
    ),
    (
        "mi",
        (
            array([1, 2, 1, 2], dtype=FOREIGN_INT32),
            array([1, 2, 1, 2], dtype=float64),
        ),
        None,
    ),
)


@pytest.mark.parametrize(
    "measure,bad_data,bad_cond",
    HARD_LAYOUT_CASES,
    ids=[
        "mi-noncontiguous",
        "cmi-cond-noncontiguous",
        "mi-3d",
        "cmi-cond-3d",
        "mi-foreign-f64",
        "cmi-cond-foreign-f64",
        "mi-foreign-i32",
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_ksg_hard_layout_errors(
    native_spy, measure, bad_data, bad_cond, backend
):
    kwargs = _measure_kwargs(measure, bad_cond)
    native_spy.reset()
    with (
        _backend(backend),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(
            *bad_data,
            measure=measure,
            approach="ksg",
            k=1,
            noise_level=0,
            **kwargs,
        ).global_val()
    assert native_spy.calls == []


@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b", "a"] * 8, dtype="<U1"),
        array(["a", "b", "a"] * 8, dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j] * 8, dtype=complex128),
    ],
    ids=["unicode", "object", "complex"],
)
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_ksg_non_numeric_dtype_soft_fallback(
    require_native, native_spy, caplog, bad_value, measure
):
    data, kwargs = _non_numeric_payload(measure, bad_value)

    def call():
        return im.estimator(
            *data,
            measure=measure,
            approach="ksg",
            k=1,
            noise_level=0,
            **kwargs,
        ).global_val()

    python_outcome = _outcome("python", call)
    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert native_spy.calls == []
    assert any(
        "does not support dtype" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        call()


DIMENSION_ABOVE_32_CASES = (
    (
        "mi-2d",
        "mi",
        lambda: im.estimator(
            zeros((4, 16), dtype=float64),
            zeros((4, 17), dtype=float64),
            measure="mi",
            approach="ksg",
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "mi-single-33",
        "mi",
        lambda: im.estimator(
            zeros((4, 33), dtype=float64),
            zeros((4, 1), dtype=float64),
            measure="mi",
            approach="ksg",
            k=1,
            noise_level=0,
        ),
        {},
    ),
    (
        "cmi-total",
        "cmi",
        lambda: im.estimator(
            zeros((4, 16), dtype=float64),
            zeros((4, 1), dtype=float64),
            measure="cmi",
            approach="ksg",
            cond=zeros((4, 16), dtype=float64),
            k=1,
            noise_level=0,
        ),
        {},
    ),
)


@pytest.mark.parametrize(
    "label,measure,call,kwargs",
    DIMENSION_ABOVE_32_CASES,
    ids=[case[0] for case in DIMENSION_ABOVE_32_CASES],
)
def test_native_ksg_dimensions_above_32_soft_fallback(
    require_native, native_spy, caplog, label, measure, call, kwargs
):
    def value_call():
        return call().global_val()

    python_outcome = _outcome("python", value_call)
    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome("auto", value_call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert native_spy.calls == []
    assert any(
        "at most 32 dimensions" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        value_call()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("k", 0, "number of nearest neighbors"),
        ("ksg_id", 3, "ksg_id must be 1 or 2"),
        ("minkowski_p", 0.5, "Minkowski power parameter must be positive"),
        ("noise_level", -1, "noise level must be non-negative"),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_ksg_mutated_invalid_parameter_policy(
    require_native, measure, data, cond, attribute, value, match, backend
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
    setattr(estimator, attribute, value)
    with _backend(backend), pytest.raises(ValueError, match=match):
        estimator.global_val()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_mutated_nonfinite_noise_policy(
    require_native, caplog, measure, data, cond
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)

    def outcome_for(value, backend):
        estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
        estimator.noise_level = value
        with caplog.at_level("WARNING"):
            return _outcome(backend, estimator.global_val)

    python_outcome = outcome_for(nan, "python")
    caplog.clear()
    auto_outcome = outcome_for(nan, "auto")
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert any(
        "non-finite noise_level" in record.getMessage() for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite noise_level"),
    ):
        estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
        estimator.noise_level = nan
        estimator.global_val()


@pytest.mark.parametrize(
    "measure,kwargs_for",
    [
        ("mi", lambda cond: {}),
        ("cmi", lambda cond: {"cond": cond}),
    ],
)
def test_native_ksg_missing_extension_falls_back_or_raises(
    monkeypatch, measure, kwargs_for
):
    monkeypatch.setattr(common, "load_native", lambda: None)
    cond = _cond_or_none(measure, THIRD)
    kwargs = kwargs_for(cond)
    expected = _python_estimate(measure, (DATA, OTHER), cond=cond, k=2)[0]
    with _backend("auto"):
        estimator = im.estimator(
            DATA,
            OTHER,
            measure=measure,
            approach="ksg",
            k=2,
            noise_level=0,
            **kwargs,
        )
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with (
        _backend("rust"),
        pytest.raises(BackendUnavailableError),
    ):
        im.estimator(
            DATA,
            OTHER,
            measure=measure,
            approach="ksg",
            k=2,
            noise_level=0,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_missing_global_capability_falls_back_or_raises(
    monkeypatch, measure, data, cond
):
    native = _missing_capability_native(measure, "global")
    monkeypatch.setattr(common, "load_native", lambda: native)
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    expected, _ = _python_estimate(measure, data, cond=cond, k=2)
    with _backend("auto"):
        estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator_cls(*data, k=2, noise_level=0, **kwargs).global_val()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_missing_local_capability_falls_back_or_raises(
    monkeypatch, measure, data, cond
):
    native = _missing_capability_native(measure, "local")
    monkeypatch.setattr(common, "load_native", lambda: native)
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=2, local=True
    )
    with _backend("auto"):
        estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
        local_values = estimator.local_vals()
    assert estimator.backend_used == "python"
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    with _backend("auto"):
        estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.backend_used == "rust"
        with pytest.raises(UnsupportedOperation, match="from the Rust backend"):
            estimator.local_vals()
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator_cls(*data, k=2, noise_level=0, **kwargs).local_vals()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_runtime_errors_not_retried_under_auto(
    monkeypatch, measure, data, cond
):
    class BrokenNative(FakeLazyNative):
        @staticmethod
        def ksg_mi_global(*args, **kwargs):
            raise RuntimeError("ksg native failure")

        @staticmethod
        def ksg_mi_local(*args, **kwargs):
            raise RuntimeError("ksg native failure")

        @staticmethod
        def ksg_cmi_global(*args, **kwargs):
            raise RuntimeError("ksg native failure")

        @staticmethod
        def ksg_cmi_local(*args, **kwargs):
            raise RuntimeError("ksg native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    with _backend("auto"):
        estimator = estimator_cls(*data, k=2, noise_level=0, **kwargs)
        with pytest.raises(RuntimeError, match="ksg native failure"):
            estimator.global_val()
        assert estimator.backend_used is None


# --- Input immutability and attribute semantics ---------------------------


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
@pytest.mark.parametrize("noise_level", [0, 0.05])
def test_native_ksg_input_immutability(
    require_native, measure, data, cond, noise_level
):
    values, cond_value = _float_payload(measure, data, cond)
    before = [item.copy() for item in values]
    cond_before = _copy_optional_cond(cond_value)
    kwargs = _measure_kwargs(measure, cond_value)
    estimator_cls = _estimator_cls(measure)
    estimator = estimator_cls(*values, k=2, noise_level=noise_level, seed=42, **kwargs)
    with _backend("rust"):
        estimator.global_val()
        estimator.local_vals()
    for item, original in zip(values, before):
        assert_array_equal(item, original)
    _assert_cond_unchanged(cond_value, cond_before)


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_data_and_cond_attributes_preserved(
    require_native, measure, data, cond
):
    estimator_cls = _estimator_cls(measure)
    kwargs = _measure_kwargs(measure, THIRD)
    estimator = estimator_cls(DATA, OTHER, k=2, noise_level=0, **kwargs)
    assert len(estimator.data) == 2
    assert all(item.ndim == 2 for item in estimator.data)
    assert estimator.data[0].shape == (len(DATA), 1)
    _assert_cond_attribute(estimator, measure, estimator.cond)
    data_before = estimator.data
    cond_before = estimator.cond
    with _backend("rust"):
        estimator.global_val()
        estimator.local_vals()
    assert estimator.data is data_before
    assert estimator.cond is cond_before
    with _backend("python"):
        estimator.res_global = None
        estimator.res_local = None
        estimator.global_val()
    assert estimator.data is data_before
    assert estimator.cond is cond_before


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_lazy_local_caching_and_global_local_intents(
    require_native, native_spy, measure, data, cond
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _estimator_cls(measure)
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=3, base=2, local=True
    )
    native_spy.reset()
    with _backend("rust"):
        estimator = estimator_cls(*data, k=3, base=2, noise_level=0, **kwargs)
        global_value = estimator.global_val()
        assert estimator.res_local is None
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert estimator.local_vals() is local_values
    assert estimator.global_val() == pytest.approx(global_value)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1

    native_spy.reset()
    with _backend("rust"):
        local_first = estimator_cls(*data, k=3, base=2, noise_level=0, **kwargs)
        local_first_values = local_first.local_vals()
        local_first_global = local_first.global_val()
    assert local_first.backend_used == "rust"
    assert native_spy.count_suffix("_local") == 1
    assert native_spy.count_suffix("_global") == 0
    assert_allclose(local_first_values, expected_local, rtol=1e-9, atol=1e-10)
    assert_allclose(local_first_global, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(
        local_first_global, float(np.mean(local_first_values)), rtol=1e-12, atol=1e-12
    )


CONSTRUCTOR_REQUIREMENT_CASES = (
    (
        lambda: KSGMIEstimator(DATA, k=2, noise_level=0),
        "At least two data arrays are required for MI estimation",
    ),
    (
        lambda: KSGCMIEstimator(DATA, OTHER, k=2, noise_level=0),
        "Conditional data must be provided for CMI estimation",
    ),
    (
        lambda: KSGCMIEstimator(DATA, cond=THIRD, k=2, noise_level=0),
        "At least two data arrays are required for CMI estimation",
    ),
    (
        lambda: KSGMIEstimator(DATA, OTHER[:5], k=2, noise_level=0),
        "same first dimension",
    ),
    (
        lambda: KSGCMIEstimator(DATA, OTHER[:5], cond=THIRD, k=2, noise_level=0),
        "same length",
    ),
    (
        lambda: KSGCMIEstimator(DATA, OTHER, cond=THIRD[:5], k=2, noise_level=0),
        "same length",
    ),
    (
        lambda: KSGMIEstimator(DATA, OTHER, THIRD, offset=1, k=2, noise_level=0),
        "Offset is only supported for two data arrays",
    ),
)


@pytest.mark.parametrize(
    "call,match",
    CONSTRUCTOR_REQUIREMENT_CASES,
    ids=[
        "mi-requires-two",
        "cmi-requires-cond",
        "cmi-requires-two",
        "mi-row-mismatch",
        "cmi-data-length",
        "cmi-cond-length",
        "mi-multi-offset",
    ],
)
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_ksg_constructor_requirements_match_python(call, match, backend):
    with _backend(backend), pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER), None),
        ("cmi", (DATA, OTHER), THIRD),
    ],
)
def test_native_ksg_zero_noise_ignores_unsupported_rng(
    require_native, measure, data, cond
):
    estimator = _make_estimator(measure, data, cond, k=3, noise_level=0)
    estimator.rng = object()
    with _backend("rust"):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(value)
