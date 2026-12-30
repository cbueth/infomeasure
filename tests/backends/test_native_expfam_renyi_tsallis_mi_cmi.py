"""Real-extension and protocol tests for native Rényi/Tsallis MI/CMI."""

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
    complex128,
    float32,
    float64,
    inf,
    int8,
    int16,
    int32,
    int64,
    nan,
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.random import RandomState, default_rng
from numpy.testing import assert_allclose, assert_array_equal

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import expfam_renyi_tsallis_mi_cmi as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import NOT_APPLICABLE, ResultRequest
from infomeasure.estimators.mutual_information.renyi import (
    RenyiCMIEstimator,
    RenyiMIEstimator,
)
from infomeasure.estimators.mutual_information.tsallis import (
    TsallisCMIEstimator,
    TsallisMIEstimator,
)
from infomeasure.estimators.utils.array import native_mi_cond_input, native_mi_inputs
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

RNG = np.random.default_rng(20261231)
DATA = RNG.normal(size=24)
OTHER = 0.6 * DATA + RNG.normal(scale=0.7, size=24)
THIRD = -0.4 * DATA + RNG.normal(scale=0.8, size=24)
FOURTH = 0.25 * DATA - 0.3 * OTHER + RNG.normal(scale=0.5, size=24)
FIFTH = 0.2 * OTHER + 0.1 * THIRD + RNG.normal(scale=0.4, size=24)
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
FAMILIES = ("renyi", "tsallis")
_PARAM_NAMES = {"renyi": "alpha", "tsallis": "q"}
_ESTIMATOR_CLASSES = {
    ("renyi", "mi"): RenyiMIEstimator,
    ("renyi", "cmi"): RenyiCMIEstimator,
    ("tsallis", "mi"): TsallisMIEstimator,
    ("tsallis", "cmi"): TsallisCMIEstimator,
}
PREPARERS = {
    ("renyi", "mi"): adapter._prepare_renyi_mi,
    ("renyi", "cmi"): adapter._prepare_renyi_cmi,
    ("tsallis", "mi"): adapter._prepare_tsallis_mi,
    ("tsallis", "cmi"): adapter._prepare_tsallis_cmi,
}
TSALLIS_VALIDATORS = {
    "mi": adapter._validate_tsallis_mi,
    "cmi": adapter._validate_tsallis_cmi,
}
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
    ("three-1d", (DATA, OTHER, THIRD), FOURTH),
    ("four-1d", (DATA, OTHER, THIRD, FOURTH), FIFTH),
    ("two-2d", (MATRIX_X, MATRIX_Y), MATRIX_Z),
    ("mixed", (DATA, MATRIX_Y), THIRD),
    ("2d-cond", (DATA, OTHER), MATRIX_Z),
    ("three-mixed", (MATRIX_X, OTHER, THIRD), FOURTH),
)
STRIDED_X = array([0.1, 9.0, 0.6, 9.0, -0.2, 9.0, 0.9, 9.0, 0.4, 9.0, 0.7, 9.0] * 4)[
    ::2
]
STRIDED_Y = array([0.2, 9.0, 0.8, 9.0, -0.3, 9.0, 0.5, 9.0, 0.1, 9.0, 0.9, 9.0] * 4)[
    ::2
]
STRIDED_I32 = array([1, 9, 2, 9, 1, 9, 3, 9, 2, 9, 1, 9] * 4, dtype=int32)[::2]
STRIDED_I32_OTHER = array([3, 9, 2, 9, 3, 9, 1, 9, 2, 9, 3, 9] * 4, dtype=int32)[::2]
STRIDED_COND = array([1, 9, 3, 9, 2, 9, 1, 9, 3, 9, 2, 9] * 4, dtype=int32)[::2]
STRIDED_RESULTS = (
    ("strided-f64", "mi", (STRIDED_X, STRIDED_Y), None),
    ("reversed-f64", "mi", (STRIDED_X[::-1], STRIDED_Y[::-1]), None),
    (
        "strided-bool",
        "mi",
        (
            array([True, False, False, True, True, False] * 4)[::2],
            array([False, True, True, False, False, True] * 4)[::2],
        ),
        None,
    ),
    ("strided-i32-cmi", "cmi", (STRIDED_I32, STRIDED_I32_OTHER), STRIDED_COND),
    ("strided-cond-f64", "cmi", (DATA, OTHER), THIRD[::-1]),
    ("matrix-blocks", "mi", (MATRIX_X, MATRIX_Y), None),
)
MI_STRUCTURAL_POLICY_CASES = (
    ("empty-1d", {"_native_raw_inputs": lambda: (array([]), array([]))}, "empty"),
    (
        "empty-2d",
        {"_native_raw_inputs": lambda: (zeros((0, 1)), zeros((0, 1)))},
        "empty",
    ),
    (
        "0d",
        {"_native_raw_inputs": lambda: (array(DATA[0]), OTHER)},
        "0-dimensional",
    ),
    (
        "zero-column",
        {"_native_raw_inputs": lambda: (zeros((3, 0)), zeros((3, 1)))},
        "zero-column",
    ),
    (
        "dimension",
        {"_native_raw_inputs": lambda: (zeros((4, 16)), zeros((4, 17)))},
        "at most 32 dimensions",
    ),
    (
        "k-bound",
        {"_native_raw_inputs": lambda: (DATA[:4], OTHER[:4]), "k": 4},
        "self-queries require k < number of samples",
    ),
    (
        "row-mismatch",
        {"_native_raw_inputs": lambda: (DATA, OTHER[:5])},
        "same number of rows",
    ),
    (
        "dtype",
        {"_native_raw_inputs": lambda: (array(["a", "b"]), OTHER[:2])},
        "does not support dtype",
    ),
    ("worker", {"_requested_workers": 1.5}, "worker request"),
)
CMI_STRUCTURAL_POLICY_CASES = (
    ("empty-1d", {"_native_cond_input": lambda: array([])}, "empty"),
    (
        "empty-2d",
        {"_native_cond_input": lambda: zeros((0, 1))},
        "empty",
    ),
    (
        "0d",
        {"_native_cond_input": lambda: array(1.0)},
        "0-dimensional",
    ),
    (
        "zero-column",
        {"_native_cond_input": lambda: zeros((24, 0))},
        "zero-column",
    ),
    (
        "dimension",
        {
            "_native_raw_inputs": lambda: (
                zeros((4, 15)),
                zeros((4, 16)),
            ),
            "_native_cond_input": lambda: zeros((4, 2)),
        },
        "at most 32 dimensions",
    ),
    (
        "k-bound",
        {
            "_native_raw_inputs": lambda: (DATA[:4], OTHER[:4]),
            "_native_cond_input": lambda: THIRD[:4],
            "k": 4,
        },
        "self-queries require k < number of samples",
    ),
    (
        "data-row-mismatch",
        {"_native_raw_inputs": lambda: (DATA, OTHER[:5])},
        "same number of rows",
    ),
    (
        "cond-row-mismatch",
        {"_native_cond_input": lambda: THIRD[:23]},
        "same number of rows",
    ),
    (
        "data-dtype",
        {"_native_raw_inputs": lambda: (DATA, array(["a"] * len(DATA)))},
        "does not support dtype",
    ),
    (
        "cond-dtype",
        {"_native_cond_input": lambda: array(["a"] * len(DATA))},
        "does not support dtype",
    ),
    ("worker", {"_requested_workers": 1.5}, "worker request"),
)
HARD_LAYOUT_CASES = (
    ("mi", (NON_CONTIGUOUS_2D, MATRIX_Y), None),
    ("cmi", (DATA, OTHER), NON_CONTIGUOUS_2D),
    ("mi", (zeros((4, 2, 2), dtype=float64), zeros((4, 2))), None),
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
    (
        "cmi",
        (DATA, OTHER),
        array([1, 2, 1, 2] * 6, dtype=FOREIGN_INT32),
    ),
)
NONFINITE_CASES = (
    ("mi", "data-0"),
    ("mi", "data-1"),
    ("cmi", "data-0"),
    ("cmi", "data-1"),
    ("cmi", "cond"),
)
DIMENSION_ABOVE_32_CASES = (
    (
        "mi-2d",
        "mi",
        lambda: im.estimator(
            zeros((4, 16)),
            zeros((4, 17)),
            measure="mi",
            approach="renyi",
            alpha=1.5,
            k=1,
            noise_level=0,
        ),
    ),
    (
        "mi-single-33",
        "mi",
        lambda: im.estimator(
            zeros((4, 33)),
            zeros((4, 1)),
            measure="mi",
            approach="tsallis",
            q=1.5,
            k=1,
            noise_level=0,
        ),
    ),
    (
        "cmi-total",
        "cmi",
        lambda: im.estimator(
            zeros((4, 16)),
            zeros((4, 1)),
            measure="cmi",
            approach="renyi",
            alpha=1.5,
            cond=zeros((4, 16)),
            k=1,
            noise_level=0,
        ),
    ),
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


def _variables_wire(values):
    return tuple(_wire(value) for value in values)


def _measure_kwargs(measure, cond):
    return {"cond": cond} if measure == "cmi" else {}


def _copy_optional_cond(cond):
    return cond.copy() if cond is not None else None


def _cond_or_none(measure, cond):
    return cond if measure == "cmi" else None


def _assert_not_applicable_for_families(missing):
    for family in FAMILIES:
        assert PREPARERS[(family, "mi")](missing) is NOT_APPLICABLE
        assert PREPARERS[(family, "cmi")](missing) is NOT_APPLICABLE


def _assert_cond_attributes_preserved(estimator, measure, cond_before):
    if measure == "cmi":
        assert estimator.cond is cond_before


def _cond_attribute(estimator, measure):
    return estimator.cond if measure == "cmi" else None


def _non_numeric_payload(measure, bad_value):
    data = (bad_value, OTHER) if measure == "mi" else (DATA, OTHER)
    kwargs = _measure_kwargs(measure, bad_value)
    return data, kwargs


def _non_numeric_outcome(measure, family, bad_value, backend):
    data, kwargs = _non_numeric_payload(measure, bad_value)
    with _backend(backend):
        try:
            estimator = _ESTIMATOR_CLASSES[(family, measure)](
                *data,
                k=1,
                noise_level=0,
                **{_PARAM_NAMES[family]: 1.5},
                **kwargs,
            )
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001 - preserving reference outcome
            return (type(error), str(error))


class ExplodingRng:
    @staticmethod
    def integers(*args, **kwargs):
        raise AssertionError("RNG must not be touched before pre-call checks")

    @staticmethod
    def randint(*args, **kwargs):
        raise AssertionError("RNG must not be touched before pre-call checks")


def _parameter_for_family(family):
    return 1.5 if family == "renyi" else 1.0


def _numeric_base(base):
    return math.e if base == "e" else float(base)


def _native_calls_named(native_spy, name):
    return [args for call_name, args, _ in native_spy.arguments if call_name == name]


def _noise_indices(measure):
    return (4, 6) if measure == "mi" else (5, 7)


def _mutated_parameter_outcome(measure, family, value, backend):
    attribute = _PARAM_NAMES[family]
    kwargs = _measure_kwargs(measure, THIRD)
    with _backend(backend):
        try:
            estimator = _ESTIMATOR_CLASSES[(family, measure)](
                DATA,
                OTHER,
                k=2,
                noise_level=0,
                **{attribute: 1.5},
                **kwargs,
            )
            setattr(estimator, attribute, value)
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001 - preserving reference outcome
            return (type(error), str(error))


def _raise_mutated_parameter(
    estimator_cls, param_kwargs, measure, cond, attribute, value
):
    estimator = estimator_cls(
        DATA,
        OTHER,
        k=2,
        noise_level=0,
        **param_kwargs,
        **_measure_kwargs(measure, cond),
    )
    setattr(estimator, attribute, value)
    return estimator.global_val()


def _estimate(
    measure,
    data,
    *,
    cond=None,
    family="renyi",
    parameter=1.5,
    backend="rust",
    base="e",
    **kwargs,
):
    kwargs.setdefault("noise_level", 0)
    extra = _measure_kwargs(measure, cond)
    with _backend(backend):
        estimator = im.estimator(
            *data,
            measure=measure,
            approach=family,
            base=base,
            **extra,
            **{_PARAM_NAMES[family]: parameter},
            **kwargs,
        )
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


def _adapter_estimator(role, family="renyi", **overrides):
    attrs = dict(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        noise_level=0,
        rng=default_rng(42),
        _requested_workers=1,
        _native_raw_inputs=lambda: (DATA, OTHER),
        _native_cond_input=lambda: THIRD,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _missing_capability_native(family, measure):
    capability = f"{measure}.{family}.global"

    class MissingCapabilityNative(FakeLazyNative):
        CAPABILITIES = tuple(
            item for item in FakeLazyNative.CAPABILITIES if item != capability
        )

    return MissingCapabilityNative()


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


def _direct_call(
    native,
    family,
    measure,
    *,
    data=None,
    cond=None,
    parameter=1.5,
    base=math.e,
    k=3,
    noise_level=0.0,
    minkowski_p=2.0,
    noise_seed=None,
    workers=None,
    force_cpu=False,
):
    if measure == "mi":
        fn = getattr(native, f"{family}_mi_global")
        return fn(
            _variables_wire(data),
            k,
            parameter,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
    fn = getattr(native, f"{family}_cmi_global")
    return fn(
        _variables_wire(data),
        _wire(cond),
        k,
        parameter,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        workers,
        force_cpu,
    )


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


def _assert_cond_unchanged(cond_value, cond_before):
    if cond_value is not None:
        assert_array_equal(cond_value, cond_before)


def _assert_values_unchanged(values, before):
    for item, original in zip(values, before):
        assert_array_equal(item, original)


def _float_payload(data, cond):
    values = [array(value, dtype=float64) for value in data]
    cond_value = array(cond, dtype=float64) if cond is not None else None
    return values, cond_value


def _run_seeded_noise_estimate(measure, data, cond, family, seed):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    with _backend("rust"):
        estimator = estimator_cls(
            *data,
            k=3,
            noise_level=0.05,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
        estimator.rng = default_rng(seed)
        value = estimator.global_val()
    return value, estimator


def _drop_attr_outcome(measure, family, attribute, backend):
    kwargs = _measure_kwargs(measure, THIRD)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    with _backend(backend):
        try:
            estimator = estimator_cls(
                DATA,
                OTHER,
                k=3,
                noise_level=0,
                base=2,
                **{_PARAM_NAMES[family]: 1.5},
                **kwargs,
            )
            delattr(estimator, attribute)
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001 - preserving reference outcome
            return (type(error), str(error))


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
    estimator.data = [DATA[:6].copy(), OTHER[:6].copy()]
    mapped = estimator._native_raw_inputs()
    assert mapped is not None
    assert mapped[0] is estimator.data[0]
    assert isinstance(mapped, tuple)
    new_2d = DATA[:6].copy()[:, None]
    estimator.data = (new_2d, OTHER[:6].copy()[:, None])
    mapped = estimator._native_raw_inputs()
    assert mapped is not None
    assert mapped[0] is new_2d
    estimator.data = (DATA[:6], OTHER[:6])
    assert estimator._native_raw_inputs() is not None


def _assert_cond_input_branches(estimator):
    del estimator.cond
    assert estimator._native_cond_input() is None
    estimator.cond = None
    assert estimator._native_cond_input() is None
    estimator.cond = [1.0, 2.0, 3.0]
    assert estimator._native_cond_input() is None
    new_cond_2d = THIRD[:6].copy()[:, None]
    estimator.cond = new_cond_2d
    assert estimator._native_cond_input() is new_cond_2d
    new_cond = THIRD[:6].copy()
    estimator.cond = new_cond
    assert estimator._native_cond_input() is new_cond


def _apply_snapshot_mode(estimator, mode, new_third):
    if mode == "reorder":
        estimator.data = (estimator.data[1], estimator.data[0])
        return (OTHER, DATA)
    if mode == "duplicate":
        estimator.data = (
            estimator.data[0],
            estimator.data[0],
            estimator.data[1],
        )
        return (DATA, DATA, OTHER)
    estimator.data = (estimator.data[0], estimator.data[1], new_third)
    return (DATA, OTHER, new_third)


# --- Adapter validation and preparation -----------------------------------


def test_adapter_helper_validation_preparation_and_worker_mapping():
    estimator = _adapter_estimator("mi")
    assert adapter._validate_renyi_mi(estimator) is None
    assert adapter._validate_renyi_cmi(estimator) is None
    assert adapter._validate_renyi_mi(SimpleNamespace(base=0)) is not None
    assert adapter._validate_renyi_cmi(SimpleNamespace(base=1)) is not None
    tsallis_est = _adapter_estimator("mi", "tsallis", base=-2)
    assert adapter._validate_tsallis_mi(tsallis_est) is None
    assert adapter._validate_tsallis_cmi(tsallis_est) is None
    assert adapter._validate_tsallis_mi(SimpleNamespace(q=1.0, base=0)) is not None
    assert adapter._validate_tsallis_cmi(SimpleNamespace(q=1.0, base=1)) is not None
    assert adapter._force_cpu(SimpleNamespace()) is False
    assert adapter._force_cpu(SimpleNamespace(force_cpu=True)) is True

    prepared_mi = adapter._prepare_renyi_mi(estimator)
    assert isinstance(prepared_mi, adapter._PreparedRenyiMI)
    assert prepared_mi.rows == len(DATA)
    assert prepared_mi.k == 2
    assert prepared_mi.alpha == 1.5
    assert prepared_mi.noise_level == 0.0
    assert prepared_mi.noise_seed is None
    assert prepared_mi.minkowski_p == 2.0
    assert prepared_mi.workers == 1
    assert prepared_mi.force_cpu is False
    assert prepared_mi.series_wire == _variables_wire((DATA, OTHER))
    assert prepared_mi.series_wire[0][0][0] == int(DATA.ctypes.data)

    prepared_cmi = adapter._prepare_renyi_cmi(estimator)
    assert isinstance(prepared_cmi, adapter._PreparedRenyiCMI)
    assert prepared_cmi.rows == len(DATA)
    assert prepared_cmi.k == 2
    assert prepared_cmi.alpha == 1.5
    assert prepared_cmi.noise_level == 0.0
    assert prepared_cmi.noise_seed is None
    assert prepared_cmi.minkowski_p == 2.0
    assert prepared_cmi.workers == 1
    assert prepared_cmi.data_wire == _variables_wire((DATA, OTHER))
    assert prepared_cmi.cond_wire == _wire(THIRD)

    tsallis_mi = adapter._prepare_tsallis_mi(tsallis_est)
    assert isinstance(tsallis_mi, adapter._PreparedTsallisMI)
    assert tsallis_mi.q == 1.5
    assert tsallis_mi.workers == 1
    tsallis_cmi = adapter._prepare_tsallis_cmi(tsallis_est)
    assert isinstance(tsallis_cmi, adapter._PreparedTsallisCMI)
    assert tsallis_cmi.q == 1.5

    missing = SimpleNamespace(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        noise_level=0,
        rng=default_rng(42),
        _native_raw_inputs=lambda: None,
        _native_cond_input=lambda: None,
    )
    _assert_not_applicable_for_families(missing)

    one_var = _adapter_estimator("mi", _native_raw_inputs=lambda: (DATA,))
    assert adapter._prepare_renyi_mi(one_var) is NOT_APPLICABLE
    no_cond = _adapter_estimator("cmi", _native_cond_input=lambda: None)
    assert adapter._prepare_renyi_cmi(no_cond) is NOT_APPLICABLE
    bare = _adapter_estimator("mi", _native_raw_inputs=lambda: DATA)
    assert adapter._prepare_renyi_mi(bare) is NOT_APPLICABLE
    assert (
        adapter._prepare_renyi_cmi(
            _adapter_estimator("cmi", _native_raw_inputs=lambda: [DATA, OTHER])
        )
        is not NOT_APPLICABLE
    )

    raw_fallback = SimpleNamespace(data=(DATA,), cond=THIRD)
    assert adapter._raw_data(raw_fallback) is raw_fallback.data
    assert adapter._raw_cond(raw_fallback) is raw_fallback.cond
    assert adapter._raw_data(SimpleNamespace()) is None
    assert adapter._raw_cond(SimpleNamespace()) is None

    assert adapter._is_0d(array(1.0)) is True
    assert adapter._is_empty_rows(array([])) is True
    assert adapter._is_zero_column_nonempty(zeros((3, 0))) is True
    assert adapter._empty_rejection("Renyi MI").hard is False
    assert adapter._row_count_rejection((3, 3), "Renyi MI", conditional=False) is None
    assert adapter._row_count_rejection((3, 3), "Renyi MI", conditional=True) is None


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "value,match",
    [
        (0, "number of nearest neighbors"),
        (-1, "number of nearest neighbors"),
        (2.0, "number of nearest neighbors"),
        (0.5, "number of nearest neighbors"),
        (True, "number of nearest neighbors"),
    ],
)
def test_adapter_invalid_k_errors(role, family, value, match):
    estimator = _adapter_estimator(role, family, k=value)
    with pytest.raises(ValueError, match=match):
        PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [0, -1, None])
def test_adapter_invalid_alpha_q_errors(role, family, value):
    estimator = _adapter_estimator(role, family, **{_PARAM_NAMES[family]: value})
    with pytest.raises(ValueError, match="parameter"):
        PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [0.999, 0, -inf, nan])
def test_adapter_invalid_minkowski_errors(role, family, value):
    estimator = _adapter_estimator(role, family, minkowski_p=value)
    with pytest.raises(ValueError, match="Minkowski power parameter must be positive"):
        PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [-1, -1e-4, -inf])
def test_adapter_invalid_negative_noise_errors(role, family, value):
    estimator = _adapter_estimator(role, family, noise_level=value)
    with pytest.raises(ValueError, match="noise level must be non-negative"):
        PREPARERS[(family, role)](estimator)


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "value,fragment",
    [
        (nan, "non-finite"),
        (inf, "non-finite"),
        (10**400, "cannot represent"),
        (4.0, "gamma pole"),
    ],
)
def test_adapter_parameter_soft_policy_rejections(role, family, value, fragment):
    estimator = _adapter_estimator(role, family, **{_PARAM_NAMES[family]: value})
    issue = PREPARERS[(family, role)](estimator)
    assert isinstance(issue, DescriptorRejection), (family, role, value, issue)
    assert issue.hard is False
    assert fragment in issue.reason
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "override,fragment",
    [
        ({"noise_level": nan}, "non-finite noise_level"),
        ({"noise_level": inf}, "non-finite noise_level"),
        ({"noise_level": 10**400}, "cannot represent this noise_level"),
        ({"minkowski_p": 10**400}, "cannot represent this minkowski_p"),
    ],
)
def test_adapter_noise_and_metric_overflow_rejections(role, family, override, fragment):
    issue = PREPARERS[(family, role)](_adapter_estimator(role, family, **override))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert fragment in issue.reason
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_nonfinite_minkowski_stub_rejection(role, family):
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

    issue = PREPARERS[(family, role)](
        _adapter_estimator(role, family, minkowski_p=NanComparable())
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "non-finite minkowski_p" in issue.reason


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_unsupported_rng_rejection_and_zero_noise_skip(role, family):
    issue = PREPARERS[(family, role)](
        _adapter_estimator(role, family, noise_level=0.05, rng=object())
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "does not support this RNG" in issue.reason
    assert "using the Python backend instead" in issue.warning

    prepared = PREPARERS[(family, role)](
        _adapter_estimator(role, family, noise_level=0, rng=object())
    )
    assert not isinstance(prepared, DescriptorRejection)
    assert prepared.noise_seed is None


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_noise_seed_derivation_is_deterministic_and_advances(role, family):
    estimator = _adapter_estimator(role, family, noise_level=0.05, rng=default_rng(123))
    fresh = _adapter_estimator(role, family, noise_level=0.05, rng=default_rng(123))
    first = PREPARERS[(family, role)](estimator)
    same_seed = PREPARERS[(family, role)](fresh)
    second = PREPARERS[(family, role)](estimator)
    assert isinstance(first.noise_seed, int)
    assert first.noise_seed == same_seed.noise_seed
    assert second.noise_seed != first.noise_seed
    other = _adapter_estimator(role, family, noise_level=0.05, rng=default_rng(124))
    assert PREPARERS[(family, role)](other).noise_seed != first.noise_seed
    zero = PREPARERS[(family, role)](_adapter_estimator(role, family, noise_level=0))
    assert zero.noise_level == 0.0
    assert zero.noise_seed is None
    negative_zero = PREPARERS[(family, role)](
        _adapter_estimator(role, family, noise_level=-0.0)
    )
    assert negative_zero.noise_level == 0.0
    assert negative_zero.noise_seed is None
    false_noise = PREPARERS[(family, role)](
        _adapter_estimator(role, family, noise_level=False)
    )
    assert false_noise.noise_level == 0.0
    assert false_noise.noise_seed is None
    none_noise = PREPARERS[(family, role)](
        _adapter_estimator(role, family, noise_level=None)
    )
    assert none_noise.noise_level == 0.0
    assert none_noise.noise_seed is None


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "override",
    [
        {"_native_raw_inputs": lambda: (zeros((4, 33)), zeros((4, 1)))},
        {"_native_raw_inputs": lambda: (DATA, OTHER[:5])},
        {"_requested_workers": 1.5},
        {"minkowski_p": 10**400},
        {"noise_level": nan},
    ],
)
def test_adapter_seed_derivation_runs_after_all_non_rng_checks(role, family, override):
    attrs = {"noise_level": 0.05, "rng": ExplodingRng()}
    attrs.update(override)
    estimator = _adapter_estimator(role, family, **attrs)
    issue = PREPARERS[(family, role)](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [nan, 4.0])
def test_adapter_seed_derivation_runs_after_parameter_rejection(role, family, value):
    estimator = _adapter_estimator(
        role,
        family,
        noise_level=0.05,
        rng=ExplodingRng(),
        **{_PARAM_NAMES[family]: value},
    )
    issue = PREPARERS[(family, role)](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("label,overrides,fragment", MI_STRUCTURAL_POLICY_CASES)
def test_adapter_mi_soft_policy_rejections(family, label, overrides, fragment):
    issue = PREPARERS[(family, "mi")](_adapter_estimator("mi", family, **overrides))
    assert isinstance(issue, DescriptorRejection), (family, label, issue)
    assert issue.hard is False
    assert fragment in issue.reason
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("label,overrides,fragment", CMI_STRUCTURAL_POLICY_CASES)
def test_adapter_cmi_soft_policy_rejections(family, label, overrides, fragment):
    issue = PREPARERS[(family, "cmi")](_adapter_estimator("cmi", family, **overrides))
    assert isinstance(issue, DescriptorRejection), (family, label, issue)
    assert issue.hard is False
    assert fragment in issue.reason
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "measure,raw,cond",
    HARD_LAYOUT_CASES,
    ids=[
        "mi-noncontiguous",
        "cmi-cond-noncontiguous",
        "mi-3d",
        "cmi-cond-3d",
        "mi-foreign-f64",
        "cmi-cond-foreign-f64",
        "mi-foreign-i32",
        "cmi-cond-foreign-i32",
    ],
)
def test_adapter_hard_layout_rejections(family, measure, raw, cond):
    estimator = _adapter_estimator(
        measure,
        family,
        _native_raw_inputs=lambda: raw,
        _native_cond_input=lambda: cond,
    )
    issue = PREPARERS[(family, measure)](estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True


@pytest.mark.parametrize("role", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_tsallis_q_not_one_does_not_touch_base(role, family):
    class ExplodingBase:
        def __eq__(self, other):
            raise AssertionError("base must not be inspected")

        def __lt__(self, other):
            raise AssertionError("base must not be inspected")

    estimator = _adapter_estimator(role, "tsallis", base=ExplodingBase(), q=1.5)
    assert TSALLIS_VALIDATORS[role](estimator) is None
    assert adapter._tsallis_scale(estimator) == 1.0
    assert not isinstance(PREPARERS[("tsallis", role)](estimator), DescriptorRejection)


# --- Fake native protocol and snapshot safety -----------------------------


@pytest.mark.parametrize("label,data", MI_CASES, ids=[case[0] for case in MI_CASES])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_fake_native_protocol_mi_flow(fake_native, label, data, family, parameter):
    expected, _ = _python_estimate(
        "mi",
        data,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    fake_native.reset_calls()
    value, estimator = _estimate(
        "mi",
        data,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    assert isinstance(estimator, _ESTIMATOR_CLASSES[(family, "mi")])
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    calls = getattr(fake_native, f"{family}_mi_global_calls")
    assert calls == 1
    assert getattr(fake_native, f"{family}_cmi_global_calls") == 0
    assert getattr(fake_native, f"{family}_mi_args") == (
        3,
        parameter,
        math.e,
        0.0,
        2.0,
        None,
        None,
        False,
    )


@pytest.mark.parametrize(
    "label,data,cond", CMI_CASES, ids=[case[0] for case in CMI_CASES]
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_fake_native_protocol_cmi_flow(
    fake_native, label, data, cond, family, parameter
):
    expected, _ = _python_estimate(
        "cmi",
        data,
        cond=cond,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    fake_native.reset_calls()
    value, estimator = _estimate(
        "cmi",
        data,
        cond=cond,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    assert isinstance(estimator, _ESTIMATOR_CLASSES[(family, "cmi")])
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert getattr(fake_native, f"{family}_cmi_global_calls") == 1
    assert getattr(fake_native, f"{family}_mi_global_calls") == 0
    assert getattr(fake_native, f"{family}_cmi_args") == (
        3,
        parameter,
        math.e,
        0.0,
        2.0,
        None,
        None,
        False,
    )


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_fake_native_protocol_noise_seed_forwarding(
    fake_native, measure, data, cond, family
):
    def call(seed):
        return _estimate(
            measure,
            data,
            cond=cond,
            family=family,
            k=3,
            noise_level=0.05,
            seed=seed,
        )

    first, first_estimator = call(7)
    second, _ = call(7)
    other, _ = call(8)
    args = getattr(fake_native, f"{family}_{measure}_args")
    assert first_estimator.backend_used == "rust"
    assert args[3] == 0.05
    assert isinstance(args[5], int)
    assert args[5] != 0
    assert first == second
    assert first != other


@pytest.mark.parametrize(
    "measure,data,cond",
    [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)],
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("noise_level", [0, -0.0, False, None])
def test_fake_native_protocol_zero_noise_passes_no_seed(
    fake_native, measure, data, cond, family, noise_level
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        k=3,
        noise_level=0,
    )
    value, estimator = _estimate(
        measure,
        data,
        cond=cond,
        family=family,
        k=3,
        noise_level=noise_level,
    )
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    args = getattr(fake_native, f"{family}_{measure}_args")
    assert args[3] == 0.0
    assert args[5] is None


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_worker_and_force_cpu_forwarding(
    fake_native, measure, data, cond, family
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        k=2,
        noise_level=0,
    )
    estimator = _ESTIMATOR_CLASSES[(family, measure)](
        *data,
        k=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **_measure_kwargs(measure, cond),
    )
    estimator._requested_workers = 2
    estimator.force_cpu = True
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    args = getattr(fake_native, f"{family}_{measure}_args")
    assert args[-2] == 2
    assert args[-1] is True


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_worker_and_force_cpu_reach_real_native_binding(
    require_native, native_spy, measure, data, cond, family
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        k=2,
        noise_level=0,
    )
    estimator = _ESTIMATOR_CLASSES[(family, measure)](
        *data,
        k=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **_measure_kwargs(measure, cond),
    )
    estimator._requested_workers = 2
    estimator.force_cpu = True
    native_spy.reset()
    with _backend("rust"):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected)
    calls = _native_calls_named(native_spy, f"{family}_{measure}_global")
    assert len(calls) == 1
    assert calls[0][-2] == 2
    assert calls[0][-1] is True


@pytest.mark.parametrize("family", FAMILIES)
def test_native_mi_snapshot_reassignment_stale_free_with_fake_native(
    fake_native, family
):
    estimator_cls = _ESTIMATOR_CLASSES[(family, "mi")]
    estimator = estimator_cls(
        DATA, OTHER, k=3, base=2, noise_level=0, **{_PARAM_NAMES[family]: 1.5}
    )
    expected, _ = _python_estimate(
        "mi", (DATA, OTHER), family=family, parameter=1.5, k=3, base=2
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    estimator.res_global = None
    estimator.res_local = None
    estimator.data = (OTHER[:, None], DATA[:, None])
    swapped_expected, _ = _python_estimate(
        "mi", (OTHER, DATA), family=family, parameter=1.5, k=3, base=2
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(swapped_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
def test_native_cmi_snapshot_reassignment_stale_free_with_fake_native(
    fake_native, family
):
    estimator_cls = _ESTIMATOR_CLASSES[(family, "cmi")]
    estimator = estimator_cls(
        DATA,
        OTHER,
        cond=THIRD,
        k=3,
        base=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
    )
    expected, _ = _python_estimate(
        "cmi", (DATA, OTHER), cond=THIRD, family=family, parameter=1.5, k=3, base=2
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    estimator.res_global = None
    estimator.res_local = None
    estimator.data = (OTHER[:, None], DATA[:, None])
    estimator.cond = matrix_cond = RNG.normal(size=(len(DATA), 2))
    swapped_expected, _ = _python_estimate(
        "cmi",
        (OTHER, DATA),
        cond=matrix_cond,
        family=family,
        parameter=1.5,
        k=3,
        base=2,
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(swapped_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_snapshot_storage_updates_with_strided_raw_views(
    fake_native, measure, data, cond, family
):
    storage_x = array([99.0] * 48, dtype=float64)
    storage_y = array([88.0] * 48, dtype=float64)
    storage_x[::2] = RNG.normal(size=24)
    storage_y[::2] = RNG.normal(size=24)
    raw_x = storage_x[::2]
    raw_y = storage_y[::2]
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    kwargs = _measure_kwargs(measure, cond)
    estimator = estimator_cls(
        raw_x,
        raw_y,
        k=2,
        base=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    estimator.data = (estimator.data[1], estimator.data[0])
    swapped_data = (raw_y, raw_x)
    expected, _ = _python_estimate(
        measure,
        swapped_data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_x[::2] = RNG.normal(size=24)
    storage_y[::2] = RNG.normal(size=24)
    updated, _ = _python_estimate(
        measure,
        swapped_data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
    )
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ["reorder", "duplicate", "arity-change"])
def test_native_mi_snapshot_reorder_duplicate_and_arity(fake_native, family, mode):
    raw_first = DATA.copy()
    raw_second = OTHER.copy()
    estimator = _ESTIMATOR_CLASSES[(family, "mi")](
        raw_first,
        raw_second,
        k=2,
        base=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
    )
    new_third = RNG.normal(size=(len(DATA), 1))
    expected_data = _apply_snapshot_mode(estimator, mode, new_third)
    expected, _ = _python_estimate(
        "mi",
        expected_data,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
def test_native_cmi_snapshot_cond_reassignment_and_storage_updates(fake_native, family):
    storage_cond = array([77.0] * 48, dtype=float64)
    storage_cond[::2] = RNG.normal(size=24)
    raw_cond = storage_cond[::2]
    estimator = _ESTIMATOR_CLASSES[(family, "cmi")](
        DATA,
        OTHER,
        cond=raw_cond,
        k=2,
        base=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
    )
    estimator.cond = estimator.cond[:]
    expected, _ = _python_estimate(
        "cmi",
        (DATA, OTHER),
        cond=raw_cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"

    storage_cond[::2] = RNG.normal(size=24)
    updated, _ = _python_estimate(
        "cmi",
        (DATA, OTHER),
        cond=raw_cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
    )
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
    new_expected, _ = _python_estimate(
        "cmi",
        (DATA, OTHER),
        cond=new_cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
    )
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(new_expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_raw_inputs_direct_fallback_and_snapshot_branches(family, measure):
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    kwargs = _measure_kwargs(measure, THIRD)
    estimator = estimator_cls(
        DATA.copy(),
        OTHER.copy(),
        k=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    _assert_raw_data_branches(estimator)
    estimator.cond = THIRD
    _assert_cond_input_branches(estimator)


def test_native_mi_input_helpers_cover_direct_metadata_branches():
    assert native_mi_inputs(SimpleNamespace()) is None
    assert native_mi_inputs(SimpleNamespace(data=None)) is None
    assert native_mi_inputs(SimpleNamespace(data=DATA)) is None
    assert native_mi_inputs(SimpleNamespace(data=(DATA,))) is None
    assert native_mi_inputs(SimpleNamespace(data=(DATA, object()))) is None
    result = native_mi_inputs(SimpleNamespace(data=[DATA, OTHER]))
    assert isinstance(result, tuple)
    assert result[0] is DATA
    assert native_mi_cond_input(SimpleNamespace()) is None
    assert native_mi_cond_input(SimpleNamespace(cond=None)) is None
    assert native_mi_cond_input(SimpleNamespace(cond=[1.0, 2.0])) is None
    assert native_mi_cond_input(SimpleNamespace(cond=THIRD)) is THIRD


# --- Deleted attributes, statistical tests and local unavailability --------


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_deleted_data_fallback_and_restore(require_native, measure, family):
    python_outcome = _drop_attr_outcome(measure, family, "data", "python")
    auto_outcome = _drop_attr_outcome(measure, family, "data", "auto")
    assert python_outcome[1] == auto_outcome[1]
    assert python_outcome[0] is AttributeError
    rust_outcome = _drop_attr_outcome(measure, family, "data", "rust")
    assert rust_outcome[0] is UnsupportedBackendOperationError

    saved_estimator = _ESTIMATOR_CLASSES[(family, measure)](
        DATA,
        OTHER,
        k=3,
        noise_level=0,
        base=2,
        **{_PARAM_NAMES[family]: 1.5},
        **_measure_kwargs(measure, THIRD),
    )
    saved = saved_estimator.data
    del saved_estimator.data
    saved_estimator.data = saved
    expected, _ = _python_estimate(
        measure,
        (DATA, OTHER),
        cond=_cond_or_none(measure, THIRD),
        family=family,
        parameter=1.5,
        k=3,
        base=2,
    )
    with _backend("rust"):
        assert saved_estimator.global_val() == pytest.approx(expected)
    assert saved_estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
def test_native_deleted_cond_fallback_and_restore(require_native, family):
    python_outcome = _drop_attr_outcome("cmi", family, "cond", "python")
    auto_outcome = _drop_attr_outcome("cmi", family, "cond", "auto")
    assert python_outcome[1] == auto_outcome[1]
    assert python_outcome[0] is AttributeError
    rust_outcome = _drop_attr_outcome("cmi", family, "cond", "rust")
    assert rust_outcome[0] is UnsupportedBackendOperationError

    restored = _ESTIMATOR_CLASSES[(family, "cmi")](
        DATA,
        OTHER,
        cond=THIRD,
        k=3,
        noise_level=0,
        base=2,
        **{_PARAM_NAMES[family]: 1.5},
    )
    saved = restored.cond
    del restored.cond
    restored.cond = saved
    expected, _ = _python_estimate(
        "cmi",
        (DATA, OTHER),
        cond=THIRD,
        family=family,
        parameter=1.5,
        k=3,
        base=2,
    )
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_fake_native_cached_statistical_test_reuses_cached_global(
    fake_native, monkeypatch, measure, data, cond, family
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    estimator = estimator_cls(
        *data,
        k=3,
        base=2,
        noise_level=0.05,
        seed=8,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    with _backend("rust"):
        native_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    fake_native.reset_calls()
    monkeypatch.setattr(
        estimator,
        "calculate",
        lambda: (_ for _ in ()).throw(
            AssertionError("cached statistical_test recomputed observed value")
        ),
    )
    with _backend("auto"):
        result = estimator.statistical_test(method="permutation_test", n_tests=5)
    assert getattr(fake_native, f"{family}_mi_global_calls") == 0
    assert getattr(fake_native, f"{family}_cmi_global_calls") == 0
    assert result.observed_value == native_value
    assert estimator.backend_used == "rust"
    assert estimator.res_global == native_value
    assert estimator.res_local is None


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_fake_native_uncached_stochastic_statistical_test_stays_python(
    fake_native, measure, data, cond, family
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    native_estimator = estimator_cls(
        *data,
        k=3,
        base=2,
        noise_level=0.05,
        seed=13,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    reference = estimator_cls(
        *data,
        k=3,
        base=2,
        noise_level=0.05,
        seed=13,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    fake_native.reset_calls()
    with _backend("auto"):
        result = native_estimator.statistical_test(method="permutation_test", n_tests=5)
    with _backend("python"):
        reference_result = reference.statistical_test(
            method="permutation_test", n_tests=5
        )
    assert getattr(fake_native, f"{family}_mi_global_calls") == 0
    assert getattr(fake_native, f"{family}_cmi_global_calls") == 0
    assert native_estimator.backend_used is None
    assert native_estimator.res_global is None
    assert native_estimator.res_local is None
    assert result.observed_value == pytest.approx(reference_result.observed_value)
    assert result.p_value == pytest.approx(reference_result.p_value)
    assert_allclose(result.test_values, reference_result.test_values)
    with _backend("auto"):
        assert np.isfinite(native_estimator.global_val())
    assert native_estimator.backend_used == "rust"


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_local_unavailable_paths(
    require_native, native_spy, measure, data, cond, family
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=3,
        base=2,
    )
    with _backend("rust"):
        estimator = estimator_cls(
            *data,
            k=3,
            base=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
        assert_allclose(estimator.global_val(), expected)
        with pytest.raises(UnsupportedOperation) as error:
            estimator.local_vals()
        assert str(error.value) == (
            f"Local values are not available for {estimator.__class__.__name__}."
        )
        assert estimator.res_local is None
        assert estimator.res_global == pytest.approx(expected)

    with _backend("rust"):
        local_request = estimator_cls(
            *data,
            k=3,
            base=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
        local_request._calculate_requested(ResultRequest.LOCAL)
        assert local_request.backend_used == "rust"
        assert local_request.res_local is None
        assert local_request.res_global == pytest.approx(expected)
        assert local_request._local.state == "unavailable_estimator"
        with pytest.raises(UnsupportedOperation):
            local_request.local_vals()


# --- Real native capabilities and direct ABI ------------------------------


def test_native_renyi_tsallis_mi_cmi_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "mi.renyi.global",
        "cmi.renyi.global",
        "mi.tsallis.global",
        "cmi.tsallis.global",
    } <= capabilities
    assert all(
        callable(getattr(require_native, name))
        for name in (
            "renyi_mi_global",
            "renyi_cmi_global",
            "tsallis_mi_global",
            "tsallis_cmi_global",
        )
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("base", ["e", 2, 10])
@pytest.mark.parametrize("parameter", [1.0, 1.5])
@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (DATA, OTHER, THIRD), None),
        ("cmi", (DATA, OTHER, THIRD), FOURTH),
    ],
)
def test_native_direct_abi_values_scaling_and_worker_forwarding(
    require_native, family, base, parameter, measure, data, cond
):
    numeric_base = _numeric_base(base)
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=parameter,
        base=base,
        k=3,
    )
    assert _direct_call(
        require_native,
        family,
        measure,
        data=data,
        cond=cond,
        parameter=parameter,
        base=numeric_base,
        k=3,
        workers=1,
        force_cpu=True,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert _direct_call(
        require_native,
        family,
        measure,
        data=data,
        cond=cond,
        parameter=parameter,
        base=numeric_base,
        k=3,
        workers=-1,
        force_cpu=False,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
def test_native_direct_abi_strided_tuple_and_matrix_decoding(require_native, family):
    tuple_group = (DATA, OTHER)
    stack = np.column_stack(tuple_group)
    expected, _ = _python_estimate(
        "mi", (stack, THIRD), family=family, parameter=1.5, k=2
    )
    assert _direct_call(
        require_native,
        family,
        "mi",
        data=(tuple_group, THIRD),
        parameter=1.5,
        k=2,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)
    expected_matrix, _ = _python_estimate(
        "mi", (MATRIX_X, MATRIX_Y), family=family, parameter=1.5, k=2
    )
    assert _direct_call(
        require_native,
        family,
        "mi",
        data=(MATRIX_X, MATRIX_Y),
        parameter=1.5,
        k=2,
    ) == pytest.approx(expected_matrix, rel=1e-9, abs=1e-10)
    expected_strided, _ = _python_estimate(
        "cmi",
        (STRIDED_X, STRIDED_Y),
        cond=THIRD[::-1],
        family=family,
        parameter=1.5,
        k=2,
    )
    assert _direct_call(
        require_native,
        family,
        "cmi",
        data=(STRIDED_X, STRIDED_Y),
        cond=THIRD[::-1],
        parameter=1.5,
        k=2,
    ) == pytest.approx(expected_strided, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "dtype,values",
    [
        (bool_, [True, False, True, True, False, True, False] * 4),
        (int16, [-3, 0, 5, 5, -3, 1, 2] * 4),
        (uint64, [0, 2**40, 2**40 + 1, 0, 2**40, 1, 3] * 4),
        (float32, [0.1, 0.7, -0.2, 0.7, 0.1, -0.5, 0.4] * 4),
    ],
)
def test_native_direct_abi_dtype_decoding(require_native, family, dtype, values):
    native_data = array(values, dtype=dtype)
    other_data = native_data[::-1]
    expected, _ = _python_estimate(
        "mi", (native_data, other_data), family=family, parameter=1.5, k=2
    )
    assert _direct_call(
        require_native,
        family,
        "mi",
        data=(native_data, other_data),
        parameter=1.5,
        k=2,
    ) == pytest.approx(expected, rel=1e-6, abs=1e-7)


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("base", [0.0, 1.0, -2.0, nan, inf])
def test_native_direct_tsallis_ignores_invalid_base_q_not_one(
    require_native, measure, data, cond, base
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family="tsallis",
        parameter=1.5,
        base="e",
        k=3,
    )
    assert _direct_call(
        require_native,
        "tsallis",
        measure,
        data=data,
        cond=cond,
        parameter=1.5,
        base=base,
        k=3,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("base", [0.0, 1.0, -2.0, nan, inf])
def test_native_direct_renyi_and_tsallis_q_one_reject_invalid_base(
    require_native, measure, data, cond, family, base
):
    parameter = _parameter_for_family(family)
    with pytest.raises(ValueError, match="Logarithm base must be finite"):
        _direct_call(
            require_native,
            family,
            measure,
            data=data,
            cond=cond,
            parameter=parameter,
            base=base,
            k=3,
        )


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_direct_abi_noise_is_seeded_and_deterministic(
    require_native, family, measure, data, cond
):
    first = _direct_call(
        require_native,
        family,
        measure,
        data=data,
        cond=cond,
        parameter=1.5,
        k=3,
        noise_level=0.05,
        noise_seed=42,
    )
    second = _direct_call(
        require_native,
        family,
        measure,
        data=data,
        cond=cond,
        parameter=1.5,
        k=3,
        noise_level=0.05,
        noise_seed=42,
    )
    other = _direct_call(
        require_native,
        family,
        measure,
        data=data,
        cond=cond,
        parameter=1.5,
        k=3,
        noise_level=0.05,
        noise_seed=43,
    )
    no_noise = _direct_call(
        require_native,
        family,
        measure,
        data=data,
        cond=cond,
        parameter=1.5,
        k=3,
        noise_level=0.0,
    )
    assert first == second
    assert first != other
    assert first != pytest.approx(no_noise)


@pytest.mark.parametrize("family", FAMILIES)
def test_native_direct_abi_validation_errors(require_native, family):
    param = 1.5
    groups = _variables_wire((DATA, OTHER))
    cond_wire = _wire(THIRD)
    mi_fn = getattr(require_native, f"{family}_mi_global")
    cmi_fn = getattr(require_native, f"{family}_cmi_global")
    with pytest.raises(ValueError, match="number of nearest neighbors"):
        mi_fn(groups, 0, param, math.e, 0.0, 2.0)
    with pytest.raises(ValueError, match="positive"):
        mi_fn(groups, 2, 0.0, math.e, 0.0, 2.0)
    with pytest.raises(ValueError, match="Minkowski power parameter"):
        mi_fn(groups, 2, param, math.e, 0.0, 0.5)
    with pytest.raises(ValueError, match="noise level must be finite"):
        mi_fn(groups, 2, param, math.e, -0.1, 2.0)
    with pytest.raises(ValueError, match="Invalid number of workers"):
        mi_fn(groups, 2, param, math.e, 0.0, 2.0, None, 0)
    with pytest.raises(
        ValueError,
        match="number of nearest neighbors must be smaller than the number of data points",
    ):
        mi_fn(
            _variables_wire((array([1.0]), array([2.0]))),
            1,
            param,
            math.e,
            0.0,
            2.0,
        )
    with pytest.raises(ValueError, match="same number of rows"):
        mi_fn(_variables_wire((DATA, OTHER[:5])), 2, param, math.e, 0.0, 2.0)
    with pytest.raises(ValueError, match="at least 2 data array"):
        mi_fn((_wire(DATA),), 2, param, math.e, 0.0, 2.0)
    with pytest.raises(ValueError, match="data must be finite"):
        mi_fn(
            _variables_wire((array([1.0, nan, 2.0]), array([1.0, 2.0, 3.0]))),
            1,
            param,
            math.e,
            0.0,
            2.0,
        )
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        mi_fn(
            _variables_wire((zeros((4, 32)), zeros((4, 1)))),
            1,
            param,
            math.e,
            0.0,
            2.0,
        )
    with pytest.raises(ValueError, match="requires non-empty data"):
        mi_fn(
            (((0, 0, 1, 11, 8, 0),), ((0, 0, 1, 11, 8, 0),)),
            1,
            param,
            math.e,
            0.0,
            2.0,
        )
    with pytest.raises(ValueError, match="at least 2 data array"):
        cmi_fn((_wire(DATA),), cond_wire, 2, param, math.e, 0.0, 2.0)
    with pytest.raises(ValueError, match="same number of rows"):
        cmi_fn(groups, _wire(THIRD[:5]), 2, param, math.e, 0.0, 2.0)
    bad_cond = array(THIRD, dtype=float64)
    bad_cond[2] = inf
    with pytest.raises(ValueError, match="data must be finite"):
        cmi_fn(groups, _wire(bad_cond), 2, param, math.e, 0.0, 2.0)
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        cmi_fn(
            _variables_wire((zeros((4, 30)), zeros((4, 1)))),
            _wire(zeros((4, 2))),
            1,
            param,
            math.e,
            0.0,
            2.0,
        )


# --- Public API parity ----------------------------------------------------


@pytest.mark.parametrize("label,data", MI_CASES, ids=[case[0] for case in MI_CASES])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_native_mi_parity_arbitrary_variables(
    require_native, native_spy, prep_guard, label, data, family, parameter
):
    expected, _ = _python_estimate(
        "mi",
        data,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_estimate(
        "mi",
        data,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix(f"{family}_mi_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize(
    "label,data,cond", CMI_CASES, ids=[case[0] for case in CMI_CASES]
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_native_cmi_parity_generalized_variables_and_conditions(
    require_native, native_spy, prep_guard, label, data, cond, family, parameter
):
    expected, _ = _python_estimate(
        "cmi",
        data,
        cond=cond,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    guard = prep_guard()
    native_spy.reset()
    value, estimator = _native_estimate(
        "cmi",
        data,
        cond=cond,
        family=family,
        parameter=parameter,
        k=3,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix(f"{family}_cmi_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_native_mi_cmi_parity_k_and_bases(require_native, measure, family, k, base):
    data = (DATA, OTHER)
    cond = _cond_or_none(measure, THIRD)
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=k,
        base=base,
    )
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=k,
        base=base,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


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
@pytest.mark.parametrize("family", FAMILIES)
def test_native_mi_cmi_offset_and_normalize_parity(
    require_native, measure, kwargs, expected_length, family
):
    data = (DATA, OTHER)
    cond = _cond_or_none(measure, THIRD)
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
        **kwargs,
    )
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
        base=2,
        **kwargs,
    )
    assert estimator.backend_used == "rust"
    assert len(estimator.data[0]) == expected_length
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_mi_cmi_supported_dtypes_parity(require_native, dtype, measure, family):
    data, cond = _dtype_payload(measure, dtype)
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "label,measure,data,cond",
    STRIDED_RESULTS,
    ids=[case[0] for case in STRIDED_RESULTS],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_mi_cmi_strided_views_parity(
    require_native, prep_guard, label, measure, data, cond, family
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    guard = prep_guard()
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("total_dimension", [2, 8, 16, 31, 32])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_mi_runtime_dimensions_up_to_32(
    require_native, prep_guard, total_dimension, family
):
    x_columns = max(1, total_dimension // 2)
    y_columns = total_dimension - x_columns
    x = RNG.normal(size=(12, x_columns))
    y = RNG.normal(size=(12, y_columns))
    expected, _ = _python_estimate("mi", (x, y), family=family, parameter=1.5, k=2)
    guard = prep_guard()
    value, estimator = _native_estimate("mi", (x, y), family=family, parameter=1.5, k=2)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("total_dimension", [4, 8, 16, 31, 32])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_cmi_runtime_dimensions_up_to_32(
    require_native, prep_guard, total_dimension, family
):
    x1 = RNG.normal(size=(12, 1))
    x2 = RNG.normal(size=(12, 1))
    x3 = RNG.normal(size=(12, 1))
    cond = RNG.normal(size=(12, total_dimension - 3))
    expected, _ = _python_estimate(
        "cmi", (x1, x2, x3), cond=cond, family=family, parameter=1.5, k=2
    )
    guard = prep_guard()
    value, estimator = _native_estimate(
        "cmi", (x1, x2, x3), cond=cond, family=family, parameter=1.5, k=2
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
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
def test_native_mi_cmi_degenerate_zero_distance_parity(
    require_native, family, measure, data, cond
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", [1, 2, 4])
def test_native_mi_cmi_exact_k_plus_one_zero_branch(require_native, measure, family, k):
    data = (array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]), OTHER[:8])
    cond = _cond_or_none(measure, THIRD[:8])
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=float(k + 1),
        k=k,
        base=2,
    )
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=float(k + 1),
        k=k,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("base", [0, 1, -2, nan, inf, True])
def test_native_tsallis_q_not_one_ignores_invalid_base_public(
    require_native, measure, base
):
    data = (DATA, OTHER)
    cond = _cond_or_none(measure, THIRD)
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family="tsallis",
        parameter=1.5,
        base=base,
        k=2,
    )
    value, estimator = _native_estimate(
        measure,
        data,
        cond=cond,
        family="tsallis",
        parameter=1.5,
        base=base,
        k=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("approach", ["renyi", "tsallis"])
@pytest.mark.parametrize("base", [0, 1, -2, nan, inf, True])
def test_native_invalid_base_falls_back_or_raises(monkeypatch, measure, approach, base):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())
    parameter = _parameter_for_family(approach)
    cond = _cond_or_none(measure, THIRD)

    def run(backend):
        return _estimate(
            measure,
            (DATA, OTHER),
            cond=cond,
            family=approach,
            parameter=parameter,
            base=base,
            k=2,
            backend=backend,
        )[0]

    _assert_outcome_matches(
        _outcome("auto", lambda: run("auto")), _outcome("python", lambda: run("python"))
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="positive base"),
    ):
        run("rust")


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [4.0, 7.0])
def test_native_integer_parameter_pole_falls_back_or_raises(
    monkeypatch, measure, family, parameter
):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())
    cond = _cond_or_none(measure, THIRD)

    def run():
        return _estimate(
            measure,
            (DATA, OTHER),
            cond=cond,
            family=family,
            parameter=parameter,
            k=2,
        )[0]

    _assert_outcome_matches(_outcome("auto", run), _outcome("python", run))
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="gamma pole"),
    ):
        run()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("parameter", [nan, inf])
def test_native_nonfinite_parameter_falls_back_or_raises(
    monkeypatch, measure, family, parameter
):
    monkeypatch.setattr(common, "load_native", lambda: FakeLazyNative())
    cond = _cond_or_none(measure, THIRD)

    def run():
        return _estimate(
            measure,
            (DATA, OTHER),
            cond=cond,
            family=family,
            parameter=parameter,
            k=2,
        )[0]

    _assert_outcome_matches(_outcome("auto", run), _outcome("python", run))
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite"),
    ):
        run()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_missing_extension_falls_back_or_raises(monkeypatch, measure, family):
    monkeypatch.setattr(common, "load_native", lambda: None)
    cond = _cond_or_none(measure, THIRD)
    expected, _ = _python_estimate(
        measure,
        (DATA, OTHER),
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    with _backend("auto"):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        )
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(BackendUnavailableError):
        _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_missing_global_capability_falls_back_or_raises(
    monkeypatch, measure, family
):
    native = _missing_capability_native(family, measure)
    monkeypatch.setattr(common, "load_native", lambda: native)
    cond = _cond_or_none(measure, THIRD)
    expected, _ = _python_estimate(
        measure,
        (DATA, OTHER),
        cond=cond,
        family=family,
        parameter=1.5,
        k=2,
    )
    with _backend("auto"):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        )
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_runtime_errors_not_retried_under_auto(monkeypatch, measure, family):
    class BrokenNative(FakeLazyNative):
        @staticmethod
        def renyi_mi_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

        @staticmethod
        def renyi_cmi_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

        @staticmethod
        def tsallis_mi_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

        @staticmethod
        def tsallis_cmi_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with _backend("auto"):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, THIRD),
        )
        with pytest.raises(RuntimeError, match="renyi tsallis native failure"):
            estimator.global_val()
        assert estimator.backend_used is None


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_invalid_reassigned_data_falls_back_or_raises(
    fake_native, measure, family
):
    kwargs = _measure_kwargs(measure, THIRD)

    def run(backend):
        with _backend(backend):
            try:
                estimator = _ESTIMATOR_CLASSES[(family, measure)](
                    DATA,
                    OTHER,
                    k=3,
                    noise_level=0,
                    **{_PARAM_NAMES[family]: 1.5},
                    **_measure_kwargs(measure, THIRD),
                )
                estimator.data = (DATA[:10], OTHER[:9])
                return ("ok", estimator.global_val())
            except Exception as error:  # noqa: BLE001
                return (type(error), str(error))

    _assert_outcome_matches(run("auto"), run("python"))
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=3,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
        estimator.data = (DATA[:10], OTHER[:9])
        estimator.global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("k", 0, "number of nearest neighbors"),
        ("noise_level", -1, "noise level must be non-negative"),
    ],
)
def test_native_mutated_invalid_parameter_policy(
    require_native, measure, family, attribute, value, match
):
    kwargs = _measure_kwargs(measure, THIRD)
    estimator = _ESTIMATOR_CLASSES[(family, measure)](
        DATA,
        OTHER,
        k=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    setattr(estimator, attribute, value)
    with _backend("rust"), pytest.raises(ValueError, match=match):
        estimator.global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [0, -1])
def test_native_mutated_parameter_matches_python_outcome(
    require_native, measure, family, value
):
    _assert_outcome_matches(
        _mutated_parameter_outcome(measure, family, value, "auto"),
        _mutated_parameter_outcome(measure, family, value, "python"),
    )
    with _backend("rust"), pytest.raises(ValueError, match="parameter"):
        _raise_mutated_parameter(
            _ESTIMATOR_CLASSES[(family, measure)],
            {_PARAM_NAMES[family]: 1.5},
            measure,
            THIRD,
            _PARAM_NAMES[family],
            value,
        )


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_mutated_nonfinite_noise_policy(require_native, caplog, measure, family):
    def outcome_for(value, backend):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, THIRD),
        )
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
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, THIRD),
        )
        estimator.noise_level = nan
        estimator.global_val()


@pytest.mark.parametrize("measure,location", NONFINITE_CASES)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_nonfinite_values_rejected_without_fallback(
    native_spy, measure, location, family, bad_value, backend
):
    values, cond_value, kwargs = _nonfinite_payload(measure, location, bad_value)
    native_spy.reset()
    with _backend(backend):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            *values,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
        with pytest.raises(
            ValueError, match="data must be finite, check for nan or inf values"
        ):
            estimator.global_val()
        assert estimator.backend_used is None
    assert native_spy.count_suffix(f"{family}_{measure}_global") >= 1


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b", "a"] * 8, dtype="<U1"),
        array(["a", "b", "a"] * 8, dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j] * 8, dtype=complex128),
    ],
    ids=["unicode", "object", "complex"],
)
def test_native_non_numeric_dtype_soft_fallback(
    require_native, native_spy, caplog, measure, family, bad_value
):
    python_outcome = _non_numeric_outcome(measure, family, bad_value, "python")
    caplog.clear()
    native_spy.reset()
    with caplog.at_level("WARNING"):
        auto_outcome = _non_numeric_outcome(measure, family, bad_value, "auto")
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert native_spy.calls == []
    assert any(
        "does not support dtype" in record.getMessage()
        and "using the Python backend instead" in record.getMessage()
        for record in caplog.records
    )
    data, kwargs = _non_numeric_payload(measure, bad_value)
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        _ESTIMATOR_CLASSES[(family, measure)](
            *data,
            k=1,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("family", FAMILIES)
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
        "cmi-cond-foreign-i32",
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_hard_layout_errors(
    native_spy, family, measure, bad_data, bad_cond, backend
):
    kwargs = _measure_kwargs(measure, bad_cond)
    native_spy.reset()
    with (
        _backend(backend),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        _ESTIMATOR_CLASSES[(family, measure)](
            *bad_data,
            k=1,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        ).global_val()
    assert native_spy.calls == []


@pytest.mark.parametrize(
    "label,measure,call",
    DIMENSION_ABOVE_32_CASES,
    ids=[case[0] for case in DIMENSION_ABOVE_32_CASES],
)
def test_native_mi_cmi_dimensions_above_32_soft_fallback(
    require_native, native_spy, caplog, label, measure, call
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


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"k": 0}, "The number of nearest neighbors"),
        ({"k": 0.5}, "The number of nearest neighbors"),
        ({"k": -1}, "The number of nearest neighbors"),
        ({"k": 1.0}, "The number of nearest neighbors"),
        ({"k": True}, "The number of nearest neighbors"),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_invalid_constructor_k(measure, family, kwargs, match, backend):
    with _backend(backend), pytest.raises(ValueError, match=match):
        _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, THIRD),
            **kwargs,
        )


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [0, -1, None])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_invalid_constructor_parameter(measure, family, value, backend):
    with _backend(backend), pytest.raises(ValueError, match="parameter"):
        _ESTIMATOR_CLASSES[(family, measure)](
            DATA,
            OTHER,
            k=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: value},
            **_measure_kwargs(measure, THIRD),
        )


def _constructor_requirement_cases():
    cases = []
    for family in FAMILIES:
        mi_cls = _ESTIMATOR_CLASSES[(family, "mi")]
        cmi_cls = _ESTIMATOR_CLASSES[(family, "cmi")]
        base_kwargs = {"k": 2, "noise_level": 0, _PARAM_NAMES[family]: 1.5}
        specs = (
            (
                "mi-requires-two",
                mi_cls,
                (DATA,),
                {},
                "At least two data arrays are required for MI estimation",
            ),
            (
                "cmi-requires-cond",
                cmi_cls,
                (DATA, OTHER),
                {},
                "Conditional data must be provided for CMI estimation",
            ),
            (
                "cmi-requires-two",
                cmi_cls,
                (DATA,),
                {"cond": THIRD},
                "At least two data arrays are required for CMI estimation",
            ),
            ("mi-row-mismatch", mi_cls, (DATA, OTHER[:5]), {}, "same first dimension"),
            (
                "cmi-data-length",
                cmi_cls,
                (DATA, OTHER[:5]),
                {"cond": THIRD},
                "same length",
            ),
            (
                "cmi-cond-length",
                cmi_cls,
                (DATA, OTHER),
                {"cond": THIRD[:5]},
                "same length",
            ),
            (
                "mi-multi-offset",
                mi_cls,
                (DATA, OTHER, THIRD),
                {"offset": 1},
                "Offset is only supported for two data arrays",
            ),
            (
                "cmi-offset",
                cmi_cls,
                (DATA, OTHER),
                {"cond": THIRD, "offset": 1},
                "Offset is not supported for CMI estimation",
            ),
            (
                "mi-normalize-2d",
                mi_cls,
                (MATRIX_X, OTHER),
                {"normalize": True},
                "Data arrays must be 1D for normalization.",
            ),
            (
                "cmi-normalize-2d",
                cmi_cls,
                (DATA, OTHER),
                {"cond": MATRIX_Z, "normalize": True},
                "Data arrays must be 1D for normalization.",
            ),
            (
                "cmi-cond-tuple-length",
                cmi_cls,
                (DATA, OTHER),
                {"cond": (THIRD, FOURTH)},
                "same length",
            ),
        )
        for label, cls, args, extra, match in specs:
            kwargs = {**base_kwargs, **extra}
            cases.append(
                (
                    f"{family}-{label}",
                    lambda cls=cls, args=args, kwargs=kwargs: cls(*args, **kwargs),
                    match,
                )
            )
    return tuple(cases)


_CONSTRUCTOR_REQUIREMENT_CASES = _constructor_requirement_cases()


@pytest.mark.parametrize(
    "case_id,call,match",
    _CONSTRUCTOR_REQUIREMENT_CASES,
    ids=[case[0] for case in _CONSTRUCTOR_REQUIREMENT_CASES],
)
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_mi_cmi_constructor_requirements_match_python(
    case_id, call, match, backend
):
    with _backend(backend), pytest.raises(ValueError, match=match):
        call()


# --- Noise policy ---------------------------------------------------------


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("noise_level", [0, -0.0, False, None])
def test_native_zero_noise_passes_no_seed_and_does_not_draw(
    require_native, native_spy, measure, data, cond, family, noise_level
):
    expected, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=3,
        noise_level=0,
    )
    estimator = _ESTIMATOR_CLASSES[(family, measure)](
        *data,
        k=3,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **_measure_kwargs(measure, cond),
    )
    estimator.noise_level = noise_level
    estimator.rng = ExplodingRng()
    native_spy.reset()
    with _backend("rust"):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    calls = _native_calls_named(native_spy, f"{family}_{measure}_global")
    assert len(calls) == 1
    noise_index, seed_index = _noise_indices(measure)
    assert calls[0][noise_index] == 0.0
    assert calls[0][seed_index] is None


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_nonzero_noise_seeded_is_deterministic(
    require_native, measure, data, cond, family
):
    no_noise, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        family=family,
        parameter=1.5,
        k=3,
        noise_level=0,
    )
    first, first_estimator = _run_seeded_noise_estimate(measure, data, cond, family, 42)
    second, _ = _run_seeded_noise_estimate(measure, data, cond, family, 42)
    other, _ = _run_seeded_noise_estimate(measure, data, cond, family, 43)
    assert first_estimator.backend_used == "rust"
    assert first == second
    assert first != other
    assert first != pytest.approx(no_noise)

    with _backend("rust"):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            *data,
            k=3,
            noise_level=0.05,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        )
        estimator.rng = default_rng(42)
        first_call = estimator.global_val()
        state_after_first = estimator.rng.bit_generator.state
        estimator.res_global = None
        estimator.res_local = None
        second_call = estimator.global_val()
        state_after_second = estimator.rng.bit_generator.state
    assert first_call == first
    assert second_call != first_call
    assert state_after_first != state_after_second


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_noise_does_not_use_python_normal_stream(
    require_native, measure, data, cond, family
):
    class ForbiddenNormalRng:
        def __init__(self, rng):
            self._rng = rng

        def integers(self, *args, **kwargs):
            return self._rng.integers(*args, **kwargs)

        def randint(self, *args, **kwargs):
            return self._rng.randint(*args, **kwargs)

        @staticmethod
        def normal(*args, **kwargs):
            raise AssertionError("Python RNG normal must not be used natively")

    with _backend("rust"):
        estimator = _ESTIMATOR_CLASSES[(family, measure)](
            *data,
            k=3,
            noise_level=0.05,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        )
        estimator.rng = ForbiddenNormalRng(default_rng(42))
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(value)


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_legacy_randomstate_noise_advances_and_reproduces(
    require_native, measure, data, cond, family
):
    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]

    def estimate(seed):
        with _backend("rust"):
            estimator = estimator_cls(
                *data,
                k=3,
                noise_level=0.05,
                **{_PARAM_NAMES[family]: 1.5},
                **kwargs,
            )
            estimator.rng = RandomState(seed)
            return estimator.global_val(), estimator

    first, first_estimator = estimate(42)
    second, _ = estimate(42)
    other, _ = estimate(43)
    assert first_estimator.backend_used == "rust"
    assert first == second
    assert first != other

    with _backend("rust"):
        estimator = estimator_cls(
            *data,
            k=3,
            noise_level=0.05,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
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
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_unsupported_rng_soft_fallback_and_rust_error(
    require_native, caplog, measure, data, cond, family
):
    class NormalOnlyRng:
        def normal(self, loc, scale, size):
            return np.zeros(size, dtype=float)

    kwargs = _measure_kwargs(measure, cond)
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]

    def estimate(backend):
        with _backend(backend):
            estimator = estimator_cls(
                *data,
                k=3,
                noise_level=0.05,
                **{_PARAM_NAMES[family]: 1.5},
                **kwargs,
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
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="does not support this RNG"
        ),
    ):
        estimator = estimator_cls(
            *data,
            k=3,
            noise_level=0.05,
            **{_PARAM_NAMES[family]: 1.5},
            **kwargs,
        )
        estimator.rng = NormalOnlyRng()
        estimator.global_val()


@pytest.mark.parametrize(
    "measure,data,cond",
    [
        ("mi", (zeros((6, 33)), zeros((6, 1))), None),
        ("cmi", (zeros((6, 33)), zeros((6, 1))), zeros((6, 1))),
    ],
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_soft_fallback_with_noise_preserves_rng_stream(
    require_native, caplog, measure, data, cond, family
):
    kwargs = _measure_kwargs(measure, cond)

    def run(backend):
        with _backend(backend):
            estimator = _ESTIMATOR_CLASSES[(family, measure)](
                *data,
                k=2,
                noise_level=0.05,
                **{_PARAM_NAMES[family]: 1.5},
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
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("noise_level", [0, 0.05])
def test_native_input_immutability(
    require_native, measure, data, cond, family, noise_level
):
    values, cond_value = _float_payload(data, cond)
    before = [item.copy() for item in values]
    cond_before = _copy_optional_cond(cond_value)
    kwargs = _measure_kwargs(measure, cond_value)
    estimator = _ESTIMATOR_CLASSES[(family, measure)](
        *values,
        k=2,
        noise_level=noise_level,
        seed=42,
        **{_PARAM_NAMES[family]: 1.5},
        **kwargs,
    )
    with _backend("rust"):
        estimator.global_val()
    _assert_values_unchanged(values, before)
    _assert_cond_unchanged(cond_value, cond_before)


@pytest.mark.parametrize(
    "measure,data,cond", [("mi", (DATA, OTHER), None), ("cmi", (DATA, OTHER), THIRD)]
)
@pytest.mark.parametrize("family", FAMILIES)
def test_native_data_and_cond_attributes_preserved(
    require_native, measure, data, cond, family
):
    estimator = _ESTIMATOR_CLASSES[(family, measure)](
        *data,
        k=2,
        noise_level=0,
        **{_PARAM_NAMES[family]: 1.5},
        **_measure_kwargs(measure, cond),
    )
    data_before = estimator.data
    cond_before = _cond_attribute(estimator, measure)
    with _backend("rust"):
        estimator.global_val()
    assert estimator.data is data_before
    _assert_cond_attributes_preserved(estimator, measure, cond_before)
    with _backend("python"):
        estimator.res_global = None
        estimator.res_local = None
        estimator.global_val()
    assert estimator.data is data_before
    _assert_cond_attributes_preserved(estimator, measure, cond_before)


# --- Structural preparation guards ----------------------------------------


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("family", FAMILIES)
def test_native_mi_cmi_global_path_avoids_prep_and_python_calculate(
    require_native, native_spy, prep_guard, monkeypatch, measure, family
):
    cond = _cond_or_none(measure, THIRD)
    expected, _ = _python_estimate(
        measure,
        (DATA, OTHER),
        cond=cond,
        family=family,
        parameter=1.5,
        k=3,
        base=2,
    )
    estimator_cls = _ESTIMATOR_CLASSES[(family, measure)]

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python calculation path")

    monkeypatch.setattr(estimator_cls, "_calculate", fail)
    guard = prep_guard()
    native_spy.reset()
    with _backend("rust"):
        estimator = estimator_cls(
            DATA,
            OTHER,
            k=3,
            base=2,
            noise_level=0,
            **{_PARAM_NAMES[family]: 1.5},
            **_measure_kwargs(measure, cond),
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix(f"{family}_{measure}_global") == 1
    assert guard.calls == []
    cached = estimator.global_val()
    assert cached == pytest.approx(value)
    assert native_spy.count_suffix(f"{family}_{measure}_global") == 1
    assert guard.calls == []
