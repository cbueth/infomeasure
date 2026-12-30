"""Real-extension and protocol tests for native Rényi/Tsallis TE/CTE."""

from contextlib import contextmanager
import copy
from io import UnsupportedOperation
import logging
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
from infomeasure.backends import expfam_renyi_tsallis_te_cte as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import NOT_APPLICABLE
from infomeasure.estimators.transfer_entropy.renyi import (
    RenyiCTEEstimator,
    RenyiTEEstimator,
)
from infomeasure.estimators.transfer_entropy.tsallis import (
    TsallisCTEEstimator,
    TsallisTEEstimator,
)
from infomeasure.estimators.utils.array import (
    capture_transfer_inputs,
    current_native_input,
    ndarray_metadata_key,
)
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

RNG = np.random.default_rng(20261231)
N = 32
SOURCE = RNG.normal(size=N)
DEST = 0.6 * np.roll(SOURCE, 1) + RNG.normal(scale=0.7, size=N)
DEST[0] = RNG.normal()
COND = 0.4 * DEST + RNG.normal(scale=0.8, size=N)
MATRIX_SOURCE = np.column_stack((SOURCE, COND))
MATRIX_DEST = np.column_stack((DEST, SOURCE))
MATRIX_COND = np.column_stack((COND, DEST))
NON_CONTIGUOUS_2D = np.asarray(MATRIX_SOURCE, dtype=float64)[:, ::2]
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
KINDS = ("te", "cte")
_PARAM_NAMES = {"renyi": "alpha", "tsallis": "q"}
TE_POSITIVE_ERROR = (
    "src_hist_len, dest_hist_len, and step_size must be positive integers."
)
CTE_POSITIVE_ERROR = (
    "src_hist_len, dest_hist_len, cond_hist_len, and step_size "
    "must be positive integers."
)
TE_HISTORY_ERROR = (
    "The history demanded by the source and destination data "
    "is greater than the length of the data and results in empty arrays."
)
CTE_HISTORY_ERROR = (
    "The history demanded by the source, destination, and condition data "
    "is greater than the length of the data and results in empty arrays."
)
TE_STEP_WARNING = (
    "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
    "having ``step_size`` > 1 does not impact the TE calculation."
)
CTE_STEP_WARNING = (
    "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` are 1, "
    "having ``step_size`` > 1 does not impact the TE calculation."
)
_DEFAULT_COND = object()
_ESTIMATOR_CLASSES = {
    ("renyi", "te"): RenyiTEEstimator,
    ("renyi", "cte"): RenyiCTEEstimator,
    ("tsallis", "te"): TsallisTEEstimator,
    ("tsallis", "cte"): TsallisCTEEstimator,
}
PREPARERS = {
    ("renyi", "te"): adapter._prepare_renyi_te,
    ("renyi", "cte"): adapter._prepare_renyi_cte,
    ("tsallis", "te"): adapter._prepare_tsallis_te,
    ("tsallis", "cte"): adapter._prepare_tsallis_cte,
}
VALIDATORS = {
    ("renyi", "te"): adapter._validate_renyi_te,
    ("renyi", "cte"): adapter._validate_renyi_cte,
    ("tsallis", "te"): adapter._validate_tsallis_te,
    ("tsallis", "cte"): adapter._validate_tsallis_cte,
}
_TRANSFER_CASES = (
    ("te", (SOURCE, DEST), None),
    ("cte", (SOURCE, DEST), COND),
    ("te", (MATRIX_SOURCE, MATRIX_DEST), None),
    ("cte", (MATRIX_SOURCE, MATRIX_DEST), MATRIX_COND),
)
_HISTORY_CASES = (
    {},
    {"src_hist_len": 2, "dest_hist_len": 2, "cond_hist_len": 2, "step_size": 2},
    {"src_hist_len": 3, "dest_hist_len": 1, "cond_hist_len": 2, "step_size": 3},
    {"src_hist_len": 2, "dest_hist_len": 1, "cond_hist_len": 3, "step_size": 1},
)
_HISTORY_FIELDS = (
    ("te", "src_hist_len"),
    ("te", "dest_hist_len"),
    ("te", "step_size"),
    ("cte", "src_hist_len"),
    ("cte", "dest_hist_len"),
    ("cte", "cond_hist_len"),
    ("cte", "step_size"),
)


@contextmanager
def _backend(name):
    with warnings.catch_warnings(), im.backend(name):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _make_estimator(
    family,
    kind,
    source=SOURCE,
    dest=DEST,
    cond=_DEFAULT_COND,
    *,
    parameter=1.5,
    **kwargs,
):
    kwargs.setdefault("noise_level", 0)
    if kind == "cte":
        kwargs["cond"] = COND if cond is _DEFAULT_COND else cond
    return im.estimator(
        source,
        dest,
        measure=kind,
        approach=family,
        **{_PARAM_NAMES[family]: parameter},
        **kwargs,
    )


def _estimate(
    family,
    kind,
    source=SOURCE,
    dest=DEST,
    *,
    cond=_DEFAULT_COND,
    parameter=1.5,
    base="e",
    backend="rust",
    **kwargs,
):
    with _backend(backend):
        estimator = _make_estimator(
            family,
            kind,
            source,
            dest,
            cond=cond,
            parameter=parameter,
            base=base,
            **kwargs,
        )
        return estimator.global_val(), estimator


def _python_estimate(
    family, kind, source=SOURCE, dest=DEST, *, cond=_DEFAULT_COND, **kwargs
):
    return _estimate(
        family,
        kind,
        source,
        dest,
        cond=cond,
        backend="python",
        **kwargs,
    )


def _native_estimate(
    family, kind, source=SOURCE, dest=DEST, *, cond=_DEFAULT_COND, **kwargs
):
    return _estimate(
        family,
        kind,
        source,
        dest,
        cond=cond,
        backend="rust",
        **kwargs,
    )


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


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _wire_or_none(value):
    return None if value is None else _wire(value)


def _step_warning(kind):
    return TE_STEP_WARNING if kind == "te" else CTE_STEP_WARNING


def _history_error(kind):
    return TE_HISTORY_ERROR if kind == "te" else CTE_HISTORY_ERROR


def _positive_error(kind):
    return TE_POSITIVE_ERROR if kind == "te" else CTE_POSITIVE_ERROR


def _cond_for(kind):
    return COND if kind == "cte" else None


def _cond_kwargs(kind, cond):
    return {} if kind == "te" else {"cond": cond}


def _cond_arg(kind, cond):
    return cond if kind == "cte" else None


def _cond_prefix(kind, length):
    return COND[:length] if kind == "cte" else None


def _cond_attribute(estimator, kind):
    return estimator.cond if kind == "cte" else None


def _short_cond(kind):
    return array([0.5, 0.5]) if kind == "cte" else None


def _empty_cond(kind):
    return array([], dtype=float64) if kind == "cte" else None


def _history_override(field, value):
    values = {field: value}
    if field != "step_size":
        values["step_size"] = 1
    return values


def _apply_overrides(estimator, overrides):
    for name, value in overrides.items():
        setattr(estimator, name, value)


def _assert_callables(native, names):
    for name in names:
        assert callable(getattr(native, name))


def _assert_assignment_parity(python_outcome, auto_outcome):
    if python_outcome[0] == "ok":
        assert auto_outcome[0] == "ok"
        assert_allclose(
            auto_outcome[1], python_outcome[1], rtol=1e-9, atol=1e-10, equal_nan=True
        )
    else:
        assert auto_outcome == python_outcome


def _assert_items_equal(items, copies):
    for item, original in zip(items, copies):
        assert_array_equal(item, original)


def _assert_optional_equal(actual, expected):
    if expected is not None:
        assert_array_equal(actual, expected)


def _reverse_in_place(values):
    for value in values:
        if value is not None:
            value[:] = value[::-1]


def _mutated_inputs(kind):
    cond = COND.copy() if kind == "cte" else None
    return SOURCE.copy(), DEST.copy(), cond


def _immutability_payload(kind):
    values = [SOURCE.copy(), DEST.copy()]
    cond_value = COND.copy() if kind == "cte" else None
    before = [item.copy() for item in values]
    cond_before = cond_value.copy() if cond_value is not None else None
    return values, cond_value, before, cond_before


def _dimension_inputs(kind, total_dimension):
    extra_cond = 1 if kind == "cte" else 0
    dest_cols = max(1, (total_dimension - extra_cond - 1) // 2)
    src_cols = total_dimension - 2 * dest_cols - extra_cond
    source = RNG.normal(size=(12, src_cols))
    dest = RNG.normal(size=(12, dest_cols))
    cond = RNG.normal(size=(12, 1)) if kind == "cte" else None
    return source, dest, cond


def _above_dimension_inputs(kind):
    source = RNG.normal(size=(12, 16))
    dest = RNG.normal(size=(12, 9))
    cond = RNG.normal(size=(12, 2)) if kind == "cte" else None
    return source, dest, cond


def _nonfinite_payload(kind, location, bad_value):
    source = SOURCE.copy()
    dest = DEST.copy()
    cond = COND.copy() if kind == "cte" else None
    if location == "source":
        source[3] = bad_value
    elif location == "dest":
        dest[2] = bad_value
    else:
        cond[1] = bad_value
    return source, dest, cond


def _noise_index(kind):
    return 7 if kind == "te" else 8


def _noise_seed_index(kind):
    return 8 if kind == "te" else 9


def _native_noise_index(kind):
    return 9 if kind == "te" else 11


def _native_noise_seed_index(kind):
    return 10 if kind == "te" else 12


def _rng_factory(rng_kind):
    return (
        (lambda: default_rng(11))
        if rng_kind == "generator"
        else (lambda: RandomState(11))
    )


def _deterministic_noise(family, kind, rng_factory):
    values = []
    for _ in range(2):
        estimator = _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            k=3,
            parameter=1.5,
            noise_level=0.05,
            base=2,
        )
        estimator.rng = rng_factory()
        with _backend("rust"):
            values.append(estimator.global_val())
    advanced = _make_estimator(
        family,
        kind,
        SOURCE,
        DEST,
        cond=_cond_for(kind),
        k=3,
        parameter=1.5,
        noise_level=0.05,
        base=2,
    )
    advanced.rng = rng_factory()
    with _backend("rust"):
        first = advanced.global_val()
        advanced.res_global = None
        advanced.res_local = None
        second = advanced.global_val()
    return values, first, second


def _adapter_estimator(family="renyi", kind="te", **overrides):
    attrs = dict(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        noise_level=0,
        minkowski_p=2.0,
        rng=default_rng(42),
        _requested_workers=1,
        source=SOURCE,
        dest=DEST,
        cond=COND,
        src_hist_len=1,
        dest_hist_len=1,
        cond_hist_len=1,
        step_size=1,
        permute_src=False,
        resample_src=False,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _prepare_for(family, kind):
    return PREPARERS[(family, kind)]


def _validator_for(family, kind):
    return VALIDATORS[(family, kind)]


def _assert_rejection(issue, fragments, *, hard=None):
    assert isinstance(issue, DescriptorRejection)
    if hard is not None:
        assert issue.hard is hard
    for fragment in fragments:
        assert fragment in issue.reason


def _param_override(family, value):
    return {_PARAM_NAMES[family]: value}


def _numeric_base(base):
    return math.e if base == "e" else float(base)


def _base_sensitive_parameter(family):
    return 1.5 if family == "renyi" else 1.0


def _request(estimator, call_kind):
    return estimator.local_vals() if call_kind == "local" else estimator.global_val()


def _direct_call(
    native,
    family,
    kind,
    source_wire,
    dest_wire,
    cond_wire=None,
    *,
    k=2,
    parameter=1.5,
    base=math.e,
    noise_level=0.0,
    minkowski_p=2.0,
    history=None,
    noise_seed=None,
    workers=None,
    force_cpu=False,
):
    history = {} if history is None else history
    src_hist = history.get("src_hist_len", 1)
    dest_hist = history.get("dest_hist_len", 1)
    cond_hist = history.get("cond_hist_len", 1)
    step = history.get("step_size", 1)
    head = [source_wire, dest_wire]
    params = [k, parameter, base, float(minkowski_p), src_hist, dest_hist]
    if kind == "cte":
        head.append(cond_wire)
        params.extend([cond_hist, step])
    else:
        params.extend([step])
    params.extend([noise_level, noise_seed, workers, force_cpu])
    method = getattr(native, f"{family}_{kind}_global")
    return method(*head, *params)


def _fake_calls(fake_native, family, kind):
    return getattr(fake_native, f"{family}_{kind}_global_calls")


def _fake_args(fake_native, family, kind):
    return getattr(fake_native, f"{family}_{kind}_args")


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


class _GuardedRng:
    """Forward-only RNG wrapper that fails if Python normal sampling is used."""

    def __init__(self, seed=7):
        self._rng = default_rng(seed)
        self.integer_calls = 0

    def integers(self, *args, **kwargs):
        self.integer_calls += 1
        return self._rng.integers(*args, **kwargs)

    def normal(self, *args, **kwargs):
        raise AssertionError("unexpected Python normal noise sampling")


class _ExplodingRng:
    def integers(self, *args, **kwargs):
        raise AssertionError("zero noise must not draw a seed")

    def randint(self, *args, **kwargs):
        raise AssertionError("zero noise must not draw a seed")

    def normal(self, *args, **kwargs):
        raise AssertionError("zero noise must not draw noise")


# --- Adapter validation and preparation -----------------------------------


def _expected_prepared_cls(family, kind):
    return {
        ("renyi", "te"): adapter._PreparedRenyiTE,
        ("renyi", "cte"): adapter._PreparedRenyiCTE,
        ("tsallis", "te"): adapter._PreparedTsallisTE,
        ("tsallis", "cte"): adapter._PreparedTsallisCTE,
    }[(family, kind)]


def _assert_prepared_fields(prepared, family, kind):
    assert isinstance(prepared, _expected_prepared_cls(family, kind))
    assert prepared.n == N
    assert prepared.rows == N
    assert prepared.local_length == N - 1
    assert prepared.k == 3
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None
    assert prepared.minkowski_p == inf
    assert prepared.workers == 1
    assert prepared.force_cpu is True
    assert prepared.src_hist_len == 1
    assert prepared.dest_hist_len == 1
    assert prepared.step_size == 1
    assert prepared.source_wire == _wire(SOURCE)
    assert prepared.dest_wire == _wire(DEST)
    assert getattr(prepared, _PARAM_NAMES[family]) == 1.5
    if kind == "cte":
        assert prepared.cond_wire == _wire(COND)
        assert prepared.cond_hist_len == 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_prepares_for_family_and_kind(family, kind):
    estimator = _adapter_estimator(family, kind, k=3, force_cpu=True, minkowski_p=inf)
    prepared = _prepare_for(family, kind)(estimator)
    _assert_prepared_fields(prepared, family, kind)


def test_adapter_helper_validation_mapping():
    assert adapter._force_cpu(SimpleNamespace(force_cpu=True)) is True
    assert adapter._force_cpu(SimpleNamespace()) is False
    assert adapter._parse_optional_noise_level(
        _adapter_estimator(noise_level=None), "probe"
    ) == (0.0, None)
    assert adapter._parse_optional_noise_level(
        _adapter_estimator(noise_level=False), "probe"
    ) == (0.0, None)
    assert adapter._transfer_measure("renyi", "te") == "Renyi transfer entropy"
    assert adapter._transfer_measure("renyi", "cte") == (
        "Renyi conditional transfer entropy"
    )
    assert adapter._transfer_measure("tsallis", "te") == "Tsallis transfer entropy"
    assert adapter._transfer_measure("tsallis", "cte") == (
        "Tsallis conditional transfer entropy"
    )
    assert adapter._validate_renyi_te(SimpleNamespace(base="e")) is None
    assert adapter._validate_renyi_cte(SimpleNamespace(base=2)) is None
    assert adapter._validate_renyi_te(SimpleNamespace(base=0)) is not None
    assert adapter._validate_renyi_cte(SimpleNamespace(base=1)) is not None
    assert adapter._validate_tsallis_te(SimpleNamespace(q=1.5, base=0)) is None
    assert adapter._validate_tsallis_cte(SimpleNamespace(q=1.5, base=1)) is None
    assert adapter._validate_tsallis_te(SimpleNamespace(q=1.0, base=0)) is not None
    assert adapter._validate_tsallis_cte(SimpleNamespace(q=1.0, base=1)) is not None
    assert adapter._validate_tsallis_te(SimpleNamespace(q=1.0, base=2)) is None


def test_adapter_helpers_cover_raw_and_history_branches():
    assert adapter._raw_source(SimpleNamespace(source=SOURCE)) is SOURCE
    assert adapter._raw_dest(SimpleNamespace(dest=DEST)) is DEST
    assert adapter._raw_cond(SimpleNamespace(cond=COND)) is COND
    hooked = SimpleNamespace(
        source=SOURCE,
        dest=DEST,
        cond=COND,
        _native_source_input=lambda: "source-hook",
        _native_dest_input=lambda: "dest-hook",
        _native_cond_input=lambda: "cond-hook",
    )
    assert adapter._raw_source(hooked) == "source-hook"
    assert adapter._raw_dest(hooked) == "dest-hook"
    assert adapter._raw_cond(hooked) == "cond-hook"
    assert adapter._raw_source(SimpleNamespace()) is None
    assert adapter._raw_dest(SimpleNamespace()) is None
    assert adapter._raw_cond(SimpleNamespace()) is None
    assert adapter._array_rows(None) is None
    assert adapter._array_rows(()) == 0
    assert adapter._array_rows((SOURCE,)) == N
    assert adapter._array_rows([1, 2, 3]) == 3
    assert adapter._array_rows(SOURCE) == N
    assert adapter._array_rows(array(1.0)) == 0
    assert adapter._history_message("te") == TE_HISTORY_ERROR
    assert adapter._history_message("cte") == CTE_HISTORY_ERROR
    assert adapter._step_warning("te") == TE_STEP_WARNING
    assert adapter._step_warning("cte") == CTE_STEP_WARNING
    with pytest.raises(ValueError, match=TE_POSITIVE_ERROR):
        adapter._positive_integers((1, 0, 2), TE_POSITIVE_ERROR)
    assert adapter._positive_integers((1, np.int64(2), 3), TE_POSITIVE_ERROR) == (
        1,
        2,
        3,
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_prepare_history_lengths_and_fields(family, kind):
    histories = _adapter_estimator(
        family,
        kind,
        src_hist_len=2,
        dest_hist_len=3,
        cond_hist_len=2,
        step_size=2,
    )
    prepared = _prepare_for(family, kind)(histories)
    assert prepared.local_length == (N - 3 * 2 + 1) // 2
    assert prepared.src_hist_len == 2
    assert prepared.dest_hist_len == 3
    assert prepared.step_size == 2
    assert getattr(prepared, "cond_hist_len", 2) == 2


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_input_source_branch_matrix(family, kind):
    prepare = _prepare_for(family, kind)
    assert prepare(_adapter_estimator(family, kind, source=None)) is NOT_APPLICABLE
    assert prepare(_adapter_estimator(family, kind, dest=None)) is NOT_APPLICABLE
    assert prepare(_adapter_estimator(family, kind, source=object())) is NOT_APPLICABLE
    missing = SimpleNamespace(
        base="e",
        k=2,
        alpha=1.5,
        q=1.5,
        noise_level=0,
        minkowski_p=2.0,
        rng=default_rng(1),
        source=None,
        dest=None,
        cond=None,
    )
    assert prepare(missing) is NOT_APPLICABLE


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_cte_missing_cond_not_applicable(family):
    prepare = _prepare_for(family, "cte")
    assert prepare(_adapter_estimator(family, "cte", cond=None)) is NOT_APPLICABLE


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "value,match",
    [
        (0, "number of nearest neighbors"),
        (-1, "number of nearest neighbors"),
        (2.0, "number of nearest neighbors"),
        (True, "number of nearest neighbors"),
    ],
)
def test_adapter_invalid_k_errors(family, kind, value, match):
    estimator = _adapter_estimator(family, kind, k=value)
    with pytest.raises(ValueError, match=match):
        _prepare_for(family, kind)(estimator)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [0, -1, None])
def test_adapter_invalid_alpha_q_errors(family, kind, value):
    estimator = _adapter_estimator(family, kind, **_param_override(family, value))
    with pytest.raises(ValueError, match="parameter"):
        _prepare_for(family, kind)(estimator)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [0.999, 0, -inf, nan])
def test_adapter_invalid_minkowski_errors(family, kind, value):
    estimator = _adapter_estimator(family, kind, minkowski_p=value)
    with pytest.raises(ValueError, match="Minkowski power parameter must be positive"):
        _prepare_for(family, kind)(estimator)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [-1, -1e-4, -inf])
def test_adapter_invalid_negative_noise_errors(family, kind, value):
    estimator = _adapter_estimator(family, kind, noise_level=value)
    with pytest.raises(ValueError, match="noise level must be non-negative"):
        _prepare_for(family, kind)(estimator)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "value,fragment",
    [
        (nan, "non-finite"),
        (inf, "non-finite"),
        (10**400, "cannot represent"),
        (4.0, "gamma pole"),
    ],
)
def test_adapter_parameter_soft_policy_rejections(family, kind, value, fragment):
    estimator = _adapter_estimator(family, kind, **_param_override(family, value))
    issue = _prepare_for(family, kind)(estimator)
    _assert_rejection(issue, (fragment,), hard=False)
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "override,fragment",
    [
        ({"noise_level": nan}, "non-finite noise_level"),
        ({"noise_level": inf}, "non-finite noise_level"),
        ({"noise_level": 10**400}, "cannot represent this noise_level"),
        ({"minkowski_p": 10**400}, "cannot represent this minkowski_p"),
    ],
)
def test_adapter_noise_and_metric_overflow_rejections(family, kind, override, fragment):
    issue = _prepare_for(family, kind)(_adapter_estimator(family, kind, **override))
    _assert_rejection(issue, (fragment,), hard=False)
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_nonfinite_minkowski_stub_rejection(family, kind):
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

    issue = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, minkowski_p=NanComparable())
    )
    _assert_rejection(issue, ("non-finite minkowski_p",), hard=False)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_unsupported_rng_rejection_and_zero_noise_skip(family, kind):
    issue = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, noise_level=0.05, rng=object())
    )
    _assert_rejection(issue, ("does not support this RNG",), hard=False)
    assert "using the Python backend instead" in issue.warning
    prepared = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, noise_level=0, rng=object())
    )
    assert not isinstance(prepared, DescriptorRejection)
    assert prepared.noise_seed is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_noise_seed_derivation_is_deterministic_and_advances(family, kind):
    estimator = _adapter_estimator(family, kind, noise_level=0.05, rng=default_rng(123))
    fresh = _adapter_estimator(family, kind, noise_level=0.05, rng=default_rng(123))
    first = _prepare_for(family, kind)(estimator)
    same_seed = _prepare_for(family, kind)(fresh)
    second = _prepare_for(family, kind)(estimator)
    assert isinstance(first.noise_seed, int)
    assert first.noise_seed == same_seed.noise_seed
    assert second.noise_seed != first.noise_seed
    other = _adapter_estimator(family, kind, noise_level=0.05, rng=default_rng(124))
    assert _prepare_for(family, kind)(other).noise_seed != first.noise_seed


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("noise_level", [0, -0.0, False, None])
def test_adapter_zero_noise_variants_skip_seed(family, kind, noise_level):
    prepared = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, noise_level=noise_level)
    )
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "override",
    [
        {"source": zeros((N, 33)), "dest": zeros((N, 1))},
        {"source": SOURCE, "dest": SOURCE[:5]},
        {"_requested_workers": 1.5},
        {"minkowski_p": 10**400},
        {"noise_level": nan},
        {"noise_level": inf},
    ],
)
def test_adapter_seed_derivation_runs_after_all_non_rng_checks(family, kind, override):
    rng = _GuardedRng(5)
    values = {"rng": rng, "noise_level": 0.05}
    values.update(override)
    estimator = _adapter_estimator(family, kind, **values)
    issue = _prepare_for(family, kind)(estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert rng.integer_calls == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_seed_derivation_runs_after_hard_rejection(family, kind):
    rng = _GuardedRng(7)
    estimator = _adapter_estimator(
        family,
        kind,
        noise_level=0.05,
        rng=rng,
        source=array(SOURCE, dtype=FOREIGN_FLOAT64),
    )
    issue = _prepare_for(family, kind)(estimator)
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True
    assert rng.integer_calls == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "override",
    [
        {"k": 0},
        {"src_hist_len": 0},
        {"source": SOURCE[:2], "dest": DEST[:2], "step_size": 2},
    ],
)
def test_adapter_seed_derivation_runs_after_exceptions_and_hard_checks(
    family, kind, override
):
    rng = _GuardedRng(6)
    values = {"rng": rng, "noise_level": 0.05}
    values.update(override)
    estimator = _adapter_estimator(family, kind, **values)
    with pytest.raises(Exception):
        issue = _prepare_for(family, kind)(estimator)
        raise ValueError(issue.reason)
    assert rng.integer_calls == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_seed_derivation_runs_after_parameter_rejections(family, kind):
    rng = _GuardedRng(8)
    estimator = _adapter_estimator(
        family,
        kind,
        noise_level=0.05,
        rng=rng,
        **_param_override(family, nan),
    )
    issue = _prepare_for(family, kind)(estimator)
    assert isinstance(issue, DescriptorRejection)
    assert rng.integer_calls == 0


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_noise_seed_legacy_randomstate_and_unsupported(family, kind):
    legacy = _adapter_estimator(family, kind, noise_level=0.05, rng=RandomState(9))
    prepared = _prepare_for(family, kind)(legacy)
    assert isinstance(prepared.noise_seed, int)
    issue = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, noise_level=0.05, rng=object())
    )
    assert isinstance(issue, DescriptorRejection)
    assert "requires a NumPy Generator or RandomState" in issue.reason


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "overrides,fragments",
    [
        (
            {"source": array(1.0), "dest": array(2.0)},
            ("0-dimensional or zero-column",),
        ),
        (
            {"source": zeros((N, 0)), "dest": zeros((N, 0))},
            ("0-dimensional or zero-column",),
        ),
        (
            {"source": SOURCE, "dest": zeros((N, 0))},
            ("0-dimensional or zero-column",),
        ),
        ({"source": SOURCE, "dest": DEST[:16]}, ("same number of rows",)),
        ({"_requested_workers": 0}, ("worker",)),
        (
            {"src_hist_len": 16, "dest_hist_len": 16},
            ("at most 32 dimensions",),
        ),
        ({"k": 100}, ("self-queries require k < number of samples",)),
        ({"permute_src": True}, ("orchestrate",)),
        ({"resample_src": True}, ("orchestrate",)),
    ],
)
def test_adapter_prepare_soft_policy_rejections(family, kind, overrides, fragments):
    issue = _prepare_for(family, kind)(_adapter_estimator(family, kind, **overrides))
    _assert_rejection(issue, fragments, hard=False)
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_cte_row_mismatch_conditional_message(family):
    issue = _prepare_for(family, "cte")(
        _adapter_estimator(family, "cte", cond=COND[:16])
    )
    _assert_rejection(
        issue, ("same number of rows", "all data and conditioning arrays"), hard=False
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_te_row_mismatch_unconditional_message(family):
    issue = _prepare_for(family, "te")(_adapter_estimator(family, "te", dest=DEST[:16]))
    _assert_rejection(issue, ("same number of rows", "all data arrays"), hard=False)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "kind,overrides,fragments",
    [
        (
            "cte",
            {"cond": NON_CONTIGUOUS_2D},
            ("materialize or reshape",),
        ),
        (
            "te",
            {"source": NON_CONTIGUOUS_2D, "dest": MATRIX_DEST},
            ("materialize or reshape",),
        ),
        (
            "te",
            {"source": array([1.0, 2.0], dtype=FOREIGN_FLOAT64), "dest": DEST[:2]},
            ("non-native byte order",),
        ),
        (
            "cte",
            {"cond": array([1.0, 2.0], dtype=FOREIGN_INT32)},
            ("non-native byte order",),
        ),
        (
            "te",
            {"source": zeros((4, 2, 2)), "dest": zeros((4, 2))},
            ("only 1D and C-contiguous 2D",),
        ),
    ],
)
def test_adapter_hard_layout_rejections(family, kind, overrides, fragments):
    issue = _prepare_for(family, kind)(_adapter_estimator(family, kind, **overrides))
    _assert_rejection(issue, fragments, hard=True)
    assert issue.warning is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_hard_rejection_precedes_resampling(family, kind):
    issue = _prepare_for(family, kind)(
        _adapter_estimator(
            family,
            kind,
            source=NON_CONTIGUOUS_2D,
            dest=MATRIX_DEST,
            cond=NON_CONTIGUOUS_2D,
            permute_src=True,
        )
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_non_numeric_dtype_soft_rejection(family, kind):
    bad = array(["a", "b"] * (N // 2))
    issue = _prepare_for(family, kind)(_adapter_estimator(family, kind, source=bad))
    _assert_rejection(issue, ("does not support dtype",), hard=False)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_prepare_emits_step_warning(caplog, family, kind):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        prepared = _prepare_for(family, kind)(
            _adapter_estimator(family, kind, step_size=2)
        )
    assert not isinstance(prepared, DescriptorRejection)
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_te_noninteger_step_warns_before_positive_error(caplog, family):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=TE_POSITIVE_ERROR),
    ):
        _prepare_for(family, "te")(_adapter_estimator(family, "te", step_size=1.5))
    _assert_step_warning(caplog, "te")


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_cte_noninteger_step_does_not_warn(caplog, family):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=CTE_POSITIVE_ERROR),
    ):
        _prepare_for(family, "cte")(
            _adapter_estimator(family, "cte", cond_hist_len=1.5, step_size=2)
        )
    _assert_step_warning(caplog, "cte", expected=0)


@pytest.mark.parametrize("family", FAMILIES)
def test_adapter_raw_step_warning_non_comparable_attribute(family):
    estimator = _adapter_estimator(family, "te", step_size=object())
    assert adapter._raw_step_warning_condition(estimator, "te") is False


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("measure_kind,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_adapter_invalid_positive_history_fields(family, measure_kind, field, value):
    values = _history_override(field, value)
    with pytest.raises(ValueError, match=_positive_error(measure_kind)):
        _prepare_for(family, measure_kind)(
            _adapter_estimator(family, measure_kind, **values)
        )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_too_short_history_raises_and_emits_warning(caplog, family, kind):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=_history_error(kind)),
    ):
        _prepare_for(family, kind)(
            _adapter_estimator(
                family,
                kind,
                source=SOURCE[:2],
                dest=DEST[:2],
                cond=COND[:2],
                step_size=2,
            )
        )
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_empty_source_raises_history_error(family, kind):
    with pytest.raises(ValueError, match=_history_error(kind)):
        _prepare_for(family, kind)(
            _adapter_estimator(
                family,
                kind,
                source=zeros(0),
                dest=zeros(0),
                cond=zeros(0),
            )
        )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "kind,values,expected",
    [
        ("te", {"step_size": 1.5}, 1),
        ("cte", {"step_size": 1.5, "cond_hist_len": 2}, 0),
    ],
)
def test_adapter_history_parameter_exception_emits_step_warning(
    caplog, family, kind, values, expected
):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=_positive_error(kind)),
    ):
        _prepare_for(family, kind)(_adapter_estimator(family, kind, **values))
    _assert_step_warning(caplog, kind, expected=expected)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_parameter_exception_emits_step_warning(caplog, family, kind):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match="number of nearest neighbors"),
    ):
        _prepare_for(family, kind)(_adapter_estimator(family, kind, k=0, step_size=2))
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_hard_layout_error_emits_step_warning(caplog, family, kind):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        issue = _prepare_for(family, kind)(
            _adapter_estimator(
                family,
                kind,
                source=array(SOURCE, dtype=FOREIGN_FLOAT64, order="C"),
                step_size=2,
            )
        )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_soft_rejection_does_not_emit_step_warning(caplog, family, kind):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        issue = _prepare_for(family, kind)(
            _adapter_estimator(family, kind, noise_level=nan, step_size=2)
        )
    assert isinstance(issue, DescriptorRejection)
    assert not issue.hard
    _assert_step_warning(caplog, kind, expected=0)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_prepare_worker_rejection_precedence(family, kind):
    issue = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, _requested_workers=-2, noise_level=nan)
    )
    assert isinstance(issue, DescriptorRejection)
    assert "worker request" in issue.reason
    prepared = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, _requested_workers=1)
    )
    assert not isinstance(prepared, DescriptorRejection)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_prepare_none_noise_level(family, kind):
    prepared = _prepare_for(family, kind)(
        _adapter_estimator(family, kind, noise_level=None, rng=_ExplodingRng())
    )
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None


def _assert_step_warning(caplog, kind, expected=1):
    needle = _step_warning(kind)
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle] * expected


def _assert_log_contains(caplog, *fragments):
    assert any(
        all(fragment in record.message for fragment in fragments)
        for record in caplog.records
    )


# --- Fake native protocol, fallback and error policy -----------------------


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("history", _HISTORY_CASES)
def test_fake_native_protocol_flow(fake_native, family, kind, history):
    expected, _ = _python_estimate(
        family,
        kind,
        parameter=1.5,
        k=3,
        base=2,
        **history,
    )
    fake_native.reset_calls()
    value, estimator = _estimate(
        family,
        kind,
        parameter=1.5,
        k=3,
        base=2,
        **history,
    )
    assert isinstance(estimator, _ESTIMATOR_CLASSES[(family, kind)])
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert _fake_calls(fake_native, family, kind) == 1
    args = _fake_args(fake_native, family, kind)
    assert args[0] == 3
    assert args[1] == 1.5
    assert args[2] == math.e
    assert args[3] == 2.0
    assert args[4] == history.get("src_hist_len", 1)
    assert args[5] == history.get("dest_hist_len", 1)
    assert args[_noise_index(kind)] == 0.0
    assert args[_noise_seed_index(kind)] is None
    assert args[-2] is None
    assert args[-1] is False


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("noise_level", [0, -0.0, False, None])
def test_fake_native_protocol_zero_noise_passes_no_seed(
    fake_native, family, kind, noise_level
):
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=noise_level,
        parameter=1.5,
    )
    estimator.rng = _ExplodingRng()
    with _backend("rust"):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(value)
    args = _fake_args(fake_native, family, kind)
    assert args[_noise_index(kind)] == 0.0
    assert args[_noise_seed_index(kind)] is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_protocol_noise_seed_forwarding(fake_native, family, kind):
    first, _ = _estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        seed=7,
        parameter=1.5,
        base=2,
    )
    first_args = _fake_args(fake_native, family, kind)
    fake_native.reset_calls()
    second, _ = _estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        seed=7,
        parameter=1.5,
        base=2,
    )
    second_args = _fake_args(fake_native, family, kind)
    fake_native.reset_calls()
    other, _ = _estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        seed=8,
        parameter=1.5,
        base=2,
    )
    other_args = _fake_args(fake_native, family, kind)
    seed_index = _noise_seed_index(kind)
    assert isinstance(first_args[seed_index], int)
    assert first_args[seed_index] != 0
    assert first_args[seed_index] == second_args[seed_index]
    assert first_args[seed_index] != other_args[seed_index]
    assert first == pytest.approx(second)
    assert other != pytest.approx(first)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_worker_and_force_cpu_forwarding(fake_native, family, kind):
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=1.5,
    )
    estimator._requested_workers = 2
    estimator.force_cpu = True
    with _backend("rust"):
        assert np.isfinite(estimator.global_val())
    args = _fake_args(fake_native, family, kind)
    assert args[-2] == 2
    assert args[-1] is True


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_worker_and_force_cpu_reach_real_native_binding(
    native_spy, family, kind
):
    expected, _ = _python_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=1.5,
        base=2,
    )
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=1.5,
        base=2,
    )
    estimator._requested_workers = 2
    estimator.force_cpu = True
    native_spy.reset()
    with _backend("rust"):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == f"{family}_{kind}_global"
    ]
    assert len(calls) == 1
    assert calls[0][-2] == 2
    assert calls[0][-1] is True


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_global_only_local_unavailable(fake_native, family, kind):
    expected, _ = _python_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        parameter=1.5,
        base=2,
    )
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        parameter=1.5,
        base=2,
    )
    fake_native.reset_calls()
    with _backend("rust"):
        with pytest.raises(UnsupportedOperation) as error:
            estimator.local_vals()
    assert str(error.value) == (
        f"Local values are not available for {estimator.__class__.__name__}."
    )
    assert estimator.backend_used == "rust"
    assert estimator.res_local is None
    assert estimator.res_global == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert estimator._local.state == "unavailable_estimator"
    assert _fake_calls(fake_native, family, kind) == 1
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
        with pytest.raises(UnsupportedOperation):
            estimator.local_vals()
    assert _fake_calls(fake_native, family, kind) == 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_global_then_local_cached_paths(fake_native, family, kind):
    expected, _ = _python_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        parameter=1.5,
        base=2,
    )
    fake_native.reset_calls()
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        parameter=1.5,
        base=2,
    )
    with _backend("rust"):
        value = estimator.global_val()
        assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
        assert _fake_calls(fake_native, family, kind) == 1
        with pytest.raises(UnsupportedOperation):
            estimator.local_vals()
    assert _fake_calls(fake_native, family, kind) == 1
    assert estimator.res_local is None
    assert estimator.res_global == pytest.approx(expected, rel=1e-9, abs=1e-10)
    with _backend("rust"):
        assert estimator.global_val() == pytest.approx(expected)
    assert _fake_calls(fake_native, family, kind) == 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_noise_applied_once_before_embedding(
    fake_native, monkeypatch, family, kind
):
    records = []
    original = fake_native._ksg_transfer_noise

    def recorder(matrices, noise_level, noise_seed):
        records.append(tuple(matrix.shape for matrix in matrices))
        return original(matrices, noise_level, noise_seed)

    monkeypatch.setattr(fake_native, "_ksg_transfer_noise", recorder)
    history = {
        "src_hist_len": 2,
        "dest_hist_len": 2,
        "cond_hist_len": 2,
        "step_size": 1,
    }
    with _backend("rust"):
        value = _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=3,
            parameter=1.5,
            noise_level=0.05,
            seed=7,
            **history,
        ).global_val()
    assert np.isfinite(value)
    assert records == [_noise_matrix_shapes(kind)]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_cached_statistical_test_reuses_cached_global(
    fake_native, monkeypatch, family, kind
):
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        base=2,
        noise_level=0,
        seed=8,
        parameter=1.5,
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
    assert _fake_calls(fake_native, family, kind) == 0
    assert result.observed_value == native_value
    assert estimator.backend_used == "rust"
    assert estimator.res_global == native_value
    assert estimator.res_local is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_fake_native_uncached_stochastic_statistical_test_stays_python(
    fake_native, family, kind
):
    native_estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        base=2,
        noise_level=0.05,
        seed=13,
        parameter=1.5,
    )
    reference = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        base=2,
        noise_level=0.05,
        seed=13,
        parameter=1.5,
    )
    fake_native.reset_calls()
    with _backend("auto"):
        result = native_estimator.statistical_test(method="permutation_test", n_tests=5)
    with _backend("python"):
        reference_result = reference.statistical_test(
            method="permutation_test", n_tests=5
        )
    assert _fake_calls(fake_native, family, kind) == 0
    assert native_estimator.backend_used is None
    assert native_estimator.res_global is None
    assert native_estimator.res_local is None
    assert result.observed_value == pytest.approx(reference_result.observed_value)
    assert result.p_value == pytest.approx(reference_result.p_value)
    assert_allclose(result.test_values, reference_result.test_values)
    with _backend("auto"):
        assert np.isfinite(native_estimator.global_val())
    assert native_estimator.backend_used == "rust"


def _missing_capability_native(family, kind):
    capability = f"{kind}.{family}.global"

    class MissingNative(FakeLazyNative):
        CAPABILITIES = tuple(
            item for item in FakeLazyNative.CAPABILITIES if item != capability
        )

    return MissingNative()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_missing_extension_falls_back_or_raises(monkeypatch, family, kind):
    monkeypatch.setattr(common, "load_native", lambda: None)
    expected, _ = _python_estimate(
        family, kind, cond=_cond_for(kind), k=2, parameter=1.5
    )
    with _backend("auto"):
        estimator = _make_estimator(
            family, kind, cond=_cond_for(kind), k=2, parameter=1.5
        )
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(BackendUnavailableError):
        _make_estimator(
            family, kind, cond=_cond_for(kind), k=2, parameter=1.5
        ).global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_missing_global_capability_falls_back_or_raises(
    monkeypatch, family, kind
):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: _missing_capability_native(family, kind),
    )
    expected, _ = _python_estimate(
        family, kind, cond=_cond_for(kind), k=2, parameter=1.5
    )
    with _backend("auto"):
        estimator = _make_estimator(
            family, kind, cond=_cond_for(kind), k=2, parameter=1.5
        )
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        _make_estimator(
            family, kind, cond=_cond_for(kind), k=2, parameter=1.5
        ).global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("call_kind", ["global", "local"])
def test_native_runtime_errors_not_retried_under_auto(
    monkeypatch, family, kind, call_kind
):
    class BrokenNative(FakeLazyNative):
        @staticmethod
        def renyi_te_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis te cte native failure")

        @staticmethod
        def renyi_cte_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis te cte native failure")

        @staticmethod
        def tsallis_te_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis te cte native failure")

        @staticmethod
        def tsallis_cte_global(*args, **kwargs):
            raise RuntimeError("renyi tsallis te cte native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    with _backend("auto"):
        with pytest.raises(RuntimeError, match="renyi tsallis te cte native failure"):
            _request(estimator, call_kind)
        assert estimator.backend_used is None


def _nonfinite_location_cases():
    cases = []
    for kind in KINDS:
        locations = ("source", "dest") if kind == "te" else ("source", "dest", "cond")
        for location in locations:
            cases.append((kind, location))
    return tuple(cases)


_NONFINITE_LOCATION_CASES = _nonfinite_location_cases()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,location", _NONFINITE_LOCATION_CASES)
@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
@pytest.mark.parametrize("call_kind", ["global", "local"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_nonfinite_values_rejected_without_fallback(
    native_spy, family, kind, location, bad_value, call_kind, backend
):
    source, dest, cond = _nonfinite_payload(kind, location, bad_value)
    native_spy.reset()
    with _backend(backend):
        estimator = _make_estimator(
            family, kind, source, dest, cond=cond, k=2, parameter=1.5
        )
        with pytest.raises(
            ValueError, match="data must be finite, check for nan or inf values"
        ):
            _request(estimator, call_kind)
        assert estimator.backend_used is None
    assert native_spy.count_suffix("_global") >= 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "kind,bad_source,bad_cond",
    [
        ("te", NON_CONTIGUOUS_2D, None),
        ("te", zeros((N, 2, 2)), None),
        ("te", array(SOURCE, dtype=FOREIGN_FLOAT64), None),
        ("cte", SOURCE, NON_CONTIGUOUS_2D),
        ("cte", zeros((N, 2, 2)), COND),
        ("cte", array(SOURCE, dtype=FOREIGN_FLOAT64), COND),
    ],
    ids=[
        "te-noncontiguous",
        "te-3d",
        "te-foreign-f64",
        "cte-cond-noncontiguous",
        "cte-3d",
        "cte-foreign-f64",
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_hard_layout_errors(
    native_spy, family, kind, bad_source, bad_cond, backend
):
    kwargs = _cond_kwargs(kind, bad_cond)
    native_spy.reset()
    with _backend(backend), pytest.raises(UnsupportedBackendOperationError):
        _make_estimator(
            family,
            kind,
            bad_source,
            DEST,
            k=1,
            parameter=1.5,
            **kwargs,
        ).global_val()
    assert native_spy.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b"] * (N // 2)),
        array(["a", "b"] * (N // 2), dtype=object),
        array([1 + 0j, 2 + 0j] * (N // 2), dtype=complex128),
    ],
    ids=["unicode", "object", "complex"],
)
def test_native_non_numeric_dtype_soft_fallback(
    native_spy, caplog, family, kind, bad_value
):
    kwargs = _cond_kwargs(kind, bad_value)

    def call():
        return _make_estimator(
            family,
            kind,
            bad_value,
            DEST,
            k=2,
            parameter=1.5,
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
        "does not support dtype" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        call()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("k", 0, "number of nearest neighbors"),
        ("noise_level", -1, "noise level must be non-negative"),
    ],
)
def test_native_mutated_invalid_params_rust_error(
    require_native, family, kind, attribute, value, match
):
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    setattr(estimator, attribute, value)
    with _backend("rust"), pytest.raises(ValueError, match=match):
        estimator.global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_mutated_nonfinite_noise_policy(require_native, caplog, family, kind):
    def outcome_for(backend):
        estimator = _make_estimator(
            family, kind, cond=_cond_for(kind), k=2, parameter=1.5
        )
        estimator.noise_level = nan
        return _outcome(backend, estimator.global_val)

    python_outcome = outcome_for("python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = outcome_for("auto")
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert any("non-finite noise_level" in record.message for record in caplog.records)
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite noise_level"),
    ):
        estimator = _make_estimator(
            family, kind, cond=_cond_for(kind), k=2, parameter=1.5
        )
        estimator.noise_level = nan
        estimator.global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_unsupported_worker_policy_auto_falls_back(
    require_native, caplog, family, kind
):
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    estimator._requested_workers = 0
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend("auto"):
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert np.isfinite(value)
    assert any(
        "worker request" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_unsupported_worker_policy_rust_raises(require_native, family, kind):
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    estimator._requested_workers = 0
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="worker request"),
    ):
        estimator.global_val()


# --- Raw capture, snapshot safety and cache semantics ----------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_renyi_tsallis_te_raw_capture_after_prop_time_and_views(family):
    original = SOURCE.copy()
    with _backend("python"):
        estimator = _make_estimator(
            family,
            "te",
            original,
            DEST,
            prop_time=2,
            step_size=2,
            parameter=1.5,
        )
    sliced_source = original[:-4]
    sliced_dest = DEST[4:]
    assert estimator.source is estimator._native_raw_source
    assert estimator.dest is estimator._native_raw_dest
    assert estimator.source is estimator._native_source_snapshot
    assert estimator.dest is estimator._native_dest_snapshot
    assert_allclose(estimator.source, sliced_source)
    assert_allclose(estimator.dest, sliced_dest)
    assert estimator._native_source_input() is estimator.source
    assert estimator._native_dest_input() is estimator.dest
    assert estimator._native_cond_input() is None
    cloned_source = sliced_source.copy()
    estimator.source = cloned_source
    assert estimator._native_source_input() is cloned_source
    view_source = cloned_source[:]
    estimator.source = view_source
    assert estimator._native_source_input() is view_source
    estimator.source = sliced_source[:]
    assert estimator._native_source_input() is estimator._native_raw_source
    estimator.source = list(sliced_source)
    assert estimator._native_source_input() is None
    estimator.source = sliced_source
    assert estimator._native_source_input() is estimator._native_raw_source


@pytest.mark.parametrize("family", FAMILIES)
def test_renyi_tsallis_cte_raw_capture_cond_snapshot(family):
    with _backend("python"):
        estimator = _make_estimator(family, "cte", SOURCE, DEST, cond=COND)
    assert estimator.cond is estimator._native_raw_cond
    assert estimator.cond is estimator._native_cond_snapshot
    assert estimator._native_cond_input() is COND
    new_cond = COND.copy()
    estimator.cond = new_cond
    assert estimator._native_cond_input() is new_cond
    estimator.cond = None
    assert estimator._native_cond_input() is None
    del estimator.cond
    assert estimator._native_cond_input() is None


def _noise_matrix_shapes(kind):
    shape = (N, 1)
    return (shape, shape) if kind == "te" else (shape, shape, shape)


def _execute_noise_flow(estimator, intent):
    if intent == "global_repeat":
        estimator.global_val()
        estimator.res_global = None
        estimator.res_local = None
        estimator.global_val()
        return 2
    if intent == "global_then_local":
        estimator.global_val()
        with pytest.raises(UnsupportedOperation):
            estimator.local_vals()
        return 1
    with pytest.raises(UnsupportedOperation):
        estimator.local_vals()
    return 1


def _run_resampling_outcome(family, kind, backend):
    with _backend(backend):
        try:
            estimator = _make_estimator(
                family, kind, SOURCE, DEST, cond=_cond_for(kind)
            )
            estimator.permute_src = default_rng(1)
            estimator.resample_src = default_rng(2)
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001
            return (type(error), str(error))


def _check_base_python_outcome(family, kind, base, parameter, python_outcome):
    with _backend("auto"):
        estimator = _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            base=base,
            parameter=parameter,
        )
        if python_outcome[0] == "ok":
            value = estimator.global_val()
            assert_allclose(
                value,
                python_outcome[1],
                rtol=1e-9,
                atol=1e-10,
                equal_nan=True,
            )
            assert estimator.backend_used == "python"
            return
        with pytest.raises(python_outcome[0]) as error:
            estimator.global_val()
        assert str(error.value) == python_outcome[1]
        assert estimator.backend_used == "python"


def test_native_inputs_shared_helper_branches():
    estimator = SimpleNamespace(source=SOURCE, snapshot=SOURCE, raw=SOURCE)
    assert ndarray_metadata_key(SOURCE) == (
        int(SOURCE.ctypes.data),
        SOURCE.shape,
        SOURCE.strides,
        SOURCE.dtype,
    )
    assert current_native_input(estimator, "source", "snapshot", "raw") is SOURCE
    assert current_native_input(SimpleNamespace(), "source", "snapshot", "raw") is None
    assert (
        current_native_input(SimpleNamespace(source=None), "source", "snapshot", "raw")
        is None
    )
    assert (
        current_native_input(SimpleNamespace(source=[1.0]), "source", "snapshot", "raw")
        is None
    )
    new_source = SOURCE.copy()
    assert (
        current_native_input(
            SimpleNamespace(source=new_source, snapshot=SOURCE, raw=SOURCE),
            "source",
            "snapshot",
            "raw",
        )
        is new_source
    )
    target = SimpleNamespace(source=SOURCE, dest=DEST, cond=COND)
    capture_transfer_inputs(target)
    assert target._native_raw_source is SOURCE
    assert target._native_dest_snapshot is DEST
    assert not hasattr(target, "_native_raw_cond")
    capture_transfer_inputs(target, include_cond=True)
    assert target._native_raw_cond is COND
    assert target._native_cond_snapshot is COND


@pytest.mark.parametrize("family", FAMILIES)
def test_renyi_tsallis_te_private_snapshot_fallback_branches(family):
    with _backend("python"):
        estimator = _make_estimator(family, "te", SOURCE, DEST)
    estimator._native_source_snapshot = None
    assert estimator._native_source_input() is estimator.source
    estimator._native_source_snapshot = estimator.source
    estimator._native_raw_source = "not-an-array"
    assert estimator._native_source_input() is estimator.source
    estimator._native_source_snapshot = "not-an-array"
    estimator._native_raw_source = estimator.source
    assert estimator._native_source_input() is estimator.source
    del estimator._native_dest_snapshot
    assert estimator._native_dest_input() is estimator.dest
    estimator._native_dest_snapshot = estimator.dest
    del estimator._native_raw_dest
    assert estimator._native_dest_input() is estimator.dest
    estimator.source = None
    assert estimator._native_source_input() is None


def _apply_assignment(estimator, assign_id):
    if assign_id == "source-list":
        estimator.source = list(SOURCE)
    elif assign_id == "dest-list":
        estimator.dest = DEST.tolist()
    elif assign_id == "source-none":
        estimator.source = None
    elif assign_id == "source-deleted":
        del estimator.source
    elif assign_id == "cond-list":
        estimator.cond = COND.tolist()
    elif assign_id == "cond-none":
        estimator.cond = None
    else:
        del estimator.cond


def _assignment_outcome(family, kind, assign_id, backend):
    with _backend(backend):
        try:
            estimator = _make_estimator(
                family, kind, SOURCE, DEST, cond=_cond_for(kind), k=2
            )
            _apply_assignment(estimator, assign_id)
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001
            return (type(error), str(error))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "assign_id",
    ["source-list", "dest-list", "source-none", "source-deleted"],
)
def test_native_invalid_reassignment_falls_back_or_raises(
    fake_native, family, kind, assign_id
):
    python_outcome = _assignment_outcome(family, kind, assign_id, "python")
    auto_outcome = _assignment_outcome(family, kind, assign_id, "auto")
    _assert_assignment_parity(python_outcome, auto_outcome)
    with (
        _backend("rust"),
        pytest.raises((UnsupportedBackendOperationError, AttributeError)),
    ):
        estimator = _make_estimator(
            family, kind, SOURCE, DEST, cond=_cond_for(kind), k=2
        )
        _apply_assignment(estimator, assign_id)
        estimator.global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("assign_id", ["cond-list", "cond-none", "cond-deleted"])
def test_native_invalid_cte_cond_reassignment_falls_back_or_raises(
    fake_native, family, assign_id
):
    python_outcome = _assignment_outcome(family, "cte", assign_id, "python")
    auto_outcome = _assignment_outcome(family, "cte", assign_id, "auto")
    _assert_assignment_parity(python_outcome, auto_outcome)
    with (
        _backend("rust"),
        pytest.raises((UnsupportedBackendOperationError, AttributeError)),
    ):
        estimator = _make_estimator(family, "cte", SOURCE, DEST, cond=COND, k=2)
        _apply_assignment(estimator, assign_id)
        estimator.global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,attr", [("te", "source"), ("cte", "cond")])
def test_native_deleted_input_fallback_and_restore(require_native, family, kind, attr):
    cond = _cond_for(kind)
    with _backend("python"), pytest.raises(AttributeError):
        estimator = _make_estimator(family, kind, SOURCE, DEST, cond=cond, k=3)
        delattr(estimator, attr)
        estimator.global_val()
    with _backend("auto"), pytest.raises(AttributeError):
        estimator = _make_estimator(family, kind, SOURCE, DEST, cond=cond, k=3)
        delattr(estimator, attr)
        estimator.global_val()
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator = _make_estimator(family, kind, SOURCE, DEST, cond=cond, k=3)
        delattr(estimator, attr)
        estimator.global_val()

    restored = _make_estimator(family, kind, SOURCE, DEST, cond=cond, k=3)
    saved = getattr(restored, attr)
    delattr(restored, attr)
    setattr(restored, attr, saved)
    expected, _ = _python_estimate(family, kind, SOURCE, DEST, cond=cond, k=3)
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert restored.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_snapshot_storage_updates_with_strided_raw_views(
    fake_native, family, kind
):
    storage_source = array([99.0] * (2 * N), dtype=float64)
    storage_dest = array([88.0] * (2 * N), dtype=float64)
    storage_source[::2] = RNG.normal(size=N)
    storage_dest[::2] = RNG.normal(size=N)
    raw_source = storage_source[::2]
    raw_dest = storage_dest[::2]
    estimator = _make_estimator(
        family,
        kind,
        raw_source,
        raw_dest,
        cond=_cond_for(kind),
        k=2,
        base=2,
        noise_level=0,
    )
    expected, _ = _python_estimate(
        family,
        kind,
        raw_dest,
        raw_source,
        cond=_cond_for(kind),
        k=2,
        base=2,
    )
    with _backend("rust"):
        estimator.source = raw_dest
        estimator.dest = raw_source
        assert estimator.global_val() == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert estimator.backend_used == "rust"
    storage_source[::2] = RNG.normal(size=N)
    storage_dest[::2] = RNG.normal(size=N)
    updated, _ = _python_estimate(
        family,
        kind,
        raw_dest,
        raw_source,
        cond=_cond_for(kind),
        k=2,
        base=2,
    )
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated, rel=1e-9, abs=1e-10)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("noise_level", [0, 0.05])
def test_native_input_immutability_levels(require_native, family, kind, noise_level):
    values, cond_value, before, cond_before = _immutability_payload(kind)
    estimator = _make_estimator(
        family,
        kind,
        *values,
        cond=cond_value,
        k=2,
        noise_level=noise_level,
        seed=42,
    )
    with _backend("rust"):
        estimator.global_val()
    _assert_items_equal(values, before)
    _assert_optional_equal(cond_value, cond_before)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_inplace_mutation_observed_on_recalculation(
    require_native, family, kind
):
    source_copy, dest_copy, cond_copy = _mutated_inputs(kind)
    with _backend("rust"):
        estimator = _make_estimator(
            family,
            kind,
            source_copy,
            dest_copy,
            cond=cond_copy,
            k=3,
            parameter=1.5,
        )
        first = estimator.global_val()
        _reverse_in_place((source_copy, dest_copy, cond_copy))
        estimator.res_global = None
        estimator.res_local = None
        second = estimator.global_val()
    expected, _ = _python_estimate(
        family,
        kind,
        source_copy,
        dest_copy,
        cond=cond_copy,
        k=3,
        parameter=1.5,
    )
    assert second == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert second != pytest.approx(first)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_attributes_preserved_after_calculation(require_native, family, kind):
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    source_before = estimator.source
    dest_before = estimator.dest
    cond_before = _cond_attribute(estimator, kind)
    with _backend("rust"):
        estimator.global_val()
    assert estimator.source is source_before
    assert estimator.dest is dest_before
    assert _cond_attribute(estimator, kind) is cond_before


def _apply_valid_reassignment(estimator, assign_id):
    if assign_id == "source-dest-swap":
        estimator.source = DEST.copy()
        estimator.dest = SOURCE
    elif assign_id == "dest-copy":
        estimator.dest = DEST.copy()[::-1]
    else:
        estimator.cond = COND.copy()[::-1]


def _reassignment_expectation(family, kind, assign_id):
    if assign_id == "source-dest-swap":
        return _python_estimate(
            family, kind, DEST, SOURCE, cond=_cond_for(kind), k=2, parameter=1.5
        )[0]
    if assign_id == "dest-copy":
        return _python_estimate(
            family,
            kind,
            SOURCE,
            DEST[::-1],
            cond=_cond_for(kind),
            k=2,
            parameter=1.5,
        )[0]
    return _python_estimate(
        family,
        kind,
        SOURCE,
        DEST,
        cond=COND[::-1],
        k=2,
        parameter=1.5,
    )[0]


_REASSIGNMENT_CASES = (
    ("te", "source-dest-swap"),
    ("te", "dest-copy"),
    ("cte", "source-dest-swap"),
    ("cte", "dest-copy"),
    ("cte", "cond-copy"),
)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,assign_id", _REASSIGNMENT_CASES)
def test_native_valid_reassignment_recalculates(
    require_native, family, kind, assign_id
):
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    _apply_valid_reassignment(estimator, assign_id)
    with _backend("rust"):
        value = estimator.global_val()
    expected = _reassignment_expectation(family, kind, assign_id)
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_parameter_reassignment_recalculates(require_native, family, kind):
    estimator = _make_estimator(family, kind, cond=_cond_for(kind), k=2, parameter=1.5)
    with _backend("rust"):
        first = estimator.global_val()
        setattr(estimator, _PARAM_NAMES[family], 1.0)
        estimator.res_global = None
        estimator.res_local = None
        second = estimator.global_val()
    expected, _ = _python_estimate(
        family, kind, cond=_cond_for(kind), k=2, parameter=1.0
    )
    assert second == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert second != pytest.approx(first)


def _step_validation_case(family, label):
    return {
        "k": ({"k": 0}, "number of nearest neighbors", 1),
        "parameter": (_param_override(family, 0), "parameter", 1),
        "metric": ({"minkowski_p": 0.5}, "Minkowski power parameter", 1),
        "noise": ({"noise_level": -1}, "noise level must be non-negative", 0),
    }[label]


def _run_transfer_intent(estimator, intent):
    if intent == "global":
        return estimator.global_val()
    with pytest.raises(UnsupportedOperation):
        estimator.local_vals()
    return estimator.res_global


def _unrepresentable_noise_outcome(family, kind, backend, rng):
    estimator = _make_estimator(
        family,
        kind,
        array([0.0, 1.0]),
        array([1.0, 0.0]),
        cond=_short_cond(kind),
        k=1,
        step_size=2,
        noise_level=10**400,
        parameter=1.5,
    )
    estimator.rng = rng
    return _outcome(backend, estimator.global_val)


# --- Offsets, histories, warnings and base policy --------------------------


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "option",
    [{"prop_time": 1}, {"offset": 1}],
    ids=["prop-time", "offset"],
)
def test_cte_rejects_prop_time_and_offset(family, option):
    with pytest.raises(ValueError, match="not compatible"):
        _make_estimator(family, "cte", SOURCE, DEST, cond=COND, **option)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "option",
    [{"prop_time": 1}, {"offset": 1}],
    ids=["prop-time", "offset"],
)
def test_te_accepts_prop_time_and_offset(family, option):
    with _backend("python"):
        estimator = _make_estimator(family, "te", SOURCE, DEST, **option)
        assert np.isfinite(estimator.global_val())


@pytest.mark.parametrize("family", FAMILIES)
def test_te_offset_alias_warning_and_parity(caplog, require_native, family):
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend("python"):
        expected = _make_estimator(family, "te", SOURCE, DEST, offset=1).global_val()
    assert any(
        "Using the `offset` parameter as `prop_time`" in record.message
        for record in caplog.records
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend("rust"):
        estimator = _make_estimator(family, "te", SOURCE, DEST, offset=1)
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert any(
        "Using the `offset` parameter as `prop_time`" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_te_offset_and_prop_time_both_set_error(family):
    with pytest.raises(ValueError, match="Both `offset` and `prop_time` are set"):
        _make_estimator(family, "te", SOURCE, DEST, prop_time=1, offset=1)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "kind,source,dest,cond,match",
    [
        ("te", SOURCE, DEST[:10], None, "same length"),
        ("cte", SOURCE, DEST[:10], COND, "same length"),
        ("cte", SOURCE, DEST, COND[:10], "same length"),
    ],
    ids=["te-dest", "cte-dest", "cte-cond"],
)
def test_transfer_length_errors_match_python(
    family, kind, backend, source, dest, cond, match
):
    kwargs = _cond_kwargs(kind, cond)
    with _backend(backend), pytest.raises(ValueError, match=match):
        _make_estimator(family, kind, source, dest, k=2, **kwargs)


def _invalid_history_error_cases():
    cases = []
    for kind, field in _HISTORY_FIELDS:
        values = (0,) if field == "step_size" else (0, -1, 1.5, True, None)
        for value in values:
            cases.append((kind, field, value))
    return tuple(cases)


_INVALID_HISTORY_CASES = _invalid_history_error_cases()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,field,value", _INVALID_HISTORY_CASES)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_invalid_positive_history_errors(
    require_native, family, kind, field, value, backend
):
    values = _history_override(field, value)
    with _backend(backend), pytest.raises(ValueError, match=_positive_error(kind)):
        _make_estimator(
            family, kind, SOURCE, DEST, cond=_cond_for(kind), **values
        ).global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [-1, 1.5, True, None])
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_invalid_step_size_constructor_errors(family, kind, value, backend):
    with (
        _backend(backend),
        pytest.raises(
            ValueError, match="The step_size must be a non-negative integer."
        ),
    ):
        _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            step_size=value,
        )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_huge_history_errors(require_native, family, kind, field, backend):
    with _backend(backend), pytest.raises(ValueError, match=_history_error(kind)):
        _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            **{field: 2**100},
        ).global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["python", "auto"])
def test_unrepresentable_noise_pure_fallback_precedes_history(
    caplog, family, kind, backend
):
    rng = default_rng(123)
    state_before = copy.deepcopy(rng.bit_generator.state)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        python_outcome = _unrepresentable_noise_outcome(
            family, kind, "python", default_rng(123)
        )
        outcome = _unrepresentable_noise_outcome(family, kind, backend, rng)
    _assert_outcome_matches(outcome, python_outcome)
    assert outcome[0] is OverflowError
    assert rng.bit_generator.state == state_before
    _assert_step_warning(caplog, kind, expected=0)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_unrepresentable_noise_auto_matches_python_without_history_warning(
    require_native, native_spy, caplog, family, kind
):
    rng_python = default_rng(123)
    py_state_before = copy.deepcopy(rng_python.bit_generator.state)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        python_outcome = _unrepresentable_noise_outcome(
            family, kind, "python", rng_python
        )
    assert rng_python.bit_generator.state == py_state_before
    _assert_step_warning(caplog, kind, expected=0)
    rng_auto = default_rng(123)
    auto_state_before = copy.deepcopy(rng_auto.bit_generator.state)
    native_spy.reset()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = _unrepresentable_noise_outcome(family, kind, "auto", rng_auto)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert auto_outcome[0] is OverflowError
    assert rng_auto.bit_generator.state == auto_state_before
    assert native_spy.calls == []
    _assert_step_warning(caplog, kind, expected=0)
    assert any(
        "cannot represent this noise_level" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("entry", ["global", "local"])
def test_native_unrepresentable_noise_rust_rejected_before_history(
    require_native, native_spy, caplog, family, kind, entry
):
    rng = default_rng(123)
    state_before = copy.deepcopy(rng.bit_generator.state)
    native_spy.reset()
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="cannot represent this noise_level"
        ),
    ):
        estimator = _make_estimator(
            family,
            kind,
            array([0.0, 1.0]),
            array([1.0, 0.0]),
            cond=_short_cond(kind),
            k=1,
            step_size=2,
            noise_level=10**400,
        )
        estimator.rng = rng
        _request(estimator, entry)
    assert estimator.backend_used is None
    assert rng.bit_generator.state == state_before
    assert native_spy.calls == []
    _assert_step_warning(caplog, kind, expected=0)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "settings,expected",
    [
        ({"src_hist_len": 1, "dest_hist_len": 1, "step_size": 2}, 1),
        ({"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2}, 0),
    ],
    ids=["warning", "silent"],
)
def test_native_short_history_warning_precedence(
    require_native, caplog, family, kind, backend, settings, expected
):
    source = array([1.0, 2.0])
    dest = array([2.0, 1.0])
    cond = _short_cond(kind)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=_history_error(kind)),
    ):
        _make_estimator(family, kind, source, dest, cond=cond, **settings).global_val()
    _assert_step_warning(caplog, kind, expected=expected)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_empty_data_history_error_and_warning(
    require_native, caplog, family, kind, backend
):
    empty = array([], dtype=float64)
    cond = _empty_cond(kind)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=_history_error(kind)),
    ):
        _make_estimator(family, kind, empty, empty, cond=cond, step_size=2).global_val()
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("intent", ["global", "local"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_step_warning_once_for_native_flows(
    require_native, caplog, family, kind, intent, backend
):
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend(backend):
        estimator = _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            step_size=2,
            parameter=1.5,
        )
        _run_transfer_intent(estimator, intent)
    assert estimator.backend_used == "rust"
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize("label", ["k", "parameter", "metric", "noise"])
def test_native_step_warning_before_hard_validation_errors(
    require_native, caplog, family, kind, backend, label
):
    overrides, match, expected = _step_validation_case(family, label)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=match),
    ):
        estimator = _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            step_size=2,
            parameter=1.5,
        )
        _apply_overrides(estimator, overrides)
        estimator.global_val()
    _assert_step_warning(caplog, kind, expected=expected)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "kind,expected_warnings",
    [("te", 1), ("cte", 0)],
    ids=["te-warns", "cte-silent"],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_noninteger_step_positive_error_warning_parity(
    require_native, caplog, family, kind, expected_warnings, backend
):
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend(backend):
        estimator = _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
        )
        estimator.step_size = 1.5
        with pytest.raises(ValueError, match=_positive_error(kind)):
            estimator.global_val()
    _assert_step_warning(caplog, kind, expected=expected_warnings)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_step_warning_before_hard_layout_error(
    require_native, caplog, family, kind, backend
):
    foreign_source = array(SOURCE, dtype=FOREIGN_FLOAT64)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(UnsupportedBackendOperationError, match="non-native byte order"),
    ):
        _make_estimator(
            family,
            kind,
            foreign_source,
            DEST,
            cond=_cond_for(kind),
            step_size=2,
        ).global_val()
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("flag", ["permute_src", "resample_src"])
def test_native_resampling_auto_soft_fallback(
    require_native, caplog, family, kind, flag
):
    estimator = _make_estimator(
        family, kind, SOURCE, DEST, cond=_cond_for(kind), step_size=2
    )
    setattr(estimator, flag, default_rng(7))
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend("auto"):
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert np.isfinite(value)
    assert any(
        "cannot orchestrate source permutation or resampling" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    _assert_step_warning(caplog, kind)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("flag", ["permute_src", "resample_src"])
def test_native_resampling_rust_unsupported(require_native, family, kind, flag):
    estimator = _make_estimator(family, kind, SOURCE, DEST, cond=_cond_for(kind))
    setattr(estimator, flag, default_rng(7))
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="orchestrate"),
    ):
        estimator.global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_both_resampling_flags_auto_matches_python(
    require_native, caplog, family, kind
):
    python_outcome = _run_resampling_outcome(family, kind, "python")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = _run_resampling_outcome(family, kind, "auto")
    assert auto_outcome[0] == python_outcome[0]
    assert auto_outcome[1] == python_outcome[1]
    assert "Only one of permute_src or resample_src" in str(auto_outcome[1])
    _assert_log_contains(caplog, "using the Python backend instead")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
def test_native_invalid_base_falls_back_or_raises(require_native, family, kind, base):
    parameter = _base_sensitive_parameter(family)

    def call():
        return _make_estimator(
            family,
            kind,
            SOURCE,
            DEST,
            cond=_cond_for(kind),
            base=base,
            parameter=parameter,
        ).global_val()

    python_outcome = _outcome("python", call)
    auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    _check_base_python_outcome(family, kind, base, parameter, python_outcome)
    with (
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        call()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf])
def test_native_tsallis_q_not_one_ignores_invalid_base_public(
    require_native, kind, base
):
    expected, _ = _python_estimate(
        "tsallis",
        kind,
        cond=_cond_for(kind),
        parameter=1.5,
        base=base,
        k=2,
    )
    value, estimator = _native_estimate(
        "tsallis",
        kind,
        cond=_cond_for(kind),
        parameter=1.5,
        base=base,
        k=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_adapter_tsallis_q_not_one_does_not_touch_base(kind):
    class ExplodingBase:
        def __eq__(self, other):
            raise AssertionError("base must not be inspected")

        def __lt__(self, other):
            raise AssertionError("base must not be inspected")

    estimator = _adapter_estimator("tsallis", kind, base=ExplodingBase(), q=1.5)
    assert _validator_for("tsallis", kind)(estimator) is None
    assert adapter._tsallis_scale(estimator) == 1.0
    assert not isinstance(_prepare_for("tsallis", kind)(estimator), DescriptorRejection)


# --- Public API parity -----------------------------------------------------


def _dtype_payload(dtype):
    if dtype is bool_:
        source = array([True, False, True, True, False, True, False, True] * 4)
        dest = array([False, True, True, False, True, False, True, True] * 4)
        cond = array([True, True, False, False, True, False, True, False] * 4)
    elif dtype in (float32, float64):
        source = array([0.1, 0.7, -0.2, 1.3, 0.4, -0.5, 0.9, 0.2] * 4, dtype=dtype)
        dest = array([0.3, 0.1, 0.8, -0.4, 0.6, 1.0, -0.1, 0.5] * 4, dtype=dtype)
        cond = array([1.0, 0.2, -0.6, 0.9, 0.1, 0.4, -0.3, 0.7] * 4, dtype=dtype)
    else:
        source = array([1, 3, 2, 4, 1, 3, 2, 0] * 4, dtype=dtype)
        dest = array([2, 1, 4, 3, 2, 1, 4, 0] * 4, dtype=dtype)
        cond = array([1, 2, 3, 4, 1, 2, 3, 4] * 4, dtype=dtype)
    return source, dest, cond


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,data,cond", _TRANSFER_CASES)
@pytest.mark.parametrize("history", _HISTORY_CASES[:3])
def test_native_parity_histories_step_and_2d(
    require_native, family, kind, data, cond, history
):
    expected, _ = _python_estimate(
        family,
        kind,
        *data,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
        **history,
    )
    value, estimator = _native_estimate(
        family,
        kind,
        *data,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
        **history,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("parameter", [0.5, 1.0, 1.5, 2.0])
def test_native_parity_k_and_alpha_q(require_native, family, kind, k, parameter):
    expected, _ = _python_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=k,
        parameter=parameter,
        base=2,
    )
    value, estimator = _native_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=k,
        parameter=parameter,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_native_parity_bases(require_native, family, kind, base, parameter):
    expected, _ = _python_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=parameter,
        base=base,
    )
    value, estimator = _native_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=parameter,
        base=base,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("k", [1, 2, 4])
def test_native_exact_k_plus_one_zero_branch(require_native, family, kind, k):
    source = SOURCE[:8]
    dest = DEST[:8]
    cond = _cond_prefix(kind, 8)
    expected, _ = _python_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond,
        k=k,
        parameter=float(k + 1),
        base=2,
    )
    value, estimator = _native_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond,
        k=k,
        parameter=float(k + 1),
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert expected == 0.0
    assert value == pytest.approx(0.0, abs=1e-12)


def _pole_outcome(family, kind, parameter, backend):
    return _outcome(
        backend,
        lambda: _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=2,
            parameter=parameter,
        ).global_val(),
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("parameter", [4.0, 7.0])
def test_native_integer_parameter_pole_falls_back_or_raises(
    fake_native, family, kind, parameter
):
    fake_native.reset_calls()
    _assert_outcome_matches(
        _pole_outcome(family, kind, parameter, "auto"),
        _pole_outcome(family, kind, parameter, "python"),
    )
    assert _fake_calls(fake_native, family, kind) == 0
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="gamma pole"),
    ):
        _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=2,
            parameter=parameter,
        ).global_val()
    assert _fake_calls(fake_native, family, kind) == 0


def _nonfinite_parameter_outcome(family, kind, value, backend):
    return _outcome(
        backend,
        lambda: _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=2,
            parameter=value,
        ).global_val(),
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [nan, inf])
def test_native_nonfinite_parameter_falls_back_or_raises(
    fake_native, family, kind, value
):
    fake_native.reset_calls()
    _assert_outcome_matches(
        _nonfinite_parameter_outcome(family, kind, value, "auto"),
        _nonfinite_parameter_outcome(family, kind, value, "python"),
    )
    assert _fake_calls(fake_native, family, kind) == 0
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="non-finite"),
    ):
        _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=2,
            parameter=value,
        ).global_val()


def _mutated_parameter_outcome(family, kind, value, backend):
    def call():
        estimator = _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=2,
            parameter=1.5,
        )
        setattr(estimator, _PARAM_NAMES[family], value)
        return estimator.global_val()

    return _outcome(backend, call)


def _raise_mutated_parameter(family, kind, value):
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=1.5,
    )
    setattr(estimator, _PARAM_NAMES[family], value)
    return estimator.global_val()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("value", [0, -1])
def test_native_mutated_parameter_matches_python_outcome(
    require_native, family, kind, value
):
    _assert_outcome_matches(
        _mutated_parameter_outcome(family, kind, value, "auto"),
        _mutated_parameter_outcome(family, kind, value, "python"),
    )
    with _backend("rust"), pytest.raises(ValueError, match="parameter"):
        _raise_mutated_parameter(family, kind, value)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "prop_time,step_size,history",
    [
        (1, 1, {}),
        (-1, 1, {}),
        (1, 2, {}),
        (2, 2, {"src_hist_len": 2, "dest_hist_len": 2}),
        (0, 1, {"src_hist_len": 2, "dest_hist_len": 2}),
    ],
)
def test_native_te_parity_prop_time_values(
    require_native, family, prop_time, step_size, history
):
    kwargs = {
        "prop_time": prop_time,
        "step_size": step_size,
        "parameter": 1.5,
        **history,
    }
    expected, _ = _python_estimate(family, "te", k=2, base=2, **kwargs)
    value, estimator = _native_estimate(family, "te", k=2, base=2, **kwargs)
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_parity_supported_dtypes(require_native, dtype, family, kind):
    source_values, dest_values, cond_values = _dtype_payload(dtype)
    cond = _cond_arg(kind, cond_values)
    expected, _ = _python_estimate(
        family,
        kind,
        source_values,
        dest_values,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
        noise_level=0,
    )
    value, estimator = _native_estimate(
        family,
        kind,
        source_values,
        dest_values,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
        noise_level=0,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_parity_strided_views(require_native, prep_guard, family, kind):
    storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0] * 8)
    source = storage[::2]
    dest = -0.5 * source + 0.3 * array([1.0, 0.2, 0.8, -0.1] * 8)
    cond = 0.2 * dest + 0.1 * array([0.3, 0.4, 0.5, 0.6] * 8)
    cond_arg = _cond_arg(kind, cond)
    expected, _ = _python_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond_arg,
        k=2,
        parameter=1.5,
        base=2,
    )
    guard = prep_guard()
    value, estimator = _native_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond_arg,
        k=2,
        parameter=1.5,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("total_dimension", [4, 8, 16, 31, 32])
def test_native_runtime_dimensions_up_to_32(
    require_native, prep_guard, family, kind, total_dimension
):
    source, dest, cond = _dimension_inputs(kind, total_dimension)
    expected, _ = _python_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
    )
    guard = prep_guard()
    value, estimator = _native_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_dimensions_above_32_soft_fallback(require_native, caplog, family, kind):
    source, dest, cond = _above_dimension_inputs(kind)

    def call():
        return _make_estimator(
            family, kind, source, dest, cond=cond, k=2, parameter=1.5
        ).global_val()

    python_outcome = _outcome("python", call)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert any(
        "at most 32 dimensions" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        call()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_embedded_dimension_33_soft_fallback(
    require_native, caplog, family, kind
):
    source, dest, cond = _dimension_inputs(kind, 33)

    def call():
        return _make_estimator(
            family, kind, source, dest, cond=cond, k=2, parameter=1.5
        ).global_val()

    python_outcome = _outcome("python", call)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert any(
        "at most 32 dimensions" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        call()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_k_ge_embedded_sample_count_soft_fallback(
    require_native, caplog, family, kind
):
    source = SOURCE[:6]
    dest = DEST[:6]
    cond = _cond_prefix(kind, 6)
    history = {"src_hist_len": 2, "step_size": 2}

    def call():
        return _make_estimator(
            family,
            kind,
            source,
            dest,
            cond=cond,
            k=1,
            parameter=1.5,
            **history,
        ).global_val()

    python_outcome = _outcome("python", call)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert any(
        "self-queries require k < number of samples (k=1, samples=1)" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="samples=1"),
    ):
        call()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "source,dest,cond",
    [
        (
            array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]),
            array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0]),
            array([0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
        ),
        (
            zeros(8),
            zeros(8),
            zeros(8),
        ),
        (
            array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]),
            array([4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0]),
            array([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]),
        ),
    ],
    ids=["clustered", "constant", "pairs"],
)
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_native_degenerate_zero_distance_parity(
    require_native, family, kind, source, dest, cond, parameter
):
    cond_arg = _cond_arg(kind, cond)
    expected, _ = _python_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond_arg,
        k=2,
        parameter=parameter,
        base=2,
    )
    value, estimator = _native_estimate(
        family,
        kind,
        source,
        dest,
        cond=cond_arg,
        k=2,
        parameter=parameter,
        base=2,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10, equal_nan=True)


# --- Noise and RNG policy --------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "noise_level",
    [0, -0.0, False, None],
    ids=["zero", "neg-zero", "false", "none"],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_zero_noise_draws_no_rng_and_passes_no_seed(
    require_native, native_spy, family, kind, noise_level, backend
):
    expected, _ = _python_estimate(
        family, kind, cond=_cond_for(kind), k=2, parameter=1.5, noise_level=0
    )
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=2,
        parameter=1.5,
        noise_level=noise_level,
    )
    estimator.rng = _ExplodingRng()
    native_spy.reset()
    with _backend(backend):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == f"{family}_{kind}_global"
    ]
    assert len(calls) == 1
    assert calls[0][_native_noise_index(kind)] == 0.0
    assert calls[0][_native_noise_seed_index(kind)] is None


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rng_kind", ["generator", "legacy"])
def test_native_nonzero_noise_seeded_deterministic_and_advances(
    require_native, family, kind, rng_kind
):
    values, first, second = _deterministic_noise(family, kind, _rng_factory(rng_kind))
    assert values[0] == pytest.approx(values[1])
    assert first != pytest.approx(second)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("intent", ["global_repeat", "global_then_local", "local_only"])
def test_native_noise_uses_seed_not_python_normal_stream(
    require_native, native_spy, family, kind, intent
):
    rng = _GuardedRng(13)
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        parameter=1.5,
    )
    estimator.rng = rng
    native_spy.reset()
    with _backend("rust"):
        expected_draws = _execute_noise_flow(estimator, intent)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name == f"{family}_{kind}_global"
    ]
    assert rng.integer_calls == expected_draws
    assert len(calls) == expected_draws
    assert all(
        isinstance(args[_native_noise_seed_index(kind)], int)
        and args[_native_noise_seed_index(kind)] != 0
        for args in calls
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_unsupported_rng_nonzero_noise_rust_error(require_native, family, kind):
    estimator = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        parameter=1.5,
    )
    estimator.rng = object()
    with (
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="requires a NumPy Generator"
        ),
    ):
        estimator.global_val()
    assert estimator.backend_used is None


def _unsupported_rng_outcome(family, kind, backend):
    def call():
        estimator = _make_estimator(
            family,
            kind,
            cond=_cond_for(kind),
            k=3,
            noise_level=0.05,
            parameter=1.5,
        )
        estimator.rng = object()
        return estimator.global_val()

    return _outcome(backend, call)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_unsupported_rng_nonzero_noise_auto_matches_python(
    require_native, family, kind
):
    _assert_outcome_matches(
        _unsupported_rng_outcome(family, kind, "auto"),
        _unsupported_rng_outcome(family, kind, "python"),
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_nonzero_noise_seed_matches_across_instances(
    require_native, family, kind
):
    first = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        parameter=1.5,
        seed=21,
    )
    second = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        parameter=1.5,
        seed=21,
    )
    other = _make_estimator(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        noise_level=0.05,
        parameter=1.5,
        seed=22,
    )
    with _backend("rust"):
        value_a = first.global_val()
        value_b = second.global_val()
        value_c = other.global_val()
    assert value_a == value_b
    assert value_a != pytest.approx(value_c)
    assert np.isfinite(value_a)


# --- Direct native ABI -----------------------------------------------------


def test_native_renyi_tsallis_te_cte_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    expected = {
        "te.renyi.global",
        "cte.renyi.global",
        "te.tsallis.global",
        "cte.tsallis.global",
    }
    assert expected <= capabilities
    local_capabilities = {
        f"{kind}.{family}.local" for family in FAMILIES for kind in KINDS
    }
    assert local_capabilities.isdisjoint(capabilities)
    _assert_callables(
        require_native,
        (
            "renyi_te_global",
            "renyi_cte_global",
            "tsallis_te_global",
            "tsallis_cte_global",
        ),
    )
    assert all(
        not hasattr(require_native, f"{family}_{kind}_local")
        for family in FAMILIES
        for kind in KINDS
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("base", ["e", 2, 10])
@pytest.mark.parametrize("parameter", [1.0, 1.5])
def test_native_direct_abi_values_and_scaling(
    require_native, family, kind, base, parameter
):
    history = {
        "src_hist_len": 2,
        "dest_hist_len": 2,
        "cond_hist_len": 2,
        "step_size": 2,
    }
    expected, _ = _python_estimate(
        family,
        kind,
        cond=_cond_for(kind),
        k=3,
        parameter=parameter,
        base=base,
        **history,
    )
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(kind))
    assert _direct_call(
        require_native,
        family,
        kind,
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        parameter=parameter,
        base=_numeric_base(base),
        history=history,
        workers=1,
        force_cpu=True,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert _direct_call(
        require_native,
        family,
        kind,
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        parameter=parameter,
        base=_numeric_base(base),
        history=history,
        workers=-1,
        force_cpu=False,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_direct_abi_strided_tuple_and_matrix_decoding(
    require_native, family, kind
):
    storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0, 0.4, 99.0] * 4)[::2]
    other = array([0.2, 0.8, -0.3, 0.5, 0.1] * 4)
    cond = array([0.3, 0.1, 0.7, 0.2, -0.1] * 4)
    cond_arg = _cond_arg(kind, cond)
    expected = _python_estimate(
        family,
        kind,
        storage,
        other,
        cond=cond_arg,
        k=2,
        parameter=1.5,
    )[0]
    assert _direct_call(
        require_native,
        family,
        kind,
        _wire(storage),
        _wire(other),
        _wire_or_none(cond_arg),
        k=2,
        parameter=1.5,
        minkowski_p=2,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)

    tuple_group = (SOURCE, COND)
    stack = np.column_stack(tuple_group)
    tuple_cond = _cond_arg(kind, COND)
    expected_tuple = _python_estimate(
        family,
        kind,
        stack,
        DEST,
        cond=tuple_cond,
        k=2,
        parameter=1.5,
    )[0]
    assert _direct_call(
        require_native,
        family,
        kind,
        _wire(tuple_group),
        _wire(DEST),
        _wire_or_none(tuple_cond),
        k=2,
        parameter=1.5,
    ) == pytest.approx(expected_tuple, rel=1e-9, abs=1e-10)

    matrix_cond = _cond_arg(kind, MATRIX_COND)
    expected_matrix = _python_estimate(
        family,
        kind,
        MATRIX_SOURCE,
        MATRIX_DEST,
        cond=matrix_cond,
        k=2,
        parameter=1.5,
    )[0]
    assert _direct_call(
        require_native,
        family,
        kind,
        _wire(MATRIX_SOURCE),
        _wire(MATRIX_DEST),
        _wire_or_none(matrix_cond),
        k=2,
        parameter=1.5,
    ) == pytest.approx(expected_matrix, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("dtype", [bool_, int16, uint64, float32])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_direct_abi_dtype_decoding(require_native, dtype, family, kind):
    source_values, dest_values, cond_values = _dtype_payload(dtype)
    cond = _cond_arg(kind, cond_values)
    expected = _python_estimate(
        family,
        kind,
        source_values,
        dest_values,
        cond=cond,
        k=2,
        parameter=1.5,
        base=2,
        noise_level=0,
    )[0]
    assert _direct_call(
        require_native,
        family,
        kind,
        _wire(source_values),
        _wire(dest_values),
        _wire_or_none(cond),
        k=2,
        parameter=1.5,
        base=2.0,
    ) == pytest.approx(expected, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("base", [0.0, 1.0, -2.0, nan, inf])
def test_native_direct_tsallis_ignores_invalid_base_q_not_one(
    require_native, kind, base
):
    expected = _python_estimate(
        "tsallis",
        kind,
        cond=_cond_for(kind),
        k=3,
        parameter=1.5,
        base="e",
    )[0]
    assert _direct_call(
        require_native,
        "tsallis",
        kind,
        _wire(SOURCE),
        _wire(DEST),
        _wire_or_none(_cond_for(kind)),
        k=3,
        parameter=1.5,
        base=base,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("base", [0.0, 1.0, -2.0, nan, inf])
def test_native_direct_renyi_and_tsallis_q_one_reject_invalid_base(
    require_native, family, kind, base
):
    with pytest.raises(ValueError, match="Logarithm base must be finite"):
        _direct_call(
            require_native,
            family,
            kind,
            _wire(SOURCE),
            _wire(DEST),
            _wire_or_none(_cond_for(kind)),
            k=3,
            parameter=_base_sensitive_parameter(family),
            base=base,
        )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_direct_abi_noise_seeded_and_deterministic(require_native, family, kind):
    history = {"src_hist_len": 2, "dest_hist_len": 1, "step_size": 2}
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(kind))
    first = _direct_call(
        require_native,
        family,
        kind,
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        history=history,
        noise_level=0.05,
        noise_seed=42,
    )
    second = _direct_call(
        require_native,
        family,
        kind,
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        history=history,
        noise_level=0.05,
        noise_seed=42,
    )
    other = _direct_call(
        require_native,
        family,
        kind,
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        history=history,
        noise_level=0.05,
        noise_seed=43,
    )
    no_noise = _direct_call(
        require_native,
        family,
        kind,
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        history=history,
        noise_level=0.0,
    )
    assert first == second
    assert first != other
    assert first != pytest.approx(no_noise)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind", KINDS)
def test_native_direct_abi_validation_errors(require_native, family, kind):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(kind))
    with pytest.raises(ValueError, match="number of nearest neighbors"):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=0,
        )
    with pytest.raises(ValueError, match="positive"):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            parameter=0.0,
        )
    with pytest.raises(ValueError, match="Minkowski power parameter"):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            minkowski_p=0.5,
        )
    with pytest.raises(ValueError, match="noise level must be finite"):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            noise_level=-0.1,
        )
    with pytest.raises(ValueError, match="Invalid number of workers"):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            workers=0,
        )
    with pytest.raises(ValueError, match=_positive_error(kind)):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            history={"src_hist_len": 0},
        )
    with pytest.raises(ValueError, match=_history_error(kind)):
        _direct_call(
            require_native,
            family,
            kind,
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            _wire_or_none(_cond_prefix(kind, 2)),
            k=1,
            history={"src_hist_len": 2},
        )
    with pytest.raises(ValueError, match="same number of rows"):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            _wire(DEST[:5]),
            cond_wire,
            k=2,
        )
    bad_source = SOURCE.copy()
    bad_source[2] = nan
    with pytest.raises(ValueError, match="data must be finite"):
        _direct_call(
            require_native,
            family,
            kind,
            _wire(bad_source),
            dest_wire,
            cond_wire,
            k=2,
        )
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        _direct_call(
            require_native,
            family,
            kind,
            _wire(zeros((4, 33))),
            _wire(zeros((4, 1))),
            _wire_or_none(_cond_prefix(kind, 4)),
            k=1,
        )
    with pytest.raises(ValueError, match="requires non-empty data"):
        _direct_call(
            require_native,
            family,
            kind,
            ((0, 0, 1, 11, 8, 0),),
            dest_wire,
            cond_wire,
            k=2,
        )
    with pytest.raises(
        ValueError, match="number of nearest neighbors must be smaller than the number"
    ):
        _direct_call(
            require_native,
            family,
            kind,
            source_wire,
            dest_wire,
            cond_wire,
            k=N,
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_native_direct_abi_cte_history_and_cond_errors(require_native, family):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    with pytest.raises(ValueError, match=CTE_POSITIVE_ERROR):
        _direct_call(
            require_native,
            family,
            "cte",
            source_wire,
            dest_wire,
            _wire(COND),
            k=2,
            history={"cond_hist_len": 0},
        )
    with pytest.raises(ValueError, match="same number of rows"):
        _direct_call(
            require_native,
            family,
            "cte",
            source_wire,
            _wire(DEST),
            _wire(COND[:5]),
            k=2,
        )
    bad_cond = COND.copy()
    bad_cond[1] = inf
    with pytest.raises(ValueError, match="data must be finite"):
        _direct_call(
            require_native,
            family,
            "cte",
            source_wire,
            _wire(DEST),
            _wire(bad_cond),
            k=2,
        )
    with pytest.raises(ValueError, match=CTE_HISTORY_ERROR):
        _direct_call(
            require_native,
            family,
            "cte",
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            _wire(COND[:2]),
            k=1,
            history={"cond_hist_len": 2},
        )
    with pytest.raises(ValueError, match=TE_HISTORY_ERROR):
        _direct_call(
            require_native,
            family,
            "te",
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            k=1,
            history={"src_hist_len": 2},
        )
