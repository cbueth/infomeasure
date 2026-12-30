"""Real-extension and protocol tests for native KSG TE/CTE operations."""

from contextlib import contextmanager
import copy
from io import UnsupportedOperation
import logging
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
from infomeasure.backends import expfam_ksg as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import NOT_APPLICABLE
from infomeasure.estimators.transfer_entropy.kraskov_stoegbauer_grassberger import (
    KSGCTEEstimator,
    KSGTEEstimator,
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
_ESTIMATOR_CLASSES = {"te": KSGTEEstimator, "cte": KSGCTEEstimator}
_TRANSFER_CASES = (
    ("te", (SOURCE, DEST), None),
    ("cte", (SOURCE, DEST), COND),
    ("te", (MATRIX_SOURCE, MATRIX_DEST), None),
    ("cte", (MATRIX_SOURCE, MATRIX_DEST), MATRIX_COND),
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
_DEFAULT_HISTORY = {
    "src_hist_len": 2,
    "dest_hist_len": 2,
    "cond_hist_len": 2,
    "step_size": 2,
}


@contextmanager
def _backend(name):
    with warnings.catch_warnings(), im.backend(name):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _make_estimator(measure, source=SOURCE, dest=DEST, cond=_DEFAULT_COND, **kwargs):
    kwargs.setdefault("noise_level", 0)
    if measure != "te":
        kwargs["cond"] = COND if cond is _DEFAULT_COND else cond
    return im.estimator(source, dest, measure=measure, approach="ksg", **kwargs)


def _estimate(
    measure,
    source=SOURCE,
    dest=DEST,
    *,
    cond=_DEFAULT_COND,
    base="e",
    local=False,
    backend="rust",
    **kwargs,
):
    with _backend(backend):
        estimator = _make_estimator(
            measure, source, dest, cond=cond, base=base, **kwargs
        )
        if local:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return global_value, local_values, estimator
        return estimator.global_val(), estimator


def _python_estimate(
    measure, data, *, cond=_DEFAULT_COND, base="e", local=False, **kwargs
):
    return _estimate(
        measure,
        *data,
        cond=cond,
        base=base,
        local=local,
        backend="python",
        **kwargs,
    )


def _native_estimate(
    measure, data, *, cond=_DEFAULT_COND, base="e", local=False, **kwargs
):
    return _estimate(
        measure,
        *data,
        cond=cond,
        base=base,
        local=local,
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


def _expected_local_length(n, history, measure):
    max_hist = max(
        history.get("src_hist_len", 1),
        history.get("dest_hist_len", 1),
        history.get("cond_hist_len", 1) if measure == "cte" else 1,
    )
    step = history.get("step_size", 1)
    return (n - max_hist * step + step - 1) // step


def _step_warning(measure):
    return TE_STEP_WARNING if measure == "te" else CTE_STEP_WARNING


def _history_error(measure):
    return TE_HISTORY_ERROR if measure == "te" else CTE_HISTORY_ERROR


def _positive_error(measure):
    return TE_POSITIVE_ERROR if measure == "te" else CTE_POSITIVE_ERROR


def _cond_for(measure):
    return COND if measure == "cte" else None


def _cond_kwargs(measure, cond):
    return {} if measure == "te" else {"cond": cond}


def _cond_arg(measure, cond):
    return cond if measure == "cte" else None


def _cond_prefix(measure, length):
    return COND[:length] if measure == "cte" else None


def _unrepresentable_noise_outcome(measure, backend, rng):
    estimator = _make_estimator(
        measure,
        array([0.0, 1.0]),
        array([1.0, 0.0]),
        cond=_short_cond(measure),
        k=1,
        step_size=2,
        noise_level=10**400,
    )
    estimator.rng = rng
    return _outcome(backend, estimator.global_val)


def _history_override(field, value):
    values = {field: value}
    if field != "step_size":
        values["step_size"] = 1
    return values


def _short_cond(measure):
    return array([0.5, 0.5]) if measure == "cte" else None


def _empty_cond(measure):
    return array([], dtype=float64) if measure == "cte" else None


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


def _mutated_inputs(measure):
    cond = COND.copy() if measure == "cte" else None
    return SOURCE.copy(), DEST.copy(), cond


def _immutability_payload(measure):
    values = [SOURCE.copy(), DEST.copy()]
    cond_value = COND.copy() if measure == "cte" else None
    before = [item.copy() for item in values]
    cond_before = cond_value.copy() if cond_value is not None else None
    return values, cond_value, before, cond_before


def _cond_attribute(estimator, measure):
    return estimator.cond if measure == "cte" else None


def _dimension_inputs(measure, total_dimension):
    extra_cond = 1 if measure == "cte" else 0
    dest_cols = max(1, (total_dimension - extra_cond - 1) // 2)
    src_cols = total_dimension - 2 * dest_cols - extra_cond
    source = RNG.normal(size=(12, src_cols))
    dest = RNG.normal(size=(12, dest_cols))
    cond = RNG.normal(size=(12, 1)) if measure == "cte" else None
    return source, dest, cond


def _above_dimension_inputs(measure):
    source = RNG.normal(size=(12, 16))
    dest = RNG.normal(size=(12, 9))
    cond = RNG.normal(size=(12, 2)) if measure == "cte" else None
    return source, dest, cond


def _nonfinite_payload(measure, location, bad_value):
    source = SOURCE.copy()
    dest = DEST.copy()
    cond = COND.copy() if measure == "cte" else None
    if location == "source":
        source[3] = bad_value
    elif location == "dest":
        dest[2] = bad_value
    else:
        cond[1] = bad_value
    return source, dest, cond


def _request(estimator, call_kind):
    return estimator.local_vals() if call_kind == "local" else estimator.global_val()


def _noise_level_native_index(measure):
    return 4 if measure == "te" else 5


def _noise_seed_native_index(measure):
    return 9 if measure == "te" else 11


def _rng_factory(rng_kind):
    return (
        (lambda: default_rng(11))
        if rng_kind == "generator"
        else (lambda: RandomState(11))
    )


def _deterministic_noise(measure, rng_factory):
    values = []
    for _ in range(2):
        estimator = _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=0.05
        )
        estimator.rng = rng_factory()
        with _backend("rust"):
            values.append(estimator.global_val())
    advanced = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=0.05
    )
    advanced.rng = rng_factory()
    with _backend("rust"):
        first = advanced.global_val()
        advanced.res_global = None
        advanced.res_local = None
        second = advanced.global_val()
    return values, first, second


def _check_direct_dtype_decoding(require_native, measure):
    for dtype, values in (
        (bool_, [True, False, True, True, False, True, False, True]),
        (int16, [-3, 0, 5, 5, -3, 1, 2, 4]),
        (uint64, [0, 2**40, 2**40 + 1, 0, 2**40, 1, 3, 4]),
        (float32, [0.1, 0.7, -0.2, 0.7, 0.1, -0.5, 0.4, 0.9]),
    ):
        native_source = array(values, dtype=dtype)
        native_dest = native_source[::-1]
        native_cond = native_source if measure == "cte" else None
        expected_dtype = _python_estimate(
            measure, (native_source, native_dest), cond=native_cond, k=2
        )[0]
        assert _direct_call(
            require_native,
            measure,
            "global",
            _wire(native_source),
            _wire(native_dest),
            _wire_or_none(native_cond),
            k=2,
        ) == pytest.approx(expected_dtype, rel=1e-9, abs=1e-10)


def test_native_direct_abi_cond_prefixes():
    assert _cond_prefix("te", 2) is None
    assert_array_equal(_cond_prefix("cte", 2), COND[:2])


def _check_base_python_outcome(measure, base, python_outcome):
    estimator = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), base=base
    )
    if python_outcome[0] == "ok":
        estimator.global_val()
        assert estimator.backend_used == "python"
    else:
        with pytest.raises(python_outcome[0]) as error:
            estimator.global_val()
        assert str(error.value) == python_outcome[1]


def _warning_messages(caplog, needle):
    return [record.message for record in caplog.records if needle in record.message]


def _assert_log_contains(caplog, *fragments):
    assert any(
        all(fragment in record.message for fragment in fragments)
        for record in caplog.records
    )


def _assert_step_warning(caplog, measure, expected=1):
    needle = _step_warning(measure)
    assert _warning_messages(caplog, needle) == [needle] * expected


def _adapter_estimator(measure, **overrides):
    attrs = dict(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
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


def _prepare_for(measure):
    return adapter._prepare_ksg_te if measure == "te" else adapter._prepare_ksg_cte


def _assert_rejection(issue, fragments, *, hard=None):
    assert isinstance(issue, DescriptorRejection)
    if hard is not None:
        assert issue.hard is hard
    for fragment in fragments:
        assert fragment in issue.reason


def _direct_call(
    native,
    measure,
    entry,
    source_wire,
    dest_wire,
    cond_wire=None,
    *,
    k=2,
    ksg_id=1,
    noise_level=0.0,
    minkowski_p=inf,
    history=None,
    noise_seed=None,
    local_ptr=None,
    scale=1.0,
    workers=None,
    force_cpu=False,
):
    history = {} if history is None else history
    src_hist = history.get("src_hist_len", 1)
    dest_hist = history.get("dest_hist_len", 1)
    cond_hist = history.get("cond_hist_len", 1)
    step = history.get("step_size", 1)
    head = [source_wire, dest_wire]
    params = [k, ksg_id, noise_level, float(minkowski_p), src_hist, dest_hist]
    if measure == "cte":
        head.append(cond_wire)
        params.extend([cond_hist, step, noise_seed])
    else:
        params.extend([step, noise_seed])
    if entry == "local":
        params.extend([local_ptr, scale])
    params.extend([workers, force_cpu])
    method = getattr(native, f"ksg_{measure}_{entry}")
    return method(*head, *params)


def _noise_seed_index(measure):
    return 7 if measure == "te" else 8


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


def _fake_transfer_args(fake_native, measure):
    return fake_native.ksg_te_args if measure == "te" else fake_native.ksg_cte_args


def _fake_transfer_calls(fake_native, measure):
    if measure == "te":
        return fake_native.ksg_te_global_calls, fake_native.ksg_te_local_calls
    return fake_native.ksg_cte_global_calls, fake_native.ksg_cte_local_calls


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


def test_adapter_helper_validation_preparation_and_worker_mapping():
    estimator = _adapter_estimator("te", k=3, ksg_id=2, force_cpu=True)
    assert adapter._validate_ksg_te(estimator) is None
    assert adapter._validate_ksg_cte(estimator) is None
    assert adapter._validate_ksg_te(SimpleNamespace(base=0)) is not None
    assert adapter._validate_ksg_cte(SimpleNamespace(base=1)) is not None
    assert adapter._force_cpu(estimator) is True
    assert adapter._force_cpu(SimpleNamespace()) is False
    assert adapter._transfer_measure("te") == "KSG transfer entropy"
    assert adapter._transfer_measure("cte") == "KSG conditional transfer entropy"
    assert adapter._parse_optional_noise_level(
        _adapter_estimator("te", noise_level=None), "KSG"
    ) == (0.0, None)
    assert adapter._parse_optional_noise_level(
        _adapter_estimator("te", noise_level=False), "KSG"
    ) == (0.0, None)

    prepared = adapter._prepare_ksg_te(estimator)
    assert isinstance(prepared, adapter._PreparedKsgTE)
    assert prepared.n == N
    assert prepared.rows == N
    assert prepared.local_length == N - 1
    assert prepared.k == 3
    assert prepared.ksg_id == 2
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

    prepared_cte = adapter._prepare_ksg_cte(estimator)
    assert isinstance(prepared_cte, adapter._PreparedKsgCTE)
    assert prepared_cte.n == N
    assert prepared_cte.rows == N
    assert prepared_cte.local_length == N - 1
    assert prepared_cte.cond_wire == _wire(COND)
    assert prepared_cte.src_hist_len == 1
    assert prepared_cte.dest_hist_len == 1
    assert prepared_cte.cond_hist_len == 1
    assert prepared_cte.step_size == 1

    histories = _adapter_estimator(
        "te",
        src_hist_len=2,
        dest_hist_len=3,
        cond_hist_len=2,
        step_size=2,
    )
    prepared_te = adapter._prepare_ksg_te(histories)
    assert prepared_te.local_length == (N - 3 * 2 + 1) // 2
    prepared_cte_hist = adapter._prepare_ksg_cte(histories)
    assert prepared_cte_hist.local_length == (N - 3 * 2 + 1) // 2
    assert prepared_cte_hist.cond_hist_len == 2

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


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_input_source_branch_matrix(measure):
    prepare = _prepare_for(measure)
    assert prepare(_adapter_estimator(measure, source=None)) is NOT_APPLICABLE
    assert prepare(_adapter_estimator(measure, dest=None)) is NOT_APPLICABLE
    assert prepare(_adapter_estimator(measure, source=object())) is NOT_APPLICABLE
    missing_hooks = SimpleNamespace(
        base="e",
        k=2,
        ksg_id=1,
        noise_level=0,
        minkowski_p=inf,
        rng=default_rng(1),
        source=None,
        dest=None,
        cond=None,
    )
    assert prepare(missing_hooks) is NOT_APPLICABLE


def test_adapter_cte_missing_cond_not_applicable():
    assert (
        adapter._prepare_ksg_cte(_adapter_estimator("cte", cond=None)) is NOT_APPLICABLE
    )


def test_adapter_te_and_cte_prepare_branch_specific_attributes():
    te = adapter._prepare_ksg_te(
        _adapter_estimator("te", src_hist_len=2, dest_hist_len=3, step_size=2)
    )
    cte = adapter._prepare_ksg_cte(
        _adapter_estimator(
            "cte", src_hist_len=2, dest_hist_len=3, cond_hist_len=4, step_size=2
        )
    )
    assert te.src_hist_len == 2
    assert te.dest_hist_len == 3
    assert te.step_size == 2
    assert cte.src_hist_len == 2
    assert cte.dest_hist_len == 3
    assert cte.cond_hist_len == 4
    assert cte.local_length == (N - 4 * 2 + 1) // 2


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("k", 0, "number of nearest neighbors"),
        ("k", -1, "number of nearest neighbors"),
        ("k", 2.0, "number of nearest neighbors"),
        ("k", True, "number of nearest neighbors"),
        ("ksg_id", 3, "ksg_id must be 1 or 2"),
        ("ksg_id", "1", "ksg_id must be 1 or 2"),
        ("ksg_id", 0, "ksg_id must be 1 or 2"),
        ("minkowski_p", 0.999, "Minkowski power parameter must be positive"),
        ("minkowski_p", 0, "Minkowski power parameter must be positive"),
        ("minkowski_p", -inf, "Minkowski power parameter must be positive"),
        ("minkowski_p", nan, "Minkowski power parameter must be positive"),
        ("noise_level", -1, "noise level must be non-negative"),
        ("noise_level", -inf, "noise level must be non-negative"),
    ],
)
def test_adapter_invalid_parameter_errors(measure, attribute, value, match):
    estimator = _adapter_estimator(measure, **{attribute: value})
    with pytest.raises(ValueError, match=match):
        _prepare_for(measure)(estimator)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("noise_level", [nan, inf])
def test_adapter_nonfinite_noise_is_soft_rejection(measure, noise_level):
    issue = _prepare_for(measure)(_adapter_estimator(measure, noise_level=noise_level))
    _assert_rejection(issue, ("non-finite noise_level",), hard=False)
    assert "using the Python backend instead" in issue.warning


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_overflow_and_nonfinite_parameter_rejections(measure):
    huge = 10**400
    issue = _prepare_for(measure)(_adapter_estimator(measure, minkowski_p=huge))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "cannot represent this minkowski_p" in issue.reason
    noise_issue = _prepare_for(measure)(_adapter_estimator(measure, noise_level=huge))
    assert isinstance(noise_issue, DescriptorRejection)
    assert noise_issue.hard is False
    assert "cannot represent this noise_level" in noise_issue.reason


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_unrepresentable_noise_precedes_history_validation(caplog, measure):
    rng = _GuardedRng(3)
    estimator = _adapter_estimator(
        measure,
        noise_level=10**400,
        rng=rng,
        source=SOURCE[:2],
        dest=DEST[:2],
        cond=COND[:2],
        step_size=2,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        issue = _prepare_for(measure)(estimator)
    _assert_rejection(issue, ("cannot represent this noise_level",), hard=False)
    assert rng.integer_calls == 0
    _assert_step_warning(caplog, measure, expected=0)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("noise_level", [nan, inf])
def test_adapter_nonfinite_noise_keeps_history_validation_precedence(
    caplog, measure, noise_level
):
    estimator = _adapter_estimator(
        measure,
        noise_level=noise_level,
        source=SOURCE[:2],
        dest=DEST[:2],
        cond=COND[:2],
        step_size=2,
    )
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        _prepare_for(measure)(estimator)
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_unsupported_rng_rejection_and_zero_noise_skip(measure):
    zero = _adapter_estimator(measure, noise_level=-0.0, rng=object())
    prepared = _prepare_for(measure)(zero)
    assert isinstance(prepared, (adapter._PreparedKsgTE, adapter._PreparedKsgCTE))
    assert prepared.noise_seed is None
    issue = _prepare_for(measure)(
        _adapter_estimator(measure, noise_level=0.05, rng=object())
    )
    _assert_rejection(issue, ("does not support this RNG",), hard=False)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"k": 0},
        {"ksg_id": 3},
        {"minkowski_p": 0.5},
        {"noise_level": -1},
        {"_requested_workers": 0},
        {"minkowski_p": nan},
        {"noise_level": nan},
        {"rng": object(), "noise_level": 0.1},
    ],
)
def test_adapter_seed_derivation_runs_after_all_non_rng_checks(measure, overrides):
    rng = _GuardedRng(5)
    values = {"rng": rng, "noise_level": 0.05}
    values.update(overrides)
    estimator = _adapter_estimator(measure, **values)
    with pytest.raises(Exception):
        issue = _prepare_for(measure)(estimator)
        raise ValueError(issue.reason)
    assert rng.integer_calls == 0


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_noise_seed_derivation_deterministic_and_advances(measure):
    first = _adapter_estimator(measure, noise_level=0.05)
    first.rng = default_rng(7)
    seeded = _adapter_estimator(measure, noise_level=0.05)
    seeded.rng = default_rng(7)
    prepared_a = _prepare_for(measure)(first)
    prepared_b = _prepare_for(measure)(seeded)
    assert isinstance(prepared_a.noise_seed, int)
    assert prepared_a.noise_seed == prepared_b.noise_seed
    assert prepared_a.noise_seed != 0
    prepared_c = _prepare_for(measure)(first)
    assert prepared_c.noise_seed != prepared_a.noise_seed


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_noise_seed_legacy_randomstate_and_unsupported(measure):
    legacy = _adapter_estimator(measure, noise_level=0.05, rng=RandomState(9))
    prepared = _prepare_for(measure)(legacy)
    assert isinstance(prepared.noise_seed, int)
    issue = _prepare_for(measure)(
        _adapter_estimator(measure, noise_level=0.05, rng=object())
    )
    assert isinstance(issue, DescriptorRejection)
    assert "requires a NumPy Generator or RandomState" in issue.reason


@pytest.mark.parametrize("measure", ["te", "cte"])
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
        ({"src_hist_len": 16, "dest_hist_len": 16}, ("at most 32 dimensions",)),
        ({"k": 100}, ("self-queries require k < number of samples",)),
        ({"permute_src": True}, ("orchestrate",)),
        ({"resample_src": True}, ("orchestrate",)),
    ],
)
def test_adapter_prepare_soft_policy_rejections(measure, overrides, fragments):
    issue = _prepare_for(measure)(_adapter_estimator(measure, **overrides))
    _assert_rejection(issue, fragments, hard=False)
    assert issue.warning is not None
    assert "using the Python backend instead" in issue.warning


def test_adapter_cte_row_mismatch_conditional_message():
    issue = adapter._prepare_ksg_cte(_adapter_estimator("cte", cond=COND[:16]))
    _assert_rejection(
        issue, ("same number of rows", "all data and conditioning arrays"), hard=False
    )


def test_adapter_te_row_mismatch_unconditional_message():
    issue = adapter._prepare_ksg_te(_adapter_estimator("te", dest=DEST[:16]))
    _assert_rejection(issue, ("same number of rows", "all data arrays"), hard=False)


@pytest.mark.parametrize(
    "measure,overrides,fragments",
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
def test_adapter_hard_layout_rejections(measure, overrides, fragments):
    issue = _prepare_for(measure)(_adapter_estimator(measure, **overrides))
    _assert_rejection(issue, fragments, hard=True)
    assert issue.warning is None


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_hard_rejection_precedes_resampling(measure):
    issue = _prepare_for(measure)(
        _adapter_estimator(
            measure,
            source=NON_CONTIGUOUS_2D,
            dest=MATRIX_DEST,
            cond=NON_CONTIGUOUS_2D,
            permute_src=True,
        )
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_non_numeric_dtype_soft_rejection(measure):
    bad = array(["a", "b"] * (N // 2))
    issue = _prepare_for(measure)(_adapter_estimator(measure, source=bad))
    _assert_rejection(issue, ("does not support dtype",), hard=False)


@pytest.mark.parametrize(
    "prepare,kind",
    [(adapter._prepare_ksg_te, "te"), (adapter._prepare_ksg_cte, "cte")],
)
def test_adapter_prepare_emits_step_warning(caplog, prepare, kind):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        prepared = prepare(_adapter_estimator(kind, step_size=2))
    assert isinstance(prepared, (adapter._PreparedKsgTE, adapter._PreparedKsgCTE))
    _assert_step_warning(caplog, kind)


def test_adapter_te_noninteger_step_warns_before_positive_error(caplog):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=TE_POSITIVE_ERROR),
    ):
        adapter._prepare_ksg_te(_adapter_estimator("te", step_size=1.5))
    _assert_step_warning(caplog, "te")


def test_adapter_cte_noninteger_step_does_not_warn(caplog):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=CTE_POSITIVE_ERROR),
    ):
        adapter._prepare_ksg_cte(
            _adapter_estimator("cte", cond_hist_len=1.5, step_size=2)
        )
    _assert_step_warning(caplog, "cte", expected=0)


def test_adapter_raw_step_warning_non_comparable_attribute():
    estimator = _adapter_estimator("te", step_size=object())
    assert adapter._raw_step_warning_condition(estimator, "te") is False


@pytest.mark.parametrize("measure,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_adapter_invalid_positive_history_fields(measure, field, value):
    values = _history_override(field, value)
    with pytest.raises(ValueError, match=_positive_error(measure)):
        _prepare_for(measure)(_adapter_estimator(measure, **values))


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_too_short_history_raises_and_emits_warning(caplog, measure):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        _prepare_for(measure)(
            _adapter_estimator(
                measure,
                source=SOURCE[:2],
                dest=DEST[:2],
                cond=COND[:2],
                step_size=2,
            )
        )
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_empty_source_raises_history_error(measure):
    with pytest.raises(ValueError, match=_history_error(measure)):
        _prepare_for(measure)(
            _adapter_estimator(measure, source=zeros(0), dest=zeros(0), cond=zeros(0))
        )


@pytest.mark.parametrize(
    "measure,values,expected",
    [
        ("te", {"step_size": 1.5}, 1),
        ("cte", {"step_size": 1.5, "cond_hist_len": 2}, 0),
    ],
)
def test_adapter_history_parameter_exception_emits_step_warning(
    caplog, measure, values, expected
):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=_positive_error(measure)),
    ):
        _prepare_for(measure)(_adapter_estimator(measure, **values))
    _assert_step_warning(caplog, measure, expected=expected)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_parameter_exception_emits_step_warning(caplog, measure):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match="number of nearest neighbors"),
    ):
        _prepare_for(measure)(_adapter_estimator(measure, k=0, step_size=2))
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_hard_layout_error_emits_step_warning(caplog, measure):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        issue = _prepare_for(measure)(
            _adapter_estimator(
                measure,
                source=array(SOURCE, dtype=FOREIGN_FLOAT64, order="C"),
                step_size=2,
            )
        )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True
    _assert_step_warning(caplog, measure)


def test_adapter_soft_rejection_does_not_emit_step_warning(caplog):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        issue = adapter._prepare_ksg_te(
            _adapter_estimator("te", noise_level=nan, step_size=2)
        )
    assert isinstance(issue, DescriptorRejection)
    assert not issue.hard
    _assert_step_warning(caplog, "te", expected=0)


def test_adapter_prepare_worker_rejection_precedence():
    issue = adapter._prepare_ksg_te(
        _adapter_estimator("te", _requested_workers=-2, noise_level=nan)
    )
    assert isinstance(issue, DescriptorRejection)
    assert "worker request" in issue.reason
    prepared = adapter._prepare_ksg_cte(_adapter_estimator("cte", _requested_workers=1))
    assert isinstance(prepared, adapter._PreparedKsgCTE)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_adapter_prepare_none_noise_level(measure):
    prepared = _prepare_for(measure)(
        _adapter_estimator(measure, noise_level=None, rng=_ExplodingRng())
    )
    assert prepared.noise_level == 0.0
    assert prepared.noise_seed is None


# --- Fake native protocol and raw capture ---------------------------------


@pytest.mark.parametrize("measure,data,cond", _TRANSFER_CASES)
@pytest.mark.parametrize(
    "history",
    [{}, _DEFAULT_HISTORY],
    ids=["default-history", "histories-step"],
)
def test_fake_native_protocol_flow(fake_native, measure, data, cond, history):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        k=3,
        ksg_id=2,
        minkowski_p=2,
        base=2,
        local=True,
        **history,
    )
    fake_native.reset_calls()
    global_value, local_values, estimator = _estimate(
        measure,
        *data,
        cond=cond,
        k=3,
        ksg_id=2,
        minkowski_p=2,
        base=2,
        local=True,
        **history,
    )
    assert isinstance(estimator, _ESTIMATOR_CLASSES[measure])
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (
        _expected_local_length(len(data[0]), history, measure),
    )
    assert _fake_transfer_calls(fake_native, measure) == (1, 1)
    args = _fake_transfer_args(fake_native, measure)
    assert args[0] == 3
    assert args[1] == 2


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "noise_level",
    [0, -0.0, False, None],
    ids=["zero", "neg-zero", "false", "none"],
)
def test_fake_native_protocol_zero_noise_passes_no_seed(
    fake_native, measure, noise_level
):
    estimator = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=noise_level
    )
    estimator.rng = _ExplodingRng()
    with _backend("rust"):
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(global_value)
    args = _fake_transfer_args(fake_native, measure)
    assert args[2] == 0.0
    assert args[_noise_seed_index(measure)] is None


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_fake_native_protocol_noise_seed_forwarding(fake_native, measure):
    first_global, first_local, _ = _estimate(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=0.05,
        seed=7,
        local=True,
    )
    second_global, second_local, _ = _estimate(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=0.05,
        seed=7,
        local=True,
    )
    fake_native.reset_calls()
    other_global, _, _ = _estimate(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=0.05,
        seed=8,
        local=True,
    )
    args = _fake_transfer_args(fake_native, measure)
    assert isinstance(args[_noise_seed_index(measure)], int)
    assert args[_noise_seed_index(measure)] != 0
    assert first_global == pytest.approx(second_global)
    assert_allclose(first_local, second_local, rtol=0, atol=0)
    assert other_global != pytest.approx(first_global)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_worker_and_force_cpu_forwarding(fake_native, measure):
    estimator = _make_estimator(measure, cond=_cond_for(measure), k=2)
    estimator._requested_workers = 2
    estimator.force_cpu = True
    with _backend("rust"):
        assert np.isfinite(estimator.global_val())
    args = _fake_transfer_args(fake_native, measure)
    assert args[-2] == 2
    assert args[-1] is True

    estimator.res_global = None
    estimator.res_local = None
    fake_native.reset_calls()
    with _backend("rust"):
        local_values = estimator.local_vals()
    assert local_values.shape == (_expected_local_length(N, {}, measure),)
    assert sum(_fake_transfer_calls(fake_native, measure)) == 1
    args = _fake_transfer_args(fake_native, measure)
    assert args[-2] == 2
    assert args[-1] is True


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_worker_and_force_cpu_reach_real_native_binding(
    require_native, native_spy, measure
):
    expected = _python_estimate(measure, (SOURCE, DEST), cond=_cond_for(measure), k=2)[
        0
    ]
    estimator = _make_estimator(measure, cond=_cond_for(measure), k=2)
    estimator._requested_workers = 2
    estimator.force_cpu = True
    native_spy.reset()
    with _backend("rust"):
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert global_value == pytest.approx(expected)
    assert local_values.shape == (_expected_local_length(N, {}, measure),)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name.startswith(f"ksg_{measure}_")
    ]
    assert len(calls) == 2
    assert all(args[-2] == 2 and args[-1] is True for args in calls)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_fake_native_global_flow_does_not_compute_locals(fake_native, measure):
    expected_global, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=3,
        **_DEFAULT_HISTORY,
    )
    fake_native.reset_calls()
    with _backend("rust"):
        estimator = _make_estimator(
            measure, cond=_cond_for(measure), k=3, **_DEFAULT_HISTORY
        )
        global_value = estimator.global_val()
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert _fake_transfer_calls(fake_native, measure) == (1, 0)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_fake_native_lazy_flow_and_caching(
    fake_native, measure, intent, expected_global_calls, expected_local_calls
):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=3,
        local=True,
        **_DEFAULT_HISTORY,
    )
    fake_native.reset_calls()
    with _backend("rust"):
        estimator = _make_estimator(
            measure, cond=_cond_for(measure), k=3, **_DEFAULT_HISTORY
        )
        global_value, local_values = _run_flow(estimator, intent)
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert _fake_transfer_calls(fake_native, measure) == (
        expected_global_calls,
        expected_local_calls,
    )


def _run_flow(estimator, intent):
    if intent == "global":
        return estimator.global_val(), None
    if intent in ("local", "local_first"):
        local_values = estimator.local_vals()
        return estimator.global_val(), local_values
    global_value = estimator.global_val()
    return global_value, estimator.local_vals()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_fake_native_cached_local_and_global_paths(fake_native, measure):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=3,
        base=2,
        local=True,
    )
    with _backend("rust"):
        estimator = _make_estimator(measure, cond=_cond_for(measure), k=3, base=2)
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
        assert estimator.local_vals() is local_values
        assert estimator.global_val() == pytest.approx(global_value)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)


def test_ksg_te_raw_capture_after_prop_time_and_views():
    original = SOURCE.copy()
    with _backend("python"):
        estimator = _make_estimator("te", original, DEST, prop_time=2, step_size=2)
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


def test_ksg_cte_raw_capture_cond_snapshot():
    with _backend("python"):
        estimator = _make_estimator("cte", SOURCE, DEST, cond=COND)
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


def test_ksg_te_private_snapshot_fallback_branches():
    with _backend("python"):
        estimator = _make_estimator("te", SOURCE, DEST)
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


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "assign",
    [
        lambda estimator: setattr(estimator, "source", list(SOURCE)),
        lambda estimator: setattr(estimator, "dest", DEST.tolist()),
        lambda estimator: setattr(estimator, "source", None),
        lambda estimator: delattr(estimator, "source"),
    ],
    ids=["source-list", "dest-list", "source-none", "source-deleted"],
)
def test_native_invalid_reassignment_falls_back_or_raises(fake_native, measure, assign):
    python_outcome = _assignment_outcome(measure, assign, "python")
    auto_outcome = _assignment_outcome(measure, assign, "auto")
    _assert_assignment_parity(python_outcome, auto_outcome)
    with (
        _backend("rust"),
        pytest.raises((UnsupportedBackendOperationError, AttributeError)),
    ):
        estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
        assign(estimator)
        estimator.global_val()


def _assignment_outcome(measure, assign, backend):
    with _backend(backend):
        try:
            estimator = _make_estimator(
                measure, SOURCE, DEST, cond=_cond_for(measure), k=2
            )
            assign(estimator)
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001
            return (type(error), str(error))


@pytest.mark.parametrize(
    "assign",
    [
        lambda estimator: setattr(estimator, "cond", COND.tolist()),
        lambda estimator: setattr(estimator, "cond", None),
        lambda estimator: delattr(estimator, "cond"),
    ],
    ids=["cond-list", "cond-none", "cond-deleted"],
)
def test_native_invalid_cte_cond_reassignment_falls_back_or_raises(fake_native, assign):
    python_outcome = _cte_assignment_outcome(assign, "python")
    auto_outcome = _cte_assignment_outcome(assign, "auto")
    _assert_assignment_parity(python_outcome, auto_outcome)
    with (
        _backend("rust"),
        pytest.raises((UnsupportedBackendOperationError, AttributeError)),
    ):
        estimator = _make_estimator("cte", SOURCE, DEST, cond=COND, k=2)
        assign(estimator)
        estimator.global_val()


def _cte_assignment_outcome(assign, backend):
    with _backend(backend):
        try:
            estimator = _make_estimator("cte", SOURCE, DEST, cond=COND, k=2)
            assign(estimator)
            return ("ok", estimator.global_val())
        except Exception as error:  # noqa: BLE001
            return (type(error), str(error))


@pytest.mark.parametrize(
    "measure,attr,cond",
    [("te", "source", None), ("cte", "cond", COND)],
)
def test_native_deleted_input_fallback_and_restore(require_native, measure, attr, cond):
    with _backend("python"), pytest.raises(AttributeError):
        estimator = _make_estimator(measure, SOURCE, DEST, cond=cond, k=3)
        delattr(estimator, attr)
        estimator.global_val()
    with _backend("auto"), pytest.raises(AttributeError):
        estimator = _make_estimator(measure, SOURCE, DEST, cond=cond, k=3)
        delattr(estimator, attr)
        estimator.global_val()
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        estimator = _make_estimator(measure, SOURCE, DEST, cond=cond, k=3)
        delattr(estimator, attr)
        estimator.global_val()

    restored = _make_estimator(measure, SOURCE, DEST, cond=cond, k=3)
    saved = getattr(restored, attr)
    delattr(restored, attr)
    setattr(restored, attr, saved)
    expected = _python_estimate(measure, (SOURCE, DEST), cond=cond, k=3)[0]
    with _backend("rust"):
        assert restored.global_val() == pytest.approx(expected)
    assert restored.backend_used == "rust"


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_snapshot_storage_updates_with_strided_raw_views(fake_native, measure):
    storage_source = array([99.0] * (2 * N), dtype=float64)
    storage_dest = array([88.0] * (2 * N), dtype=float64)
    storage_source[::2] = RNG.normal(size=N)
    storage_dest[::2] = RNG.normal(size=N)
    raw_source = storage_source[::2]
    raw_dest = storage_dest[::2]
    estimator = _make_estimator(
        measure, raw_source, raw_dest, cond=_cond_for(measure), k=2, base=2
    )
    expected = _python_estimate(
        measure, (raw_dest, raw_source), cond=_cond_for(measure), k=2, base=2
    )[0]
    with _backend("rust"):
        estimator.source = raw_dest
        estimator.dest = raw_source
        assert estimator.global_val() == pytest.approx(expected)
    storage_source[::2] = RNG.normal(size=N)
    storage_dest[::2] = RNG.normal(size=N)
    updated = _python_estimate(
        measure, (raw_dest, raw_source), cond=_cond_for(measure), k=2, base=2
    )[0]
    estimator.res_global = None
    estimator.res_local = None
    with _backend("rust"):
        estimator.calculate()
        assert estimator.global_val() == pytest.approx(updated)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("noise_level", [0, 0.05])
def test_native_input_immutability(require_native, measure, noise_level):
    values, cond_value, before, cond_before = _immutability_payload(measure)
    estimator = _make_estimator(
        measure,
        *values,
        cond=cond_value,
        k=2,
        noise_level=noise_level,
        seed=42,
    )
    with _backend("rust"):
        estimator.global_val()
        estimator.local_vals()
    _assert_items_equal(values, before)
    _assert_optional_equal(cond_value, cond_before)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_inplace_mutation_observed_on_recalculation(require_native, measure):
    source_copy, dest_copy, cond_copy = _mutated_inputs(measure)
    with _backend("rust"):
        estimator = _make_estimator(
            measure, source_copy, dest_copy, cond=cond_copy, k=3
        )
        first = estimator.global_val()
        _reverse_in_place((source_copy, dest_copy, cond_copy))
        estimator.res_global = None
        estimator.res_local = None
        second = estimator.global_val()
    expected = _python_estimate(measure, (source_copy, dest_copy), cond=cond_copy, k=3)[
        0
    ]
    assert second == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert second != pytest.approx(first)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_attributes_preserved_after_calculation(require_native, measure):
    estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
    source_before = estimator.source
    dest_before = estimator.dest
    cond_before = _cond_attribute(estimator, measure)
    with _backend("rust"):
        estimator.global_val()
        estimator.local_vals()
    assert estimator.source is source_before
    assert estimator.dest is dest_before
    assert _cond_attribute(estimator, measure) is cond_before


# --- Offsets, histories, warnings and base/metric policy -------------------


@pytest.mark.parametrize(
    "option",
    [{"prop_time": 1}, {"offset": 1}],
    ids=["prop-time", "offset"],
)
def test_cte_rejects_prop_time_and_offset(option):
    with pytest.raises(ValueError, match="not compatible"):
        _make_estimator("cte", SOURCE, DEST, cond=COND, **option)


@pytest.mark.parametrize(
    "option",
    [{"prop_time": 1}, {"offset": 1}],
    ids=["prop-time", "offset"],
)
def test_te_accepts_prop_time_and_offset(option):
    with _backend("python"):
        estimator = _make_estimator("te", SOURCE, DEST, **option)
        assert np.isfinite(estimator.global_val())


def test_te_offset_alias_warning_and_parity(caplog, require_native):
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend("python"):
        expected = _make_estimator("te", SOURCE, DEST, offset=1).global_val()
    assert any(
        "Using the `offset` parameter as `prop_time`" in record.message
        for record in caplog.records
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend("rust"):
        estimator = _make_estimator("te", SOURCE, DEST, offset=1)
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert any(
        "Using the `offset` parameter as `prop_time`" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "measure,source,dest,cond,match",
    [
        ("te", SOURCE, DEST[:10], None, "same length"),
        ("cte", SOURCE, DEST[:10], COND, "same length"),
        ("cte", SOURCE, DEST, COND[:10], "same length"),
    ],
    ids=["te-dest", "cte-dest", "cte-cond"],
)
def test_transfer_length_errors_match_python(
    measure, backend, source, dest, cond, match
):
    kwargs = _cond_kwargs(measure, cond)
    with _backend(backend), pytest.raises(ValueError, match=match):
        _make_estimator(measure, source, dest, k=2, **kwargs)


@pytest.mark.parametrize("measure,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_invalid_positive_history_errors(
    require_native, measure, field, value, backend
):
    values = _history_override(field, value)
    with _backend(backend), pytest.raises(ValueError, match=_positive_error(measure)):
        _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), **values
        ).global_val()


@pytest.mark.parametrize("measure,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_huge_history_errors(require_native, measure, field, backend):
    with _backend(backend), pytest.raises(ValueError, match=_history_error(measure)):
        _make_estimator(
            measure,
            SOURCE,
            DEST,
            cond=_cond_for(measure),
            **{field: 2**100},
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["python", "auto"])
def test_unrepresentable_noise_pure_fallback_precedes_history(caplog, measure, backend):
    rng = default_rng(123)
    state_before = copy.deepcopy(rng.bit_generator.state)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        python_outcome = _unrepresentable_noise_outcome(
            measure, "python", default_rng(123)
        )
        outcome = _unrepresentable_noise_outcome(measure, backend, rng)
    _assert_outcome_matches(outcome, python_outcome)
    assert outcome[0] is OverflowError
    assert rng.bit_generator.state == state_before
    _assert_step_warning(caplog, measure, expected=0)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_unrepresentable_noise_auto_matches_python_without_history_warning(
    require_native, native_spy, caplog, measure
):
    rng_python = default_rng(123)
    py_state_before = copy.deepcopy(rng_python.bit_generator.state)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        python_outcome = _unrepresentable_noise_outcome(measure, "python", rng_python)
    assert rng_python.bit_generator.state == py_state_before
    _assert_step_warning(caplog, measure, expected=0)

    rng_auto = default_rng(123)
    auto_state_before = copy.deepcopy(rng_auto.bit_generator.state)
    native_spy.reset()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = _unrepresentable_noise_outcome(measure, "auto", rng_auto)
    _assert_outcome_matches(auto_outcome, python_outcome)
    assert auto_outcome[0] is OverflowError
    assert rng_auto.bit_generator.state == auto_state_before
    assert native_spy.calls == []
    _assert_step_warning(caplog, measure, expected=0)
    assert any(
        "cannot represent this noise_level" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("entry", ["global", "local"])
def test_native_unrepresentable_noise_rust_rejected_before_history(
    require_native, native_spy, caplog, measure, entry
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
            measure,
            array([0.0, 1.0]),
            array([1.0, 0.0]),
            cond=_short_cond(measure),
            k=1,
            step_size=2,
            noise_level=10**400,
        )
        estimator.rng = rng
        _request(estimator, entry)
    assert estimator.backend_used is None
    assert rng.bit_generator.state == state_before
    assert native_spy.calls == []
    _assert_step_warning(caplog, measure, expected=0)


@pytest.mark.parametrize("measure", ["te", "cte"])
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
    require_native, caplog, measure, backend, settings, expected
):
    source = array([1.0, 2.0])
    dest = array([2.0, 1.0])
    cond = _short_cond(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        _make_estimator(measure, source, dest, cond=cond, **settings).global_val()
    _assert_step_warning(caplog, measure, expected=expected)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_empty_data_history_error_and_warning(
    require_native, caplog, measure, backend
):
    empty = array([], dtype=float64)
    cond = _empty_cond(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        _make_estimator(measure, empty, empty, cond=cond, step_size=2).global_val()
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "intent", ["global", "local", "local_first", "global_then_local"]
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_step_warning_once_for_native_flows(
    require_native, caplog, measure, intent, backend
):
    caplog.clear()
    with caplog.at_level(logging.WARNING), _backend(backend):
        estimator = _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), step_size=2
        )
        _run_flow(estimator, intent)
    assert estimator.backend_used == "rust"
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "overrides,match,expected",
    [
        ({"k": 0}, "number of nearest neighbors", 1),
        ({"ksg_id": 3}, "ksg_id must be 1 or 2", 1),
        ({"minkowski_p": 0.5}, "Minkowski power parameter", 1),
        ({"noise_level": -1}, "noise level must be non-negative", 0),
    ],
    ids=["k", "ksg-id", "metric", "noise"],
)
def test_native_step_warning_before_hard_validation_errors(
    require_native, caplog, measure, backend, overrides, match, expected
):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=match),
    ):
        estimator = _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), step_size=2
        )
        _apply_overrides(estimator, overrides)
        estimator.global_val()
    _assert_step_warning(caplog, measure, expected=expected)


@pytest.mark.parametrize(
    "measure,expected_warnings",
    [("te", 1), ("cte", 0)],
    ids=["te-warns", "cte-silent"],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_noninteger_step_positive_error_warning_parity(
    require_native, caplog, measure, expected_warnings, backend
):
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(ValueError, match=_positive_error(measure)),
    ):
        _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), step_size=1.5
        ).global_val()
    _assert_step_warning(caplog, measure, expected=expected_warnings)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_step_warning_before_hard_layout_error(
    require_native, caplog, measure, backend
):
    foreign_source = array(SOURCE, dtype=FOREIGN_FLOAT64)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        _backend(backend),
        pytest.raises(UnsupportedBackendOperationError, match="non-native byte order"),
    ):
        _make_estimator(
            measure,
            foreign_source,
            DEST,
            cond=_cond_for(measure),
            step_size=2,
        ).global_val()
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("flag", ["permute_src", "resample_src"])
def test_native_resampling_auto_soft_fallback(require_native, caplog, measure, flag):
    estimator = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), step_size=2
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
    _assert_step_warning(caplog, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("flag", ["permute_src", "resample_src"])
def test_native_resampling_rust_unsupported(require_native, measure, flag):
    estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure))
    setattr(estimator, flag, default_rng(7))
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="orchestrate"),
    ):
        estimator.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_both_resampling_flags_auto_matches_python(
    require_native, caplog, measure
):
    def run(backend):
        with _backend(backend):
            try:
                estimator = _make_estimator(
                    measure, SOURCE, DEST, cond=_cond_for(measure)
                )
                estimator.permute_src = default_rng(1)
                estimator.resample_src = default_rng(2)
                return ("ok", estimator.global_val())
            except Exception as error:  # noqa: BLE001
                return (type(error), str(error))

    python_outcome = run("python")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = run("auto")
    assert auto_outcome[0] == python_outcome[0]
    assert auto_outcome[1] == python_outcome[1]
    assert "Only one of permute_src or resample_src" in str(auto_outcome[1])
    _assert_log_contains(caplog, "using the Python backend instead")


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
def test_native_invalid_base_policy(require_native, measure, base):
    call = lambda: _make_estimator(  # noqa: E731
        measure, SOURCE, DEST, cond=_cond_for(measure), base=base
    ).global_val()
    python_outcome = _outcome("python", call)
    auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)
    with _backend("auto"):
        _check_base_python_outcome(measure, base, python_outcome)
    with (
        _backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), base=base
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("ksg_id", [1, 2])
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
def test_native_parity_ksg_and_metrics(require_native, measure, ksg_id, minkowski_p):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        base=2,
        local=True,
    )
    global_value, local_values, estimator = _native_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        base=2,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (N - 1,)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_native_parity_bases_and_k(require_native, measure, base, k):
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=k,
        base=base,
        local=True,
    )
    global_value, local_values, estimator = _native_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=k,
        base=base,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("measure,data,cond", _TRANSFER_CASES)
@pytest.mark.parametrize(
    "history",
    [
        _DEFAULT_HISTORY,
        {
            "src_hist_len": 3,
            "dest_hist_len": 1,
            "cond_hist_len": 2,
            "step_size": 3,
        },
    ],
    ids=["history-2-step-2", "history-mixed-step-3"],
)
def test_native_parity_histories_step_and_2d(
    require_native, measure, data, cond, history
):
    expected_global, expected_local, _ = _python_estimate(
        measure, data, cond=cond, k=2, local=True, **history
    )
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, k=2, local=True, **history
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (
        _expected_local_length(len(data[0]), history, measure),
    )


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
def test_native_te_parity_prop_time_and_offset(
    require_native, prop_time, step_size, history
):
    kwargs = {"prop_time": prop_time, "step_size": step_size, **history}
    expected_global, expected_local, _ = _python_estimate(
        "te", (SOURCE, DEST), k=2, local=True, **kwargs
    )
    global_value, local_values, estimator = _native_estimate(
        "te", (SOURCE, DEST), k=2, local=True, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


def test_native_te_parity_offset_alias(require_native):
    expected_global, expected_local, _ = _python_estimate(
        "te", (SOURCE, DEST), k=2, local=True, offset=1
    )
    global_value, local_values, estimator = _native_estimate(
        "te", (SOURCE, DEST), k=2, local=True, offset=1
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


def _dtype_payload(dtype):
    if dtype is bool_:
        source = array([True, False, True, True, False] * 6)
        dest = array([False, True, True, False, True] * 6)
        cond = array([True, True, False, False, True] * 6)
        return source, dest, cond
    source = array([1, 3, 2, 4, 1, 3, 2, 4] * 4, dtype=dtype)
    dest = array([2, 1, 4, 3, 2, 1, 4, 3] * 4, dtype=dtype)
    cond = array([1, 2, 3, 4, 1, 2, 3, 4] * 4, dtype=dtype)
    return source, dest, cond


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_parity_supported_dtypes(require_native, dtype, measure):
    source_values, dest_values, cond_values = _dtype_payload(dtype)
    cond = _cond_arg(measure, cond_values)
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (source_values, dest_values),
        cond=cond,
        k=2,
        local=True,
        noise_level=0,
    )
    global_value, local_values, estimator = _native_estimate(
        measure,
        (source_values, dest_values),
        cond=cond,
        k=2,
        local=True,
        noise_level=0,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_parity_strided_views(require_native, prep_guard, measure):
    storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0] * 8)
    source = storage[::2]
    dest = -0.5 * source + 0.3
    cond = 0.2 * dest + 0.1
    cond_arg = _cond_arg(measure, cond)
    expected_global, expected_local, _ = _python_estimate(
        measure, (source, dest), cond=cond_arg, k=2, local=True
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        measure, (source, dest), cond=cond_arg, k=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


DUP_SOURCE = array([-1.0, -1.0, 0.0, 1.0, 1.0, 2.0, 0.0, 1.0, -1.0, 2.0])
DUP_DEST = array([0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 0.0, 3.0])
DUP_COND = array([1.0, 1.0, 0.0, -1.0, -1.0, 2.0, 0.0, -1.0, 1.0, 2.0])


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("minkowski_p", [2, 3, inf])
def test_native_zero_radius_type1_finite_metric_parity(
    require_native, measure, minkowski_p
):
    cond = _cond_arg(measure, DUP_COND)
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (DUP_SOURCE, DUP_DEST),
        cond=cond,
        k=1,
        ksg_id=1,
        minkowski_p=minkowski_p,
        noise_level=0,
        local=True,
    )
    global_value, local_values, estimator = _native_estimate(
        measure,
        (DUP_SOURCE, DUP_DEST),
        cond=cond,
        k=1,
        ksg_id=1,
        minkowski_p=minkowski_p,
        noise_level=0,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert np.isfinite(global_value)
    assert np.isfinite(local_values).all()
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("total_dimension", [8, 16, 31, 32])
def test_native_dimensions_up_to_32(require_native, measure, total_dimension):
    source, dest, cond = _dimension_inputs(measure, total_dimension)
    expected_global, expected_local, _ = _python_estimate(
        measure, (source, dest), cond=cond, k=2, local=True
    )
    global_value, local_values, estimator = _native_estimate(
        measure, (source, dest), cond=cond, k=2, local=True
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_dimensions_above_32_soft_fallback(require_native, caplog, measure):
    source, dest, cond = _above_dimension_inputs(measure)

    def call():
        return _make_estimator(measure, source, dest, cond=cond, k=2).global_val()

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


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_k_ge_embedded_sample_count_soft_fallback(
    require_native, caplog, measure
):
    source = SOURCE[:6]
    dest = DEST[:6]
    cond = _cond_prefix(measure, 6)
    history = {"src_hist_len": 2, "step_size": 2}

    def call():
        return _make_estimator(
            measure, source, dest, cond=cond, k=1, **history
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


@pytest.mark.parametrize(
    "measure,location",
    [
        ("te", "source"),
        ("te", "dest"),
        ("cte", "source"),
        ("cte", "dest"),
        ("cte", "cond"),
    ],
)
@pytest.mark.parametrize("bad_value", [nan, inf, -inf])
@pytest.mark.parametrize("call_kind", ["global", "local"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_nonfinite_values_rejected_without_fallback(
    native_spy, measure, location, bad_value, call_kind, backend
):
    source, dest, cond = _nonfinite_payload(measure, location, bad_value)
    native_spy.reset()
    with _backend(backend):
        estimator = _make_estimator(measure, source, dest, cond=cond, k=2)
        with pytest.raises(
            ValueError, match="data must be finite, check for nan or inf values"
        ):
            _request(estimator, call_kind)
        assert estimator.backend_used is None
    assert native_spy.count_suffix("_global") + native_spy.count_suffix("_local") >= 1


@pytest.mark.parametrize(
    "measure,bad_source,bad_cond",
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
def test_native_hard_layout_errors(native_spy, measure, bad_source, bad_cond, backend):
    kwargs = _cond_kwargs(measure, bad_cond)
    native_spy.reset()
    with _backend(backend), pytest.raises(UnsupportedBackendOperationError):
        _make_estimator(measure, bad_source, DEST, k=1, **kwargs).global_val()
    assert native_spy.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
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
    require_native, native_spy, caplog, measure, bad_value
):
    kwargs = _cond_kwargs(measure, bad_value)
    call = lambda: _make_estimator(  # noqa: E731
        measure, bad_value, DEST, k=2, **kwargs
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


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_missing_extension_falls_back_or_raises(monkeypatch, measure):
    monkeypatch.setattr(common, "load_native", lambda: None)
    kwargs = {"cond": _cond_for(measure)}
    expected = _python_estimate(measure, (SOURCE, DEST), cond=_cond_for(measure), k=2)[
        0
    ]
    with _backend("auto"):
        estimator = _make_estimator(measure, SOURCE, DEST, k=2, **kwargs)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(BackendUnavailableError):
        _make_estimator(measure, SOURCE, DEST, k=2, **kwargs).global_val()


def _missing_capability_native(measure, scope):
    capability = f"{measure}.ksg.{scope}"

    class MissingNative(FakeLazyNative):
        CAPABILITIES = tuple(
            item for item in FakeLazyNative.CAPABILITIES if item != capability
        )

    return MissingNative()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_missing_global_capability_falls_back_or_raises(monkeypatch, measure):
    monkeypatch.setattr(
        common, "load_native", lambda: _missing_capability_native(measure, "global")
    )
    kwargs = {"cond": _cond_for(measure)}
    expected = _python_estimate(measure, (SOURCE, DEST), cond=_cond_for(measure), k=2)[
        0
    ]
    with _backend("auto"):
        estimator = _make_estimator(measure, SOURCE, DEST, k=2, **kwargs)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "python"
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        _make_estimator(measure, SOURCE, DEST, k=2, **kwargs).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_missing_local_capability_behavior(monkeypatch, measure):
    monkeypatch.setattr(
        common, "load_native", lambda: _missing_capability_native(measure, "local")
    )
    kwargs = {"cond": _cond_for(measure)}
    expected_global, expected_local, _ = _python_estimate(
        measure, (SOURCE, DEST), cond=_cond_for(measure), k=2, local=True
    )
    with _backend("auto"):
        estimator = _make_estimator(measure, SOURCE, DEST, k=2, **kwargs)
        assert_allclose(estimator.local_vals(), expected_local, rtol=1e-9, atol=1e-10)
        assert estimator.backend_used == "python"
    with _backend("auto"):
        estimator = _make_estimator(measure, SOURCE, DEST, k=2, **kwargs)
        assert estimator.global_val() == pytest.approx(expected_global)
        assert estimator.backend_used == "rust"
        with pytest.raises(UnsupportedOperation):
            estimator.local_vals()
    with _backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        _make_estimator(measure, SOURCE, DEST, k=2, **kwargs).local_vals()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_runtime_errors_not_retried_under_auto(monkeypatch, measure):
    class BrokenNative(FakeLazyNative):
        @staticmethod
        def ksg_te_global(*args, **kwargs):
            raise RuntimeError("ksg transfer native failure")

        @staticmethod
        def ksg_te_local(*args, **kwargs):
            raise RuntimeError("ksg transfer native failure")

        @staticmethod
        def ksg_cte_global(*args, **kwargs):
            raise RuntimeError("ksg transfer native failure")

        @staticmethod
        def ksg_cte_local(*args, **kwargs):
            raise RuntimeError("ksg transfer native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
    with _backend("auto"):
        with pytest.raises(RuntimeError, match="ksg transfer native failure"):
            estimator.global_val()
        assert estimator.backend_used is None


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "attribute,value,match",
    [
        ("k", 0, "number of nearest neighbors"),
        ("ksg_id", 3, "ksg_id must be 1 or 2"),
        ("minkowski_p", 0.5, "Minkowski power parameter"),
        ("noise_level", -1, "noise level must be non-negative"),
    ],
)
def test_native_mutated_invalid_params_rust_error(
    require_native, measure, attribute, value, match
):
    estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
    setattr(estimator, attribute, value)
    with _backend("rust"), pytest.raises(ValueError, match=match):
        estimator.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_mutated_nonfinite_noise_policy(require_native, caplog, measure):
    def outcome_for(backend):
        estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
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
        estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
        estimator.noise_level = nan
        estimator.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_unsupported_worker_policy_auto_falls_back(
    require_native, caplog, measure
):
    estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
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


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_unsupported_worker_policy_rust_raises(require_native, measure):
    estimator = _make_estimator(measure, SOURCE, DEST, cond=_cond_for(measure), k=2)
    estimator._requested_workers = 0
    with (
        _backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="worker request"),
    ):
        estimator.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_fake_native_statistical_test_is_python_owned(fake_native, measure):
    kwargs = {"cond": _cond_for(measure), "k": 3, "base": 2, "noise_level": 0}
    estimator = _make_estimator(measure, SOURCE, DEST, seed=8, **kwargs)
    with _backend("rust"):
        native_value = estimator.global_val()
    calls_before = sum(_fake_transfer_calls(fake_native, measure))
    result = estimator.statistical_test(method="permutation_test", n_tests=5)
    assert estimator.backend_used == "rust"
    assert sum(_fake_transfer_calls(fake_native, measure)) == calls_before
    reference = _make_estimator(measure, SOURCE, DEST, seed=8, **kwargs)
    with _backend("python"):
        reference_result = reference.statistical_test(
            method="permutation_test", n_tests=5
        )
    assert result.observed_value == pytest.approx(native_value)
    assert result.p_value == pytest.approx(reference_result.p_value)
    assert_allclose(result.test_values, reference_result.test_values)


def test_te_offset_and_prop_time_both_set_error():
    with pytest.raises(ValueError, match="Both `offset` and `prop_time` are set"):
        _make_estimator("te", SOURCE, DEST, prop_time=1, offset=1)


# --- Noise and RNG policy --------------------------------------------------


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "noise_level",
    [0, -0.0, False, None],
    ids=["zero", "neg-zero", "false", "none"],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_zero_noise_draws_no_rng_and_passes_no_seed(
    require_native, native_spy, measure, noise_level, backend
):
    estimator = _make_estimator(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=noise_level,
    )
    estimator.rng = _ExplodingRng()
    native_spy.reset()
    with _backend(backend):
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert np.isfinite(value)
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name.startswith(f"ksg_{measure}_")
    ]
    assert len(calls) == 1
    assert calls[0][_noise_level_native_index(measure)] == 0.0
    assert calls[0][_noise_seed_native_index(measure)] is None


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("rng_kind", ["generator", "legacy"])
def test_native_nonzero_noise_seeded_deterministic_and_advances(
    require_native, measure, rng_kind
):
    rng_factory = _rng_factory(rng_kind)
    values, first, second = _deterministic_noise(measure, rng_factory)
    assert values[0] == pytest.approx(values[1])
    assert first != pytest.approx(second)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_noise_uses_seed_not_python_normal_stream(require_native, measure):
    rng = _GuardedRng(13)
    estimator = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=0.05
    )
    estimator.rng = rng
    with _backend("rust"):
        estimator.global_val()
        estimator.local_vals()
    assert rng.integer_calls == 1


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_noise_seed_reused_for_lazy_local_and_global(
    require_native, native_spy, measure
):
    rng = _GuardedRng(17)
    estimator = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=0.05
    )
    estimator.rng = rng
    native_spy.reset()
    with _backend("rust"):
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert rng.integer_calls == 1
    calls = [
        args
        for name, args, _ in native_spy.arguments
        if name.startswith(f"ksg_{measure}_")
    ]
    assert len(calls) == 2
    noise_index = _noise_seed_native_index(measure)
    seeds = [args[noise_index] for args in calls]
    assert isinstance(seeds[0], int)
    assert seeds[0] != 0
    assert seeds[0] == seeds[1]
    assert global_value == pytest.approx(
        float(np.mean(local_values)), rel=1e-9, abs=1e-10
    )
    assert local_values.shape == (_expected_local_length(N, {}, measure),)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_unsupported_rng_nonzero_noise_rust_error(require_native, measure):
    estimator = _make_estimator(
        measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=0.05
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


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_unsupported_rng_nonzero_noise_auto_matches_python(
    require_native, measure
):
    def call():
        estimator = _make_estimator(
            measure, SOURCE, DEST, cond=_cond_for(measure), k=3, noise_level=0.05
        )
        estimator.rng = object()
        return estimator.global_val()

    python_outcome = _outcome("python", call)
    auto_outcome = _outcome("auto", call)
    _assert_outcome_matches(auto_outcome, python_outcome)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_nonzero_noise_seed_matches_across_instances(require_native, measure):
    first = _make_estimator(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=0.05,
        seed=21,
    )
    second = _make_estimator(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=0.05,
        seed=21,
    )
    other = _make_estimator(
        measure,
        SOURCE,
        DEST,
        cond=_cond_for(measure),
        k=3,
        noise_level=0.05,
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


def test_native_ksg_transfer_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "te.ksg.global",
        "te.ksg.local",
        "cte.ksg.global",
        "cte.ksg.local",
    } <= capabilities
    _assert_callables(
        require_native,
        (
            "ksg_te_global",
            "ksg_te_local",
            "ksg_cte_global",
            "ksg_cte_local",
        ),
    )


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("ksg_id", [1, 2])
@pytest.mark.parametrize("minkowski_p", [1, 1.5, 2, 3, inf])
def test_native_direct_abi_values_and_scaling(
    require_native, measure, ksg_id, minkowski_p
):
    history = {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2}
    expected_global, expected_local, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=_cond_for(measure),
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        base="e",
        local=True,
        **history,
    )
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(measure))
    needed = _expected_local_length(N, history, measure)
    global_value = _direct_call(
        require_native,
        measure,
        "global",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        history=history,
        workers=1,
        force_cpu=True,
    )
    assert global_value == pytest.approx(expected_global, rel=1e-9, abs=1e-10)
    output = full(needed, 424242.0, dtype=float64)
    local_global = _direct_call(
        require_native,
        measure,
        "local",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        history=history,
        local_ptr=int(output.ctypes.data),
        scale=1.0,
        workers=2,
        force_cpu=True,
    )
    assert_allclose(output, expected_local, rtol=1e-9, atol=1e-10)
    assert local_global == pytest.approx(expected_global, rel=1e-9, abs=1e-10)
    scaled = full(needed, 424242.0, dtype=float64)
    scaled_global = _direct_call(
        require_native,
        measure,
        "local",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        ksg_id=ksg_id,
        minkowski_p=minkowski_p,
        history=history,
        local_ptr=int(scaled.ctypes.data),
        scale=2.5,
        workers=-1,
        force_cpu=False,
    )
    assert_allclose(scaled, expected_local * 2.5, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.5, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_direct_abi_strided_tuple_and_dtype_decoding(require_native, measure):
    storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0, 0.4, 99.0] * 4)[::2]
    other = array([0.2, 0.8, -0.3, 0.5, 0.1] * 4)
    cond = array([0.3, 0.1, 0.7, 0.2, -0.1] * 4)
    cond_arg = _cond_arg(measure, cond)
    expected = _python_estimate(
        measure, (storage, other), cond=cond_arg, k=2, minkowski_p=2
    )[0]
    assert _direct_call(
        require_native,
        measure,
        "global",
        _wire(storage),
        _wire(other),
        _wire_or_none(cond_arg),
        k=2,
        minkowski_p=2,
    ) == pytest.approx(expected, rel=1e-9, abs=1e-10)

    tuple_group = (SOURCE, COND)
    stack = np.column_stack(tuple_group)
    tuple_cond = _cond_arg(measure, COND)
    expected_tuple = _python_estimate(measure, (stack, DEST), cond=tuple_cond, k=2)[0]
    assert _direct_call(
        require_native,
        measure,
        "global",
        _wire(tuple_group),
        _wire(DEST),
        _wire_or_none(tuple_cond),
        k=2,
    ) == pytest.approx(expected_tuple, rel=1e-9, abs=1e-10)

    _check_direct_dtype_decoding(require_native, measure)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_direct_abi_noise_seeded_and_deterministic(require_native, measure):
    history = {"src_hist_len": 2, "dest_hist_len": 1, "step_size": 2}
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(measure))
    first = _direct_call(
        require_native,
        measure,
        "global",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        noise_level=0.05,
        noise_seed=42,
        history=history,
    )
    second = _direct_call(
        require_native,
        measure,
        "global",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        noise_level=0.05,
        noise_seed=42,
        history=history,
    )
    other = _direct_call(
        require_native,
        measure,
        "global",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        noise_level=0.05,
        noise_seed=43,
        history=history,
    )
    assert first == second
    assert first != other
    needed = _expected_local_length(N, history, measure)
    output = full(needed, 7.0, dtype=float64)
    local_global = _direct_call(
        require_native,
        measure,
        "local",
        source_wire,
        dest_wire,
        cond_wire,
        k=3,
        noise_level=0.05,
        noise_seed=42,
        history=history,
        local_ptr=int(output.ctypes.data),
        scale=1.0,
    )
    assert local_global == pytest.approx(first, rel=1e-9, abs=1e-10)
    assert output.shape == (needed,)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_direct_abi_output_pointer_and_error_validation(require_native, measure):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(measure))
    output = zeros(_expected_local_length(N, {}, measure), dtype=float64)

    with pytest.raises(ValueError, match="must not be null"):
        _direct_call(
            require_native,
            measure,
            "local",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            local_ptr=0,
        )
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        _direct_call(
            require_native,
            measure,
            "local",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            local_ptr=int(output.ctypes.data) + 1,
        )
    with pytest.raises(ValueError, match="number of nearest neighbors"):
        _direct_call(
            require_native, measure, "global", source_wire, dest_wire, cond_wire, k=0
        )
    with pytest.raises(ValueError, match="ksg_id must be 1 or 2"):
        _direct_call(
            require_native,
            measure,
            "global",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            ksg_id=3,
        )
    with pytest.raises(ValueError, match="Minkowski power parameter"):
        _direct_call(
            require_native,
            measure,
            "global",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            minkowski_p=0.5,
        )
    with pytest.raises(ValueError, match="noise level must be finite"):
        _direct_call(
            require_native,
            measure,
            "global",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            noise_level=-0.1,
        )
    with pytest.raises(ValueError, match="Invalid number of workers"):
        _direct_call(
            require_native,
            measure,
            "global",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            workers=0,
        )
    with pytest.raises(ValueError, match="same number of rows"):
        _direct_call(
            require_native,
            measure,
            "global",
            source_wire,
            _wire(DEST[:5]),
            cond_wire,
            k=2,
        )
    with pytest.raises(ValueError, match=_history_error(measure)):
        _direct_call(
            require_native,
            measure,
            "global",
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            _wire_or_none(_cond_prefix(measure, 2)),
            k=1,
            history={"src_hist_len": 2},
        )
    with pytest.raises(ValueError, match="self-queries require k < number of samples"):
        _direct_call(
            require_native,
            measure,
            "global",
            _wire(SOURCE[:4]),
            _wire(DEST[:4]),
            _wire_or_none(_cond_prefix(measure, 4)),
            k=4,
        )
    with pytest.raises(ValueError, match="data must be finite"):
        bad_source = SOURCE.copy()
        bad_source[2] = nan
        _direct_call(
            require_native,
            measure,
            "global",
            _wire(bad_source),
            dest_wire,
            cond_wire,
            k=2,
        )
    with pytest.raises(ValueError, match="1..=32 dimensions"):
        _direct_call(
            require_native,
            measure,
            "global",
            _wire(zeros((4, 32))),
            _wire(zeros((4, 1))),
            _wire_or_none(_cond_prefix(measure, 4)),
            k=1,
        )
    with pytest.raises(ValueError, match="requires non-empty data"):
        empty_descriptor = ((0, 0, 1, 11, 8, 0),)
        _direct_call(
            require_native,
            measure,
            "global",
            empty_descriptor,
            dest_wire,
            cond_wire,
            k=2,
        )


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("field", ["src_hist_len", "step_size"])
@pytest.mark.parametrize("value", [0, -1])
def test_native_direct_abi_invalid_positive_history(
    require_native, measure, field, value
):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire_or_none(_cond_for(measure))
    with pytest.raises(ValueError, match=_positive_error(measure)):
        _direct_call(
            require_native,
            measure,
            "global",
            source_wire,
            dest_wire,
            cond_wire,
            k=2,
            history={field: value},
        )


def test_native_direct_abi_cte_history_and_cond_errors(require_native):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    with pytest.raises(ValueError, match=CTE_POSITIVE_ERROR):
        _direct_call(
            require_native,
            "cte",
            "global",
            source_wire,
            dest_wire,
            _wire(COND),
            k=2,
            history={"cond_hist_len": 0},
        )
    with pytest.raises(ValueError, match="same number of rows"):
        _direct_call(
            require_native,
            "cte",
            "global",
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
            "cte",
            "global",
            source_wire,
            _wire(DEST),
            _wire(bad_cond),
            k=2,
        )
    with pytest.raises(ValueError, match=CTE_HISTORY_ERROR):
        _direct_call(
            require_native,
            "cte",
            "global",
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            _wire(COND[:2]),
            k=1,
            history={"cond_hist_len": 2},
        )
    with pytest.raises(ValueError, match=TE_HISTORY_ERROR):
        _direct_call(
            require_native,
            "te",
            "global",
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            k=1,
            history={"src_hist_len": 2},
        )
