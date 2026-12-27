"""Real-extension and protocol tests for native kernel TE/CTE operations."""

from io import UnsupportedOperation
import logging
from types import SimpleNamespace
import sys
import warnings

import numpy as np
import pytest
from numpy import (
    array,
    ascontiguousarray,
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
    uint8,
    uint16,
    uint32,
    uint64,
    zeros,
)
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends import kernel_te_cte as adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
)
from infomeasure.backends.models import NOT_APPLICABLE
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

RNG = np.random.default_rng(20261227)
N = 32
SOURCE = RNG.normal(size=N)
DEST = 0.6 * np.roll(SOURCE, 1) + RNG.normal(scale=0.7, size=N)
COND = 0.4 * DEST + RNG.normal(scale=0.8, size=N)
DEST[0] = RNG.normal()
MATRIX_SOURCE = np.column_stack((SOURCE, COND))
MATRIX_DEST = np.column_stack((DEST, SOURCE))
MATRIX_COND = np.column_stack((COND, DEST))
NON_CONTIGUOUS_2D = np.asarray(MATRIX_SOURCE, dtype=float64)[:, ::2]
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


def _wire(value):
    descriptor = continuous_variable_descriptor(value)
    assert isinstance(descriptor, NativeGroup), descriptor
    return descriptor.wire


def _python_estimate(measure, data, *, cond=None, base="e", local=False, **kwargs):
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                base=base,
                **extra,
                **kwargs,
            )
            if local:
                return (
                    estimator.global_val(),
                    estimator.local_vals(),
                    estimator,
                    None,
                )
            return estimator.global_val(), None, estimator, None
        except Exception as error:
            return None, None, None, (type(error), str(error))


def _native_estimate(
    measure,
    data,
    *,
    cond=None,
    base="e",
    local=False,
    backend="rust",
    **kwargs,
):
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            base=base,
            **extra,
            **kwargs,
        )
        if local:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return global_value, local_values, estimator
        return estimator.global_val(), estimator


def _estimator_kwargs(**overrides):
    values = dict(
        base="e",
        bandwidth=0.8,
        kernel="box",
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
    values.update(overrides)
    return SimpleNamespace(**values)


def _outcome(measure, data, cond, backend, *, base="e", local=False, **kwargs):
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                base=base,
                **extra,
                **kwargs,
            )
            global_value = estimator.global_val()
            local_values = estimator.local_vals() if local else None
            return estimator, global_value, local_values, None
        except Exception as error:
            return None, None, None, (type(error), str(error))


def _assert_outcomes_match(actual, expected):
    estimator, global_value, local_values, error = actual
    expected_estimator, expected_global, expected_local, expected_error = expected
    if expected_error is not None:
        assert error == expected_error
        return
    assert error is None
    assert estimator is not None
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    if expected_local is not None:
        assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    if expected_estimator is not None:
        assert estimator.backend_used == "python"


_HISTORY_FIELDS = (
    ("te", "src_hist_len"),
    ("te", "dest_hist_len"),
    ("te", "step_size"),
    ("cte", "src_hist_len"),
    ("cte", "dest_hist_len"),
    ("cte", "cond_hist_len"),
    ("cte", "step_size"),
)
_NONFINITE_FIELDS = (
    ("te", "source"),
    ("te", "dest"),
    ("cte", "source"),
    ("cte", "dest"),
    ("cte", "cond"),
)


def _step_warning(measure):
    return TE_STEP_WARNING if measure == "te" else CTE_STEP_WARNING


def _history_error(measure):
    return TE_HISTORY_ERROR if measure == "te" else CTE_HISTORY_ERROR


def _positive_error(measure):
    return TE_POSITIVE_ERROR if measure == "te" else CTE_POSITIVE_ERROR


def _expected_local_length(n, history, measure):
    max_hist = max(
        history.get("src_hist_len", 1),
        history.get("dest_hist_len", 1),
        history.get("cond_hist_len", 1) if measure == "cte" else 1,
    )
    step = history.get("step_size", 1)
    return (n - max_hist * step + step - 1) // step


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


# --- Adapter helper unit tests --------------------------------------------


def test_adapter_helper_validation_and_worker_mapping():
    estimator = _estimator_kwargs()
    assert adapter._validate_kernel_te(estimator) is None
    assert adapter._validate_kernel_cte(estimator) is None
    assert adapter._validate_kernel_te(SimpleNamespace(base=0)) is not None
    assert adapter._validate_kernel_cte(SimpleNamespace(base=1)) is not None
    assert adapter._worker_request(SimpleNamespace(_requested_workers=2)) == 2
    assert adapter._worker_request(SimpleNamespace(_requested_workers=-1)) is None
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        adapter._worker_request(SimpleNamespace(_requested_workers=0))
    for bad in [0, -2, True, False, 1.5, "2"]:
        with pytest.raises(ValueError, match="positive integer|Invalid number"):
            adapter._worker_request(SimpleNamespace(_requested_workers=bad))

    prepared = adapter._prepare_kernel_te(estimator)
    assert isinstance(prepared, adapter._PreparedKernelTE)
    assert prepared.n == N
    assert prepared.rows == N
    assert prepared.local_length == N - 1
    assert prepared.src_hist_len == 1
    assert prepared.dest_hist_len == 1
    assert prepared.step_size == 1
    assert prepared.bandwidth == 0.8
    assert prepared.kernel == "box"
    assert prepared.workers == 1
    assert prepared.cond_wire is None
    assert prepared.source_wire == _wire(SOURCE)
    assert prepared.dest_wire == _wire(DEST)

    prepared_cte = adapter._prepare_kernel_cte(estimator)
    assert isinstance(prepared_cte, adapter._PreparedKernelCTE)
    assert prepared_cte.n == N
    assert prepared_cte.local_length == N - 1
    assert prepared_cte.cond.rows == N
    assert prepared_cte.cond_wire == _wire(COND)
    assert prepared_cte.source_wire == _wire(SOURCE)
    assert prepared_cte.dest_wire == _wire(DEST)

    missing = _estimator_kwargs(source=None)
    assert adapter._prepare_kernel_te(missing) is NOT_APPLICABLE
    assert adapter._prepare_kernel_cte(missing) is NOT_APPLICABLE
    assert adapter._prepare_kernel_te(_estimator_kwargs(dest=None)) is NOT_APPLICABLE
    assert adapter._prepare_kernel_cte(_estimator_kwargs(cond=None)) is NOT_APPLICABLE

    histories = _estimator_kwargs(
        src_hist_len=2, dest_hist_len=3, cond_hist_len=2, step_size=2
    )
    prepared_te = adapter._prepare_kernel_te(histories)
    assert prepared_te.local_length == (N - 3 * 2 + 1) // 2
    assert prepared_te.cond_hist_len == 1
    assert prepared_te.rows == N
    prepared_cte_hist = adapter._prepare_kernel_cte(histories)
    assert prepared_cte_hist.local_length == (N - 3 * 2 + 1) // 2
    assert prepared_cte_hist.rows == N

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


def test_adapter_raw_getters_fall_back_without_native_hooks():
    estimator = SimpleNamespace(source=SOURCE, dest=DEST, cond=COND)
    assert adapter._raw_source(estimator) is SOURCE
    assert adapter._raw_dest(estimator) is DEST
    assert adapter._raw_cond(estimator) is COND
    no_hooks = SimpleNamespace(
        _native_source_input=None,
        _native_dest_input=None,
        _native_cond_input=None,
        source=SOURCE,
        dest=DEST,
        cond=COND,
    )
    assert adapter._raw_source(no_hooks) is SOURCE
    assert adapter._raw_dest(no_hooks) is DEST
    assert adapter._raw_cond(no_hooks) is COND
    assert adapter._raw_source(SimpleNamespace()) is None
    assert adapter._raw_dest(SimpleNamespace()) is None
    assert adapter._raw_cond(SimpleNamespace()) is None


@pytest.mark.parametrize(
    "prepare",
    [adapter._prepare_kernel_te, adapter._prepare_kernel_cte],
    ids=["te", "cte"],
)
def test_adapter_prepare_non_sized_source_not_applicable(prepare):
    assert prepare(_estimator_kwargs(source=object())) is NOT_APPLICABLE


def test_adapter_raw_step_warning_non_comparable_attribute():
    estimator = _estimator_kwargs(step_size=object())
    assert adapter._raw_step_warning_condition(estimator, "te") is False


@pytest.mark.parametrize(
    "prepare,kind",
    [(adapter._prepare_kernel_te, "te"), (adapter._prepare_kernel_cte, "cte")],
    ids=["te", "cte"],
)
def test_adapter_prepare_emits_step_warning(caplog, prepare, kind):
    needle = _step_warning(kind)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        prepared = prepare(_estimator_kwargs(step_size=2))
    assert isinstance(prepared, (adapter._PreparedKernelTE, adapter._PreparedKernelCTE))
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


def test_adapter_te_noninteger_step_warns_before_positive_error(caplog):
    needle = TE_STEP_WARNING
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=TE_POSITIVE_ERROR),
    ):
        adapter._prepare_kernel_te(_estimator_kwargs(step_size=1.5))
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


def test_adapter_prepare_rejections_and_error_precedence():
    issue = adapter._prepare_kernel_te(
        _estimator_kwargs(source=array(["a", "b"] * (N // 2)))
    )
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is False
    assert "does not support dtype" in issue.reason
    assert "using the Python backend instead" in issue.warning

    issue = adapter._prepare_kernel_cte(_estimator_kwargs(cond=NON_CONTIGUOUS_2D[:N]))
    assert isinstance(issue, DescriptorRejection)
    assert issue.hard is True
    assert issue.warning is None

    with pytest.raises(ValueError, match="The bandwidth must be a positive number."):
        adapter._prepare_kernel_te(_estimator_kwargs(bandwidth=0))
    with pytest.raises(ValueError, match="Unsupported kernel type: bad"):
        adapter._prepare_kernel_te(_estimator_kwargs(kernel="bad"))
    with pytest.raises(ValueError, match=TE_POSITIVE_ERROR):
        adapter._prepare_kernel_te(_estimator_kwargs(src_hist_len=0))
    with pytest.raises(ValueError, match=CTE_POSITIVE_ERROR):
        adapter._prepare_kernel_cte(_estimator_kwargs(cond_hist_len=1.5))
    with pytest.raises(ValueError, match=TE_HISTORY_ERROR):
        adapter._prepare_kernel_te(
            _estimator_kwargs(source=SOURCE[:2], dest=DEST[:2], src_hist_len=2)
        )
    with pytest.raises(ValueError, match=CTE_HISTORY_ERROR):
        adapter._prepare_kernel_cte(
            _estimator_kwargs(
                source=SOURCE[:2],
                dest=DEST[:2],
                cond=COND[:2],
                cond_hist_len=2,
            )
        )
    with pytest.raises(ValueError, match=TE_POSITIVE_ERROR):
        adapter._prepare_kernel_te(
            _estimator_kwargs(
                source=SOURCE[:8],
                dest=DEST[:8],
                src_hist_len=0,
                step_size=2,
                bandwidth=0,
            )
        )
    with pytest.raises(ValueError, match=TE_HISTORY_ERROR):
        adapter._prepare_kernel_te(
            _estimator_kwargs(
                source=SOURCE[:8],
                dest=DEST[:8],
                src_hist_len=9,
                bandwidth=0,
            )
        )
    with pytest.raises(ValueError, match="The bandwidth must be a positive number."):
        adapter._prepare_kernel_te(_estimator_kwargs(bandwidth=0, kernel="bad"))

    shape = adapter._prepare_kernel_te(
        _estimator_kwargs(
            source=zeros((N, 0), dtype=float64),
            dest=zeros((N, 0), dtype=float64),
        )
    )
    assert isinstance(shape, DescriptorRejection)
    assert shape.hard is False
    assert "0-dimensional or zero-column" in shape.reason
    zero_dim = adapter._prepare_kernel_te(
        _estimator_kwargs(source=array(1.0), dest=array(2.0))
    )
    assert isinstance(zero_dim, DescriptorRejection)
    assert "0-dimensional or zero-column" in zero_dim.reason

    row_issue = adapter._prepare_kernel_te(_estimator_kwargs(dest=DEST[:16]))
    assert isinstance(row_issue, DescriptorRejection)
    assert row_issue.hard is False
    assert "same number of rows" in row_issue.reason
    assert "all data arrays" in row_issue.reason
    row_cte = adapter._prepare_kernel_cte(_estimator_kwargs(cond=COND[:16]))
    assert isinstance(row_cte, DescriptorRejection)
    assert "same number of rows" in row_cte.reason
    assert "all data and conditioning arrays" in row_cte.reason

    high_source = zeros((N, 17), dtype=float64)
    high_dest = zeros((N, 8), dtype=float64)
    dimension = adapter._prepare_kernel_te(
        _estimator_kwargs(source=high_source, dest=high_dest)
    )
    assert isinstance(dimension, DescriptorRejection)
    assert dimension.hard is False
    assert "at most 32 dimensions" in dimension.reason
    embedded_dimension = adapter._prepare_kernel_te(
        _estimator_kwargs(src_hist_len=16, dest_hist_len=16)
    )
    assert isinstance(embedded_dimension, DescriptorRejection)
    assert "at most 32 dimensions" in embedded_dimension.reason

    workers = adapter._prepare_kernel_te(_estimator_kwargs(_requested_workers=0))
    assert isinstance(workers, DescriptorRejection)
    assert workers.hard is False
    assert "worker" in workers.reason
    bandwidth = adapter._prepare_kernel_te(_estimator_kwargs(bandwidth=nan))
    assert isinstance(bandwidth, DescriptorRejection)
    assert bandwidth.hard is False
    assert "bandwidth" in bandwidth.reason
    extreme = adapter._prepare_kernel_te(
        _estimator_kwargs(bandwidth=1e-200, kernel="box")
    )
    assert isinstance(extreme, DescriptorRejection)
    assert "bandwidth" in extreme.reason

    resampling = adapter._prepare_kernel_te(_estimator_kwargs(permute_src=True))
    assert isinstance(resampling, DescriptorRejection)
    assert resampling.hard is False
    assert "orchestrate" in resampling.reason
    assert "using the Python backend instead" in resampling.warning
    resample_cte = adapter._prepare_kernel_cte(
        _estimator_kwargs(resample_src=np.random.default_rng(1))
    )
    assert isinstance(resample_cte, DescriptorRejection)
    assert "orchestrate" in resample_cte.reason

    hard = array([1.0, 2.0], dtype=FOREIGN_FLOAT64)
    rejection = adapter._prepare_kernel_te(
        _estimator_kwargs(source=hard, dest=DEST[:2])
    )
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True


def test_adapter_prepare_hard_rejection_precedes_soft_and_resampling(monkeypatch):
    estimator = _estimator_kwargs(
        source=NON_CONTIGUOUS_2D,
        dest=MATRIX_DEST,
        cond=MATRIX_COND,
        permute_src=True,
    )
    rejection = adapter._prepare_kernel_cte(estimator)
    assert isinstance(rejection, DescriptorRejection)
    assert rejection.hard is True


# --- Raw capture hooks and estimator snapshots ----------------------------


def test_kernel_te_raw_capture_after_prop_time_and_views():
    original = SOURCE.copy()
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            original,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            prop_time=2,
            step_size=2,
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


def test_kernel_cte_raw_capture_cond_snapshot():
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure="cte",
            approach="kernel",
            cond=COND,
            bandwidth=0.8,
            kernel="box",
        )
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


def test_kernel_te_private_snapshot_and_raw_fallback():
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        )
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


def _assignment_outcome(measure, assign, backend, **kwargs):
    extra = {"cond": COND} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            estimator = im.estimator(
                SOURCE,
                DEST,
                measure=measure,
                approach="kernel",
                base="e",
                bandwidth=0.8,
                kernel="box",
                **extra,
                **kwargs,
            )
            assign(estimator)
            value = estimator.global_val()
            return estimator, value, None
        except Exception as error:
            return None, None, (type(error), str(error))


def test_kernel_te_cte_reassignment_and_inplace_mutation(require_native):
    measure = "te"
    expected = _python_estimate(
        measure,
        (MATRIX_SOURCE, MATRIX_DEST),
        bandwidth=1.0,
        kernel="box",
    )[0]
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=1.0,
            kernel="box",
        )
        assert estimator.global_val() == pytest.approx(
            _python_estimate(measure, (SOURCE, DEST), bandwidth=1.0, kernel="box")[0],
            rel=1e-9,
            abs=1e-10,
        )
        estimator.source = MATRIX_SOURCE
        estimator.dest = MATRIX_DEST
        estimator.res_global = None
        estimator.res_local = None
        assert estimator.global_val() == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert estimator.backend_used == "rust"

    source_copy = SOURCE.copy()
    dest_copy = DEST.copy()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mutated = im.estimator(
            source_copy,
            dest_copy,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        )
        first = mutated.global_val()
        source_copy[:] = source_copy[::-1]
        dest_copy[:] = dest_copy[::-1]
        mutated.res_global = None
        mutated.res_local = None
        second = mutated.global_val()
    expected_mutated = _python_estimate(
        "te", (source_copy, dest_copy), bandwidth=0.8, kernel="box"
    )[0]
    assert second == pytest.approx(expected_mutated, rel=1e-9, abs=1e-10)
    assert second != pytest.approx(first)

    cond_copy = COND.copy()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mutated_cte = im.estimator(
            SOURCE,
            DEST,
            measure="cte",
            approach="kernel",
            cond=cond_copy,
            bandwidth=0.8,
            kernel="box",
        )
        first_cte = mutated_cte.global_val()
        cond_copy[:] = cond_copy[::-1]
        mutated_cte.res_global = None
        mutated_cte.res_local = None
        second_cte = mutated_cte.global_val()
    expected_cte = _python_estimate(
        "cte", (SOURCE, DEST), cond=cond_copy, bandwidth=0.8, kernel="box"
    )[0]
    assert second_cte == pytest.approx(expected_cte, rel=1e-9, abs=1e-10)
    assert second_cte != pytest.approx(first_cte)


@pytest.mark.parametrize(
    "measure,assign",
    [
        ("te", lambda estimator: setattr(estimator, "source", list(SOURCE))),
        ("te", lambda estimator: setattr(estimator, "dest", DEST.tolist())),
        ("te", lambda estimator: setattr(estimator, "source", None)),
        ("te", lambda estimator: delattr(estimator, "source")),
        ("cte", lambda estimator: setattr(estimator, "cond", COND.tolist())),
        ("cte", lambda estimator: delattr(estimator, "cond")),
        ("cte", lambda estimator: setattr(estimator, "source", list(SOURCE))),
        ("cte", lambda estimator: delattr(estimator, "dest")),
    ],
    ids=[
        "te-source-list",
        "te-dest-list",
        "te-source-none",
        "te-source-deleted",
        "cte-cond-list",
        "cte-cond-deleted",
        "cte-source-list",
        "cte-dest-deleted",
    ],
)
def test_kernel_te_cte_invalid_reassignment_auto_matches_python(
    require_native, measure, assign
):
    python_outcome = _assignment_outcome(measure, assign, "python")
    auto_outcome = _assignment_outcome(measure, assign, "auto")
    if python_outcome[2] is not None:
        assert auto_outcome[2] == python_outcome[2]
    else:
        assert auto_outcome[2] is None
        assert auto_outcome[0].backend_used == "python"
        assert_allclose(
            auto_outcome[1],
            python_outcome[1],
            rtol=1e-9,
            atol=1e-10,
            equal_nan=True,
        )


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_kernel_te_cte_deleted_input_rust_rejected_and_restored(
    require_native, measure
):
    assign = (
        (lambda estimator: delattr(estimator, "source"))
        if measure == "te"
        else (lambda estimator: delattr(estimator, "cond"))
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=COND if measure == "cte" else None,
            bandwidth=0.8,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()

    restored = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        cond=COND if measure == "cte" else None,
        bandwidth=0.8,
        kernel="box",
    )
    attr = "source" if measure == "te" else "cond"
    saved = getattr(restored, attr)
    delattr(restored, attr)
    setattr(restored, attr, saved)
    expected = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=COND if measure == "cte" else None,
        bandwidth=0.8,
        kernel="box",
    )[0]
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert restored.global_val() == pytest.approx(expected, rel=1e-9, abs=1e-10)
    assert restored.backend_used == "rust"


# --- Real native capabilities and direct ABI ------------------------------


def test_native_kernel_te_cte_capabilities_and_methods(require_native):
    capabilities = set(require_native.CAPABILITIES)
    assert {
        "te.kernel.global",
        "te.kernel.local",
        "cte.kernel.global",
        "cte.kernel.local",
    } <= capabilities
    for name in (
        "kernel_te_global",
        "kernel_te_local",
        "kernel_cte_global",
        "kernel_cte_local",
    ):
        assert callable(getattr(require_native, name))


def test_native_kernel_te_direct_abi_parity_and_scaling(require_native):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    expected_global = _python_estimate(
        "te", (SOURCE, DEST), bandwidth=0.8, kernel="box"
    )[0]
    expected_local = _python_estimate(
        "te", (SOURCE, DEST), bandwidth=0.8, kernel="box", local=True
    )[1]
    assert require_native.kernel_te_global(
        source_wire, dest_wire, 1, 1, 1, 0.8, "box"
    ) == pytest.approx(expected_global)
    assert require_native.kernel_te_global(
        source_wire, dest_wire, 1, 1, 1, 0.8, "box", 2, True
    ) == pytest.approx(expected_global)

    output = full(N, 424242.0, dtype=float64)
    global_value = require_native.kernel_te_local(
        source_wire,
        dest_wire,
        1,
        1,
        1,
        0.8,
        "box",
        int(output.ctypes.data),
        1.0,
    )
    assert_allclose(output[: N - 1], expected_local, rtol=1e-9, atol=1e-10)
    assert np.all(output[N - 1 :] == 424242.0)
    assert global_value == pytest.approx(expected_global, rel=1e-9, abs=1e-10)

    scaled = full(N - 1, 424242.0, dtype=float64)
    scaled_global = require_native.kernel_te_local(
        source_wire,
        dest_wire,
        1,
        1,
        1,
        0.8,
        "box",
        int(scaled.ctypes.data),
        2.0,
        1,
    )
    assert_allclose(scaled, expected_local * 2.0, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.0, rel=1e-9, abs=1e-10)

    history_global, history_local, _, _ = _python_estimate(
        "te",
        (MATRIX_SOURCE, MATRIX_DEST),
        bandwidth=1.0,
        kernel="gaussian",
        local=True,
        src_hist_len=2,
        dest_hist_len=1,
        step_size=2,
    )
    history_output = empty((N - 2 * 2 + 2 - 1) // 2, dtype=float64)
    history_result = require_native.kernel_te_local(
        _wire(MATRIX_SOURCE),
        _wire(MATRIX_DEST),
        2,
        1,
        2,
        1.0,
        "gaussian",
        int(history_output.ctypes.data),
        1.0,
    )
    assert_allclose(history_output, history_local, rtol=1e-9, atol=1e-10)
    assert history_result == pytest.approx(history_global, rel=1e-9, abs=1e-10)


def test_native_kernel_cte_direct_abi_parity_and_scaling(require_native):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire(COND)
    expected_global = _python_estimate(
        "cte", (SOURCE, DEST), cond=COND, bandwidth=0.8, kernel="box"
    )[0]
    expected_local = _python_estimate(
        "cte", (SOURCE, DEST), cond=COND, bandwidth=0.8, kernel="box", local=True
    )[1]
    assert require_native.kernel_cte_global(
        source_wire, dest_wire, cond_wire, 1, 1, 1, 1, 0.8, "box"
    ) == pytest.approx(expected_global)
    assert require_native.kernel_cte_global(
        source_wire, dest_wire, cond_wire, 1, 1, 1, 1, 0.8, "box", -1, False
    ) == pytest.approx(expected_global)

    output = full(N, 424242.0, dtype=float64)
    global_value = require_native.kernel_cte_local(
        source_wire,
        dest_wire,
        cond_wire,
        1,
        1,
        1,
        1,
        0.8,
        "box",
        int(output.ctypes.data),
        1.0,
    )
    assert_allclose(output[: N - 1], expected_local, rtol=1e-9, atol=1e-10)
    assert np.all(output[N - 1 :] == 424242.0)
    assert global_value == pytest.approx(expected_global, rel=1e-9, abs=1e-10)

    scaled = full(N - 1, 424242.0, dtype=float64)
    scaled_global = require_native.kernel_cte_local(
        source_wire,
        dest_wire,
        cond_wire,
        1,
        1,
        1,
        1,
        0.8,
        "box",
        int(scaled.ctypes.data),
        2.5,
        1,
    )
    assert_allclose(scaled, expected_local * 2.5, rtol=1e-9, atol=1e-10)
    assert scaled_global == pytest.approx(expected_global * 2.5, rel=1e-9, abs=1e-10)

    history_global, history_local, _, _ = _python_estimate(
        "cte",
        (MATRIX_SOURCE, MATRIX_DEST),
        cond=MATRIX_COND,
        bandwidth=1.0,
        kernel="gaussian",
        local=True,
        src_hist_len=1,
        dest_hist_len=2,
        cond_hist_len=2,
        step_size=2,
    )
    local_length = (N - 2 * 2 + 2 - 1) // 2
    history_output = empty(local_length, dtype=float64)
    history_result = require_native.kernel_cte_local(
        _wire(MATRIX_SOURCE),
        _wire(MATRIX_DEST),
        _wire(MATRIX_COND),
        1,
        2,
        2,
        2,
        1.0,
        "gaussian",
        int(history_output.ctypes.data),
        1.0,
    )
    assert_allclose(history_output, history_local, rtol=1e-9, atol=1e-10)
    assert history_result == pytest.approx(history_global, rel=1e-9, abs=1e-10)


def test_native_kernel_te_cte_direct_dtype_strided_and_tuple_decoding(require_native):
    storage = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0] * (2 * N // 8))
    strided = storage[::2][:N]
    expected = _python_estimate("te", (strided, DEST), bandwidth=0.8, kernel="box")[0]
    assert require_native.kernel_te_global(
        _wire(strided), _wire(DEST), 1, 1, 1, 0.8, "box"
    ) == pytest.approx(expected)

    expected_group = _python_estimate(
        "te", (MATRIX_SOURCE, MATRIX_DEST), bandwidth=1.0, kernel="box"
    )[0]
    assert require_native.kernel_te_global(
        _wire((SOURCE, COND)),
        _wire((DEST, SOURCE)),
        1,
        1,
        1,
        1.0,
        "box",
    ) == pytest.approx(expected_group, rel=1e-9, abs=1e-10)

    expected_cte = _python_estimate(
        "cte",
        (MATRIX_SOURCE, MATRIX_DEST),
        cond=MATRIX_COND,
        bandwidth=1.0,
        kernel="box",
    )[0]
    assert require_native.kernel_cte_global(
        _wire(MATRIX_SOURCE),
        _wire(MATRIX_DEST),
        _wire(MATRIX_COND),
        1,
        1,
        1,
        1,
        1.0,
        "box",
    ) == pytest.approx(expected_cte, rel=1e-9, abs=1e-10)

    negative_x = SOURCE.copy()[::-1]
    expected_negative = _python_estimate(
        "te", (negative_x, DEST), bandwidth=0.8, kernel="gaussian"
    )[0]
    assert require_native.kernel_te_global(
        _wire(negative_x), _wire(DEST), 1, 1, 1, 0.8, "gaussian"
    ) == pytest.approx(expected_negative, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize(
    "dtype,values_x,values_y,values_z",
    [
        pytest.param(
            bool_,
            [True, False, True, True, False, True] * 2,
            [False, True, True, False, True, False] * 2,
            [True, True, False, False, True, False] * 2,
            id="bool",
        ),
        pytest.param(
            int16,
            [-3, 0, 5, 5, -3, 1] * 2,
            [2, 2, -4, 1, 0, 3] * 2,
            [1, -2, 0, 3, 2, 1] * 2,
            id="int16",
        ),
        pytest.param(
            uint64,
            [0, 2**40, 2**40 + 1, 0, 2**40, 1] * 2,
            [1, 0, 2, 2, 1, 0] * 2,
            [2, 1, 0, 1, 2, 2] * 2,
            id="uint64",
        ),
        pytest.param(
            float32,
            [0.1, 0.7, -0.2, 0.7, 0.1, -0.5] * 2,
            [-0.3, 0.2, 0.6, -0.4, 0.3, 0.1] * 2,
            [0.2, -0.1, 0.4, 0.5, -0.3, 0.0] * 2,
            id="float32",
        ),
    ],
)
def test_native_kernel_te_cte_direct_dtype_decoding(
    require_native, dtype, values_x, values_y, values_z
):
    x = array(values_x, dtype=dtype)
    y = array(values_y, dtype=dtype)
    z = array(values_z, dtype=dtype)
    expected_dtype = _python_estimate(
        "cte", (x, y), cond=z, bandwidth=0.7, kernel="box"
    )[0]
    assert require_native.kernel_cte_global(
        _wire(x), _wire(y), _wire(z), 1, 1, 1, 1, 0.7, "box"
    ) == pytest.approx(expected_dtype, rel=1e-9, abs=1e-10)


def test_native_kernel_te_cte_direct_error_validation(require_native):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire(COND)
    output = zeros(N, dtype=float64)
    with pytest.raises(ValueError, match="must not be null"):
        require_native.kernel_te_local(
            source_wire, dest_wire, 1, 1, 1, 0.8, "box", 0, 1.0
        )
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.kernel_te_local(
            source_wire,
            dest_wire,
            1,
            1,
            1,
            0.8,
            "box",
            int(output.ctypes.data) + 1,
            1.0,
        )
    with pytest.raises(ValueError, match="aligned to 8 bytes"):
        require_native.kernel_cte_local(
            source_wire,
            dest_wire,
            cond_wire,
            1,
            1,
            1,
            1,
            0.8,
            "box",
            int(output.ctypes.data) + 1,
            1.0,
        )
    with pytest.raises(ValueError, match="The bandwidth must be a positive"):
        require_native.kernel_te_global(source_wire, dest_wire, 1, 1, 1, 0.0, "box")
    with pytest.raises(ValueError, match="The bandwidth must be a positive"):
        require_native.kernel_cte_global(
            source_wire, dest_wire, cond_wire, 1, 1, 1, 1, nan, "box"
        )
    with pytest.raises(ValueError, match="Unsupported kernel type: Box"):
        require_native.kernel_te_global(source_wire, dest_wire, 1, 1, 1, 1.0, "Box")
    with pytest.raises(ValueError, match="Invalid number of workers 0"):
        require_native.kernel_te_global(source_wire, dest_wire, 1, 1, 1, 1.0, "box", 0)
    with pytest.raises(ValueError, match="Invalid number of workers -2"):
        require_native.kernel_cte_global(
            source_wire, dest_wire, cond_wire, 1, 1, 1, 1, 1.0, "box", -2
        )
    with pytest.raises(ValueError, match=TE_HISTORY_ERROR):
        require_native.kernel_te_global(
            _wire(SOURCE[:2]), _wire(DEST[:2]), 2, 1, 1, 1.0, "box"
        )
    with pytest.raises(ValueError, match=CTE_HISTORY_ERROR):
        require_native.kernel_cte_global(
            _wire(SOURCE[:2]),
            _wire(DEST[:2]),
            _wire(COND[:2]),
            1,
            1,
            2,
            1,
            1.0,
            "box",
        )
    bad_source = SOURCE.copy()
    bad_source[3] = nan
    with pytest.raises(ValueError, match="data must be finite"):
        require_native.kernel_te_global(
            _wire(bad_source), dest_wire, 1, 1, 1, 1.0, "box"
        )
    bad_cond = COND.copy()
    bad_cond[2] = inf
    with pytest.raises(ValueError, match="data must be finite"):
        require_native.kernel_cte_global(
            source_wire, dest_wire, _wire(bad_cond), 1, 1, 1, 1, 1.0, "box"
        )
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_te_global(
            source_wire, _wire(DEST[:8]), 1, 1, 1, 1.0, "box"
        )
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_cte_global(
            source_wire, dest_wire, _wire(COND[:8]), 1, 1, 1, 1, 1.0, "box"
        )
    short_source = _wire(SOURCE[:2])
    other_dest = _wire(DEST[:4])
    local_pointer = int(output.ctypes.data)
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_te_global(short_source, other_dest, 2, 1, 1, 1.0, "box")
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_te_local(
            short_source,
            other_dest,
            2,
            1,
            1,
            1.0,
            "box",
            local_pointer,
            1.0,
        )
    other_cond = _wire(COND[:4])
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_cte_global(
            short_source, other_dest, other_cond, 2, 1, 1, 1, 1.0, "box"
        )
    with pytest.raises(ValueError, match="same number of rows"):
        require_native.kernel_cte_local(
            short_source,
            other_dest,
            other_cond,
            2,
            1,
            1,
            1,
            1.0,
            "box",
            local_pointer,
            1.0,
        )
    with pytest.raises(ValueError, match="Gaussian kernel requires at least 2"):
        require_native.kernel_te_global(
            _wire(array([1.0, 2.0])),
            _wire(array([2.0, 1.0])),
            1,
            1,
            1,
            1.0,
            "gaussian",
        )
    with pytest.raises(ValueError, match="effective rank zero"):
        require_native.kernel_te_global(
            _wire(zeros(4)),
            _wire(zeros(4)),
            1,
            1,
            1,
            1.0,
            "gaussian",
        )
    with pytest.raises(ValueError, match="at most 32 dimensions"):
        require_native.kernel_te_global(
            _wire(zeros((4, 17), dtype=float64)),
            _wire(zeros((4, 8), dtype=float64)),
            1,
            1,
            1,
            1.0,
            "box",
        )
    empty_descriptor = (int(array([1.0]).ctypes.data), 0, 1, 11, 8, 0)
    with pytest.raises(ValueError, match="kernel estimator requires non-empty"):
        require_native.kernel_te_global(
            (empty_descriptor,), dest_wire, 1, 1, 1, 1.0, "box"
        )


@pytest.mark.parametrize("value", [0, -1])
def test_native_kernel_te_cte_direct_invalid_positive_history(require_native, value):
    source_wire = _wire(SOURCE)
    dest_wire = _wire(DEST)
    cond_wire = _wire(COND)
    with pytest.raises(ValueError, match=TE_POSITIVE_ERROR):
        require_native.kernel_te_global(source_wire, dest_wire, value, 1, 1, 1.0, "box")
    with pytest.raises(ValueError, match=CTE_POSITIVE_ERROR):
        require_native.kernel_cte_global(
            source_wire, dest_wire, cond_wire, 1, 1, value, 1, 1.0, "box"
        )
    with pytest.raises(ValueError, match=TE_POSITIVE_ERROR):
        require_native.kernel_te_global(source_wire, dest_wire, 1, 1, value, 1.0, "box")


# --- Public API parity, histories and lazy flows --------------------------


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "data,cond",
    [
        ((SOURCE, DEST), COND),
        ((MATRIX_SOURCE, MATRIX_DEST), MATRIX_COND),
        (
            (ascontiguousarray(MATRIX_SOURCE), ascontiguousarray(MATRIX_DEST)),
            MATRIX_COND,
        ),
    ],
    ids=["1d", "matrix", "contiguous"],
)
@pytest.mark.parametrize(
    "history",
    [
        {},
        {
            "src_hist_len": 2,
            "dest_hist_len": 2,
            "cond_hist_len": 2,
            "step_size": 2,
        },
    ],
    ids=["default-history", "histories-step"],
)
def test_native_kernel_te_cte_parity_global_and_local(
    require_native, prep_guard, measure, kernel, data, cond, history
):
    kwargs = dict(bandwidth=1.0, kernel=kernel, **history)
    expected_global, expected_local, _, _ = _python_estimate(
        measure, data, cond=cond, local=True, **kwargs
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        measure, data, cond=cond, local=True, **kwargs
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.dtype == float64
    assert local_values.shape == (_expected_local_length(N, history, measure),)
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("base", ["e", 2])
def test_native_kernel_te_cte_matches_cmi_identity(
    require_native, prep_guard, measure, kernel, base
):
    cond = COND if measure == "cte" else None
    history_cond = (
        DEST[:-1] if measure == "te" else np.column_stack((DEST[:-1], COND[:-1]))
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        cmi_estimator = im.estimator(
            SOURCE[:-1],
            DEST[1:],
            measure="cmi",
            approach="kernel",
            cond=history_cond,
            bandwidth=0.8,
            kernel=kernel,
            base=base,
        )
        expected_global = cmi_estimator.global_val()
        expected_local = cmi_estimator.local_vals()
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        bandwidth=0.8,
        kernel=kernel,
        base=base,
        local=True,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("base", ["e", 2, 10, 3.7])
def test_native_kernel_te_cte_base_scaling_parity(
    require_native, prep_guard, measure, kernel, base
):
    cond = COND if measure == "cte" else None
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        base=base,
        local=True,
        bandwidth=0.8,
        kernel=kernel,
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        base=base,
        local=True,
        bandwidth=0.8,
        kernel=kernel,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("prop_time", [-2, -1, 0, 1, 2])
def test_native_kernel_te_prop_time_and_offset(
    require_native, prep_guard, kernel, prop_time
):
    data = (SOURCE, DEST)
    expected_global, expected_local, _, _ = _python_estimate(
        "te",
        data,
        local=True,
        bandwidth=0.8,
        kernel=kernel,
        prop_time=prop_time,
    )
    expected_offset = _python_estimate(
        "te",
        data,
        local=True,
        bandwidth=0.8,
        kernel=kernel,
        offset=prop_time,
    )
    guard = prep_guard()
    global_value, local_values, estimator = _native_estimate(
        "te",
        data,
        local=True,
        bandwidth=0.8,
        kernel=kernel,
        prop_time=prop_time,
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    offset_value, offset_local, offset_estimator = _native_estimate(
        "te",
        data,
        local=True,
        bandwidth=0.8,
        kernel=kernel,
        offset=prop_time,
    )
    assert offset_estimator.backend_used == "rust"
    assert_allclose(offset_value, expected_offset[0], rtol=1e-9, atol=1e-10)
    assert_allclose(offset_local, expected_offset[1], rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("prop_time", [-2, -1, 1, 2])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_cte_prop_time_and_offset_rejected(
    require_native, kernel, prop_time, backend
):
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match="not compatible"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure="cte",
            approach="kernel",
            cond=COND,
            bandwidth=0.8,
            kernel=kernel,
            prop_time=prop_time,
        ).global_val()
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match="not compatible"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure="cte",
            approach="kernel",
            cond=COND,
            bandwidth=0.8,
            kernel=kernel,
            offset=prop_time,
        ).global_val()


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_native_kernel_te_cte_supported_dtypes_parity(
    require_native, prep_guard, dtype
):
    values_x = [0, 1, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0]
    values_y = [1, 2, 1, 0, 2, 2, 0, 1, 2, 0, 1, 1]
    values_z = [2, 0, 2, 1, 1, 0, 2, 2, 1, 0, 0, 1]
    x = array(values_x, dtype=dtype)
    y = array(values_y, dtype=dtype)
    z = array(values_z, dtype=dtype)
    expected_te, expected_te_local, _, _ = _python_estimate(
        "te", (x, y), bandwidth=0.7, kernel="box", local=True
    )
    expected_cte, expected_cte_local, _, _ = _python_estimate(
        "cte", (x, y), cond=z, bandwidth=0.7, kernel="box", local=True
    )
    guard = prep_guard()
    te_value, te_local, te_estimator = _native_estimate(
        "te", (x, y), bandwidth=0.7, kernel="box", local=True
    )
    cte_value, cte_local, cte_estimator = _native_estimate(
        "cte", (x, y), cond=z, bandwidth=0.7, kernel="box", local=True
    )
    assert te_estimator.backend_used == "rust"
    assert cte_estimator.backend_used == "rust"
    assert_allclose(te_value, expected_te, rtol=1e-9, atol=1e-10)
    assert_allclose(te_local, expected_te_local, rtol=1e-9, atol=1e-10)
    assert_allclose(cte_value, expected_cte, rtol=1e-9, atol=1e-10)
    assert_allclose(cte_local, expected_cte_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


def test_native_kernel_te_cte_strided_views_parity(require_native, prep_guard):
    storage_source = array([0.1, 99.0, 0.6, 99.0, -0.2, 99.0, 0.9, 99.0] * (2 * N // 8))
    storage_dest = array([0.4, 99.0, -0.1, 99.0, 0.7, 99.0, -0.3, 99.0] * (2 * N // 8))
    storage_cond = array([0.3, 99.0, 0.8, 99.0, -0.5, 99.0, 0.2, 99.0] * (2 * N // 8))
    strided_source = storage_source[::2][:N]
    strided_dest = storage_dest[::2][:N]
    strided_cond = storage_cond[::2][:N]
    expected_te, expected_te_local, _, _ = _python_estimate(
        "te",
        (strided_source, strided_dest),
        bandwidth=0.8,
        kernel="gaussian",
        local=True,
    )
    expected_cte, expected_cte_local, _, _ = _python_estimate(
        "cte",
        (strided_source, strided_dest),
        cond=strided_cond,
        bandwidth=0.8,
        kernel="gaussian",
        local=True,
    )
    guard = prep_guard()
    te_value, te_local, te_estimator = _native_estimate(
        "te",
        (strided_source, strided_dest),
        bandwidth=0.8,
        kernel="gaussian",
        local=True,
    )
    cte_value, cte_local, cte_estimator = _native_estimate(
        "cte",
        (strided_source, strided_dest),
        cond=strided_cond,
        bandwidth=0.8,
        kernel="gaussian",
        local=True,
    )
    assert te_estimator.backend_used == "rust"
    assert cte_estimator.backend_used == "rust"
    assert_allclose(te_value, expected_te, rtol=1e-9, atol=1e-10)
    assert_allclose(te_local, expected_te_local, rtol=1e-9, atol=1e-10)
    assert_allclose(cte_value, expected_cte, rtol=1e-9, atol=1e-10)
    assert_allclose(cte_local, expected_cte_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []


@pytest.mark.parametrize(
    "workers,requested,expected_argument",
    [
        (1, 1, 1),
        (2, 2, 2),
        (3, 3, 3),
        (-1, -1, None),
        (None, None, None),
        ("omitted", 1, 1),
    ],
)
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_worker_modes_parity(
    require_native,
    native_spy,
    prep_guard,
    workers,
    requested,
    expected_argument,
    measure,
):
    estimator_args = {} if workers == "omitted" else {"workers": workers}
    cond = COND if measure == "cte" else None
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        bandwidth=0.8,
        kernel="gaussian",
        base=2,
        local=True,
    )
    guard = prep_guard()
    native_spy.reset()
    global_value, local_values, estimator = _native_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        bandwidth=0.8,
        kernel="gaussian",
        base=2,
        local=True,
        **estimator_args,
    )
    assert estimator.backend_used == "rust"
    assert estimator._requested_workers == requested
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    method = "kernel_te_global" if measure == "te" else "kernel_cte_global"
    calls = [args for name, args, _ in native_spy.arguments if name == method]
    assert calls
    assert calls[-1][-1] == expected_argument
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("global", 1, 0),
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_kernel_te_cte_lazy_flow_and_caching(
    require_native,
    native_spy,
    prep_guard,
    measure,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    cond = COND if measure == "cte" else None
    kwargs = dict(bandwidth=0.8, kernel="gaussian", base=2)
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        local=True,
        **kwargs,
    )
    guard = prep_guard()
    native_spy.reset()
    global_name = "kernel_te_global" if measure == "te" else "kernel_cte_global"
    local_name = "kernel_te_local" if measure == "te" else "kernel_cte_local"
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            **kwargs,
        )
        if intent == "global":
            global_value = estimator.global_val()
            assert estimator.res_local is None
            assert native_spy.count(global_name) == 1
            assert native_spy.count(local_name) == 0
            local_values = None
        elif intent in ("local", "local_first"):
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
        else:
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
        assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert native_spy.count(global_name) == expected_global_calls
    assert native_spy.count(local_name) == expected_local_calls
    assert guard.calls == []
    if local_values is None:
        local_values = estimator.local_vals()
        expected_local_calls += 1
        assert native_spy.count(local_name) == expected_local_calls
        assert native_spy.count(global_name) == expected_global_calls
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert cached_global == pytest.approx(global_value)
    assert native_spy.count(global_name) == expected_global_calls
    assert native_spy.count(local_name) == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "base", [np.int64(2), np.int32(10), np.float64(2.5), np.float32(2.5)]
)
def test_native_kernel_te_cte_numpy_scalar_bases_use_native(
    require_native, prep_guard, measure, base
):
    cond = COND if measure == "cte" else None
    expected_value = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        base=base,
        bandwidth=0.8,
        kernel="box",
    )[0]
    guard = prep_guard()
    value, estimator = _native_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        base=base,
        bandwidth=0.8,
        kernel="box",
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected_value, rtol=1e-6, atol=1e-7)
    assert guard.calls == []


# --- Validation, policy, errors and fallback ------------------------------


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("bandwidth", [0, -1, -10, -inf, None, "1", True])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_invalid_bandwidth_errors(
    require_native, measure, bandwidth, backend
):
    cond = COND if measure == "cte" else None
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match="The bandwidth must be a positive number."),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=bandwidth,
            kernel="box",
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["invalid_kernel", None, 1, "Box", "Gaussian", ""])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_invalid_kernel_errors(
    require_native, measure, kernel, backend
):
    cond = COND if measure == "cte" else None
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(
            ValueError,
            match=f"Unsupported kernel type: {kernel}. Use 'gaussian' or 'box'.",
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize("measure,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_invalid_positive_history_errors(
    require_native, measure, field, value, backend
):
    cond = COND if measure == "cte" else None
    with im.backend(backend), pytest.raises(ValueError, match=_positive_error(measure)):
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
            **{field: value},
        ).global_val()


@pytest.mark.parametrize("measure,field", _HISTORY_FIELDS)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_huge_history_errors(
    require_native, measure, field, backend
):
    cond = COND if measure == "cte" else None
    with (
        im.backend(backend),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
            **{field: 2**100},
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
@pytest.mark.parametrize(
    "settings",
    [
        {"src_hist_len": 1, "dest_hist_len": 1, "step_size": 2},
        {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2},
    ],
    ids=["warning", "silent"],
)
def test_native_kernel_te_cte_too_short_history_warning_precedence(
    require_native, caplog, measure, backend, settings
):
    source = array([1.0, 2.0])
    dest = array([2.0, 1.0])
    cond = array([0.5, 0.5])
    extra = {"cond": cond} if measure == "cte" else {}
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend(backend),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            **extra,
            **settings,
        ).global_val()
    needle = _step_warning(measure)
    messages = [record.message for record in caplog.records if needle in record.message]
    silent = settings["src_hist_len"] > 1 or settings["dest_hist_len"] > 1
    assert messages == ([] if silent else [needle])


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["python", "auto", "rust"])
def test_native_kernel_te_cte_empty_data_history_error_and_warning(
    require_native, caplog, measure, backend
):
    empty = array([], dtype=float64)
    extra = {"cond": empty} if measure == "cte" else {}
    needle = _step_warning(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend(backend),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        im.estimator(
            empty,
            empty,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            step_size=2,
            **extra,
        ).global_val()
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "flow", ["global", "local", "local_first", "global_then_local"]
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_step_warning_once_for_native_flows(
    require_native, caplog, measure, flow, backend
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    needle = _step_warning(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        im.backend(backend),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            step_size=2,
            **extra,
        )
        if flow == "global":
            estimator.global_val()
        elif flow == "local":
            estimator.local_vals()
        elif flow == "local_first":
            estimator.local_vals()
            estimator.global_val()
        else:
            estimator.global_val()
            estimator.local_vals()
    assert estimator.backend_used == "rust"
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


def _nonfinite_transfer_case(measure, field, bad_value):
    source = SOURCE
    dest = DEST
    cond = COND if measure == "cte" else None
    if field == "source":
        source = SOURCE.copy()
        source[3] = bad_value
    elif field == "dest":
        dest = DEST.copy()
        dest[2] = bad_value
    else:
        cond = COND.copy()
        cond[1] = bad_value
    return (source, dest), cond


@pytest.mark.parametrize("measure,field", _NONFINITE_FIELDS)
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("bad_value", [nan, inf, -inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_nonfinite_values_rejected(
    require_native, measure, field, kernel, bad_value, backend
):
    data, cond = _nonfinite_transfer_case(measure, field, bad_value)
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel=kernel,
        )
        with pytest.raises(ValueError, match="data must be finite"):
            estimator.global_val()
        assert estimator.backend_used is None


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"bandwidth": 0}, "The bandwidth must be a positive number."),
        ({"kernel": "bad"}, "Unsupported kernel type: bad"),
    ],
    ids=["bandwidth", "kernel"],
)
def test_native_kernel_te_cte_step_warning_before_hard_validation_errors(
    require_native, caplog, measure, backend, overrides, match
):
    cond = COND if measure == "cte" else None
    needle = _step_warning(measure)
    kwargs = {"bandwidth": 0.8, "kernel": "box", "step_size": 2}
    kwargs.update(overrides)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match=match),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            **kwargs,
        ).global_val()
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


@pytest.mark.parametrize(
    "measure,expected_warnings",
    [("te", 1), ("cte", 0)],
    ids=["te-warns", "cte-silent"],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_noninteger_step_positive_error_warning_parity(
    require_native, caplog, measure, expected_warnings, backend
):
    cond = COND if measure == "cte" else None
    needle = _step_warning(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend(backend),
        pytest.raises(ValueError, match=_positive_error(measure)),
    ):
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
            step_size=1.5,
        ).global_val()
    messages = [record.message for record in caplog.records if needle in record.message]
    assert len(messages) == expected_warnings


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_step_warning_before_hard_layout_error(
    require_native, caplog, measure, backend
):
    cond = COND if measure == "cte" else None
    foreign_source = array(SOURCE, dtype=FOREIGN_FLOAT64)
    needle = _step_warning(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(UnsupportedBackendOperationError, match="non-native byte order"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            foreign_source,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
            step_size=2,
        ).global_val()
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_one_sample_history_error(
    require_native, measure, kernel, backend
):
    extra = {"cond": array([1.0])} if measure == "cte" else {}
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(ValueError, match=_history_error(measure)),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            array([1.0]),
            array([2.0]),
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel=kernel,
            **extra,
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_box_two_samples(require_native, measure):
    cond = array([2.0, 1.0]) if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (array([1.0, 2.0]), array([2.0, 1.0])),
        cond=cond,
        bandwidth=0.8,
        kernel="box",
        local=True,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            array([1.0, 2.0]),
            array([2.0, 1.0]),
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            **extra,
        )
        assert estimator.global_val() == pytest.approx(
            expected_global, rel=1e-9, abs=1e-12
        )
        assert_allclose(estimator.local_vals(), expected_local, rtol=1e-9, atol=1e-12)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_gaussian_degenerate_errors(
    require_native, measure, backend
):
    extra2 = {"cond": array([2.0, 1.0])} if measure == "cte" else {}
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(
            ValueError,
            match=r"Gaussian kernel requires at least 2 samples, got 1",
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            array([1.0, 2.0]),
            array([2.0, 1.0]),
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="gaussian",
            **extra2,
        ).global_val()
    with (
        warnings.catch_warnings(),
        im.backend(backend),
        pytest.raises(
            ValueError,
            match="Gaussian covariance has effective rank zero",
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            zeros(6),
            zeros(6),
            measure=measure,
            approach="kernel",
            cond=zeros(6) if measure == "cte" else None,
            bandwidth=0.8,
            kernel="gaussian",
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("base", [0, 1, -2, True, nan, inf, "10"])
def test_native_kernel_te_cte_invalid_base_policy(require_native, measure, base):
    cond = COND if measure == "cte" else None
    python_outcome = _outcome(
        measure,
        (SOURCE, DEST),
        cond,
        "python",
        base=base,
        bandwidth=0.8,
        kernel="box",
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            base=base,
            bandwidth=0.8,
            kernel="box",
        )
        if python_outcome[3] is not None:
            with pytest.raises(python_outcome[3][0]) as error:
                estimator.global_val()
            assert str(error.value) == python_outcome[3][1]
        else:
            value = estimator.global_val()
            assert estimator.backend_used == "python"
            assert_allclose(value, python_outcome[1], equal_nan=True)
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError, match="positive base other than 1"
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            base=base,
            bandwidth=0.8,
            kernel="box",
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "bandwidth",
    [nan, inf, 10**400, 1e-308, 1e308, 1e200],
)
def test_native_kernel_te_cte_nonfinite_and_extreme_bandwidth_soft_fallback(
    require_native, caplog, measure, kernel, bandwidth
):
    cond = COND if measure == "cte" else None
    python_outcome = _outcome(
        measure,
        (SOURCE, DEST),
        cond,
        "python",
        bandwidth=bandwidth,
        kernel=kernel,
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome(
            measure,
            (SOURCE, DEST),
            cond,
            "auto",
            bandwidth=bandwidth,
            kernel=kernel,
        )
    _assert_outcomes_match(auto_outcome, python_outcome)
    assert any(
        "bandwidth" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="bandwidth"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=bandwidth,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize(
    "measure,field,value,expected_fragments",
    [
        pytest.param(
            "te",
            "source",
            NON_CONTIGUOUS_2D,
            ("materialize or reshape",),
            id="source-column-sliced",
        ),
        pytest.param(
            "te",
            "source",
            zeros((N, 2, 2), dtype=float64),
            ("3D arrays", "materialize or reshape"),
            id="source-3d",
        ),
        pytest.param(
            "te",
            "source",
            array(SOURCE, dtype=FOREIGN_FLOAT64),
            ("non-native byte order",),
            id="source-foreign-f64",
        ),
        pytest.param(
            "cte",
            "dest",
            array(np.arange(N) % 2, dtype=FOREIGN_INT32),
            ("non-native byte order",),
            id="dest-foreign-i32",
        ),
        pytest.param(
            "cte",
            "cond",
            NON_CONTIGUOUS_2D,
            ("materialize or reshape",),
            id="cond-column-sliced",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_numeric_layout_hard_errors(
    require_native, measure, backend, field, value, expected_fragments
):
    data = {"source": SOURCE, "dest": DEST, "cond": COND if measure == "cte" else None}
    data[field] = value
    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        with pytest.raises(UnsupportedBackendOperationError) as error:
            im.estimator(
                data["source"],
                data["dest"],
                measure=measure,
                approach="kernel",
                cond=data["cond"],
                bandwidth=0.8,
                kernel="box",
            ).global_val()
    message = str(error.value)
    assert all(fragment in message for fragment in expected_fragments)


def _unaligned_float64(values):
    raw = bytearray(values.nbytes + 1)
    array_value = np.ndarray(values.shape, dtype=float64, buffer=raw, offset=1)
    array_value[:] = values
    assert int(array_value.ctypes.data) % np.dtype(float64).itemsize == 1
    return array_value


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend", ["auto", "rust"])
def test_native_kernel_te_cte_unaligned_input_hard_rejection(
    require_native, measure, backend
):
    unaligned_source = _unaligned_float64(SOURCE)
    unaligned_cond = _unaligned_float64(COND)
    cases = [((unaligned_source, DEST), COND if measure == "cte" else None)]
    if measure == "cte":
        cases.append(((SOURCE, DEST), unaligned_cond))
    for data, cond in cases:
        with (
            warnings.catch_warnings(),
            im.backend(backend),
            pytest.raises(
                UnsupportedBackendOperationError, match="not aligned to 8 bytes"
            ),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            im.estimator(
                *data,
                measure=measure,
                approach="kernel",
                cond=cond,
                bandwidth=0.8,
                kernel="box",
            ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "bad_value",
    [
        array(["a", "b", "a", "b"] * (N // 4), dtype="<U1"),
        array(["a", "b", "a", "b"] * (N // 4), dtype=object),
        array([1 + 0j, 2 + 0j, 1 + 0j, 2 + 0j] * (N // 4), dtype=complex128),
    ],
    ids=["unicode", "object", "complex"],
)
def test_native_kernel_te_cte_nonnumeric_fallback_and_rust_error(
    require_native, caplog, measure, bad_value
):
    cond = COND if measure == "cte" else None
    python_outcome = _outcome(
        measure,
        (bad_value, DEST),
        cond,
        "python",
        bandwidth=0.8,
        kernel="box",
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome(
            measure,
            (bad_value, DEST),
            cond,
            "auto",
            bandwidth=0.8,
            kernel="box",
        )
    _assert_outcomes_match(auto_outcome, python_outcome)
    assert any(
        "does not support dtype" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="does not support dtype"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            bad_value,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_te_cte_zero_column_soft_fallback(
    require_native, caplog, measure, kernel
):
    value = zeros((N, 0), dtype=float64)
    dest = DEST
    cond = COND if measure == "cte" else None
    python_outcome = _outcome(
        measure,
        (value, dest),
        cond,
        "python",
        bandwidth=1.0,
        kernel=kernel,
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome(
            measure,
            (value, dest),
            cond,
            "auto",
            bandwidth=1.0,
            kernel=kernel,
        )
    _assert_outcomes_match(auto_outcome, python_outcome)
    assert any(
        "0-dimensional or zero-column" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="0-dimensional"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            value,
            dest,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=1.0,
            kernel=kernel,
        ).global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_zero_dimensional_reassignment_fallback(
    require_native, caplog, measure
):
    def assign(estimator):
        estimator.source = array(1.0)

    python_outcome = _assignment_outcome(measure, assign, "python")
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _assignment_outcome(measure, assign, "auto")
    if python_outcome[2] is not None:
        assert auto_outcome[2] == python_outcome[2]
    else:
        assert auto_outcome[2] is None
        assert_allclose(auto_outcome[1], python_outcome[1], equal_nan=True)
    assert any(
        "0-dimensional or zero-column" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="0-dimensional"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=COND if measure == "cte" else None,
            bandwidth=0.8,
            kernel="box",
        )
        assign(estimator)
        estimator.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_te_cte_32_dimensions_native(
    require_native, caplog, measure, kernel
):
    rng = np.random.default_rng(20261229)
    if measure == "te":
        source = rng.normal(size=(8, 16))
        dest = rng.normal(size=(8, 8))
        cond = None
    else:
        source = rng.normal(size=(8, 8))
        dest = rng.normal(size=(8, 8))
        cond = rng.normal(size=(8, 8))
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (source, dest),
        cond=cond,
        bandwidth=1.0,
        kernel=kernel,
        local=True,
    )
    caplog.clear()
    with warnings.catch_warnings(), caplog.at_level("WARNING"), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            source,
            dest,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=1.0,
            kernel=kernel,
        )
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(
        global_value, expected_global, rtol=1e-9, atol=1e-10, equal_nan=True
    )
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert local_values.shape == (7,)
    assert not [
        record for record in caplog.records if "at most 32 dimensions" in record.message
    ]


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_te_cte_33_dimensions_soft_fallback(
    require_native, caplog, measure, kernel
):
    rng = np.random.default_rng(20261230)
    if measure == "te":
        source = rng.normal(size=(8, 17))
        dest = rng.normal(size=(8, 8))
        cond = None
    else:
        source = rng.normal(size=(8, 9))
        dest = rng.normal(size=(8, 8))
        cond = rng.normal(size=(8, 8))
    python_outcome = _outcome(
        measure,
        (source, dest),
        cond,
        "python",
        bandwidth=1.0,
        kernel=kernel,
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        auto_outcome = _outcome(
            measure,
            (source, dest),
            cond,
            "auto",
            bandwidth=1.0,
            kernel=kernel,
        )
    _assert_outcomes_match(auto_outcome, python_outcome)
    assert any(
        "at most 32 dimensions" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="at most 32 dimensions"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            source,
            dest,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=1.0,
            kernel=kernel,
        ).global_val()


def test_native_kernel_te_cte_embedded_32_dimensions_boundary(require_native):
    source = RNG.normal(size=N)
    dest = RNG.normal(size=N)
    cond = RNG.normal(size=N)
    expected_te = _python_estimate(
        "te",
        (source, dest),
        bandwidth=0.8,
        kernel="box",
        src_hist_len=16,
        dest_hist_len=15,
    )[0]
    expected_cte = _python_estimate(
        "cte",
        (source, dest),
        cond=cond,
        bandwidth=0.8,
        kernel="box",
        src_hist_len=10,
        dest_hist_len=11,
        cond_hist_len=10,
    )[0]
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        te_estimator = im.estimator(
            source,
            dest,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            src_hist_len=16,
            dest_hist_len=15,
        )
        te_value = te_estimator.global_val()
        cte_estimator = im.estimator(
            source,
            dest,
            measure="cte",
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
            src_hist_len=10,
            dest_hist_len=11,
            cond_hist_len=10,
        )
        cte_value = cte_estimator.global_val()
    assert te_estimator.backend_used == "rust"
    assert cte_estimator.backend_used == "rust"
    assert te_value == pytest.approx(expected_te, rel=1e-9, abs=1e-10)
    assert cte_value == pytest.approx(expected_cte, rel=1e-9, abs=1e-10)


def test_native_kernel_te_cte_missing_extension_fallback_and_rust_error(
    monkeypatch, require_native
):
    expected = _python_estimate("te", (SOURCE, DEST), bandwidth=0.8, kernel="box")[0]
    monkeypatch.setattr(common, "load_native", lambda: None)
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        )
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        ).global_val()


def test_native_kernel_te_cte_runtime_error_does_not_fallback(
    monkeypatch, require_native
):
    class BrokenNative:
        BINDING_API_VERSION = 2
        CAPABILITIES = (
            "te.kernel.global",
            "te.kernel.local",
            "cte.kernel.global",
            "cte.kernel.local",
        )

        @staticmethod
        def kernel_te_global(*args, **kwargs):
            raise RuntimeError("kernel te native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        )
        with pytest.raises(RuntimeError, match="kernel te native failure"):
            estimator.global_val()
    assert estimator.backend_used is None
    assert estimator.res_global is None
    assert estimator.res_local is None


def test_native_kernel_te_cte_missing_capability_falls_back_or_raises(
    monkeypatch, require_native
):
    class GlobalOnlyNative(FakeLazyNative):
        CAPABILITIES = ("te.kernel.global", "cte.kernel.global")

    native = GlobalOnlyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_local = _python_estimate(
        "te", (SOURCE, DEST), bandwidth=0.8, kernel="box", local=True
    )[1]
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        local_first = im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        )
        local_values = local_first.local_vals()
    assert local_first.backend_used == "python"
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert native.kernel_te_global_calls == 0

    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        )
        assert estimator.global_val() == pytest.approx(
            _python_estimate("te", (SOURCE, DEST), bandwidth=0.8, kernel="box")[0],
            rel=1e-9,
            abs=1e-10,
        )
        assert estimator.backend_used == "rust"
        with pytest.raises(
            UnsupportedOperation,
            match="not available for .* from the Rust backend",
        ):
            estimator.local_vals()
    assert native.kernel_te_global_calls == 1

    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        im.estimator(
            SOURCE,
            DEST,
            measure="te",
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
        ).local_vals()


# --- Resampling flags and statistical tests --------------------------------


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("flag", ["permute_src", "resample_src"])
def test_kernel_te_cte_resampling_flags_auto_warns_and_falls_back(
    require_native, caplog, measure, flag
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            base=2,
            **extra,
        )
        setattr(estimator, flag, True)
        value = estimator.global_val()
    assert estimator.backend_used == "python"
    assert np.isfinite(value)
    assert any(
        "cannot orchestrate source permutation or resampling" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("flag", ["permute_src", "resample_src"])
def test_kernel_te_cte_resampling_flags_rust_unsupported(require_native, measure, flag):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    with (
        warnings.catch_warnings(),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="cannot orchestrate source permutation or resampling",
        ),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            **extra,
        )
        setattr(estimator, flag, np.random.default_rng(7))
        estimator.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_kernel_te_cte_both_resampling_flags_auto_matches_python(
    require_native, caplog, measure
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}

    def run(backend):
        with warnings.catch_warnings(), im.backend(backend):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                estimator = im.estimator(
                    SOURCE,
                    DEST,
                    measure=measure,
                    approach="kernel",
                    bandwidth=0.8,
                    kernel="box",
                    **extra,
                )
                estimator.permute_src = np.random.default_rng(1)
                estimator.resample_src = np.random.default_rng(2)
                return estimator, estimator.global_val(), None
            except Exception as error:
                return None, None, (type(error), str(error))

    python_outcome = run("python")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        auto_outcome = run("auto")
    assert auto_outcome[2] == python_outcome[2]
    assert "Only one of permute_src or resample_src" in str(auto_outcome[2][1])
    assert any(
        "using the Python backend instead" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_kernel_te_cte_resampling_fallback_step_warning_not_duplicated(
    require_native, caplog, measure
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    needle = _step_warning(measure)
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        warnings.catch_warnings(),
        im.backend("auto"),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            step_size=2,
            **extra,
        )
        estimator.resample_src = lambda n: np.arange(n)
        estimator.global_val()
    assert estimator.backend_used == "python"
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_kernel_te_cte_soft_fallback_step_warning_not_duplicated(
    require_native, caplog, measure
):
    cond = COND if measure == "cte" else None
    needle = _step_warning(measure)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _outcome(
            measure,
            (SOURCE, DEST),
            cond,
            "auto",
            bandwidth=nan,
            kernel="box",
            step_size=2,
        )
    messages = [record.message for record in caplog.records if needle in record.message]
    assert messages == [needle]
    assert any(
        "non-finite bandwidth" in record.message
        and "using the Python backend instead" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_kernel_te_cte_python_reference_resampling_works(measure):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            **extra,
        )
        estimator.resample_src = lambda n: np.arange(n)
        value = estimator.global_val()
    assert np.isfinite(value)
    assert estimator.backend_used == "python"


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "method,block_len",
    [
        ("permutation_test", None),
        ("bootstrap", None),
        ("block_bootstrap", 4),
    ],
)
def test_native_kernel_te_cte_statistical_test_restores_and_observes(
    require_native, measure, method, block_len
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    kwargs = dict(
        bandwidth=0.8,
        kernel="box",
        base=2,
        seed=8,
        **extra,
    )
    python_est = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_result = python_est.statistical_test(
            n_tests=4, method=method, block_len=block_len
        )
    python_observed = python_est.global_val()

    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            **kwargs,
        )
        native_global = estimator.global_val()
        original_source = estimator.source
        original_dest = estimator.dest
        original_cond = estimator.cond if measure == "cte" else None
        result = estimator.statistical_test(
            n_tests=4, method=method, block_len=block_len
        )
        assert estimator.source is original_source
        assert estimator.dest is original_dest
        if measure == "cte":
            assert estimator.cond is original_cond
        assert estimator.global_val() == pytest.approx(native_global)
        assert estimator.permute_src is False
        assert estimator.resample_src is False
    assert estimator.backend_used == "rust"
    assert result.n_tests == 4
    assert result.method == method
    assert result.test_values.shape == (4,)
    assert np.ptp(result.test_values) > 0
    assert result.observed_value == pytest.approx(python_observed, rel=1e-9, abs=1e-10)
    assert result.p_value == pytest.approx(python_result.p_value)
    assert_allclose(result.test_values, python_result.test_values)

    fresh = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        fresh_result = fresh.statistical_test(
            n_tests=4, method=method, block_len=block_len
        )
    assert fresh_result.observed_value == pytest.approx(
        python_observed, rel=1e-9, abs=1e-10
    )
    assert fresh_result.p_value == pytest.approx(python_result.p_value)
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert fresh.global_val() == pytest.approx(python_observed)
    assert fresh.backend_used == "rust"


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_statistical_test_under_rust_context(
    require_native, measure
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    kwargs = dict(bandwidth=0.8, kernel="box", base=2, seed=8, **extra)
    python_est = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        python_result = python_est.statistical_test(n_tests=4, method="bootstrap")
    estimator = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        result = estimator.statistical_test(n_tests=4, method="bootstrap")
    assert result.p_value == pytest.approx(python_result.p_value)
    assert_allclose(result.test_values, python_result.test_values)
    assert np.ptp(result.test_values) > 0
    assert estimator.backend_used is None
    expected = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        base=2,
        bandwidth=0.8,
        kernel="box",
    )[0]
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        assert estimator.global_val() == pytest.approx(expected)
    assert estimator.backend_used == "rust"


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_statistical_test_preserves_global_only_lazy_loader(
    require_native, native_spy, measure
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        bandwidth=0.8,
        kernel="box",
        base=2,
        local=True,
    )
    global_name = "kernel_te_global" if measure == "te" else "kernel_cte_global"
    local_name = "kernel_te_local" if measure == "te" else "kernel_cte_local"
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            base=2,
            seed=8,
            **extra,
        )
        assert estimator.global_val() == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert estimator.res_local is None
        assert estimator.backend_used == "rust"
        loader = estimator._local.loader
        assert loader is not None
        assert estimator._local.state == "lazy"
        assert native_spy.count(global_name) == 1
        assert native_spy.count(local_name) == 0

        result = estimator.statistical_test(n_tests=3, method="permutation_test")
        assert result.observed_value == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert result.n_tests == 3
        assert np.ptp(result.test_values) > 0
        assert estimator.res_global == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert estimator.res_local is None
        assert estimator.backend_used == "rust"
        assert estimator._local.loader is loader
        assert estimator._local.state == "lazy"
        assert native_spy.count(global_name) == 1
        assert native_spy.count(local_name) == 0

        local_values = estimator.local_vals()
        assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
        assert local_values.shape == (N - 1,)
        assert estimator.backend_used == "rust"
        assert estimator.res_global == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert native_spy.count(global_name) == 1
        assert native_spy.count(local_name) == 1
        assert estimator._local.loader is None
        assert estimator.local_vals() is local_values
        assert native_spy.count(local_name) == 1


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_statistical_test_nested_native_stays_python(
    monkeypatch, require_native, measure
):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            bandwidth=0.8,
            kernel="box",
            base=2,
            seed=8,
            **extra,
        )
        cached_global = estimator.global_val()
        cached_local = np.array(estimator.local_vals(), copy=True)
        assert estimator.backend_used == "rust"

        def fail_native():
            raise AssertionError("native backend used during statistical test")

        monkeypatch.setattr(common, "load_native", fail_native)
        result = estimator.statistical_test(n_tests=3, method="permutation_test")
        effective = estimator.effective_val(method="bootstrap")
        assert estimator.res_global == cached_global
        assert np.array_equal(estimator.res_local, cached_local)
        assert estimator.backend_used == "rust"
    assert 0 <= result.p_value <= 1
    assert np.isfinite(effective)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_kernel_te_cte_effective_value_parity(require_native, measure):
    cond = COND if measure == "cte" else None
    extra = {"cond": cond} if measure == "cte" else {}
    kwargs = dict(bandwidth=0.8, kernel="box", base=2, seed=8, **extra)
    python_est = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        py_effective = python_est.effective_val(method="bootstrap")
    native_est = im.estimator(
        SOURCE,
        DEST,
        measure=measure,
        approach="kernel",
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        native_effective = native_est.effective_val(method="bootstrap")
    assert native_est.backend_used is None
    assert_allclose(native_effective, py_effective, atol=1e-12)


# --- Fake native protocol flow ---------------------------------------------


@pytest.mark.parametrize(
    "measure,cond,global_counter,local_counter",
    [
        ("te", None, "kernel_te_global_calls", "kernel_te_local_calls"),
        ("cte", COND, "kernel_cte_global_calls", "kernel_cte_local_calls"),
    ],
)
def test_fake_native_kernel_te_cte_protocol_flow(
    monkeypatch, measure, cond, global_counter, local_counter
):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        (SOURCE, DEST),
        cond=cond,
        bandwidth=0.8,
        kernel="box",
        base=2,
        local=True,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            SOURCE,
            DEST,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.8,
            kernel="box",
            base=2,
        )
        assert estimator.global_val() == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert estimator.backend_used == "rust"
        local_values = estimator.local_vals()
        assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert getattr(native, global_counter) == 1
    assert getattr(native, local_counter) == 1


@pytest.mark.parametrize(
    "measure,cond,data,history,global_counter,local_counter",
    [
        (
            "te",
            None,
            (MATRIX_SOURCE, MATRIX_DEST),
            {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2},
            "kernel_te_global_calls",
            "kernel_te_local_calls",
        ),
        (
            "cte",
            MATRIX_COND,
            (MATRIX_SOURCE, MATRIX_DEST),
            {
                "src_hist_len": 2,
                "dest_hist_len": 2,
                "cond_hist_len": 2,
                "step_size": 2,
            },
            "kernel_cte_global_calls",
            "kernel_cte_local_calls",
        ),
    ],
    ids=["te-matrix-history", "cte-matrix-history"],
)
def test_fake_native_kernel_te_cte_multivariate_local_first_flow(
    monkeypatch,
    measure,
    cond,
    data,
    history,
    global_counter,
    local_counter,
):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    kwargs = dict(bandwidth=1.0, kernel="box", base=2, **history)
    expected_global, expected_local, _, _ = _python_estimate(
        measure,
        data,
        cond=cond,
        local=True,
        **kwargs,
    )
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            **kwargs,
        )
        local_values = estimator.local_vals()
        assert estimator.res_global == pytest.approx(
            expected_global, rel=1e-9, abs=1e-10
        )
        assert estimator.backend_used == "rust"
        global_value = estimator.global_val()
    assert local_values.shape == (_expected_local_length(N, history, measure),)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert global_value == pytest.approx(expected_global, rel=1e-9, abs=1e-10)
    assert getattr(native, global_counter) == 0
    assert getattr(native, local_counter) == 1
