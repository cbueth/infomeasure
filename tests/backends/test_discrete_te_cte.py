"""Tests for native discrete transfer and conditional transfer entropy adapters."""

from io import UnsupportedOperation
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common, discrete_te_cte as te_adapter
from infomeasure.backends.native import load_native
from infomeasure.estimators.mixins import StatisticalTestingMixin
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)

ESTIMATORS = [
    ("discrete", {}),
    ("miller_madow", {}),
    ("shrink", {}),
    ("grassberger", {}),
    ("zhang", {}),
    ("chao_shen", {}),
    ("bonachela", {}),
    ("chao_wang_jost", {}),
    ("ansb", {}),
    ("bayes", {"alpha": "jeffrey"}),
]

LOCAL_ESTIMATORS = [
    "discrete",
    "miller_madow",
    "shrink",
    "grassberger",
    "zhang",
]


def _data(n=72, seed=123):
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 4, n)
    dest = np.zeros(n, dtype=int)
    for i in range(1, n):
        dest[i] = (source[i - 1] + rng.integers(0, 2) + rng.integers(0, 2)) % 4
    cond = rng.integers(0, 3, n)
    return source, dest, cond


def _compare(measure, approach, kwargs, **settings):
    source, dest, cond = _data()
    extra = {"cond": cond} if measure == "cte" else {}
    python = im.estimator(
        source,
        dest,
        measure=measure,
        approach=approach,
        base=2,
        **kwargs,
        **extra,
        **settings,
    )
    py_global = python.global_val()
    py_local = None
    py_has_local = True
    try:
        py_local = python.local_vals()
    except Exception:
        py_has_local = False

    with im.backend("rust"):
        native = im.estimator(
            source,
            dest,
            measure=measure,
            approach=approach,
            base=2,
            **kwargs,
            **extra,
            **settings,
        )
        rust_global = native.global_val()
        rust_local = None
        rust_has_local = True
        try:
            rust_local = native.local_vals()
        except Exception:
            rust_has_local = False
    assert native.backend_used == "rust"
    assert_allclose(rust_global, py_global, rtol=1e-9, atol=1e-9)
    assert rust_has_local == py_has_local
    if py_has_local:
        assert_allclose(rust_local, py_local, rtol=1e-9, atol=1e-9)


def _warnings_matching(caplog, needles):
    return [
        record.getMessage()
        for record in caplog.records
        if any(needle in record.getMessage() for needle in needles)
    ]


def test_capabilities_include_discrete_te_and_cte(require_native):
    capabilities = load_native().CAPABILITIES
    for kind in ("te", "cte"):
        for suffix in (
            "mle",
            "miller_madow",
            "shrink",
            "grassberger",
            "zhang",
            "chao_shen",
            "bonachela",
            "chao_wang_jost",
            "ansb",
            "bayes",
        ):
            assert f"{kind}.discrete.{suffix}" in capabilities
    assert "te.discrete.nsb" not in capabilities
    assert "cte.discrete.nsb" not in capabilities
    assert not any(
        capability.endswith(".nsb")
        for capability in capabilities
        if capability.startswith(("te.", "cte."))
    )


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("approach,kwargs", ESTIMATORS)
def test_estimator_global_values_match_python(
    measure, approach, kwargs, require_native
):
    _compare(measure, approach, kwargs)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("approach", LOCAL_ESTIMATORS)
def test_histories_step_sizes_and_local_values(measure, approach, require_native):
    _compare(
        measure,
        approach,
        {},
        src_hist_len=2,
        dest_hist_len=1,
        cond_hist_len=2 if measure == "cte" else 1,
        step_size=2,
    )


@pytest.mark.parametrize("prop_time", [-1, 0, 1, 2])
@pytest.mark.parametrize("approach", ["discrete", "miller_madow", "shrink"])
def test_te_prop_time_and_offset(prop_time, approach, require_native):
    source, dest = _data()[:2]
    expected = im.transfer_entropy(
        source, dest, approach=approach, base=2, prop_time=prop_time
    )
    with im.backend("rust"):
        native = im.transfer_entropy(
            source, dest, approach=approach, base=2, prop_time=prop_time
        )
        offset = im.transfer_entropy(
            source, dest, approach=approach, base=2, offset=prop_time
        )
    assert_allclose(native, expected)
    assert_allclose(offset, expected)


@pytest.mark.parametrize("base", [2, "e", 10, 2.5])
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_base_conversion(base, measure, require_native):
    source, dest, cond = _data()
    extra = {"cond": cond} if measure == "cte" else {}
    python = im.estimator(
        source, dest, measure=measure, approach="discrete", base=base, **extra
    )
    py_global, py_local = python.global_val(), python.local_vals()
    with im.backend("rust"):
        native = im.estimator(
            source, dest, measure=measure, approach="discrete", base=base, **extra
        )
        rust_global, rust_local = native.global_val(), native.local_vals()
    assert_allclose(rust_global, py_global)
    assert_allclose(rust_local, py_local)


@pytest.mark.parametrize("base", [0, 1])
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_edge_base_auto_falls_back_to_python(base, measure):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with im.backend("python"):
            py = im.estimator(
                source, dest, measure=measure, approach="discrete", base=base, **extra
            )
            py_value = py.global_val()
        with im.backend("auto"):
            auto = im.estimator(
                source, dest, measure=measure, approach="discrete", base=base, **extra
            )
            auto_value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(auto_value, py_value, equal_nan=True)
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=base, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="logarithmic bases"):
            est.global_val()


@pytest.mark.parametrize(
    "base", [np.int64(2), np.int32(10), np.float64(2.5), np.float32(2.5)]
)
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_numpy_scalar_bases_use_native(base, measure, require_native):
    source, dest, cond = _data()
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=base, **extra
        )
        py_value = py.global_val()
    with im.backend("rust"):
        native = im.estimator(
            source, dest, measure=measure, approach="discrete", base=base, **extra
        )
        rust_value = native.global_val()
    assert native.backend_used == "rust"
    assert_allclose(rust_value, py_value)


@pytest.mark.parametrize(
    "base",
    [
        float("inf"),
        float("nan"),
        np.inf,
        np.nan,
        "bad",
        None,
        2 + 0j,
        True,
        10**400,
    ],
)
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_invalid_bases_fall_back_and_are_rejected_in_rust(base, measure):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with im.backend("python"):
            py = im.estimator(
                source, dest, measure=measure, approach="discrete", base=base, **extra
            )
            try:
                py_outcome = ("value", py.global_val())
            except Exception as exc:
                py_outcome = ("error", type(exc), str(exc))
        with im.backend("auto"):
            auto = im.estimator(
                source, dest, measure=measure, approach="discrete", base=base, **extra
            )
            try:
                auto_outcome = ("value", auto.global_val(), auto.backend_used)
            except Exception as exc:
                auto_outcome = ("error", type(exc), str(exc))
    if py_outcome[0] == "value":
        assert auto_outcome[0] == "value"
        assert auto_outcome[2] == "python"
        assert_allclose(auto_outcome[1], py_outcome[1], equal_nan=True)
    else:
        assert auto_outcome == py_outcome
    with im.backend("rust"):
        strict = im.estimator(
            source, dest, measure=measure, approach="discrete", base=base, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="logarithmic bases"):
            strict.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_negative_base_auto_falls_back_to_python_error(measure):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("auto"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=-2, **extra
        )
        with pytest.raises(ValueError, match="Logarithm base must be positive"):
            est.global_val()
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=-2, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="logarithmic bases"):
            est.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_joint_condition_and_non_integer_labels(measure, require_native):
    source, dest, cond = _data()
    labels = np.array(["a", "b", "c", "d"])
    source = labels[source]
    dest = labels[dest]
    if measure == "cte":
        joint_condition = (cond, cond % 2)
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            cond=joint_condition,
            base=2,
        )
        with im.backend("rust"):
            native = im.estimator(
                source,
                dest,
                measure=measure,
                approach="discrete",
                cond=joint_condition,
                base=2,
            )
            assert_allclose(native.global_val(), py.global_val())
    else:
        py = im.estimator(source, dest, measure=measure, approach="discrete", base=2)
        with im.backend("rust"):
            native = im.estimator(
                source, dest, measure=measure, approach="discrete", base=2
            )
            assert_allclose(native.global_val(), py.global_val())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.5},
        {"alpha": "laplace"},
        {"alpha": "sch-grass"},
        {"alpha": "min-max"},
        {"alpha": 1.0, "K": 7},
    ],
)
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_bayes_parameter_coverage(kwargs, measure, require_native):
    _compare(measure, "bayes", kwargs, src_hist_len=2, dest_hist_len=2, step_size=1)


@pytest.mark.parametrize("alpha", ["bad", "MIN-MAX"])
def test_bayes_invalid_alpha_matches_python_error(alpha, require_native):
    source, dest, _ = _data()
    with im.backend("python"):
        py_est = im.estimator(
            source, dest, measure="te", approach="bayes", alpha=alpha, base=2
        )
        with pytest.raises(ValueError) as py_exc:
            py_est.global_val()
    with im.backend("rust"):
        native_est = im.estimator(
            source, dest, measure="te", approach="bayes", alpha=alpha, base=2
        )
        with pytest.raises(ValueError) as native_exc:
            native_est.global_val()
    assert str(native_exc.value) == str(py_exc.value)


def test_step_size_warning_text_and_invalid_window_errors(caplog, require_native):
    source, dest, cond = _data()
    with im.backend("rust"):
        im.transfer_entropy(source, dest, approach="discrete", step_size=2, base=2)
        assert (
            "If both ``src_hist_len`` and ``dest_hist_len`` are 1, "
            "having ``step_size`` > 1 does not impact the TE calculation."
        ) in caplog.text
        caplog.clear()
        im.transfer_entropy(
            source, dest, cond=cond, approach="discrete", step_size=2, base=2
        )
        assert (
            "If all ``src_hist_len``, ``dest_hist_len``, and ``cond_hist_len`` "
            "are 1, having ``step_size`` > 1 does not impact the TE calculation."
        ) in caplog.text

    with im.backend("rust"):
        with pytest.raises(
            ValueError,
            match="src_hist_len, dest_hist_len, and step_size must be positive integers.",
        ):
            im.transfer_entropy(
                source, dest, approach="discrete", src_hist_len=0, base=2
            )
        with pytest.raises(
            ValueError,
            match="src_hist_len, dest_hist_len, cond_hist_len, and step_size "
            "must be positive integers.",
        ):
            im.transfer_entropy(
                source,
                dest,
                cond=cond,
                approach="discrete",
                cond_hist_len=2.5,
                base=2,
            )
        with pytest.raises(
            ValueError,
            match="The history demanded by the source and destination data "
            "is greater than the length of the data and results in empty arrays.",
        ):
            im.transfer_entropy(
                source, dest, approach="discrete", src_hist_len=1000, base=2
            )


@pytest.mark.parametrize(
    "measure,field",
    [
        (measure, field)
        for measure in ("te", "cte")
        for field in ("source", "destination")
    ]
    + [("cte", "condition")],
)
def test_nan_labels_warn_and_fall_back_to_python(measure, field, caplog):
    source, dest, cond = _data(n=32)
    source = source.astype(float)
    dest = dest.astype(float)
    cond = cond.astype(float)
    arrays = {"source": source, "destination": dest, "condition": cond}
    arrays[field][5] = np.nan
    extra = {"cond": cond} if measure == "cte" else {}
    caplog.clear()
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        auto_value = auto.global_val()
    assert auto.backend_used == "python"
    messages = _warnings_matching(caplog, ["NaN labels"])
    assert messages
    message = messages[-1]
    assert "NaN labels" in message
    assert field in message
    assert "unsupported natively" in message
    assert "Python fallback" in message
    assert "Remove or encode NaN labels" in message
    assert "Rust backend" in message

    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        py_value = py.global_val()
    assert_allclose(auto_value, py_value, equal_nan=True)

    caplog.clear()
    with im.backend("rust"):
        strict = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="NaN labels"):
            strict.global_val()
    explicit_messages = _warnings_matching(caplog, ["NaN labels"])
    assert explicit_messages
    assert "explicit Rust backend" in explicit_messages[-1]
    assert "Python fallback" not in explicit_messages[-1]


@pytest.mark.parametrize(
    "measure,field",
    [
        ("te", "src_hist_len"),
        ("te", "dest_hist_len"),
        ("te", "step_size"),
        ("cte", "src_hist_len"),
        ("cte", "dest_hist_len"),
        ("cte", "cond_hist_len"),
        ("cte", "step_size"),
    ],
)
def test_huge_history_or_step_falls_back_without_overflow(measure, field):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    settings = {field: 2**100}
    with im.backend("auto"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **extra,
            **settings,
        )
        with pytest.raises(ValueError, match="history demanded"):
            est.global_val()
    with im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            **extra,
            **settings,
        )
        with pytest.raises(UnsupportedBackendOperationError, match="64-bit"):
            est.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("backend_name", ["python", "auto", "rust"])
def test_empty_data_raises_history_error(measure, backend_name):
    empty = np.array([], dtype=int)
    extra = {"cond": empty} if measure == "cte" else {}
    with im.backend(backend_name):
        est = im.estimator(
            empty, empty, measure=measure, approach="discrete", base=2, **extra
        )
        with pytest.raises(ValueError, match="history demanded"):
            est.global_val()


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("field", ["source", "destination"])
def test_two_dimensional_data_falls_back_and_is_rejected_in_rust(measure, field):
    rng = np.random.default_rng(9)
    source = rng.integers(0, 3, 32)
    dest = rng.integers(0, 3, 32)
    cond = rng.integers(0, 2, 32)
    if field == "source":
        source = rng.integers(0, 3, (32, 2))
    else:
        dest = rng.integers(0, 3, (32, 2))
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        py_value = py.global_val()
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        auto_value = auto.global_val()
    assert auto.backend_used == "python"
    assert_allclose(auto_value, py_value)
    with im.backend("rust"):
        strict = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="one-dimensional"):
            strict.global_val()


@pytest.mark.parametrize("backend_name", ["auto", "rust"])
def test_cte_list_condition_is_reduced_by_adapter(backend_name, require_native):
    source, dest, cond = _data(n=40)
    condition_list = [[int(value), int(value % 2)] for value in cond]
    with im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure="cte",
            approach="discrete",
            cond=condition_list,
            base=2,
        )
        py_value = py.global_val()
    with im.backend(backend_name):
        native = im.estimator(
            source,
            dest,
            measure="cte",
            approach="discrete",
            cond=condition_list,
            base=2,
        )
        rust_value = native.global_val()
    assert native.backend_used == "rust"
    assert_allclose(rust_value, py_value)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize(
    "threshold,expected_warnings", [(0.1, 4), (10.0, 4), (1000.0, 0)]
)
def test_ansb_warnings_match_python_and_core_stderr_is_suppressed(
    measure, threshold, expected_warnings, caplog, capfd, require_native
):
    source = np.ones(30, dtype=int)
    dest = np.ones(30, dtype=int)
    cond = np.ones(30, dtype=int)
    extra = {"cond": cond} if measure == "cte" else {}
    caplog.clear()
    capfd.readouterr()
    with im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach="ansb",
            base=2,
            undersampled=threshold,
            **extra,
        )
        py_value = py.global_val()
        py_messages = _warnings_matching(caplog, ["undersampled", "coincidences"])

    caplog.clear()
    capfd.readouterr()
    with im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="ansb",
            base=2,
            undersampled=threshold,
            **extra,
        )
        rust_value = est.global_val()
        rust_messages = _warnings_matching(caplog, ["undersampled", "coincidences"])
        captured = capfd.readouterr()
    assert est.backend_used == "rust"
    assert_allclose(rust_value, py_value, equal_nan=True)
    assert rust_messages == py_messages
    assert len(rust_messages) == expected_warnings
    assert "Warning: Data is not sufficiently undersampled" not in captured.err


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_ansb_no_coincidences_matches_python_without_core_stderr(
    measure, caplog, capfd, require_native
):
    source = np.arange(8)
    dest = np.arange(8)
    cond = np.arange(8)
    extra = {"cond": cond} if measure == "cte" else {}
    caplog.clear()
    capfd.readouterr()
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="ansb", base=2, **extra
        )
        py_value = py.global_val()
        py_messages = _warnings_matching(caplog, ["undersampled", "coincidences"])

    caplog.clear()
    capfd.readouterr()
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="ansb", base=2, **extra
        )
        rust_value = est.global_val()
        rust_messages = _warnings_matching(caplog, ["undersampled", "coincidences"])
        captured = capfd.readouterr()
    assert est.backend_used == "rust"
    assert np.isnan(py_value)
    assert np.isnan(rust_value)
    assert rust_messages == py_messages
    assert (
        rust_messages.count("No coincidences in data - ANSB estimator is undefined")
        == 4
    )
    assert "Warning: No coincidences in data" not in captured.err


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_chao_wang_jost_warnings_match_python_per_space(
    measure, caplog, require_native
):
    constant = (np.ones(24, dtype=int), np.ones(24, dtype=int), np.ones(24, dtype=int))
    random_data = _data(n=30)
    for source, dest, cond in (constant, random_data):
        extra = {"cond": cond} if measure == "cte" else {}
        caplog.clear()
        with im.backend("python"):
            py = im.estimator(
                source,
                dest,
                measure=measure,
                approach="chao_wang_jost",
                base=2,
                **extra,
            )
            py_value = py.global_val()
            py_messages = _warnings_matching(caplog, ["singletons and doubletons"])

        caplog.clear()
        with im.backend("rust"):
            est = im.estimator(
                source,
                dest,
                measure=measure,
                approach="chao_wang_jost",
                base=2,
                **extra,
            )
            rust_value = est.global_val()
            rust_messages = _warnings_matching(caplog, ["singletons and doubletons"])
        assert est.backend_used == "rust"
        assert_allclose(rust_value, py_value)
        assert rust_messages == py_messages


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_chao_wang_jost_constant_data_warns_for_all_four_spaces(
    measure, caplog, require_native
):
    source = np.ones(24, dtype=int)
    dest = np.ones(24, dtype=int)
    cond = np.ones(24, dtype=int)
    extra = {"cond": cond} if measure == "cte" else {}
    caplog.clear()
    with im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **extra,
        )
        est.global_val()
    messages = _warnings_matching(caplog, ["singletons and doubletons"])
    assert est.backend_used == "rust"
    assert len(messages) == 4
    assert all(
        "There are no singletons and doubletons in the data, "
        "the corrections becomes negible." == message
        for message in messages
    )


def test_resampling_orchestration_stays_python():
    source, dest, cond = _data()
    with im.backend("auto"):
        auto = im.estimator(source, dest, measure="te", approach="discrete", base=2)
        auto.permute_src = np.random.default_rng(7)
        auto_value = auto.global_val()
    assert auto.backend_used == "python"

    with im.backend("python"):
        py = im.estimator(source, dest, measure="te", approach="discrete", base=2)
        py.permute_src = np.random.default_rng(7)
        py_value = py.global_val()
    assert_allclose(auto_value, py_value)

    with im.backend("auto"):
        auto_r = im.estimator(
            source, dest, measure="cte", approach="discrete", cond=cond, base=2
        )
        auto_r.resample_src = np.random.default_rng(7)
        auto_r_value = auto_r.global_val()
    assert auto_r.backend_used == "python"
    with im.backend("python"):
        py_r = im.estimator(
            source, dest, measure="cte", approach="discrete", cond=cond, base=2
        )
        py_r.resample_src = np.random.default_rng(7)
        py_r_value = py_r.global_val()
    assert_allclose(auto_r_value, py_r_value)

    with im.backend("rust"):
        strict = im.estimator(source, dest, measure="te", approach="discrete", base=2)
        strict.permute_src = True
        with pytest.raises(UnsupportedBackendOperationError):
            strict.global_val()


@pytest.mark.parametrize("approach", ["discrete", "shrink"])
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_statistical_test_and_effective_value_match_python(approach, measure):
    source, dest, cond = _data(n=56)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach=approach,
            base=2,
            seed=8,
            **extra,
        )
        py_result = py.statistical_test(method="permutation_test", n_tests=5)
        py_effective = py.effective_val(method="bootstrap")

    with im.backend("rust"):
        native = im.estimator(
            source,
            dest,
            measure=measure,
            approach=approach,
            base=2,
            seed=8,
            **extra,
        )
        result = native.statistical_test(method="permutation_test", n_tests=5)
        effective = native.effective_val(method="bootstrap")
    assert native.backend_used is None
    assert_allclose(result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(result.test_values, py_result.test_values, atol=1e-12)
    assert_allclose(result.p_value, py_result.p_value)
    assert_allclose(effective, py_effective, atol=1e-12)


@pytest.mark.parametrize("backend_name", ["auto", "rust"])
@pytest.mark.parametrize("approach", ["discrete", "shrink"])
@pytest.mark.parametrize("measure", ["te", "cte"])
def test_statistical_test_preserves_precomputed_rust_cache(
    backend_name, approach, measure, require_native
):
    source, dest, cond = _data(n=56)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach=approach,
            base=2,
            seed=8,
            **extra,
        )
        py_result = py.statistical_test(method="permutation_test", n_tests=5)
        py_effective = py.effective_val(method="bootstrap")

    with im.backend(backend_name):
        native = im.estimator(
            source,
            dest,
            measure=measure,
            approach=approach,
            base=2,
            seed=8,
            **extra,
        )
        cached_global = native.global_val()
        cached_local = np.array(native.local_vals(), copy=True)
        assert native.backend_used == "rust"
        result = native.statistical_test(method="permutation_test", n_tests=5)
        assert native.res_global == cached_global
        assert np.array_equal(native.res_local, cached_local)
        assert native.backend_used == "rust"
        effective = native.effective_val(method="bootstrap")
        assert native.res_global == cached_global
        assert np.array_equal(native.res_local, cached_local)
        assert native.backend_used == "rust"

    assert_allclose(result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(result.test_values, py_result.test_values, atol=1e-12)
    assert_allclose(result.p_value, py_result.p_value)
    assert_allclose(effective, py_effective, atol=1e-12)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_statistical_test_works_under_explicit_rust(measure, require_native):
    source, dest, cond = _data(n=40)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            seed=8,
            **extra,
        )
        py_result = py.statistical_test(method="permutation_test", n_tests=5)
        py_effective = py.effective_val(method="bootstrap")
    with im.backend("rust"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="discrete",
            base=2,
            seed=8,
            **extra,
        )
        result = est.statistical_test(method="permutation_test", n_tests=5)
        effective = est.effective_val(method="bootstrap")
        assert est.backend_used is None
        assert est.res_global is None
        # The user's next ordinary calculation still uses the native backend.
        native_value = est.global_val()
        assert est.backend_used == "rust"
    assert 0 <= result.p_value <= 1
    assert_allclose(result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(result.p_value, py_result.p_value)
    assert_allclose(effective, py_effective, atol=1e-12)
    assert_allclose(native_value, py_result.observed_value, rtol=1e-9, atol=1e-9)


def test_statistical_test_nested_estimators_stay_python(monkeypatch, require_native):
    source, dest, cond = _data(n=40)
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure="te", approach="shrink", base=2, seed=8
        )
        cached_global = est.global_val()
        cached_local = np.array(est.local_vals(), copy=True)
        assert est.backend_used == "rust"

        def fail_native():
            raise AssertionError("native backend used during statistical test")

        monkeypatch.setattr(common, "load_native", fail_native)
        result = est.statistical_test(method="permutation_test", n_tests=5)
        effective = est.effective_val(method="bootstrap")
        assert est.res_global == cached_global
        assert np.array_equal(est.res_local, cached_local)
        assert est.backend_used == "rust"
    assert 0 <= result.p_value <= 1
    assert np.isfinite(effective)

    source, dest, cond = _data(n=40)
    with im.backend("python"):
        py_mi = im.estimator(
            source, dest, measure="mi", approach="shrink", base=2, seed=8
        )
        py_result = py_mi.statistical_test(method="permutation_test", n_tests=5)
    with im.backend("rust"):
        mi = im.estimator(source, dest, measure="mi", approach="shrink", base=2, seed=8)
        mi_result = mi.statistical_test(method="permutation_test", n_tests=5)
        assert mi.backend_used is None
    assert_allclose(mi_result.observed_value, py_result.observed_value, atol=1e-12)
    assert_allclose(mi_result.test_values, py_result.test_values, atol=1e-12)
    assert_allclose(mi_result.p_value, py_result.p_value)


@pytest.mark.parametrize("backend_name", ["python", "rust"])
@pytest.mark.parametrize("method", ["permutation_test", "bootstrap"])
@pytest.mark.parametrize(
    "measure",
    ["mutual_information", "conditional_mutual_information", "transfer_entropy"],
)
def test_cached_python_stochastic_statistical_test_reuses_cache(
    backend_name, method, measure, monkeypatch
):
    source, dest, cond = _data(n=32)
    extra = {"cond": cond} if "conditional" in measure else {}
    with im.backend("python"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="metric",
            noise_level=0.1,
            seed=11,
            base=2,
            **extra,
        )
        cached_global = est.global_val()
        assert est.backend_used == "python"
        assert est.res_local is not None
        cached_local = np.array(est.res_local, copy=True)

    calls = 0
    original_calculate = est._calculate

    def counted_calculate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_calculate(*args, **kwargs)

    monkeypatch.setattr(est, "_calculate", counted_calculate)
    with im.backend(backend_name):
        result = est.statistical_test(method=method, n_tests=3)
    assert calls == 3
    assert result.observed_value == cached_global
    assert est.res_global == cached_global
    assert np.array_equal(est.res_local, cached_local)
    assert est.backend_used == "python"

    calls = 0
    if measure == "transfer_entropy":
        with im.backend(backend_name):
            effective = est.effective_val(method="bootstrap")
        assert calls == 1
        assert np.isfinite(effective)
        assert est.res_global == cached_global
        assert np.array_equal(est.res_local, cached_local)
        assert est.backend_used == "python"


def test_cached_ksg_te_effective_val_uses_cached_observed(monkeypatch):
    source, dest, _ = _data(n=32)
    with im.backend("python"):
        est = im.estimator(
            source,
            dest,
            measure="transfer_entropy",
            approach="metric",
            noise_level=0.2,
            seed=5,
            base=2,
        )
        cached_global = est.global_val()
        cached_local = np.array(est.res_local, copy=True)
    rng_state = est.rng.bit_generator.state

    def fake_statistical_test(n_tests=1, method=None):
        return "permutation_test", 1, np.array([0.0])

    monkeypatch.setattr(est, "_statistical_test", fake_statistical_test)
    with im.backend("rust"):
        effective = est.effective_val(method="permutation_test")
    assert effective == cached_global
    assert est.rng.bit_generator.state == rng_state
    assert est.res_global == cached_global
    assert np.array_equal(est.res_local, cached_local)
    assert est.backend_used == "python"


@pytest.mark.parametrize("cached_kind", ["python_stochastic", "rust_discrete"])
def test_failed_statistical_test_preserves_cache(cached_kind, request):
    if cached_kind == "rust_discrete":
        request.getfixturevalue("require_native")
    source, dest, _ = _data(n=32)
    if cached_kind == "python_stochastic":
        with im.backend("python"):
            est = im.estimator(
                source,
                dest,
                measure="transfer_entropy",
                approach="metric",
                noise_level=0.2,
                seed=5,
                base=2,
            )
            cached_global = est.global_val()
            cached_local = np.array(est.res_local, copy=True)
            cached_backend = est.backend_used
    else:
        with im.backend("rust"):
            est = im.estimator(
                source, dest, measure="transfer_entropy", approach="discrete", base=2
            )
            cached_global = est.global_val()
            cached_local = np.array(est.res_local, copy=True)
            cached_backend = est.backend_used
    rng_state = est.rng.bit_generator.state
    with im.backend("rust"):
        with pytest.raises(ValueError, match="Not enough test values"):
            est.statistical_test(method="permutation_test", n_tests=1)
    assert est.rng.bit_generator.state == rng_state
    assert est.res_global == cached_global
    assert np.array_equal(est.res_local, cached_local)
    assert est.backend_used == cached_backend


def test_failed_observed_calculation_preserves_cache(monkeypatch, require_native):
    source, dest, _ = _data(n=32)
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure="transfer_entropy", approach="discrete", base=2
        )
        cached_global = est.global_val()
        cached_local = np.array(est.res_local, copy=True)
        cached_backend = est.backend_used

    def fake_statistical_test(n_tests=None, method=None, min_tests=1):
        return "permutation_test", 2, np.array([0.0, 1.0])

    def fail_calculate():
        raise RuntimeError("observed calculation failed")

    monkeypatch.setattr(est, "_statistical_test", fake_statistical_test)
    monkeypatch.setattr(est, "_calculate", fail_calculate)
    with im.backend("rust"):
        with pytest.raises(RuntimeError, match="observed calculation failed"):
            est.statistical_test(method="permutation_test", n_tests=2)
    assert est.res_global == cached_global
    assert np.array_equal(est.res_local, cached_local)
    assert est.backend_used == cached_backend


@pytest.mark.parametrize("backend_name", ["python", "rust"])
def test_fresh_stochastic_statistical_test_leaves_cache_unset(backend_name):
    source, dest, _ = _data(n=32)
    with im.backend(backend_name):
        est = im.estimator(
            source,
            dest,
            measure="transfer_entropy",
            approach="metric",
            noise_level=0.5,
            seed=5,
            base=2,
        )
        first = est.statistical_test(method="permutation_test", n_tests=2)
        assert est.res_global is None
        assert est.res_local is None
        assert est.backend_used is None
        state_after_first = est.rng.bit_generator.state
        second = est.statistical_test(method="permutation_test", n_tests=2)
        assert est.res_global is None
        assert est.res_local is None
        assert est.backend_used is None
        assert est.rng.bit_generator.state != state_after_first
    assert first.observed_value != second.observed_value


@pytest.mark.parametrize(
    "call_kwargs,expected_n_tests,expected_method",
    [
        ({}, 2, "bootstrap"),
        ({"n_tests": 3}, 3, "bootstrap"),
        ({"method": "permutation_test"}, 2, "permutation_test"),
        ({"n_tests": 3, "method": "permutation_test"}, 3, "permutation_test"),
    ],
)
def test_statistical_test_defaults_from_config(
    call_kwargs, expected_n_tests, expected_method
):
    source, dest, _ = _data(n=32)
    im.Config.set("statistical_test_n_tests", 2)
    im.Config.set("statistical_test_method", "bootstrap")
    with im.backend("python"):
        est = im.estimator(
            source, dest, measure="transfer_entropy", approach="discrete", base=2
        )
        result = est.statistical_test(**call_kwargs)
    assert result.n_tests == expected_n_tests
    assert result.method == expected_method
    assert 0 <= result.p_value <= 1


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("n_tests", [0, -2, 1.5, False, True, np.int64(0)])
def test_statistical_test_invalid_n_tests_rejected(measure, n_tests):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        with pytest.raises(ValueError, match="Number of tests must be a positive"):
            est.statistical_test(method="permutation_test", n_tests=n_tests)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_statistical_test_transfer_entropy_dispatch(measure):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        result = est.statistical_test(method="permutation_test", n_tests=2)
    assert 0 <= result.p_value <= 1
    assert len(result.test_values) == 2


@pytest.mark.parametrize(
    "measure", ["mutual_information", "conditional_mutual_information"]
)
def test_statistical_test_mutual_information_dispatch(measure):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if "conditional" in measure else {}
    with im.backend("python"):
        est = im.estimator(
            source,
            dest,
            measure=measure,
            approach="metric",
            noise_level=0.0,
            seed=3,
            base=2,
            **extra,
        )
        result = est.statistical_test(method="permutation_test", n_tests=2)
    assert 0 <= result.p_value <= 1
    assert len(result.test_values) == 2


def test_statistical_testing_mixin_rejects_unsupported_class():
    class UnsupportedEstimator(StatisticalTestingMixin):
        pass

    with pytest.raises(
        NotImplementedError,
        match="Statistical test is not implemented for the estimator",
    ):
        UnsupportedEstimator()


def test_statistical_test_rejects_unsupported_estimator_dispatch():
    class UnsupportedEstimator(StatisticalTestingMixin):
        def __init__(self):
            # Skip the constructor guard to exercise the dispatch-time guard.
            pass

    est = UnsupportedEstimator()
    with pytest.raises(
        NotImplementedError,
        match="Statistical test is not implemented for this estimator",
    ):
        est.statistical_test(method="permutation_test", n_tests=2)


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("n_tests", [0, -2, 1.5, False])
def test_statistical_test_invalid_n_tests(measure, n_tests, require_native):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        cached_global = est.global_val()
        cached_local = np.array(est.res_local, copy=True)
        with pytest.raises(ValueError, match="Number of tests must be a positive"):
            est.statistical_test(method="permutation_test", n_tests=n_tests)
        assert est.res_global == cached_global
        assert np.array_equal(est.res_local, cached_local)
        assert est.backend_used == "rust"


@pytest.mark.parametrize("measure", ["te", "mi"])
def test_statistical_test_invalid_method_rejected(measure):
    source, dest, _ = _data(n=24)
    with im.backend("python"):
        est = im.estimator(source, dest, measure=measure, approach="discrete", base=2)
        with pytest.raises(ValueError, match="Invalid statistical test method"):
            est.statistical_test(method="invalid_method", n_tests=2)


def test_statistical_test_mutual_information_three_variables_rejected():
    source, dest, _ = _data(n=24)
    with im.backend("python"):
        est = im.estimator(
            source,
            dest,
            source,
            measure="mutual_information",
            approach="discrete",
            base=2,
        )
        with pytest.raises(
            UnsupportedOperation, match="only supported for two variables"
        ):
            est.statistical_test(method="permutation_test", n_tests=2)


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_missing_native_extension_falls_back_and_errors(measure, monkeypatch):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        expected = py.global_val()
    monkeypatch.setattr(common, "load_native", lambda: None)
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        with pytest.raises(BackendUnavailableError, match="not installed"):
            est.global_val()


@pytest.mark.parametrize(
    "observed_value,test_values,match",
    [
        ("bad", [0.1, 0.2], "Observed value must be numeric"),
        (0.5, 1.0, "Test values must be array-like"),
        (0.5, [1.0], "Not enough test values for statistical test"),
    ],
)
def test_statistical_test_result_validation(observed_value, test_values, match):
    with pytest.raises(ValueError, match=match):
        StatisticalTestingMixin._statistical_test_result(
            observed_value,
            test_values,
            n_tests=2,
            method="permutation_test",
        )


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_missing_native_capability_falls_back_and_is_rejected(
    measure, monkeypatch, require_native
):
    source, dest, cond = _data(n=24)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        expected = py.global_val()
    monkeypatch.setattr(common, "native_capabilities", lambda native: frozenset())
    with im.backend("auto"):
        auto = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="discrete", base=2, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="does not provide"):
            est.global_val()


def test_contains_nan_fallback_guard_returns_false():
    class RaisingNotEqual:
        def __ne__(self, other):
            raise TypeError("comparison is not supported")

    class NoRavel:
        pass

    for values in (NoRavel(), np.array([RaisingNotEqual()], dtype=object)):
        assert te_adapter._contains_nan(values) is False


@pytest.mark.parametrize("backend_name", ["auto", "rust"])
def test_cte_condition_factorization_none_fallback(backend_name, monkeypatch):
    source, dest, cond = _data(n=24)
    with im.backend("python"):
        py = im.estimator(
            source, dest, measure="cte", approach="discrete", cond=cond, base=2
        )
        expected = py.global_val()
    est = im.estimator(
        source, dest, measure="cte", approach="discrete", cond=cond, base=2
    )
    condition = est.cond
    original_factorize = te_adapter.factorize_discrete

    def condition_factorize(values, selected_backend):
        if values is condition:
            return original_factorize(np.array([], dtype=int), selected_backend)
        return original_factorize(values, selected_backend)

    monkeypatch.setattr(te_adapter, "factorize_discrete", condition_factorize)
    with im.backend(backend_name):
        if backend_name == "auto":
            value = est.global_val()
            assert est.backend_used == "python"
            assert_allclose(value, expected)
        else:
            with pytest.raises(
                UnsupportedBackendOperationError, match="one-dimensional array"
            ):
                est.global_val()


def test_nsb_remains_on_python():
    source, dest, cond = _data(n=16)
    with im.backend("auto"):
        te = im.estimator(source, dest, measure="te", approach="nsb", base=2)
        te.global_val()
        cte = im.estimator(
            source, dest, measure="cte", approach="nsb", cond=cond, base=2
        )
        cte.global_val()
    assert te.backend_used == "python"
    assert cte.backend_used == "python"


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_nsb_explicit_rust_is_rejected(measure):
    source, dest, cond = _data(n=12)
    extra = {"cond": cond} if measure == "cte" else {}
    with im.backend("rust"):
        est = im.estimator(
            source, dest, measure=measure, approach="nsb", base=2, **extra
        )
        with pytest.raises(UnsupportedBackendOperationError, match="does not support"):
            est.global_val()
