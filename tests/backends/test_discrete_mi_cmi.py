"""Integration tests for native discrete MI and CMI operations."""

import logging
from io import UnsupportedOperation
from math import isnan
from types import SimpleNamespace

import pytest
from numpy import array, errstate, float64, nan, ndarray
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import discrete_mi_cmi
from infomeasure.utils.exceptions import UnsupportedBackendOperationError

MI_X = [1, 1, 2, 2, 1, 1, 2, 2]
MI_Y = [1, 2, 1, 2, 1, 2, 1, 2]
MI_Z = [0, 0, 1, 1, 0, 0, 1, 1]

MI_APPROACHES = [
    ("discrete", {}),
    ("miller_madow", {}),
    ("shrink", {}),
    ("grassberger", {}),
    ("zhang", {}),
    ("bonachela", {}),
    ("chao_shen", {}),
    ("chao_wang_jost", {}),
    ("ansb", {}),
    ("bayes", {"alpha": "jeffrey"}),
]

LOCAL_APPROACHES = {"discrete", "miller_madow", "shrink", "grassberger", "zhang"}
ANSB_MESSAGES = (
    "Data is not sufficiently undersampled",
    "No coincidences in data - ANSB estimator is undefined",
)
CORE_WARNING_PREFIXES = (
    "Warning: Data is not sufficiently undersampled",
    "Warning: No coincidences in data - ANSB estimator is undefined",
)

CAPABILITY_NAME = {"discrete": "mle"}


class _ComparableObjectLabel:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _ComparableObjectLabel) and self.value == other.value

    def __hash__(self):
        return hash(self.value)

    def __lt__(self, other):
        if isinstance(other, _ComparableObjectLabel):
            return self.value < other.value
        return NotImplemented


class _RaisingNeLabel(_ComparableObjectLabel):
    def __ne__(self, other):
        raise TypeError("object label comparison failure")


class _ArrayNeLabel(_ComparableObjectLabel):
    def __ne__(self, other):
        return array([False, True])


def assert_close(actual, expected):
    assert_allclose(actual, expected, atol=1e-12)


def _warning_messages(caplog):
    return [record.message for record in caplog.records]


def test_capabilities_registered(require_native):
    expected = {
        f"mi.discrete.{CAPABILITY_NAME.get(name, name)}" for name, _ in MI_APPROACHES
    }
    expected |= {
        f"cmi.discrete.{CAPABILITY_NAME.get(name, name)}" for name, _ in MI_APPROACHES
    }
    assert expected <= set(require_native.CAPABILITIES)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
@pytest.mark.parametrize("base", [2, "e", 10, 2.5])
def test_mi_operations_match_python(require_native, approach, kwargs, base):
    python = im.estimator(
        MI_X, MI_Y, measure="mi", approach=approach, base=base, **kwargs
    )
    p_global = python.global_val()
    has_local = approach in LOCAL_APPROACHES
    p_local = python.local_vals() if has_local else None

    with im.backend("rust"):
        rust = im.estimator(
            MI_X, MI_Y, measure="mi", approach=approach, base=base, **kwargs
        )
        r_global = rust.global_val()
        assert rust.backend_used == "rust"
        if has_local:
            r_local = rust.local_vals()
            assert isinstance(r_local, ndarray)
            assert r_local.dtype == float64
            assert r_local.shape == (len(MI_X),)
        else:
            with pytest.raises(UnsupportedOperation):
                rust.local_vals()

    assert_close(r_global, p_global)
    if has_local:
        assert_close(r_local, p_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
@pytest.mark.parametrize("base", [2, "e", 10])
def test_cmi_operations_match_python(require_native, approach, kwargs, base):
    python = im.estimator(
        MI_X,
        MI_Y,
        measure="cmi",
        approach=approach,
        cond=MI_Z,
        base=base,
        **kwargs,
    )
    p_global = python.global_val()
    has_local = approach in LOCAL_APPROACHES
    p_local = python.local_vals() if has_local else None

    with im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure="cmi",
            approach=approach,
            cond=MI_Z,
            base=base,
            **kwargs,
        )
        r_global = rust.global_val()
        assert rust.backend_used == "rust"
        if has_local:
            r_local = rust.local_vals()
            assert r_local.dtype == float64
            assert r_local.shape == (len(MI_X),)
        else:
            with pytest.raises(UnsupportedOperation):
                rust.local_vals()

    assert_close(r_global, p_global)
    if has_local:
        assert_close(r_local, p_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_mi_multi_variable(require_native, approach, kwargs):
    data = (MI_X, MI_Y, MI_Z, [3, 4, 3, 4, 3, 4, 3, 4])
    python = im.estimator(*data, measure="mi", approach=approach, base=2, **kwargs)
    p_global = python.global_val()
    has_local = approach in LOCAL_APPROACHES
    p_local = python.local_vals() if has_local else None

    with im.backend("rust"):
        rust = im.estimator(*data, measure="mi", approach=approach, base=2, **kwargs)
        r_global = rust.global_val()
        assert rust.backend_used == "rust"
        r_local = rust.local_vals() if has_local else None

    assert_close(r_global, p_global)
    if has_local:
        assert_close(r_local, p_local)


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
def test_cmi_multi_variable_falls_back(require_native, approach, kwargs):
    data = (MI_X, MI_Y, [3, 4, 3, 4, 3, 4, 3, 4])
    python = im.estimator(
        *data, measure="cmi", approach=approach, cond=MI_Z, base=2, **kwargs
    )
    p_global = python.global_val()

    with im.backend("auto"):
        auto = im.estimator(
            *data,
            measure="cmi",
            approach=approach,
            cond=MI_Z,
            base=2,
            **kwargs,
        )
        assert_close(auto.global_val(), p_global)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            *data,
            measure="cmi",
            approach=approach,
            cond=MI_Z,
            base=2,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("approach,kwargs", MI_APPROACHES)
@pytest.mark.parametrize("offset", [1, 2, -1, 3])
def test_mi_offset(require_native, approach, kwargs, offset):
    python = im.estimator(
        MI_X,
        MI_Y,
        measure="mi",
        approach=approach,
        base=2,
        offset=offset,
        **kwargs,
    )
    p_global = python.global_val()
    has_local = approach in LOCAL_APPROACHES
    p_local = python.local_vals() if has_local else None

    with im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure="mi",
            approach=approach,
            base=2,
            offset=offset,
            **kwargs,
        )
        r_global = rust.global_val()
        assert rust.backend_used == "rust"
        r_local = rust.local_vals() if has_local else None

    assert_close(r_global, p_global)
    if has_local:
        assert_close(r_local, p_local)


def _base_outcome(measure, base, backend):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with errstate(all="ignore"):
        try:
            with im.backend(backend):
                estimator = im.estimator(
                    MI_X,
                    MI_Y,
                    measure=measure,
                    approach="discrete",
                    base=base,
                    **kwargs,
                )
                value = estimator.global_val()
        except Exception as exc:
            return ("error", type(exc), str(exc), None)
        return ("value", type(value), value, estimator.backend_used)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "base",
    [
        0,
        0.0,
        1,
        1.0,
        -2,
        -1.5,
        float("inf"),
        float("nan"),
        True,
        False,
        "bits",
        None,
        1 + 2j,
    ],
)
def test_unsupported_base_falls_back(require_native, measure, base):
    baseline = _base_outcome(measure, base, "python")
    auto = _base_outcome(measure, base, "auto")
    assert auto[0] == baseline[0]
    if baseline[0] == "error":
        assert auto[1] is baseline[1]
        assert auto[2] == baseline[2]
    else:
        assert auto[3] == "python"
        if isinstance(baseline[2], (int, float)) and isnan(baseline[2]):
            assert isnan(auto[2])
        else:
            assert_close(auto[2], baseline[2])

    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="discrete",
            base=base,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("approach", ["discrete", "miller_madow"])
def test_labels_and_non_contiguous_arrays(require_native, approach):
    labels = array(["a", "x", "b", "x", "c", "x", "a", "x", "b", "x", "a", "x"])[::2]
    values = array([1.5, 2.5, 1.5, 2.5, 1.5, 2.5])
    python = im.estimator(labels, values, measure="mi", approach=approach, base=2)
    p_global, p_local = python.global_val(), python.local_vals()

    with im.backend("rust"):
        rust = im.estimator(labels, values, measure="mi", approach=approach, base=2)
        r_global, r_local = rust.global_val(), rust.local_vals()
    assert rust.backend_used == "rust"
    assert_close(r_global, p_global)
    assert_close(r_local, p_local)


@pytest.mark.parametrize(
    "label_type,error_type",
    [
        (_RaisingNeLabel, TypeError),
        (_ArrayNeLabel, ValueError),
    ],
)
def test_object_labels_with_comparison_errors_preserve_python_error(
    require_native, label_type, error_type
):
    data_x = array(
        [label_type(1), label_type(2)] * 3,
        dtype=object,
    )
    data_y = array([1, 2] * 3)
    with pytest.raises(error_type) as python_error:
        im.estimator(
            data_x, data_y, measure="mi", approach="discrete", base=2
        ).global_val()
    with im.backend("auto"), pytest.raises(error_type) as auto_error:
        im.estimator(
            data_x, data_y, measure="mi", approach="discrete", base=2
        ).global_val()
    with im.backend("rust"), pytest.raises(error_type) as rust_error:
        im.estimator(
            data_x, data_y, measure="mi", approach="discrete", base=2
        ).global_val()
    assert str(auto_error.value) == str(python_error.value)
    assert str(rust_error.value) == str(python_error.value)


@pytest.mark.parametrize("has_nan", [False, True])
def test_complex_labels_fall_back_and_route(require_native, caplog, has_nan):
    data_x = array([1 + 0j, 1 + 0j, 2 + 0j, 2 + 0j, 1 + 0j, 1 + 0j, 2 + 0j, 2 + 0j])
    if has_nan:
        data_x[1] = complex(nan, 0)
    data_y = array(MI_Y)
    python = im.estimator(data_x, data_y, measure="mi", approach="discrete", base=2)
    p_global = python.global_val()
    caplog.clear()
    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = im.estimator(data_x, data_y, measure="mi", approach="discrete", base=2)
        r_global = auto.global_val()
    if has_nan:
        assert auto.backend_used == "python"
        assert any(
            "NaN labels are not supported" in m for m in _warning_messages(caplog)
        )
        assert_close(r_global, p_global)
    else:
        assert auto.backend_used == "rust"
        assert_close(r_global, p_global)


def test_cmi_joint_cond_tuple(require_native):
    data_x = array([0, 1, 0, 1, 0, 1, 0, 1])
    data_y = array([0, 1, 0, 1, 1, 0, 1, 0])
    cond = (
        array([0, 0, 0, 0, 1, 1, 1, 1]),
        array([0, 0, 1, 1, 0, 0, 1, 1]),
    )
    python = im.estimator(
        data_x, data_y, measure="cmi", approach="discrete", cond=cond, base=2
    )
    p_global, p_local = python.global_val(), python.local_vals()

    with im.backend("rust"):
        rust = im.estimator(
            data_x, data_y, measure="cmi", approach="discrete", cond=cond, base=2
        )
        r_global = rust.global_val()
        r_local = rust.local_vals()
    assert rust.backend_used == "rust"
    assert_close(r_global, p_global)
    assert_close(r_local, p_local)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("undersampled", [None, 0.1, 2.0, 10.0])
def test_ansb_thresholds_route_to_rust(require_native, measure, undersampled):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    extra = {} if undersampled is None else {"undersampled": undersampled}
    python = im.estimator(
        MI_X,
        MI_Y,
        measure=measure,
        approach="ansb",
        base=2,
        **extra,
        **kwargs,
    )
    p_global = python.global_val()

    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        assert_close(auto.global_val(), p_global)
    assert auto.backend_used == "rust"

    with im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        assert_close(rust.global_val(), p_global)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("undersampled", [None, 0.1, 2.0, 10.0])
def test_ansb_warnings_and_stderr_match_python(
    require_native, caplog, capfd, measure, undersampled
):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    extra = {} if undersampled is None else {"undersampled": undersampled}
    with caplog.at_level(logging.WARNING):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        p_global = python.global_val()
    p_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    caplog.clear()
    capfd.readouterr()

    with caplog.at_level(logging.WARNING), im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        r_global = rust.global_val()
    r_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    captured = capfd.readouterr()

    assert rust.backend_used == "rust"
    assert r_messages == p_messages
    assert_close(r_global, p_global)
    assert not any(prefix in captured.err for prefix in CORE_WARNING_PREFIXES)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("undersampled", [None, 0.1, 2.0, 10.0])
def test_ansb_no_coincidence_warnings_and_stderr_match_python(
    require_native, caplog, capfd, measure, undersampled
):
    unique_x = [1, 2, 3, 4, 5]
    unique_y = [1, 2, 3, 4, 5]
    unique_cond = [1, 2, 1, 2, 1]
    extra = {} if undersampled is None else {"undersampled": undersampled}
    kwargs = {"cond": unique_cond} if measure == "cmi" else {}
    with caplog.at_level(logging.WARNING):
        python = im.estimator(
            unique_x,
            unique_y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        p_global = python.global_val()
    p_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    caplog.clear()
    capfd.readouterr()

    with caplog.at_level(logging.WARNING), im.backend("rust"):
        rust = im.estimator(
            unique_x,
            unique_y,
            measure=measure,
            approach="ansb",
            base=2,
            **extra,
            **kwargs,
        )
        r_global = rust.global_val()
    r_messages = [m for m in _warning_messages(caplog) if m.startswith(ANSB_MESSAGES)]
    captured = capfd.readouterr()

    assert rust.backend_used == "rust"
    assert r_messages == p_messages
    assert isnan(p_global)
    assert isnan(r_global)
    assert not any(prefix in captured.err for prefix in CORE_WARNING_PREFIXES)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_chao_wang_jost_warning_matches_python(require_native, caplog, measure):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with caplog.at_level(logging.WARNING):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **kwargs,
        )
        p_global = python.global_val()
    p_messages = _warning_messages(caplog)
    caplog.clear()

    with caplog.at_level(logging.WARNING), im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="chao_wang_jost",
            base=2,
            **kwargs,
        )
        r_global = rust.global_val()
    r_messages = _warning_messages(caplog)
    assert rust.backend_used == "rust"
    assert r_messages == p_messages
    assert p_messages
    assert_close(r_global, p_global)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "alpha,K",
    [
        ("jeffrey", None),
        ("Jeffrey", None),
        ("JEFFREY", None),
        ("laplace", None),
        ("sch-grass", None),
        ("min-max", None),
        (0.5, None),
        (1, None),
        (2.0, None),
        (0, None),
        (0.25, None),
        (True, None),
        (False, None),
        ("jeffrey", 1),
        ("jeffrey", 2),
        ("min-max", 5),
        ("sch-grass", 10),
        (1.0, 30),
        ("jeffrey", 10**6),
    ],
)
def test_bayes_valid_parameters_route_to_rust(require_native, measure, alpha, K):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    python = im.estimator(
        MI_X,
        MI_Y,
        measure=measure,
        approach="bayes",
        base=2,
        alpha=alpha,
        K=K,
        **kwargs,
    )
    p_global = python.global_val()

    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            K=K,
            **kwargs,
        )
        assert_close(auto.global_val(), p_global)
    assert auto.backend_used == "rust"

    with im.backend("rust"):
        rust = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            K=K,
            **kwargs,
        )
        assert_close(rust.global_val(), p_global)
    assert rust.backend_used == "rust"


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("alpha", ["not-a-prior", "MIN-MAX"])
def test_bayes_invalid_alpha_preserves_python_error(require_native, measure, alpha):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with pytest.raises(ValueError) as python_error:
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()
    with pytest.raises(ValueError) as auto_error:
        with im.backend("auto"):
            im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            ).global_val()
    with pytest.raises(ValueError) as rust_error:
        with im.backend("rust"):
            im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            ).global_val()
    assert str(auto_error.value) == str(python_error.value)
    assert str(rust_error.value) == str(python_error.value)


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_bayes_overflow_parameters_fall_back(require_native, measure):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    huge_alpha = 10**400
    with pytest.raises(OverflowError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=huge_alpha,
            **kwargs,
        ).global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=huge_alpha,
            **kwargs,
        )
        with pytest.raises(OverflowError):
            auto.global_val()
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=huge_alpha,
            **kwargs,
        ).global_val()

    huge_k = 10**30
    python = im.estimator(
        MI_X,
        MI_Y,
        measure=measure,
        approach="bayes",
        base=2,
        alpha="jeffrey",
        K=huge_k,
        **kwargs,
    )
    p_global = python.global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha="jeffrey",
            K=huge_k,
            **kwargs,
        )
        assert_close(auto.global_val(), p_global)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha="jeffrey",
            K=huge_k,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("alpha", [2**63 - 1, 2**63, 10**30, 10**100])
def test_bayes_large_python_int_alpha_matches_python_boundary(
    require_native, measure, alpha
):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    if alpha == 2**63 - 1:
        with errstate(invalid="ignore", divide="ignore"):
            python = im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            )
            p_global = python.global_val()
            assert isnan(p_global)
            with im.backend("auto"):
                auto = im.estimator(
                    MI_X,
                    MI_Y,
                    measure=measure,
                    approach="bayes",
                    base=2,
                    alpha=alpha,
                    **kwargs,
                )
                r_global = auto.global_val()
            assert isnan(r_global)
        assert auto.backend_used == "python"
        with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
            im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            ).global_val()
        return

    with pytest.raises(OverflowError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        )
        with pytest.raises(OverflowError):
            auto.global_val()
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("alpha", [-1, nan, float("inf"), 1e308])
def test_bayes_nonfinite_or_negative_alpha_falls_back(require_native, measure, alpha):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with errstate(invalid="ignore", divide="ignore"):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        )
        p_global = python.global_val()
        with im.backend("auto"):
            auto = im.estimator(
                MI_X,
                MI_Y,
                measure=measure,
                approach="bayes",
                base=2,
                alpha=alpha,
                **kwargs,
            )
            r_global = auto.global_val()
        assert auto.backend_used == "python"
        if isnan(p_global):
            assert isnan(r_global)
        else:
            assert_close(r_global, p_global)
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach="bayes",
            base=2,
            alpha=alpha,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize(
    "measure,nan_in",
    [
        ("mi", "first"),
        ("mi", "second"),
        ("cmi", "first"),
        ("cmi", "second"),
        ("cmi", "cond"),
    ],
)
@pytest.mark.parametrize("object_labels", [False, True])
def test_nan_labels_fall_back_with_warning(
    require_native, caplog, measure, nan_in, object_labels
):
    data_x = list(MI_X)
    data_y = list(MI_Y)
    data_z = list(MI_Z)
    target = {"first": data_x, "second": data_y, "cond": data_z}[nan_in]
    target[0] = nan
    if object_labels:
        data_x = array(data_x, dtype=object)
        data_y = array(data_y, dtype=object)
        data_z = array(data_z, dtype=object)
    kwargs = {"cond": data_z} if measure == "cmi" else {}

    python = im.estimator(
        data_x,
        data_y,
        measure=measure,
        approach="discrete",
        base=2,
        **kwargs,
    )
    p_global = python.global_val()
    caplog.clear()

    with caplog.at_level(logging.WARNING), im.backend("auto"):
        auto = im.estimator(
            data_x,
            data_y,
            measure=measure,
            approach="discrete",
            base=2,
            **kwargs,
        )
        r_global = auto.global_val()
    messages = _warning_messages(caplog)
    assert auto.backend_used == "python"
    assert any(
        "NaN labels are not supported by the native discrete MI/CMI backend" in m
        and "Rust backend" in m
        for m in messages
    )
    if isnan(p_global):
        assert isnan(r_global)
    else:
        assert_close(r_global, p_global)

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(
            data_x,
            data_y,
            measure=measure,
            approach="discrete",
            base=2,
            **kwargs,
        ).global_val()
    assert any(
        "NaN labels are not supported by the native discrete MI/CMI backend" in m
        for m in _warning_messages(caplog)
    )


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("shrink", {}),
        ("bayes", {"alpha": "jeffrey"}),
        ("chao_wang_jost", {}),
        ("bonachela", {}),
        ("chao_shen", {}),
        ("ansb", {}),
    ],
)
def test_capability_fallback_forces_python_nested_backend(
    require_native, monkeypatch, measure, approach, kwargs
):
    from infomeasure.backends import common

    class NestedEntropyNative:
        CAPABILITIES = (
            "entropy.discrete.shrink.global",
            "entropy.discrete.shrink.local",
            "entropy.discrete.bayes.global",
            "entropy.discrete.chao_wang_jost.global",
            "entropy.discrete.bonachela.global",
            "entropy.discrete.chao_shen.global",
            "entropy.discrete.ansb.global",
        )

        def __getattr__(self, name):
            if name.startswith("discrete_entropy_"):

                def fail(*_args, **_kwargs):
                    raise AssertionError(f"nested Rust entropy call: {name}")

                return fail
            raise AttributeError(name)

    cond_kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    with im.backend("python"):
        python = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach=approach,
            base=2,
            **kwargs,
            **cond_kwargs,
        )
        p_global = python.global_val()

    monkeypatch.setattr(common, "load_native", lambda: NestedEntropyNative())
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach=approach,
            base=2,
            **kwargs,
            **cond_kwargs,
        )
        r_global = auto.global_val()
    assert auto.backend_used == "python"
    assert_close(r_global, p_global)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach=approach,
            base=2,
            **kwargs,
            **cond_kwargs,
        ).global_val()


@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("shrink", {}),
        ("bayes", {"alpha": "jeffrey"}),
        ("chao_wang_jost", {}),
    ],
)
def test_non_1d_structural_fallback_forces_python(require_native, approach, kwargs):
    data = array([[1, 2], [1, 2], [3, 4], [3, 4], [1, 2], [1, 2]])
    with im.backend("python"):
        python = im.estimator(
            data,
            data,
            measure="mi",
            approach=approach,
            base=2,
            **kwargs,
        )
        p_global = python.global_val()
    with im.backend("auto"):
        auto = im.estimator(
            data,
            data,
            measure="mi",
            approach=approach,
            base=2,
            **kwargs,
        )
        r_global = auto.global_val()
    assert auto.backend_used == "python"
    assert_close(r_global, p_global)
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            data,
            data,
            measure="mi",
            approach=approach,
            base=2,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("shrink", {}),
        ("bayes", {"alpha": "jeffrey"}),
        ("chao_wang_jost", {}),
    ],
)
def test_cmi_non_1d_structural_fallback_forces_python(require_native, approach, kwargs):
    data = array([[1, 2], [1, 2], [3, 4], [3, 4], [1, 2], [1, 2], [3, 4], [3, 4]])
    with im.backend("python"):
        python = im.estimator(
            data,
            MI_Y,
            measure="cmi",
            approach=approach,
            base=2,
            cond=MI_Z,
            **kwargs,
        )
        p_global = python.global_val()
    with im.backend("auto"):
        auto = im.estimator(
            data,
            MI_Y,
            measure="cmi",
            approach=approach,
            base=2,
            cond=MI_Z,
            **kwargs,
        )
        r_global = auto.global_val()
    assert auto.backend_used == "python"
    assert_close(r_global, p_global)
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            data,
            MI_Y,
            measure="cmi",
            approach=approach,
            base=2,
            cond=MI_Z,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize(
    "approach,kwargs",
    [
        ("shrink", {}),
        ("bonachela", {}),
        ("chao_wang_jost", {}),
        ("bayes", {"alpha": "jeffrey"}),
    ],
)
def test_cmi_2d_condition_falls_back(require_native, approach, kwargs):
    cond = array([[0, 0], [0, 0], [1, 1], [1, 1], [0, 0], [0, 0], [1, 1], [1, 1]])
    python = im.estimator(
        MI_X,
        MI_Y,
        measure="cmi",
        approach=approach,
        base=2,
        cond=cond,
        **kwargs,
    )
    p_global = python.global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X,
            MI_Y,
            measure="cmi",
            approach=approach,
            base=2,
            cond=cond,
            **kwargs,
        )
        assert_close(auto.global_val(), p_global)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X,
            MI_Y,
            measure="cmi",
            approach=approach,
            base=2,
            cond=cond,
            **kwargs,
        ).global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_nsb_remains_on_python(require_native, measure):
    kwargs = {"cond": MI_Z} if measure == "cmi" else {}
    python = im.estimator(MI_X, MI_Y, measure=measure, approach="nsb", base=2, **kwargs)
    p_global = python.global_val()
    with im.backend("auto"):
        auto = im.estimator(
            MI_X, MI_Y, measure=measure, approach="nsb", base=2, **kwargs
        )
        assert_close(auto.global_val(), p_global)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            MI_X, MI_Y, measure=measure, approach="nsb", base=2, **kwargs
        ).global_val()


def test_contains_nan_none_is_false():
    assert discrete_mi_cmi._contains_nan(None) is False


def test_bayes_alpha_kind_rejects_invalid_type():
    with pytest.raises(ValueError, match="Concentration parameter must be"):
        discrete_mi_cmi._bayes_alpha_kind(object())


@pytest.mark.parametrize(
    "result,message",
    [
        (array([[1, 2], [3, 4]]), "Local values must be a 1D array"),
        ("invalid-result", "Invalid result type"),
    ],
)
def test_calculate_python_invalid_results_raise(result, message):
    estimator = SimpleNamespace(_calculate=lambda: result)
    with pytest.raises(RuntimeError, match=message):
        discrete_mi_cmi._calculate_python(estimator)


@pytest.mark.parametrize(
    "arrays,message",
    [
        ([], "requires at least one data array"),
        ([array([1, 2]), array([1, 2, 3])], "requires equally sized arrays"),
    ],
)
def test_factorize_series_guard_fallbacks(arrays, message):
    assert (
        discrete_mi_cmi._factorize_series(arrays, "auto") is discrete_mi_cmi._FALLBACK
    )
    with pytest.raises(UnsupportedBackendOperationError, match=message):
        discrete_mi_cmi._factorize_series(arrays, "rust")


@pytest.mark.parametrize(
    "estimator,message",
    [
        (
            SimpleNamespace(data=(array([1, 2]),), cond=array([1, 2])),
            "requires exactly two data arrays",
        ),
        (
            SimpleNamespace(
                data=(array([1, 2]), array([1, 2])),
                cond=array([1, 2, 3]),
            ),
            "requires equally sized arrays",
        ),
    ],
)
def test_prepare_cmi_guard_fallbacks(estimator, message):
    assert discrete_mi_cmi._prepare_cmi(estimator, "auto") is discrete_mi_cmi._FALLBACK
    with pytest.raises(UnsupportedBackendOperationError, match=message):
        discrete_mi_cmi._prepare_cmi(estimator, "rust")


def test_non_1d_arrays_fall_back(require_native):
    data = array([[1, 2], [1, 2], [3, 4], [3, 4], [1, 2], [1, 2]])
    expected = im.mutual_information(data, data, approach="discrete", base=2)
    with im.backend("auto"):
        auto = im.estimator(data, data, measure="mi", approach="discrete", base=2)
        assert_close(auto.global_val(), expected)
    assert auto.backend_used == "python"
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(data, data, measure="mi", approach="discrete", base=2).global_val()
