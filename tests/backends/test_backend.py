"""Integration tests for backend selection and the discrete native adapter."""

import pytest
from numpy import array, e, float64, nan, ndarray
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.utils import Config
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)


def test_config_backend_selection_and_reset():
    Config.set("backend", "auto")
    assert Config.get("backend") == "auto"
    Config.reset()
    assert Config.get("backend") == "python"


def test_scoped_backend_restores_configuration(require_native):
    Config.set("backend", "auto")
    with im.backend("python"):
        inside = im.estimator([1, 1, 2], measure="h", approach="discrete")
        inside.global_val()
        assert inside.backend_used == "python"

    after = im.estimator([1, 1, 2], measure="h", approach="discrete")
    after.global_val()
    assert after.backend_used == "rust"
    assert Config.get("backend") == "auto"


def test_python_and_native_results_are_usable(require_native):
    data = [1, 1, 2, 3, 3, 4, 5]
    python = im.estimator(data, measure="h", approach="discrete")
    assert python.backend_used is None
    with im.backend("rust"):
        rust = im.estimator(data, measure="h", approach="discrete")
        assert rust.backend_used is None
        rust_global = rust.global_val()
        rust_local = rust.local_vals()

    assert_allclose(python.global_val(), rust_global)
    assert_allclose(python.local_vals(), rust_local)
    assert python.backend_used == "python"
    assert rust.backend_used == "rust"


@pytest.mark.parametrize(
    "kwargs, has_local",
    [
        ({"approach": "miller_madow"}, True),
        ({"approach": "shrink"}, True),
        ({"approach": "grassberger"}, True),
        ({"approach": "zhang"}, True),
        ({"approach": "bonachela"}, False),
        ({"approach": "chao_shen"}, False),
        ({"approach": "chao_wang_jost"}, False),
        ({"approach": "bayes", "alpha": "jeffrey"}, False),
        ({"approach": "ansb", "undersampled": 10}, False),
    ],
)
def test_discrete_entropy_operations(require_native, kwargs, has_local):
    data = [1, 1, 2, 3, 3, 4, 5]
    python = im.estimator(data, measure="h", **kwargs)
    p_global = python.global_val()
    p_local = python.local_vals() if has_local else None

    with im.backend("auto"):
        native = im.estimator(data, measure="h", **kwargs)
        r_global = native.global_val()
        r_local = native.local_vals() if has_local else None

    assert native.backend_used == "rust"
    assert_allclose(r_global, p_global)
    if has_local:
        assert_allclose(r_local, p_local)


def test_auto_uses_native_and_python_reports_itself(require_native):
    data = [1, 2, 1, 3]
    expected = im.entropy(data, approach="discrete")
    with im.backend("auto"):
        auto = im.estimator(data, measure="h", approach="discrete")
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "rust"

    with im.backend("python"):
        python = im.estimator(data, measure="h", approach="discrete")
        python.global_val()
    assert python.backend_used == "python"


@pytest.mark.parametrize("base", [2, 10, e, 2.5, 0])
def test_base_handling_matches_python(require_native, base):
    data = [1, 2, 1, 3, 1]
    python = im.estimator(data, measure="h", approach="discrete", base=base)
    p_global, p_local = python.global_val(), python.local_vals()
    with im.backend("rust"):
        rust = im.estimator(data, measure="h", approach="discrete", base=base)
        r_global, r_local = rust.global_val(), rust.local_vals()
    assert_allclose(r_global, p_global)
    assert_allclose(r_local, p_local)


def test_negative_base_error(require_native):
    with (
        im.backend("rust"),
        pytest.raises(ValueError, match="Logarithm base must be positive"),
    ):
        im.entropy([1, 2], approach="discrete", base=-2)


@pytest.mark.parametrize(
    "data",
    [
        array(["b", "a", "b", "c", "a"], dtype=object),
        array([1.0, nan, 2.0, nan, 1.0], dtype=float64),
    ],
)
def test_labels_and_local_order(require_native, data):
    python = im.estimator(data, measure="h", approach="discrete")
    p_global, p_local = python.global_val(), python.local_vals()
    with im.backend("auto"):
        auto = im.estimator(data, measure="h", approach="discrete")
        r_global, r_local = auto.global_val(), auto.local_vals()
    assert auto.backend_used == "python"
    assert_allclose(r_global, p_global)
    assert_allclose(r_local, p_local)
    assert isinstance(r_local, ndarray)
    assert r_local.dtype == float64
    assert r_local.shape == (len(data),)

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError),
    ):
        im.estimator(data, measure="h", approach="discrete").global_val()


def test_joint_and_cross_entropy_selection(require_native):
    python_joint = im.estimator(
        ([1, 2, 1, 2], [4, 4, 5, 5]), measure="h", approach="discrete"
    )
    p_global, p_local = python_joint.global_val(), python_joint.local_vals()
    with im.backend("auto"):
        auto_joint = im.estimator(
            ([1, 2, 1, 2], [4, 4, 5, 5]), measure="h", approach="discrete"
        )
        r_global, r_local = auto_joint.global_val(), auto_joint.local_vals()
    assert auto_joint.backend_used == "rust"
    assert_allclose(r_global, p_global)
    assert_allclose(r_local, p_local)
    with im.backend("rust"):
        rust_joint = im.estimator(
            ([1, 2, 1, 2], [4, 4, 5, 5]), measure="h", approach="discrete"
        )
        assert_allclose(rust_joint.global_val(), p_global)
        assert_allclose(rust_joint.local_vals(), p_local)
    assert rust_joint.backend_used == "rust"

    with im.backend("python"):
        python_cross = im.estimator(
            [1, 2], [1, 2], measure="cross_entropy", approach="discrete"
        )
        expected_cross = python_cross.global_val()
    assert python_cross.backend_used == "python"

    with im.backend("rust"):
        rust_cross = im.estimator(
            [1, 2], [1, 2], measure="cross_entropy", approach="discrete"
        )
        rust_cross_value = rust_cross.global_val()
    assert rust_cross.backend_used == "rust"
    assert_allclose(rust_cross_value, expected_cross)

    with im.backend("auto"):
        auto_cross = im.estimator(
            [1, 2], [1, 2], measure="cross_entropy", approach="discrete"
        )
        auto_cross_value = auto_cross.global_val()
    assert auto_cross.backend_used == "rust"
    assert_allclose(auto_cross_value, expected_cross)


def test_unsupported_estimator_and_config_fallback():
    Config.set("backend", "auto")
    kwargs = {"approach": "ordinal", "embedding_dim": 2}
    est = im.estimator([1, 2, 1, 3], measure="h", **kwargs)
    assert_allclose(est.global_val(), im.entropy([1, 2, 1, 3], **kwargs))
    assert est.backend_used == "python"

    Config.set("backend", "rust")
    with pytest.raises(UnsupportedBackendOperationError):
        im.entropy([1, 2, 1, 3], **kwargs)


def test_scoped_python_overrides_global_rust(require_native):
    Config.set("backend", "rust")
    with im.backend("python"):
        est = im.estimator([1, 2, 1], measure="h", approach="discrete")
        est.global_val()
    assert est.backend_used == "python"


def test_missing_extension(monkeypatch):
    monkeypatch.setattr(common, "load_native", lambda: None)
    expected = im.entropy([1, 2, 1], approach="discrete")
    with im.backend("auto"):
        auto = im.estimator([1, 2, 1], measure="h", approach="discrete")
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"

    with (
        im.backend("rust"),
        pytest.raises(BackendUnavailableError, match="not installed"),
    ):
        im.entropy([1, 2, 1], approach="discrete")


def test_counts_without_original_data_fall_back():
    from infomeasure.estimators.entropy.discrete import DiscreteEntropyEstimator

    expected = im.entropy([0, 0, 1], approach="discrete")
    with im.backend("auto"):
        auto = DiscreteEntropyEstimator.from_counts(uniq=[0, 1], counts=[2, 1])
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"

    with (
        im.backend("rust"),
        pytest.raises(UnsupportedBackendOperationError, match="requires observations"),
    ):
        DiscreteEntropyEstimator.from_counts(uniq=[0, 1], counts=[2, 1]).global_val()


def test_native_runtime_error_is_not_retried(monkeypatch):
    class BrokenNative:
        CAPABILITIES = ("entropy.discrete.mle.global",)

        @staticmethod
        def discrete_entropy_mle_global(descriptor):
            raise RuntimeError("native failure")

    monkeypatch.setattr(common, "load_native", lambda: BrokenNative())
    with im.backend("auto"):
        est = im.estimator([1, 2, 1], measure="h", approach="discrete")
        with pytest.raises(RuntimeError, match="native failure"):
            est.global_val()
    assert est.backend_used is None


def test_invalid_backend_is_rejected():
    with pytest.raises(TypeError):
        Config.set("backend", "other")
    with pytest.raises(ValueError, match="Invalid backend"), im.backend("other"):
        pass
    with pytest.raises(TypeError):
        im.estimator([1, 2], measure="h", approach="discrete", backend="python")


def test_auto_available_operation_without_capability(monkeypatch, require_native):
    class NoCapabilities:
        CAPABILITIES = ()

    monkeypatch.setattr(common, "load_native", lambda: NoCapabilities())
    expected = im.entropy([1, 2, 1], approach="discrete")
    with im.backend("auto"):
        auto = im.estimator([1, 2, 1], measure="h", approach="discrete")
        assert_allclose(auto.global_val(), expected)
    assert auto.backend_used == "python"

    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.entropy([1, 2, 1], approach="discrete")
