"""Tests for estimator mixins."""

import multiprocessing
from types import MethodType

import numpy as np
import pytest
from numpy.random import default_rng

from infomeasure.estimators.mixins import StatisticalTestingMixin, WorkersMixin


class DummyWorkersEstimator(WorkersMixin):
    """Minimal WorkersMixin consumer for unit tests."""

    def __init__(self, *args, workers=1, **kwargs):
        super().__init__(*args, workers=workers, **kwargs)


def test_workers_mixin_default_tracks_requested_value():
    estimator = DummyWorkersEstimator()
    assert estimator.n_workers == 1
    assert estimator._requested_workers == 1


def test_workers_mixin_keeps_explicit_requested_value():
    estimator = DummyWorkersEstimator(workers=3)
    assert estimator.n_workers == 3
    assert estimator._requested_workers == 3


def test_workers_mixin_all_cpus_preserves_original_request(monkeypatch):
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: 7)
    estimator = DummyWorkersEstimator(workers=-1)
    assert estimator.n_workers == 7
    assert estimator._requested_workers == -1


class _MIMixinHarness(StatisticalTestingMixin):
    """Minimal harness for MI statistical-test resampling state."""

    def __init__(self):
        self.rng = default_rng(0)
        self.data = (np.arange(4.0), np.arange(4.0))
        self.original_data = None


class _TEMixinHarness(StatisticalTestingMixin):
    """Minimal harness for TE statistical-test resampling state."""

    def __init__(self):
        self.rng = default_rng(0)


def _calculate_mutating_resampling_attrs(self):
    self.permute_src = "mutated_permute"
    self.resample_src = "mutated_resample"
    return 1.0


def _calculate_mutating_resampling_attrs_and_raising(self):
    self.permute_src = "mutated_permute"
    self.resample_src = "mutated_resample"
    raise RuntimeError("calculation boom")


def _calculate_attaching_data(self):
    self.data = np.arange(3)
    return 1.0


def _calculate_attaching_data_and_raising(self):
    self.data = np.arange(3)
    raise RuntimeError("calculation boom")


def _calculate_plain(self):
    return 1.0


def _calculate_removing_resampling_attrs(self):
    del self.permute_src
    del self.resample_src
    return 1.0


@pytest.mark.parametrize("method", ["invalid", "unknown_method"])
def test_test_mi_rejects_unknown_method(method):
    estimator = _MIMixinHarness()
    with pytest.raises(ValueError, match=f"Invalid statistical test method: {method}"):
        estimator._test_mi(1, method)


@pytest.mark.parametrize("method", ["invalid", "unknown_method"])
def test_test_te_rejects_unknown_method(method):
    estimator = _TEMixinHarness()
    with pytest.raises(ValueError, match=f"Invalid statistical test method: {method}"):
        estimator._test_te(1, method)


def test_test_mi_restores_existing_resampling_attrs(monkeypatch):
    estimator = _MIMixinHarness()
    original_data = estimator.data
    estimator.permute_src = "original_permute"
    estimator.resample_src = "original_resample"
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_mutating_resampling_attrs, estimator),
        raising=False,
    )
    values = estimator._test_mi(2, "permutation_test")
    np.testing.assert_allclose(values, [1.0, 1.0])
    assert estimator.data is original_data
    assert estimator.original_data is None
    assert estimator.permute_src == "original_permute"
    assert estimator.resample_src == "original_resample"


def test_test_mi_restores_existing_resampling_attrs_on_error(monkeypatch):
    estimator = _MIMixinHarness()
    original_data = estimator.data
    estimator.permute_src = "original_permute"
    estimator.resample_src = "original_resample"
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_mutating_resampling_attrs_and_raising, estimator),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="calculation boom"):
        estimator._test_mi(1, "bootstrap")
    assert estimator.data is original_data
    assert estimator.original_data is None
    assert estimator.permute_src == "original_permute"
    assert estimator.resample_src == "original_resample"


def test_test_mi_removes_acquired_resampling_attrs(monkeypatch):
    estimator = _MIMixinHarness()
    original_data = estimator.data
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_mutating_resampling_attrs, estimator),
        raising=False,
    )
    values = estimator._test_mi(2, "block_bootstrap", block_len=2)
    np.testing.assert_allclose(values, [1.0, 1.0])
    assert estimator.data is original_data
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")


def test_test_mi_removes_acquired_resampling_attrs_on_error(monkeypatch):
    estimator = _MIMixinHarness()
    original_data = estimator.data
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_mutating_resampling_attrs_and_raising, estimator),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="calculation boom"):
        estimator._test_mi(1, "bootstrap")
    assert estimator.data is original_data
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")


def test_test_te_leaves_no_data_when_not_attached(monkeypatch):
    estimator = _TEMixinHarness()
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_plain, estimator),
        raising=False,
    )
    values = estimator._test_te(2, "bootstrap")
    np.testing.assert_allclose(values, [1.0, 1.0])
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")
    assert not hasattr(estimator, "data")


@pytest.mark.parametrize(
    "method,block_len",
    [
        ("permutation_test", None),
        ("bootstrap", None),
        ("block_bootstrap", 2),
    ],
)
def test_test_te_cleans_up_created_attrs(method, block_len, monkeypatch):
    estimator = _TEMixinHarness()
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_attaching_data, estimator),
        raising=False,
    )
    values = estimator._test_te(2, method, block_len=block_len)
    np.testing.assert_allclose(values, [1.0, 1.0])
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")
    assert not hasattr(estimator, "data")


def test_test_te_skips_cleanup_when_calculate_removes_attrs(monkeypatch):
    estimator = _TEMixinHarness()
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_removing_resampling_attrs, estimator),
        raising=False,
    )
    values = estimator._test_te(1, "permutation_test")
    np.testing.assert_allclose(values, [1.0])
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")
    assert not hasattr(estimator, "data")


def test_test_te_cleans_up_created_attrs_on_error(monkeypatch):
    estimator = _TEMixinHarness()
    monkeypatch.setattr(
        estimator,
        "_calculate",
        MethodType(_calculate_attaching_data_and_raising, estimator),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="calculation boom"):
        estimator._test_te(2, "permutation_test")
    assert not hasattr(estimator, "permute_src")
    assert not hasattr(estimator, "resample_src")
    assert not hasattr(estimator, "data")
