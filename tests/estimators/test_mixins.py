"""Tests for estimator mixins."""

import multiprocessing

from infomeasure.estimators.mixins import WorkersMixin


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
