"""Shared fixtures for backend integration tests."""

import pytest

from infomeasure.backends.native import load_native
from infomeasure.utils import Config


@pytest.fixture(autouse=True)
def reset_config():
    Config.reset()
    yield
    Config.reset()


@pytest.fixture
def require_native():
    native = load_native()
    if native is None:
        pytest.skip("native extension is not installed")
    return native


class PrepGuard:
    """Fail if the supported protocol path touches Python O(n) preparation."""

    def __init__(self, monkeypatch):
        self.calls = []

        def fail(name):
            def wrapped(*args, **kwargs):
                self.calls.append(name)
                raise AssertionError(f"unexpected Python preparation call: {name}")

            return wrapped

        from infomeasure.backends import common
        from infomeasure.backends import discrete_mi_cmi as mi_adapter
        from infomeasure.utils.data import DiscreteData, LazyDiscreteData
        import infomeasure.utils.data as data_module

        monkeypatch.setattr(
            DiscreteData,
            "from_data",
            classmethod(fail("DiscreteData.from_data")),
        )
        monkeypatch.setattr(
            LazyDiscreteData, "resolve", fail("LazyDiscreteData.resolve")
        )
        monkeypatch.setattr(common, "factorize_discrete", fail("factorize_discrete"))
        monkeypatch.setattr(
            mi_adapter, "factorize_discrete", fail("factorize_discrete")
        )
        monkeypatch.setattr(data_module, "unique", fail("numpy.unique"))

    def assert_clean(self):
        assert self.calls == []


@pytest.fixture
def prep_guard(monkeypatch):
    """Create and install a preparation guard after reference setup runs."""
    guards = []

    def install():
        guard = PrepGuard(monkeypatch)
        guards.append(guard)
        return guard

    yield install
    for guard in guards:
        guard.assert_clean()
