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
