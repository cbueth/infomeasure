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

        from infomeasure.estimators.entropy import discrete as entropy_discrete
        from infomeasure.estimators.entropy import (
            kozachenko_leonenko as kl_estimator_module,
        )
        from infomeasure.estimators.entropy import kernel as kernel_estimator_module
        from infomeasure.estimators import base as estimator_base
        from infomeasure.estimators.entropy import ordinal as ordinal_estimator_module
        from infomeasure.estimators.entropy import renyi as renyi_estimator_module
        from infomeasure.estimators.entropy import tsallis as tsallis_estimator_module
        from infomeasure.estimators.utils import (
            exponential_family as exponential_family_module,
        )
        from infomeasure.estimators.mutual_information import (
            kernel as mi_kernel_estimator_module,
        )
        from infomeasure.estimators.mutual_information import (
            kraskov_stoegbauer_grassberger as mi_ksg_estimator_module,
        )
        from infomeasure.estimators.transfer_entropy import (
            kraskov_stoegbauer_grassberger as te_ksg_estimator_module,
        )
        from infomeasure.estimators.transfer_entropy import (
            kernel as te_kernel_estimator_module,
        )
        from infomeasure.estimators.utils import kde as kde_module
        from infomeasure.estimators.utils import ordinal as ordinal_module
        from infomeasure.utils.data import DiscreteData, LazyDiscreteData
        import infomeasure.utils.data as data_module
        import numpy as np

        monkeypatch.setattr(
            DiscreteData,
            "from_data",
            classmethod(fail("DiscreteData.from_data")),
        )
        monkeypatch.setattr(
            LazyDiscreteData, "resolve", fail("LazyDiscreteData.resolve")
        )
        monkeypatch.setattr(np, "ascontiguousarray", fail("numpy.ascontiguousarray"))
        monkeypatch.setattr(
            ordinal_estimator_module,
            "symbolize_series",
            fail("symbolize_series"),
        )
        monkeypatch.setattr(
            ordinal_estimator_module,
            "reduce_joint_space",
            fail("reduce_joint_space"),
        )
        monkeypatch.setattr(
            ordinal_module, "symbolize_series", fail("symbolize_series")
        )
        monkeypatch.setattr(
            ordinal_module, "reduce_joint_space", fail("reduce_joint_space")
        )
        for bound_name in (
            "apply_along_axis",
            "argsort",
            "as_strided",
            "unique",
            "column_stack",
        ):
            monkeypatch.setattr(ordinal_module, bound_name, fail(bound_name))
        monkeypatch.setattr(data_module, "unique", fail("numpy.unique"))
        monkeypatch.setattr(entropy_discrete, "unique", fail("numpy.unique"))
        monkeypatch.setattr(np, "unique", fail("numpy.unique"))
        monkeypatch.setattr(np, "argsort", fail("numpy.argsort"))
        monkeypatch.setattr(np, "isnan", fail("numpy.isnan"))
        monkeypatch.setattr(np, "column_stack", fail("numpy.column_stack"))
        monkeypatch.setattr(np, "copy", fail("numpy.copy"))
        monkeypatch.setattr(
            kernel_estimator_module, "column_stack", fail("column_stack")
        )
        monkeypatch.setattr(kernel_estimator_module, "isnan", fail("isnan"))
        monkeypatch.setattr(kl_estimator_module, "column_stack", fail("column_stack"))
        monkeypatch.setattr(kl_estimator_module, "KDTree", fail("KDTree"))
        monkeypatch.setattr(kl_estimator_module, "isnan", fail("isnan"))
        monkeypatch.setattr(
            renyi_estimator_module, "column_stack", fail("column_stack")
        )
        monkeypatch.setattr(
            tsallis_estimator_module, "column_stack", fail("column_stack")
        )
        for name in (
            "calculate_common_entropy_components",
            "exponential_family_iq",
            "exponential_family_i1",
        ):
            monkeypatch.setattr(renyi_estimator_module, name, fail(name))
            monkeypatch.setattr(tsallis_estimator_module, name, fail(name))
        for name in (
            "KDTree",
            "calculate_common_entropy_components",
            "exponential_family_iq",
            "exponential_family_i1",
        ):
            monkeypatch.setattr(exponential_family_module, name, fail(name))
        monkeypatch.setattr(
            kernel_estimator_module,
            "kde_probability_density_function",
            fail("kde_probability_density_function"),
        )
        monkeypatch.setattr(
            mi_kernel_estimator_module, "column_stack", fail("column_stack")
        )
        monkeypatch.setattr(
            mi_kernel_estimator_module,
            "kde_probability_density_function",
            fail("kde_probability_density_function"),
        )
        monkeypatch.setattr(
            mi_ksg_estimator_module, "column_stack", fail("column_stack")
        )
        monkeypatch.setattr(mi_ksg_estimator_module, "KDTree", fail("KDTree"))
        monkeypatch.setattr(
            estimator_base.MutualInformationEstimator,
            "_generic_mi_from_entropy",
            fail("_generic_mi_from_entropy"),
        )
        monkeypatch.setattr(
            estimator_base.ConditionalMutualInformationEstimator,
            "_generic_cmi_from_entropy",
            fail("_generic_cmi_from_entropy"),
        )
        monkeypatch.setattr(
            estimator_base.TransferEntropyEstimator,
            "_generic_te_from_entropy",
            fail("_generic_te_from_entropy"),
        )
        monkeypatch.setattr(
            estimator_base.ConditionalTransferEntropyEstimator,
            "_generic_cte_from_entropy",
            fail("_generic_cte_from_entropy"),
        )
        monkeypatch.setattr(estimator_base, "te_observations", fail("te_observations"))
        monkeypatch.setattr(
            estimator_base, "cte_observations", fail("cte_observations")
        )
        for name in (
            "te_observations",
            "cte_observations",
            "kde_probability_density_function",
            "isinf",
            "isnan",
        ):
            monkeypatch.setattr(te_kernel_estimator_module, name, fail(name))
        for name in (
            "KDTree",
            "te_observations",
            "cte_observations",
        ):
            monkeypatch.setattr(te_ksg_estimator_module, name, fail(name))
        monkeypatch.setattr(
            kde_module,
            "kde_probability_density_function",
            fail("kde_probability_density_function"),
        )
        monkeypatch.setattr(
            kde_module,
            "gaussian_kernel_densities",
            fail("gaussian_kernel_densities"),
        )
        monkeypatch.setattr(kde_module, "query_chunk", fail("query_chunk"))
        for name in ("KDTree", "gaussian_kde"):
            monkeypatch.setattr(kde_module, name, fail(name))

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
