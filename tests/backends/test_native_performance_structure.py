"""Structural performance and acceptance tests for native discrete paths.

These tests are intentionally fast and structural.  They verify the
descriptor-based native operations (discrete entropy, cross-entropy, MI/CMI
and TE/CTE) without making wall-clock assertions: no Python O(n) preparation
calls, no eager local computation, lazy/cached global-local intents, and
zero-copy descriptors.
"""

from __future__ import annotations

from io import UnsupportedOperation
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common
from infomeasure.backends.models import ResultRequest
from infomeasure.backends import discrete_entropy as entropy_adapter
from infomeasure.backends import discrete_mi_cmi as mi_cmi_adapter
from infomeasure.backends import discrete_te_cte as te_cte_adapter
from infomeasure.backends import expfam_kl as expfam_kl_adapter
from infomeasure.backends import expfam_ksg as expfam_ksg_adapter
from infomeasure.backends import (
    expfam_renyi_tsallis_te_cte as expfam_renyi_tsallis_te_cte_adapter,
)
from infomeasure.backends import kernel_entropy as kernel_adapter
from infomeasure.backends import kernel_mi_cmi as kernel_mi_cmi_adapter
from infomeasure.backends import kernel_te_cte as kernel_te_cte_adapter
from infomeasure.backends import ordinal_entropy as ordinal_adapter
from infomeasure.backends.descriptors import (
    DescriptorRejection,
    NativeArray,
    NativeGroup,
    discrete_array_descriptor,
    discrete_variable_descriptor,
    dtype_code,
)
from infomeasure.estimators import base as estimator_base
from infomeasure.estimators import entropy as entropy_module
from infomeasure.estimators import mutual_information as mutual_information_module
from infomeasure.estimators import transfer_entropy as transfer_entropy_module
from infomeasure.estimators.entropy import kozachenko_leonenko as kl_estimator_module
from infomeasure.estimators.entropy import renyi as renyi_estimator_module
from infomeasure.estimators.entropy import tsallis as tsallis_estimator_module
from infomeasure.estimators.utils import exponential_family as exponential_family_module
from infomeasure.estimators.mutual_information import discrete as mi_discrete_module
from infomeasure.estimators.mutual_information import (
    kraskov_stoegbauer_grassberger as ksg_estimator_module,
)
from infomeasure.estimators.transfer_entropy import (
    kraskov_stoegbauer_grassberger as te_ksg_estimator_module,
)
from infomeasure.estimators.transfer_entropy import discrete as te_discrete_module
from infomeasure.estimators.transfer_entropy import kernel as te_kernel_module
from infomeasure.estimators.transfer_entropy import renyi as te_renyi_module
from infomeasure.estimators.transfer_entropy import tsallis as te_tsallis_module
from infomeasure.estimators.utils import ordinal as ordinal_utils
from infomeasure.utils.exceptions import UnsupportedBackendOperationError


DATA = np.array([1, 1, 2, 3, 3, 4, 5], dtype=np.int64)
P_CROSS = np.array([1, 1, 2, 2, 3, 3, 3, 4], dtype=np.int64)
Q_CROSS = np.array([2, 3, 3, 5, 6], dtype=np.int64)
CONSTANT_DATA = np.zeros(12, dtype=np.int64)

SUPPORTED_DTYPE_CASES = (
    (np.int8, (0, 1, 2, -1, 1, 0, 2)),
    (np.int16, (0, 1, 2, -1, 1, 0, 2)),
    (np.int32, (0, 1, 2, -1, 1, 0, 2)),
    (np.int64, (0, 1, 2, 1, 0, 2, 2)),
    (np.uint8, (0, 1, 2, 1, 0, 2, 2)),
    (np.uint16, (0, 1, 2, 1, 0, 2, 2)),
    (np.uint32, (0, 1, 2, 1, 0, 2, 2)),
    (np.uint64, (0, 1, 2, 1, 0, 2, 2)),
    (np.bool_, (True, True, False, True, False, True)),
)
LOCAL_ENTROPY_CASES = (
    ("discrete", {}),
    ("miller_madow", {}),
    ("shrink", {}),
    ("grassberger", {}),
    ("zhang", {}),
)
GLOBAL_ENTROPY_CASES = (
    ("bonachela", {}),
    ("chao_shen", {}),
    ("chao_wang_jost", {}),
    ("bayes", {"alpha": "jeffrey"}),
    ("ansb", {"undersampled": 10}),
)
ENTROPY_CASES = LOCAL_ENTROPY_CASES + GLOBAL_ENTROPY_CASES
CROSS_CASES = (
    ("discrete", {}),
    ("miller_madow", {}),
    ("bayes", {"alpha": "jeffrey"}),
)
LOCAL_INTENT_EXPECTATIONS = (
    ("local", 0, 1),
    ("local_first", 0, 1),
    ("global_then_local", 1, 1),
)
WARNING_ENTROPY_CASES = (
    (
        "chao_wang_jost",
        {},
        CONSTANT_DATA,
        "There are no singletons and doubletons",
    ),
    (
        "ansb",
        {"undersampled": 0.1},
        DATA,
        "Data is not sufficiently undersampled",
    ),
)
ENTROPY_ESTIMATOR_CLASSES = (
    entropy_module.DiscreteEntropyEstimator,
    entropy_module.MillerMadowEntropyEstimator,
    entropy_module.ShrinkEntropyEstimator,
    entropy_module.GrassbergerEntropyEstimator,
    entropy_module.ZhangEntropyEstimator,
    entropy_module.BonachelaEntropyEstimator,
    entropy_module.ChaoShenEntropyEstimator,
    entropy_module.ChaoWangJostEntropyEstimator,
    entropy_module.BayesEntropyEstimator,
    entropy_module.AnsbEntropyEstimator,
)
MI_CMI_ESTIMATOR_CLASSES = (
    mutual_information_module.DiscreteMIEstimator,
    mutual_information_module.DiscreteCMIEstimator,
    mutual_information_module.MillerMadowMIEstimator,
    mutual_information_module.MillerMadowCMIEstimator,
    mutual_information_module.ShrinkMIEstimator,
    mutual_information_module.ShrinkCMIEstimator,
    mutual_information_module.GrassbergerMIEstimator,
    mutual_information_module.GrassbergerCMIEstimator,
    mutual_information_module.ZhangMIEstimator,
    mutual_information_module.ZhangCMIEstimator,
    mutual_information_module.BonachelaMIEstimator,
    mutual_information_module.BonachelaCMIEstimator,
    mutual_information_module.ChaoShenMIEstimator,
    mutual_information_module.ChaoShenCMIEstimator,
    mutual_information_module.ChaoWangJostMIEstimator,
    mutual_information_module.ChaoWangJostCMIEstimator,
    mutual_information_module.BayesMIEstimator,
    mutual_information_module.BayesCMIEstimator,
    mutual_information_module.AnsbMIEstimator,
    mutual_information_module.AnsbCMIEstimator,
)
TE_CTE_ESTIMATOR_CLASSES = (
    transfer_entropy_module.DiscreteTEEstimator,
    transfer_entropy_module.DiscreteCTEEstimator,
    transfer_entropy_module.MillerMadowTEEstimator,
    transfer_entropy_module.MillerMadowCTEEstimator,
    transfer_entropy_module.ShrinkTEEstimator,
    transfer_entropy_module.ShrinkCTEEstimator,
    transfer_entropy_module.GrassbergerTEEstimator,
    transfer_entropy_module.GrassbergerCTEEstimator,
    transfer_entropy_module.ZhangTEEstimator,
    transfer_entropy_module.ZhangCTEEstimator,
    transfer_entropy_module.BonachelaTEEstimator,
    transfer_entropy_module.BonachelaCTEEstimator,
    transfer_entropy_module.ChaoShenTEEstimator,
    transfer_entropy_module.ChaoShenCTEEstimator,
    transfer_entropy_module.ChaoWangJostTEEstimator,
    transfer_entropy_module.ChaoWangJostCTEEstimator,
    transfer_entropy_module.BayesTEEstimator,
    transfer_entropy_module.BayesCTEEstimator,
    transfer_entropy_module.AnsbTEEstimator,
    transfer_entropy_module.AnsbCTEEstimator,
)

MI_X = np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=np.int64)
MI_Y = np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=np.int64)
MI_Z = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)
JOINT_COND_2D = np.array(
    [[0, 0], [0, 0], [1, 1], [1, 1], [0, 0], [0, 0], [1, 1], [1, 1]],
    dtype=np.int64,
)
JOINT_COND_TUPLE = (
    np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
    np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64),
)
MI_CMI_CASES = tuple(
    (measure, approach, kwargs)
    for measure in ("mi", "cmi")
    for approach, kwargs in (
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
    )
)
MI_CMI_LOCAL_CASES = tuple(
    (measure, approach, kwargs)
    for measure, approach, kwargs in MI_CMI_CASES
    if approach in {"discrete", "miller_madow", "shrink", "grassberger", "zhang"}
)


TE_CTE_CASES = tuple(
    (measure, approach, kwargs)
    for measure in ("te", "cte")
    for approach, kwargs in (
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
    )
)
TE_CTE_LOCAL_CASES = tuple(
    (measure, approach, kwargs)
    for measure, approach, kwargs in TE_CTE_CASES
    if approach in {"discrete", "miller_madow", "shrink", "grassberger", "zhang"}
)
TE_SOURCE = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.int64)
TE_DEST = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1], dtype=np.int64)
TE_COND = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], dtype=np.int64)
TE_JOINT_COND_2D = np.stack([TE_COND, TE_COND % 2], axis=1)
TE_JOINT_COND_TUPLE = (TE_COND, TE_COND % 2)


def _python_entropy(data, approach, *, base="e", local=False, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach=approach, base=base, **kwargs
        )
        if local:
            return estimator.local_vals()
        return estimator.global_val()


def _python_cross(p, data_q, approach, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.cross_entropy(p, data_q, approach=approach, **kwargs)


def _exercise_entropy_flow(approach, kwargs, flow, *, data=DATA, base="e"):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach=approach, base=base, **kwargs
        )
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
        raise ValueError(f"Unknown flow: {flow!r}")


def _exercise_cross(p, q, approach, kwargs):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            p, q, measure="cross_entropy", approach=approach, **kwargs
        )
        return estimator, estimator.global_val()


def _unaligned_int32():
    raw = bytearray(64)
    base = np.frombuffer(raw, dtype=np.uint8).ctypes.data
    offset = next(index for index in (1, 2, 3) if (base + index) % 4 != 0)
    data = np.frombuffer(raw, dtype=np.int32, offset=offset, count=4)
    data[:] = [1, 2, 1, 2]
    assert not data.flags.aligned
    return data


NON_CONTIGUOUS_2D = np.array([[0, 1, 2, 3], [3, 4, 5, 6]], dtype=np.int64)[:, ::2]
STRIDED_DATA = np.array([1, 9, 2, 9, 1, 9, 3, 9], dtype=np.int32)[::2]
JOINT_GROUP_DATA = (
    np.array([-5, 1, -5, 7, 1, 7], dtype=np.int16),
    np.array([2**63, 3, 2**63, 4, 3, 4], dtype=np.uint64),
)
MATRIX_GROUP_DATA = np.array([[1, 2], [2, 1], [1, 2], [3, 4]], dtype=np.int32)

UNSUPPORTED_DESCRIPTOR_INPUTS = (
    np.array([1.0, 2.0], dtype=np.float64),
    np.array([1.0, np.nan, 2.0], dtype=np.float64),
    np.array([1 + 0j, 2 + 0j], dtype=np.complex128),
    np.array(["a", "b"]),
    np.array(["a", "b"], dtype=object),
    NON_CONTIGUOUS_2D,
    np.array([], dtype=np.int64),
    [1, 2, 3],
    _unaligned_int32(),
)


class NativeCallSpy:
    """Recording proxy around the real native extension module."""

    def __init__(self, native):
        self._native = native
        self.calls = []

    def __getattr__(self, name):
        attribute = getattr(self._native, name)
        if not callable(attribute):
            return attribute

        def recorded(*args, **kwargs):
            self.calls.append(name)
            return attribute(*args, **kwargs)

        return recorded

    def reset(self):
        self.calls.clear()

    def count(self, name):
        return self.calls.count(name)

    def count_suffix(self, suffix):
        return sum(1 for name in self.calls if name.endswith(suffix))


@pytest.fixture
def native_spy(monkeypatch, require_native):
    spy = NativeCallSpy(require_native)
    monkeypatch.setattr(common, "load_native", lambda: spy)
    return spy


@pytest.fixture
def strict_prep_guard(monkeypatch, prep_guard):
    """Extend the shared PrepGuard with global NumPy/estimator O(n) guards."""

    def install():
        guard = prep_guard()

        def fail(name):
            def wrapped(*args, **kwargs):
                guard.calls.append(name)
                raise AssertionError(f"unexpected Python preparation call: {name}")

            return wrapped

        monkeypatch.setattr(np, "unique", fail("np.unique"))
        monkeypatch.setattr(np, "ascontiguousarray", fail("np.ascontiguousarray"))
        from infomeasure.estimators.entropy import ordinal as ordinal_estimator_module

        for name in ("column_stack", "KDTree", "isnan", "unit_ball_volume"):
            monkeypatch.setattr(kl_estimator_module, name, fail(name))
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
        for name in ("column_stack", "KDTree"):
            monkeypatch.setattr(ksg_estimator_module, name, fail(name))
        for name in ("KDTree", "te_observations", "cte_observations"):
            monkeypatch.setattr(te_ksg_estimator_module, name, fail(name))
        for module in (te_renyi_module, te_tsallis_module):
            for name in (
                "RenyiEntropyEstimator",
                "TsallisEntropyEstimator",
            ):
                if hasattr(module, name):
                    monkeypatch.setattr(module, name, fail(name))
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
            ordinal_utils,
            "reduce_joint_space",
            fail("reduce_joint_space"),
        )
        monkeypatch.setattr(
            ordinal_utils,
            "symbolize_series",
            fail("symbolize_series"),
        )
        for bound_name in (
            "apply_along_axis",
            "argsort",
            "as_strided",
            "unique",
            "column_stack",
        ):
            monkeypatch.setattr(ordinal_utils, bound_name, fail(bound_name))
        monkeypatch.setattr(np, "copy", fail("np.copy"))
        monkeypatch.setattr(
            entropy_module.OrdinalEntropyEstimator,
            "_extract_local_values",
            fail("eager local computation"),
        )
        monkeypatch.setattr(
            estimator_base,
            "reduce_joint_space",
            fail("reduce_joint_space"),
        )
        monkeypatch.setattr(
            mi_discrete_module,
            "reduce_joint_space",
            fail("reduce_joint_space"),
        )
        monkeypatch.setattr(
            te_discrete_module,
            "reduce_joint_space",
            fail("reduce_joint_space"),
        )
        monkeypatch.setattr(
            estimator_base.Estimator,
            "_extract_local_values",
            fail("eager local computation"),
        )
        for estimator_class in (
            ENTROPY_ESTIMATOR_CLASSES
            + MI_CMI_ESTIMATOR_CLASSES
            + TE_CTE_ESTIMATOR_CLASSES
            + (
                te_kernel_module.KernelTEEstimator,
                te_kernel_module.KernelCTEEstimator,
                te_ksg_estimator_module.KSGTEEstimator,
                te_ksg_estimator_module.KSGCTEEstimator,
                te_renyi_module.RenyiTEEstimator,
                te_renyi_module.RenyiCTEEstimator,
                te_tsallis_module.TsallisTEEstimator,
                te_tsallis_module.TsallisCTEEstimator,
            )
        ):
            monkeypatch.setattr(
                estimator_class,
                "_extract_local_values",
                fail("eager local computation"),
            )
        return guard

    return install


@pytest.fixture
def forbid_local_allocation(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError(
            "unexpected local output allocation during a global-only call"
        )

    monkeypatch.setattr(entropy_adapter, "empty", fail)
    monkeypatch.setattr(mi_cmi_adapter, "empty", fail)
    monkeypatch.setattr(te_cte_adapter, "empty", fail)
    monkeypatch.setattr(expfam_kl_adapter, "empty", fail)
    monkeypatch.setattr(expfam_ksg_adapter, "empty", fail)
    monkeypatch.setattr(
        expfam_renyi_tsallis_te_cte_adapter, "empty", fail, raising=False
    )
    monkeypatch.setattr(kernel_adapter, "empty", fail)
    monkeypatch.setattr(kernel_mi_cmi_adapter, "empty", fail)
    monkeypatch.setattr(kernel_te_cte_adapter, "empty", fail)
    monkeypatch.setattr(ordinal_adapter, "empty", fail)


@pytest.mark.parametrize("approach,kwargs", ENTROPY_CASES)
def test_native_entropy_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    approach,
    kwargs,
):
    expected = _python_entropy(DATA, approach, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, value, _ = _exercise_entropy_flow(approach, kwargs, "global")

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    repeated = estimator.global_val()
    assert_allclose(repeated, value)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("approach,kwargs", LOCAL_ENTROPY_CASES)
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls", LOCAL_INTENT_EXPECTATIONS
)
def test_native_local_entropy_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    approach,
    kwargs,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global = _python_entropy(DATA, approach, **kwargs)
    expected_local = _python_entropy(DATA, approach, local=True, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_entropy_flow(
        approach, kwargs, intent
    )

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()

    assert cached_local is local_values
    assert_allclose(cached_global, global_value, atol=1e-12)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("approach,kwargs", LOCAL_ENTROPY_CASES)
@pytest.mark.parametrize("base", ["e", 2, 10, 0])
def test_native_local_first_derives_global_without_second_native_call(
    require_native,
    native_spy,
    strict_prep_guard,
    approach,
    kwargs,
    base,
):
    expected_global = _python_entropy(DATA, approach, base=base, **kwargs)
    expected_local = _python_entropy(DATA, approach, base=base, local=True, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_entropy_flow(
        approach, kwargs, "local_first", base=base
    )

    assert estimator.backend_used == "rust"
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert_allclose(local_values, expected_local)
    assert_allclose(global_value, expected_global)
    assert_allclose(global_value, float(np.mean(local_values)), rtol=1e-12, atol=1e-12)
    assert guard.calls == []


@pytest.mark.parametrize("dtype,values", SUPPORTED_DTYPE_CASES)
def test_native_entropy_supported_dtypes_zero_copy_and_no_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    dtype,
    values,
):
    data = np.array(values, dtype=dtype)
    expected = _python_entropy(data, "discrete")
    descriptor = discrete_array_descriptor(data)

    assert isinstance(descriptor, NativeArray)
    assert descriptor.address == int(data.ctypes.data)
    assert descriptor.rows == len(data)
    assert descriptor.cols == 1
    assert descriptor.dtype_code == int(dtype_code(data.dtype))
    assert descriptor.row_stride == int(data.strides[0])
    assert descriptor.col_stride == 0
    assert descriptor.owner is data

    guard = strict_prep_guard()
    native_spy.reset()
    estimator, value, _ = _exercise_entropy_flow("discrete", {}, "global", data=data)

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("approach,kwargs,data,expected_warning", WARNING_ENTROPY_CASES)
def test_native_warning_metadata_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    caplog,
    approach,
    kwargs,
    data,
    expected_warning,
):
    expected = _python_entropy(data, approach, **kwargs)
    caplog.clear()
    guard = strict_prep_guard()
    native_spy.reset()

    with caplog.at_level("WARNING"):
        estimator, value, _ = _exercise_entropy_flow(
            approach, kwargs, "global", data=data
        )

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, atol=1e-12)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert any(expected_warning in record.message for record in caplog.records)
    assert guard.calls == []


@pytest.mark.parametrize("approach,kwargs", CROSS_CASES)
def test_native_cross_entropy_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    approach,
    kwargs,
):
    expected = _python_cross(P_CROSS, Q_CROSS, approach, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, value = _exercise_cross(P_CROSS, Q_CROSS, approach, kwargs)

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("approach,kwargs", CROSS_CASES)
def test_cross_entropy_local_request_does_not_call_native_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    approach,
    kwargs,
):
    expected = _python_cross(P_CROSS, Q_CROSS, approach, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            P_CROSS,
            Q_CROSS,
            measure="cross_entropy",
            approach=approach,
            **kwargs,
        )
        value = estimator.global_val()
        with pytest.raises(UnsupportedOperation):
            estimator.local_vals()

    assert_allclose(value, expected)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("dtype,values", SUPPORTED_DTYPE_CASES)
def test_native_array_descriptor_is_zero_copy(dtype, values):
    data = np.array(values, dtype=dtype)
    descriptor = discrete_array_descriptor(data)
    group = discrete_variable_descriptor(data)
    pair = discrete_variable_descriptor((data, data))

    assert isinstance(descriptor, NativeArray)
    assert descriptor.address == int(data.ctypes.data)
    assert descriptor.rows == len(data)
    assert descriptor.cols == 1
    assert descriptor.dtype_code == int(dtype_code(data.dtype))
    assert descriptor.row_stride == int(data.strides[0])
    assert descriptor.col_stride == 0
    assert descriptor.owner is data
    assert isinstance(group, NativeGroup)
    assert group.wire == (descriptor.wire,)
    assert isinstance(pair, NativeGroup)
    assert len(pair.wire) == 2
    assert pair.wire[0] == descriptor.wire
    assert pair.wire[1] == descriptor.wire
    assert pair.arrays[0].owner is data
    assert pair.arrays[1].owner is data


@pytest.mark.parametrize("values", UNSUPPORTED_DESCRIPTOR_INPUTS)
def test_native_descriptor_rejects_unsupported_inputs(values):
    assert isinstance(discrete_array_descriptor(values), DescriptorRejection)
    assert isinstance(discrete_variable_descriptor(values), DescriptorRejection)
    group = discrete_variable_descriptor((DATA, values))
    assert isinstance(group, DescriptorRejection)


def test_strided_and_joint_descriptors_have_final_wire_semantics():
    descriptor = discrete_array_descriptor(STRIDED_DATA)
    assert isinstance(descriptor, NativeArray)
    assert descriptor.rows == len(STRIDED_DATA)
    assert descriptor.cols == 1
    assert descriptor.row_stride == 8
    assert descriptor.col_stride == 0
    assert descriptor.wire[4] == 8
    assert descriptor.wire[5] == 0
    joint_group = discrete_variable_descriptor(JOINT_GROUP_DATA)
    assert isinstance(joint_group, NativeGroup)
    assert len(joint_group.wire) == 2
    matrix_group = discrete_variable_descriptor(MATRIX_GROUP_DATA)
    assert isinstance(matrix_group, NativeGroup)
    assert matrix_group.rows == 4
    assert matrix_group.column_count == 2
    assert matrix_group.wire[0][2] == 2


@pytest.mark.parametrize(
    "data",
    [STRIDED_DATA, JOINT_GROUP_DATA, MATRIX_GROUP_DATA],
    ids=["strided", "joint", "matrix"],
)
def test_native_strided_and_joint_descriptor_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    data,
):
    expected_global = _python_entropy(data, "discrete")
    expected_local = _python_entropy(data, "discrete", local=True)
    guard = strict_prep_guard()
    native_spy.reset()
    estimator, global_value, local_values = _exercise_entropy_flow(
        "discrete", {}, "local_first", data=data
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global)
    assert_allclose(local_values, expected_local)
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


def _python_mi_cmi(measure, approach, *, base="e", local=False, cond=MI_Z, **kwargs):
    extra = {"cond": cond} if measure == "cmi" else {}
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            MI_X,
            MI_Y,
            measure=measure,
            approach=approach,
            base=base,
            **extra,
            **kwargs,
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _mi_cmi_estimator(measure, approach, *, base="e", cond=MI_Z, **kwargs):
    extra = {"cond": cond} if measure == "cmi" else {}
    return im.estimator(
        MI_X,
        MI_Y,
        measure=measure,
        approach=approach,
        base=base,
        **extra,
        **kwargs,
    )


def _exercise_mi_cmi_flow(measure, approach, kwargs, flow, *, base="e", cond=MI_Z):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _mi_cmi_estimator(measure, approach, base=base, cond=cond, **kwargs)
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
    raise ValueError(f"Unknown flow: {flow!r}")


@pytest.mark.parametrize("measure,approach,kwargs", MI_CMI_CASES)
def test_native_mi_cmi_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    measure,
    approach,
    kwargs,
):
    expected = _python_mi_cmi(measure, approach, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, value, _ = _exercise_mi_cmi_flow(measure, approach, kwargs, "global")

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, atol=1e-12)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    repeated = estimator.global_val()
    assert_allclose(repeated, value, atol=1e-12)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("measure,approach,kwargs", MI_CMI_LOCAL_CASES)
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls", LOCAL_INTENT_EXPECTATIONS
)
def test_native_mi_cmi_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    approach,
    kwargs,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global = _python_mi_cmi(measure, approach, **kwargs)
    expected_local = _python_mi_cmi(measure, approach, local=True, **kwargs)[1]
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_mi_cmi_flow(
        measure, approach, kwargs, intent
    )

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()

    assert cached_local is local_values
    assert_allclose(cached_global, global_value, atol=1e-12)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("measure,approach,kwargs", MI_CMI_LOCAL_CASES)
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_native_mi_cmi_local_first_derives_global_without_second_native_call(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    approach,
    kwargs,
    base,
):
    expected_global = _python_mi_cmi(measure, approach, base=base, **kwargs)
    expected_local = _python_mi_cmi(measure, approach, base=base, local=True, **kwargs)[
        1
    ]
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_mi_cmi_flow(
        measure, approach, kwargs, "local_first", base=base
    )

    assert estimator.backend_used == "rust"
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(
        global_value,
        float(np.mean(local_values)),
        rtol=1e-12,
        atol=1e-12,
    )
    assert guard.calls == []


def _python_mi_cmi_arrays(measure, approach, arrays, cond, **kwargs):
    extra = dict(kwargs)
    if measure == "cmi":
        extra["cond"] = cond
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays, measure=measure, approach=approach, base="e", **extra
        )
        return estimator.global_val(), estimator.local_vals()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_mi_cmi_strided_mixed_and_wide_descriptor_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
):
    arrays = (
        np.array([-3, 99, 0, 99, 7, 99, -3, 99, 0, 99, 7, 99], dtype=np.int16)[::2],
        np.array([0, 2**63, 2**64 - 1, 0, 2**63, 1], dtype=np.uint64),
    )
    cond = np.array(
        [True, False, False, True, True, False, False, True, True, False, False, True],
        dtype=np.bool_,
    )[::2]
    expected_global, expected_local = _python_mi_cmi_arrays(
        measure, "shrink", arrays, cond
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        extra = {"cond": cond} if measure == "cmi" else {}
        estimator = im.estimator(
            *arrays, measure=measure, approach="shrink", base="e", **extra
        )
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


@pytest.mark.parametrize(
    "measure,approach,arrays,cond,kwargs,needle",
    [
        (
            "mi",
            "ansb",
            (MI_X, MI_Y),
            None,
            {"undersampled": 0.1},
            "Data is not sufficiently undersampled",
        ),
        (
            "cmi",
            "ansb",
            (MI_X, MI_Y),
            MI_Z,
            {"undersampled": 0.1},
            "Data is not sufficiently undersampled",
        ),
        (
            "mi",
            "chao_wang_jost",
            (np.zeros(len(MI_X), dtype=np.int64), MI_Y),
            None,
            {},
            "There are no singletons and doubletons",
        ),
        (
            "cmi",
            "chao_wang_jost",
            (MI_X, MI_Y),
            np.zeros(len(MI_X), dtype=np.int64),
            {},
            "There are no singletons and doubletons",
        ),
    ],
)
def test_native_mi_cmi_warning_metadata_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    caplog,
    measure,
    approach,
    arrays,
    cond,
    kwargs,
    needle,
):
    guard = strict_prep_guard()
    native_spy.reset()
    caplog.clear()
    with caplog.at_level("WARNING"), warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _mi_cmi_estimator(measure, approach, base="e", cond=cond, **kwargs)
        estimator.global_val()
    assert estimator.backend_used == "rust"
    assert any(needle in record.getMessage() for record in caplog.records)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize(
    "cond",
    [JOINT_COND_2D, JOINT_COND_TUPLE],
    ids=["2d", "tuple"],
)
def test_native_cmi_mle_joint_condition_construction_avoids_reduce(
    require_native,
    native_spy,
    strict_prep_guard,
    cond,
):
    expected_global, expected_local = _python_mi_cmi(
        "cmi", "discrete", base=2, local=True, cond=cond
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            MI_X,
            MI_Y,
            measure="cmi",
            approach="discrete",
            cond=cond,
            base=2,
        )
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert estimator._cond_cache is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_mi_cmi_fallback_paths_make_no_native_calls(
    require_native, native_spy, caplog, measure
):
    extra = {"cond": np.array(MI_Z)} if measure == "cmi" else {}
    unsupported = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    native_spy.reset()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            unsupported,
            MI_Y,
            measure=measure,
            approach="shrink",
            base="e",
            **extra,
        )
        estimator.global_val()
    assert estimator.backend_used == "python"
    assert native_spy.calls == []
    assert any(
        "does not support label dtype" in record.getMessage()
        for record in caplog.records
    )

    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            unsupported,
            MI_Y,
            measure=measure,
            approach="shrink",
            base="e",
            **extra,
        ).global_val()
    assert native_spy.calls == []


def _python_te_cte(measure, approach, *, base="e", local=False, cond=TE_COND, **kwargs):
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            TE_SOURCE,
            TE_DEST,
            measure=measure,
            approach=approach,
            base=base,
            **extra,
            **kwargs,
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _te_cte_estimator(measure, approach, *, base="e", cond=TE_COND, **kwargs):
    extra = {"cond": cond} if measure == "cte" else {}
    return im.estimator(
        TE_SOURCE,
        TE_DEST,
        measure=measure,
        approach=approach,
        base=base,
        **extra,
        **kwargs,
    )


def _exercise_te_cte_flow(
    measure, approach, kwargs, flow, *, base="e", cond=TE_COND, history=None
):
    extra = dict(history or {})
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _te_cte_estimator(
            measure, approach, base=base, cond=cond, **extra, **kwargs
        )
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
    raise ValueError(f"Unknown flow: {flow!r}")


@pytest.mark.parametrize("measure,approach,kwargs", TE_CTE_CASES)
def test_native_te_cte_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    measure,
    approach,
    kwargs,
):
    expected = _python_te_cte(measure, approach, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, value, _ = _exercise_te_cte_flow(measure, approach, kwargs, "global")

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, atol=1e-12)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    repeated = estimator.global_val()
    assert_allclose(repeated, value, atol=1e-12)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("measure,approach,kwargs", TE_CTE_LOCAL_CASES)
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls", LOCAL_INTENT_EXPECTATIONS
)
def test_native_te_cte_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    approach,
    kwargs,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global = _python_te_cte(measure, approach, **kwargs)
    expected_local = _python_te_cte(measure, approach, local=True, **kwargs)[1]
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_te_cte_flow(
        measure, approach, kwargs, intent
    )

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert local_values.shape == (len(TE_SOURCE) - 1,)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert_allclose(cached_global, global_value, atol=1e-12)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("measure,approach,kwargs", TE_CTE_LOCAL_CASES)
@pytest.mark.parametrize("base", ["e", 2, 10])
@pytest.mark.parametrize(
    "history",
    [
        {},
        {"src_hist_len": 2, "dest_hist_len": 2, "cond_hist_len": 2, "step_size": 2},
    ],
)
def test_native_te_cte_local_first_derives_global_without_second_native_call(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    approach,
    kwargs,
    base,
    history,
):
    expected_global = _python_te_cte(measure, approach, base=base, **history, **kwargs)
    expected_local = _python_te_cte(
        measure, approach, base=base, local=True, **history, **kwargs
    )[1]
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_te_cte_flow(
        measure, approach, kwargs, "local_first", base=base, history=history
    )

    max_hist = max(
        history.get("src_hist_len", 1),
        history.get("dest_hist_len", 1),
        history.get("cond_hist_len", 1) if measure == "cte" else 1,
    )
    step = history.get("step_size", 1)
    expected_length = (len(TE_SOURCE) - max_hist * step + step - 1) // step
    assert estimator.backend_used == "rust"
    assert local_values.dtype == np.float64
    assert local_values.shape == (expected_length,)
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(global_value, float(np.mean(local_values)), rtol=1e-12, atol=1e-12)
    assert guard.calls == []


@pytest.mark.parametrize(
    "measure,approach,arrays,cond,kwargs,needle",
    [
        (
            "te",
            "ansb",
            (TE_SOURCE, TE_DEST),
            None,
            {"undersampled": 0.1},
            "Data is not sufficiently undersampled",
        ),
        (
            "cte",
            "ansb",
            (TE_SOURCE, TE_DEST),
            TE_COND,
            {"undersampled": 0.1},
            "Data is not sufficiently undersampled",
        ),
        (
            "te",
            "chao_wang_jost",
            (np.zeros(len(TE_SOURCE), dtype=np.int64), TE_DEST),
            None,
            {},
            "There are no singletons and doubletons",
        ),
        (
            "cte",
            "chao_wang_jost",
            (TE_SOURCE, TE_DEST),
            np.zeros(len(TE_SOURCE), dtype=np.int64),
            {},
            "There are no singletons and doubletons",
        ),
    ],
)
def test_native_te_cte_warning_metadata_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    caplog,
    measure,
    approach,
    arrays,
    cond,
    kwargs,
    needle,
):
    guard = strict_prep_guard()
    native_spy.reset()
    caplog.clear()
    extra = {"cond": cond} if measure == "cte" else {}
    with caplog.at_level("WARNING"), warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays,
            measure=measure,
            approach=approach,
            base="e",
            **extra,
            **kwargs,
        )
        estimator.global_val()
    assert estimator.backend_used == "rust"
    assert any(needle in record.getMessage() for record in caplog.records)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize(
    "cond",
    [
        TE_JOINT_COND_2D,
        TE_JOINT_COND_TUPLE,
    ],
    ids=["2d", "tuple"],
)
def test_native_cte_joint_condition_construction_avoids_reduce(
    require_native,
    native_spy,
    strict_prep_guard,
    cond,
):
    expected_global = _python_te_cte("cte", "discrete", cond=cond, base=2)
    expected_local = _python_te_cte("cte", "discrete", cond=cond, base=2, local=True)[1]
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            TE_SOURCE,
            TE_DEST,
            measure="cte",
            approach="discrete",
            cond=cond,
            base=2,
        )
        global_value = estimator.global_val()
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert estimator._cond_cache is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_te_cte_strided_mixed_and_wide_descriptor_paths_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
):
    arrays = (
        np.array([-3, 99, 0, 99, 7, 99, -3, 99, 0, 99, 7, 99, 1, 99], dtype=np.int16)[
            ::2
        ],
        np.array([0, 2**63, 2**64 - 1, 0, 2**63, 1, 0], dtype=np.uint64),
    )
    cond = np.array([True, False] * 7, dtype=np.bool_)[::2]
    extra = {"cond": cond} if measure == "cte" else {}
    expected_global, expected_local = _python_te_cte_ref_arrays(
        measure, "shrink", arrays, cond
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays,
            measure=measure,
            approach="shrink",
            base="e",
            **extra,
        )
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, atol=1e-12)
    assert_allclose(global_value, expected_global, atol=1e-12)
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


def _python_te_cte_ref_arrays(measure, approach, arrays, cond):
    extra = {"cond": cond} if measure == "cte" else {}
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *arrays, measure=measure, approach=approach, base="e", **extra
        )
        return estimator.global_val(), estimator.local_vals()


@pytest.mark.parametrize("measure", ["te", "cte"])
def test_native_te_cte_fallback_paths_make_no_native_calls(
    require_native, native_spy, caplog, measure
):
    source = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0], dtype=np.float64)
    dest = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    cond = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    extra = {"cond": cond} if measure == "cte" else {}
    native_spy.reset()
    caplog.clear()
    with caplog.at_level("WARNING"), im.backend("auto"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            source, dest, measure=measure, approach="shrink", base="e", **extra
        )
        estimator.global_val()
    assert estimator.backend_used == "python"
    assert native_spy.calls == []
    assert any(
        "does not support label dtype" in record.getMessage()
        for record in caplog.records
    )
    with im.backend("rust"), pytest.raises(UnsupportedBackendOperationError):
        im.estimator(
            source, dest, measure=measure, approach="shrink", base="e", **extra
        ).global_val()
    assert native_spy.calls == []


# --- Ordinal continuous operations ----------------------------------------

ORDINAL_DATA = np.array(
    [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 4.0, 2.0], dtype=np.float64
)
ORDINAL_CROSS_Q = np.array(
    [2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 2.0, 3.0, 1.0], dtype=np.float64
)


def _python_ordinal_local(data=ORDINAL_DATA, *, local=False, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data,
            measure="h",
            approach="ordinal",
            base=base,
            **kwargs,
        )
        if local:
            return estimator.local_vals()
        return estimator.global_val()


def test_native_ordinal_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
):
    expected = _python_ordinal_local(embedding_dim=3, stable=True)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            ORDINAL_DATA, measure="h", approach="ordinal", embedding_dim=3, stable=True
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_ordinal_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    expected_global = _python_ordinal_local(embedding_dim=3, stable=True)
    expected_local = _python_ordinal_local(local=True, embedding_dim=3, stable=True)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            ORDINAL_DATA, measure="h", approach="ordinal", embedding_dim=3, stable=True
        )
        if intent == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
        else:
            local_values = estimator.local_vals()
            global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local)
    assert_allclose(global_value, expected_global)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize(
    "data",
    [
        np.array([1.0, 9.0, 2.0, 9.0, 1.0, 9.0, 3.0, 9.0, 2.0, 9.0, 1.0])[::2],
        np.array([1, 9, 2, 9, 1, 9, 3, 9, 2, 9, 1], dtype=np.int32)[::2],
    ],
)
def test_native_ordinal_strided_descriptor_paths_avoid_prep(
    require_native, native_spy, strict_prep_guard, data
):
    expected = _python_ordinal_local(data, embedding_dim=3, stable=True, local=True)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="ordinal", embedding_dim=3, stable=True
        )
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected)
    assert native_spy.count_suffix("_local") == 1
    assert native_spy.count_suffix("_global") == 0
    assert guard.calls == []


def test_native_ordinal_cross_paths_avoid_prep(
    require_native, native_spy, strict_prep_guard
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.cross_entropy(
            ORDINAL_DATA,
            ORDINAL_CROSS_Q,
            approach="ordinal",
            embedding_dim=3,
            stable=True,
        )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            ORDINAL_DATA,
            ORDINAL_CROSS_Q,
            measure="cross_entropy",
            approach="ordinal",
            embedding_dim=3,
            stable=True,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


KERNEL_TE_SOURCE = np.array(
    [0.1, 0.8, -0.3, 0.5, 1.2, 0.2, -0.6, 0.9, 0.4, -0.1, 0.7, 0.3],
    dtype=np.float64,
)
KERNEL_TE_DEST = np.array(
    [-0.2, 0.4, 0.1, 0.9, -0.5, 0.8, 0.2, -0.4, 0.7, 0.3, -0.1, 0.6],
    dtype=np.float64,
)
KERNEL_TE_COND = np.array(
    [0.3, -0.4, 0.6, 0.1, 0.5, -0.2, 0.8, 0.0, -0.5, 0.2, 0.9, -0.3],
    dtype=np.float64,
)
KERNEL_TE_MATRIX_SOURCE = np.column_stack((KERNEL_TE_SOURCE, KERNEL_TE_DEST))
KERNEL_TE_MATRIX_DEST = np.column_stack((KERNEL_TE_DEST, KERNEL_TE_COND))
KERNEL_TE_MATRIX_COND = np.column_stack((KERNEL_TE_COND, KERNEL_TE_SOURCE))
KERNEL_TE_CTE_CASES = (
    ("te", (KERNEL_TE_SOURCE, KERNEL_TE_DEST), None),
    ("cte", (KERNEL_TE_SOURCE, KERNEL_TE_DEST), KERNEL_TE_COND),
    (
        "te",
        (KERNEL_TE_MATRIX_SOURCE, KERNEL_TE_MATRIX_DEST),
        None,
    ),
    (
        "cte",
        (KERNEL_TE_MATRIX_SOURCE, KERNEL_TE_MATRIX_DEST),
        KERNEL_TE_MATRIX_COND,
    ),
)


def _kernel_te_cte_estimator(measure, data, cond, *, base="e", **kwargs):
    extra = {"cond": cond} if measure == "cte" else {}
    return im.estimator(
        *data,
        measure=measure,
        approach="kernel",
        base=base,
        **extra,
        **kwargs,
    )


def _kernel_te_cte_cond(measure):
    return KERNEL_TE_COND if measure == "cte" else None


def _python_kernel_te_cte(measure, data, cond, *, base="e", local=False, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _kernel_te_cte_estimator(measure, data, cond, base=base, **kwargs)
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _exercise_kernel_te_cte_flow(measure, data, cond, kwargs, flow, base="e"):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _kernel_te_cte_estimator(measure, data, cond, base=base, **kwargs)
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
    raise ValueError(f"Unknown flow: {flow!r}")


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
def test_native_kernel_te_cte_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    measure,
    kernel,
):
    cond = _kernel_te_cte_cond(measure)
    data = (KERNEL_TE_SOURCE, KERNEL_TE_DEST)
    kwargs = dict(bandwidth=0.8, kernel=kernel)
    expected = _python_kernel_te_cte(measure, data, cond, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, value, _ = _exercise_kernel_te_cte_flow(
        measure, data, cond, kwargs, "global"
    )

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    repeated = estimator.global_val()
    assert_allclose(repeated, value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls", LOCAL_INTENT_EXPECTATIONS
)
def test_native_kernel_te_cte_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    kernel,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    cond = _kernel_te_cte_cond(measure)
    data = (KERNEL_TE_SOURCE, KERNEL_TE_DEST)
    kwargs = dict(bandwidth=0.8, kernel=kernel, base=2)
    expected_global, expected_local = _python_kernel_te_cte(
        measure, data, cond, local=True, **kwargs
    )
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_kernel_te_cte_flow(
        measure, data, cond, dict(bandwidth=0.8, kernel=kernel), intent, base=2
    )

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (len(KERNEL_TE_SOURCE) - 1,)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert_allclose(cached_global, global_value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["te", "cte"])
@pytest.mark.parametrize("base", ["e", 2, 10])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"src_hist_len": 2, "dest_hist_len": 2, "cond_hist_len": 2, "step_size": 2},
    ],
)
def test_native_kernel_te_cte_local_first_derives_global_and_shape(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    base,
    settings,
):
    cond = _kernel_te_cte_cond(measure)
    data = (KERNEL_TE_SOURCE, KERNEL_TE_DEST)
    kwargs = {"bandwidth": 0.8, "kernel": "box", **settings}
    expected_global, expected_local = _python_kernel_te_cte(
        measure, data, cond, base=base, local=True, **kwargs
    )
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_kernel_te_cte_flow(
        measure, data, cond, kwargs, "local_first", base=base
    )

    max_hist = max(
        settings.get("src_hist_len", 1),
        settings.get("dest_hist_len", 1),
        settings.get("cond_hist_len", 1) if measure == "cte" else 1,
    )
    step = settings.get("step_size", 1)
    expected_length = (len(KERNEL_TE_SOURCE) - max_hist * step + step - 1) // step
    assert estimator.backend_used == "rust"
    assert local_values.dtype == np.float64
    assert local_values.shape == (expected_length,)
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(global_value, float(np.mean(local_values)), rtol=1e-12, atol=1e-12)
    assert guard.calls == []


@pytest.mark.parametrize("measure,kernel", [("te", "box"), ("cte", "box")])
def test_native_kernel_te_cte_multivariate_strided_descriptors_avoid_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    kernel,
):
    cond = _kernel_te_cte_cond(measure)
    data = (KERNEL_TE_MATRIX_SOURCE, KERNEL_TE_MATRIX_DEST)
    kwargs = {"bandwidth": 1.1, "kernel": kernel}
    expected_global, expected_local = _python_kernel_te_cte(
        measure, data, cond, local=True, **kwargs
    )
    guard = strict_prep_guard()
    native_spy.reset()
    estimator, global_value, local_values = _exercise_kernel_te_cte_flow(
        measure, data, cond, kwargs, "global_then_local"
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


def test_structural_prep_guard_catches_reintroduced_te_embedding(
    strict_prep_guard,
):
    guard = strict_prep_guard()
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: te_observations"
    ):
        te_kernel_module.te_observations(KERNEL_TE_SOURCE, KERNEL_TE_DEST)
    assert "te_observations" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: KDTree"
    ):
        from infomeasure.estimators.utils import kde as kde_module

        kde_module.KDTree(np.zeros((2, 2)))
    assert "KDTree" in guard.calls
    guard.calls.clear()


def test_structural_prep_guard_catches_reintroduced_python_symbolization(
    strict_prep_guard,
):
    from infomeasure.estimators.entropy import ordinal as entropy_ordinal_module

    guard = strict_prep_guard()
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: symbolize_series"
    ):
        entropy_ordinal_module.symbolize_series(ORDINAL_DATA, 3)
    assert "symbolize_series" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: apply_along_axis"
    ):
        ordinal_utils.apply_along_axis(lambda row: row, 1, np.zeros((2, 2)))
    assert "apply_along_axis" in guard.calls
    guard.calls.clear()


# --- Native kernel entropy structure --------------------------------------


KERNEL_DATA = np.array(
    [0.1, 0.9, 0.2, 1.4, -0.3, 0.5, 0.7, -0.8, 1.1, 0.0, 0.4, 0.6],
    dtype=np.float64,
)
KERNEL_OTHER = np.array(
    [-0.4, 0.3, 0.8, 0.1, 1.2, -0.7, 0.2, 0.9, -0.1, 0.5, 0.4, -0.2],
    dtype=np.float64,
)


def _python_kernel_entropy(data, *, local=False, kernel="box", base="e"):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data,
            measure="h",
            approach="kernel",
            bandwidth=0.6,
            kernel=kernel,
            base=base,
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize(
    "data",
    [KERNEL_DATA, (KERNEL_DATA, KERNEL_OTHER)],
    ids=["1d", "joint-tuple"],
)
def test_native_kernel_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    kernel,
    data,
):
    expected = _python_kernel_entropy(data, kernel=kernel)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data,
            measure="h",
            approach="kernel",
            bandwidth=0.6,
            kernel=kernel,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    assert estimator.global_val() == value
    assert native_spy.count_suffix("_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_native_kernel_local_first_paths_avoid_prep_and_second_global(
    require_native,
    native_spy,
    strict_prep_guard,
    kernel,
    base,
):
    expected_global, expected_local = _python_kernel_entropy(
        (KERNEL_DATA, KERNEL_OTHER), local=True, kernel=kernel, base=base
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            (KERNEL_DATA, KERNEL_OTHER),
            measure="h",
            approach="kernel",
            bandwidth=0.6,
            kernel=kernel,
            base=base,
        )
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 0
    assert native_spy.count_suffix("_local") == 1
    assert guard.calls == []


# --- Native kernel MI/CMI structure ---------------------------------------


KERNEL_THIRD = np.array(
    [0.3, -0.1, 0.7, 0.2, -0.5, 0.8, -0.2, 0.4, 0.6, -0.6, 0.1, 0.9],
    dtype=np.float64,
)
KERNEL_MATRIX_1 = np.column_stack((KERNEL_DATA, KERNEL_OTHER))
KERNEL_MATRIX_2 = np.column_stack((KERNEL_OTHER, KERNEL_THIRD))
KERNEL_MATRIX_COND = np.column_stack((KERNEL_THIRD, KERNEL_DATA))


def _python_kernel_mi_cmi(
    measure,
    data,
    *,
    cond=None,
    kernel="box",
    base="e",
    local=False,
):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.6,
            kernel=kernel,
            base=base,
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("shape", ["1d", "2d"])
def test_native_kernel_mi_cmi_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    measure,
    kernel,
    shape,
):
    if shape == "1d":
        data = (KERNEL_DATA, KERNEL_OTHER)
        cond = KERNEL_THIRD if measure == "cmi" else None
    else:
        data = (KERNEL_MATRIX_1, KERNEL_MATRIX_2)
        cond = KERNEL_MATRIX_COND if measure == "cmi" else None
    expected = _python_kernel_mi_cmi(measure, data, cond=cond, kernel=kernel)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.6,
            kernel=kernel,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    global_name = "kernel_mi_global" if measure == "mi" else "kernel_cmi_global"
    local_name = "kernel_mi_local" if measure == "mi" else "kernel_cmi_local"
    assert native_spy.count(global_name) == 1
    assert native_spy.count(local_name) == 0
    assert guard.calls == []

    assert estimator.global_val() == value
    assert native_spy.count(global_name) == 1
    assert native_spy.count(local_name) == 0
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["mi", "cmi"])
@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_native_kernel_mi_cmi_local_first_paths_avoid_prep_and_second_global(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    kernel,
    base,
):
    data = (KERNEL_DATA, KERNEL_OTHER)
    cond = KERNEL_THIRD if measure == "cmi" else None
    expected_global, expected_local = _python_kernel_mi_cmi(
        measure, data, cond=cond, kernel=kernel, base=base, local=True
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.6,
            kernel=kernel,
            base=base,
        )
        local_values = estimator.local_vals()
        global_value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    global_name = "kernel_mi_global" if measure == "mi" else "kernel_cmi_global"
    local_name = "kernel_mi_local" if measure == "mi" else "kernel_cmi_local"
    assert native_spy.count(global_name) == 0
    assert native_spy.count(local_name) == 1
    assert guard.calls == []


@pytest.mark.parametrize("measure", ["mi", "cmi"])
def test_native_kernel_mi_cmi_global_then_local_structural_flow(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
):
    data = (KERNEL_DATA, KERNEL_OTHER)
    cond = KERNEL_THIRD if measure == "cmi" else None
    expected_global, expected_local = _python_kernel_mi_cmi(
        measure, data, cond=cond, kernel="box", base=2, local=True
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="kernel",
            cond=cond,
            bandwidth=0.6,
            kernel="box",
            base=2,
        )
        global_value = estimator.global_val()
        assert estimator.res_local is None
        local_values = estimator.local_vals()
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    global_name = "kernel_mi_global" if measure == "mi" else "kernel_cmi_global"
    local_name = "kernel_mi_local" if measure == "mi" else "kernel_cmi_local"
    assert native_spy.count(global_name) == 1
    assert native_spy.count(local_name) == 1
    assert guard.calls == []

    cached_local = estimator.local_vals()
    assert cached_local is local_values
    assert estimator.global_val() == pytest.approx(global_value)
    assert native_spy.count(global_name) == 1
    assert native_spy.count(local_name) == 1
    assert guard.calls == []


# --- Native KL entropy/cross-entropy structure ----------------------------


def _python_kl_entropy(data, *, base="e", local=False, **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="kl", base=base, noise_level=0, **kwargs
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _python_kl_cross(p, q, *, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.cross_entropy(p, q, approach="kl", base=base, noise_level=0, **kwargs)


def _kl_entropy_flow(data, kwargs, flow, *, base="e"):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            data, measure="h", approach="kl", base=base, noise_level=0, **kwargs
        )
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
    raise ValueError(f"Unknown flow: {flow!r}")


@pytest.mark.parametrize(
    "data",
    [KERNEL_DATA, (KERNEL_DATA, KERNEL_OTHER)],
    ids=["1d", "joint-tuple"],
)
def test_native_kl_entropy_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    monkeypatch,
    data,
):
    expected = _python_kl_entropy(data, k=3)
    guard = strict_prep_guard()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python KL calculation")

    kl_class = kl_estimator_module.KozachenkoLeonenkoEntropyEstimator
    monkeypatch.setattr(kl_class, "_simple_entropy", fail)
    monkeypatch.setattr(kl_class, "_joint_entropy", fail)
    native_spy.reset()
    estimator, value, _ = _kl_entropy_flow(data, {"k": 3}, "global")
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    assert estimator.global_val() == value
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls", LOCAL_INTENT_EXPECTATIONS
)
@pytest.mark.parametrize("base", ["e", 2, 10])
def test_native_kl_entropy_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    intent,
    expected_global_calls,
    expected_local_calls,
    base,
):
    data = (KERNEL_DATA, KERNEL_OTHER)
    expected_global, expected_local = _python_kl_entropy(
        data, k=3, base=base, local=True
    )
    guard = strict_prep_guard()
    native_spy.reset()
    estimator, global_value, local_values = _kl_entropy_flow(
        data, {"k": 3}, intent, base=base
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert_allclose(cached_global, global_value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


def test_native_kl_cross_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    monkeypatch,
):
    expected = _python_kl_cross(KERNEL_DATA, KERNEL_OTHER, k=3, base=2)
    guard = strict_prep_guard()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python KL calculation")

    monkeypatch.setattr(
        kl_estimator_module.KozachenkoLeonenkoEntropyEstimator,
        "_cross_entropy",
        fail,
    )
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            KERNEL_DATA,
            KERNEL_OTHER,
            measure="cross_entropy",
            approach="kl",
            base=2,
            k=3,
            noise_level=0,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_structural_prep_guard_catches_reintroduced_kl_python_path(strict_prep_guard):
    guard = strict_prep_guard()
    estimator = im.estimator(
        KERNEL_DATA, measure="h", approach="kl", k=3, noise_level=0
    )
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: KDTree"
    ):
        kl_estimator_module.KDTree(estimator.data[0])
    assert "KDTree" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: column_stack"
    ):
        kl_estimator_module.column_stack((KERNEL_DATA, KERNEL_OTHER))
    assert "column_stack" in guard.calls
    guard.calls.clear()


def test_structural_prep_guard_catches_reintroduced_renyi_tsallis_python_path(
    strict_prep_guard,
):
    guard = strict_prep_guard()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: calculate_common_entropy_components",
    ):
        renyi_estimator_module.calculate_common_entropy_components(None, 1)
    assert "calculate_common_entropy_components" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: exponential_family_iq",
    ):
        tsallis_estimator_module.exponential_family_iq(
            None, None, None, None, None, None
        )
    assert "exponential_family_iq" in guard.calls
    guard.calls.clear()


# --- Rényi / Tsallis continuous operations --------------------------------

RENYI_TSALLIS_DATA = np.array(
    [0.1, 0.7, -0.4, 1.3, 0.2, -0.9, 2.1, 0.5, 1.7, -0.3, 0.9, 1.1, 2.4, -1.2],
    dtype=np.float64,
)
RENYI_TSALLIS_P = np.array([0.1, 0.4, -0.2, 0.9, 1.3, -0.5, 1.8, 0.2], dtype=np.float64)
RENYI_TSALLIS_Q = np.array(
    [0.2, 0.5, -0.1, 0.8, 1.1, -0.7, 1.6, 0.3, 2.0, -0.9, 0.6], dtype=np.float64
)
RENYI_TSALLIS_CASES = (
    ("renyi", {"alpha": 1.5}),
    ("renyi", {"alpha": 1.0}),
    ("tsallis", {"q": 1.5}),
    ("tsallis", {"q": 1.0}),
)


@pytest.mark.parametrize("approach,kwargs", RENYI_TSALLIS_CASES)
def test_native_renyi_tsallis_entropy_global_avoids_prep_and_caches(
    require_native, native_spy, strict_prep_guard, approach, kwargs
):
    expected = _python_entropy(RENYI_TSALLIS_DATA, approach, base=2, k=3, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            RENYI_TSALLIS_DATA, measure="h", approach=approach, base=2, k=3, **kwargs
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count(f"{approach}_entropy_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []
    assert estimator.global_val() == pytest.approx(value)
    assert native_spy.count(f"{approach}_entropy_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("approach,kwargs", RENYI_TSALLIS_CASES)
def test_native_renyi_tsallis_cross_global_avoids_prep(
    require_native, native_spy, strict_prep_guard, approach, kwargs
):
    expected = _python_cross(
        RENYI_TSALLIS_P, RENYI_TSALLIS_Q, approach, base=2, k=2, **kwargs
    )
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            RENYI_TSALLIS_P,
            RENYI_TSALLIS_Q,
            measure="cross_entropy",
            approach=approach,
            base=2,
            k=2,
            **kwargs,
        )
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count(f"{approach}_cross_entropy_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


# --- KSG MI/CMI continuous operations -------------------------------------

_KSG_RNG = np.random.default_rng(20261229)
KSG_X = _KSG_RNG.normal(size=14)
KSG_Y = 0.6 * KSG_X + _KSG_RNG.normal(scale=0.7, size=14)
KSG_Z = -0.4 * KSG_X + _KSG_RNG.normal(scale=0.8, size=14)
KSG_MATRIX_X = np.column_stack((KSG_X, KSG_Y))
KSG_MATRIX_Y = np.column_stack((KSG_Y, KSG_Z))
KSG_MATRIX_Z = np.column_stack((KSG_Z, KSG_X))
KSG_CASES = (
    ("mi", (KSG_X, KSG_Y), None),
    ("mi", (KSG_X, KSG_Y, KSG_Z), None),
    ("mi", (KSG_MATRIX_X, KSG_MATRIX_Y), None),
    ("cmi", (KSG_X, KSG_Y), KSG_Z),
    ("cmi", (KSG_MATRIX_X, KSG_MATRIX_Y), KSG_MATRIX_Z),
)


def _python_ksg(measure, data, cond, *, base="e", local=False, **kwargs):
    extra = {"cond": cond} if measure in ("cmi", "cte") else {}
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = im.estimator(
            *data,
            measure=measure,
            approach="ksg",
            base=base,
            **extra,
            **kwargs,
        )
        if local:
            return estimator.global_val(), estimator.local_vals()
        return estimator.global_val()


def _ksg_estimator(measure, data, cond, *, base="e", **kwargs):
    extra = {"cond": cond} if measure in ("cmi", "cte") else {}
    return im.estimator(
        *data,
        measure=measure,
        approach="ksg",
        base=base,
        **extra,
        **kwargs,
    )


def _exercise_ksg_flow(measure, data, cond, kwargs, flow, base="e"):
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _ksg_estimator(measure, data, cond, base=base, **kwargs)
        if flow == "global":
            return estimator, estimator.global_val(), None
        if flow == "local":
            local_values = estimator.local_vals()
            return estimator, estimator.res_global, local_values
        if flow == "local_first":
            local_values = estimator.local_vals()
            return estimator, estimator.global_val(), local_values
        if flow == "global_then_local":
            global_value = estimator.global_val()
            local_values = estimator.local_vals()
            return estimator, global_value, local_values
    raise ValueError(f"Unknown flow: {flow!r}")


@pytest.mark.parametrize("measure,data,cond", KSG_CASES)
def test_native_ksg_mi_cmi_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    measure,
    data,
    cond,
):
    kwargs = {"k": 3, "ksg_id": 1, "minkowski_p": 2, "noise_level": 0}
    expected = _python_ksg(measure, data, cond, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, value, _ = _exercise_ksg_flow(measure, data, cond, kwargs, "global")

    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    repeated = estimator.global_val()
    assert_allclose(repeated, value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("measure,data,cond", KSG_CASES)
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_ksg_mi_cmi_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    data,
    cond,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    kwargs = {"k": 3, "ksg_id": 2, "minkowski_p": 2, "noise_level": 0}
    expected_global, expected_local = _python_ksg(
        measure, data, cond, base=2, local=True, **kwargs
    )
    guard = strict_prep_guard()
    native_spy.reset()

    estimator, global_value, local_values = _exercise_ksg_flow(
        measure,
        data,
        cond,
        {"k": 3, "ksg_id": 2, "minkowski_p": 2, "noise_level": 0},
        intent,
        base=2,
    )

    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (len(data[0]),)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert_allclose(cached_global, global_value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("measure,data,cond", KSG_CASES)
def test_native_ksg_global_paths_avoid_python_calculation_and_prep(
    require_native,
    native_spy,
    strict_prep_guard,
    monkeypatch,
    measure,
    data,
    cond,
):
    expected = _python_ksg(measure, data, cond, k=3, noise_level=0)
    guard = strict_prep_guard()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python KSG calculation")

    monkeypatch.setattr(ksg_estimator_module.KSGMIEstimator, "_calculate", fail)
    monkeypatch.setattr(ksg_estimator_module.KSGCMIEstimator, "_calculate", fail)
    native_spy.reset()
    estimator, value, _ = _exercise_ksg_flow(
        measure, data, cond, {"k": 3, "noise_level": 0}, "global"
    )
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_structural_prep_guard_catches_reintroduced_ksg_python_path(
    strict_prep_guard,
):
    guard = strict_prep_guard()
    estimator = im.estimator(
        KSG_X, KSG_Y, measure="mi", approach="ksg", k=3, noise_level=0
    )
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: KDTree"
    ):
        ksg_estimator_module.KDTree(estimator.data[0])
    assert "KDTree" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: column_stack"
    ):
        ksg_estimator_module.column_stack((KSG_X, KSG_Y))
    assert "column_stack" in guard.calls
    guard.calls.clear()


# --- KSG TE/CTE continuous operations -------------------------------------

KSG_TE_CTE_CASES = (
    ("te", (KSG_X, KSG_Y), None, {}),
    (
        "te",
        (KSG_X, KSG_Y),
        None,
        {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2},
    ),
    ("cte", (KSG_X, KSG_Y), KSG_Z, {}),
    (
        "cte",
        (KSG_MATRIX_X, KSG_MATRIX_Y),
        KSG_MATRIX_Z,
        {"src_hist_len": 2, "dest_hist_len": 1, "cond_hist_len": 2, "step_size": 2},
    ),
)


def _ksg_transfer_local_length(n, history, measure):
    max_hist = max(
        history.get("src_hist_len", 1),
        history.get("dest_hist_len", 1),
        history.get("cond_hist_len", 1) if measure == "cte" else 1,
    )
    step = history.get("step_size", 1)
    return (n - max_hist * step + step - 1) // step


@pytest.mark.parametrize("measure,data,cond,history", KSG_TE_CTE_CASES)
def test_native_ksg_te_cte_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    measure,
    data,
    cond,
    history,
):
    kwargs = {"k": 2, "ksg_id": 1, "minkowski_p": 2, "noise_level": 0, **history}
    expected = _python_ksg(measure, data, cond, **kwargs)
    guard = strict_prep_guard()
    native_spy.reset()
    estimator, value, _ = _exercise_ksg_flow(measure, data, cond, kwargs, "global")
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []

    repeated = estimator.global_val()
    assert_allclose(repeated, value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("measure,data,cond,history", KSG_TE_CTE_CASES)
@pytest.mark.parametrize(
    "intent,expected_global_calls,expected_local_calls",
    [
        ("local", 0, 1),
        ("local_first", 0, 1),
        ("global_then_local", 1, 1),
    ],
)
def test_native_ksg_te_cte_local_intents_are_lazy_and_cached(
    require_native,
    native_spy,
    strict_prep_guard,
    measure,
    data,
    cond,
    history,
    intent,
    expected_global_calls,
    expected_local_calls,
):
    kwargs = {"k": 2, "ksg_id": 2, "minkowski_p": 2, "noise_level": 0, **history}
    expected_global, expected_local = _python_ksg(
        measure, data, cond, base=2, local=True, **kwargs
    )
    guard = strict_prep_guard()
    native_spy.reset()
    estimator, global_value, local_values = _exercise_ksg_flow(
        measure, data, cond, kwargs, intent, base=2
    )
    assert estimator.backend_used == "rust"
    assert_allclose(global_value, expected_global, rtol=1e-9, atol=1e-10)
    assert_allclose(local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert local_values.shape == (
        _ksg_transfer_local_length(len(data[0]), history, measure),
    )
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []

    cached_local = estimator.local_vals()
    cached_global = estimator.global_val()
    assert cached_local is local_values
    assert_allclose(cached_global, global_value, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == expected_global_calls
    assert native_spy.count_suffix("_local") == expected_local_calls
    assert guard.calls == []


@pytest.mark.parametrize("measure,data,cond,history", KSG_TE_CTE_CASES)
def test_native_ksg_te_cte_global_paths_avoid_python_calculation(
    require_native,
    native_spy,
    strict_prep_guard,
    monkeypatch,
    measure,
    data,
    cond,
    history,
):
    kwargs = {"k": 2, "noise_level": 0, **history}
    expected = _python_ksg(measure, data, cond, **kwargs)
    guard = strict_prep_guard()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python KSG transfer calculation")

    monkeypatch.setattr(te_ksg_estimator_module.KSGTEEstimator, "_calculate", fail)
    monkeypatch.setattr(te_ksg_estimator_module.KSGCTEEstimator, "_calculate", fail)
    native_spy.reset()
    estimator, value, _ = _exercise_ksg_flow(measure, data, cond, kwargs, "global")
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count_suffix("_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_structural_prep_guard_catches_reintroduced_ksg_transfer_python_path(
    strict_prep_guard,
):
    guard = strict_prep_guard()
    estimator = im.estimator(
        KSG_X, KSG_Y, measure="te", approach="ksg", k=2, noise_level=0
    )
    with pytest.raises(
        AssertionError, match="unexpected Python preparation call: KDTree"
    ):
        te_ksg_estimator_module.KDTree(estimator.source)
    assert "KDTree" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: te_observations",
    ):
        te_ksg_estimator_module.te_observations(KSG_X, KSG_Y)
    assert "te_observations" in guard.calls
    guard.calls.clear()


# --- Rényi / Tsallis TE/CTE continuous operations --------------------------

RENYI_TSALLIS_TE_CTE_CASES = (
    (
        "renyi",
        "te",
        (KSG_X, KSG_Y),
        None,
        {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2},
    ),
    ("renyi", "cte", (KSG_X, KSG_Y), KSG_Z, {}),
    (
        "tsallis",
        "te",
        (KSG_X, KSG_Y),
        None,
        {"src_hist_len": 2, "dest_hist_len": 2, "step_size": 2},
    ),
    ("tsallis", "cte", (KSG_X, KSG_Y), KSG_Z, {}),
)


def _renyi_tsallis_transfer_kwargs(family, history):
    parameter_name = "alpha" if family == "renyi" else "q"
    return {
        "k": 2,
        parameter_name: 1.5,
        **history,
    }


def _renyi_tsallis_transfer_estimator(
    family, kind, data, cond, history, *, base="e", noise_level=0
):
    extra = {"cond": cond} if kind == "cte" else {}
    return im.estimator(
        *data,
        measure=kind,
        approach=family,
        base=base,
        noise_level=noise_level,
        **extra,
        **_renyi_tsallis_transfer_kwargs(family, history),
    )


def _python_renyi_tsallis_transfer(family, kind, data, cond, history):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _renyi_tsallis_transfer_estimator(family, kind, data, cond, history)
        return estimator.global_val()


def _renyi_tsallis_transfer_class(family, kind):
    if family == "renyi":
        return (
            te_renyi_module.RenyiTEEstimator
            if kind == "te"
            else te_renyi_module.RenyiCTEEstimator
        )
    return (
        te_tsallis_module.TsallisTEEstimator
        if kind == "te"
        else te_tsallis_module.TsallisCTEEstimator
    )


@pytest.mark.parametrize("family,kind,data,cond,history", RENYI_TSALLIS_TE_CTE_CASES)
def test_native_renyi_tsallis_te_cte_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    family,
    kind,
    data,
    cond,
    history,
):
    expected = _python_renyi_tsallis_transfer(family, kind, data, cond, history)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _renyi_tsallis_transfer_estimator(family, kind, data, cond, history)
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert estimator.res_local is None
    assert native_spy.count(f"{family}_{kind}_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []
    assert estimator.global_val() == pytest.approx(value)
    assert native_spy.count(f"{family}_{kind}_global") == 1
    assert guard.calls == []


@pytest.mark.parametrize("family,kind,data,cond,history", RENYI_TSALLIS_TE_CTE_CASES)
def test_native_renyi_tsallis_te_cte_global_avoids_python_calculation(
    require_native,
    native_spy,
    strict_prep_guard,
    monkeypatch,
    family,
    kind,
    data,
    cond,
    history,
):
    expected = _python_renyi_tsallis_transfer(family, kind, data, cond, history)
    guard = strict_prep_guard()

    def fail(*args, **kwargs):
        raise AssertionError("unexpected Python transfer calculation")

    monkeypatch.setattr(_renyi_tsallis_transfer_class(family, kind), "_calculate", fail)
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _renyi_tsallis_transfer_estimator(family, kind, data, cond, history)
        value = estimator.global_val()
    assert estimator.backend_used == "rust"
    assert_allclose(value, expected, rtol=1e-9, atol=1e-10)
    assert native_spy.count(f"{family}_{kind}_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


@pytest.mark.parametrize("family,kind,data,cond,history", RENYI_TSALLIS_TE_CTE_CASES)
def test_native_renyi_tsallis_te_cte_local_request_global_then_unavailable(
    require_native,
    native_spy,
    strict_prep_guard,
    family,
    kind,
    data,
    cond,
    history,
):
    expected = _python_renyi_tsallis_transfer(family, kind, data, cond, history)
    guard = strict_prep_guard()
    native_spy.reset()
    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        estimator = _renyi_tsallis_transfer_estimator(family, kind, data, cond, history)
        estimator._calculate_requested(ResultRequest.LOCAL)
        assert estimator.backend_used == "rust"
        assert estimator.res_local is None
        assert estimator.res_global == pytest.approx(expected, rel=1e-9, abs=1e-10)
        assert estimator._local.state == "unavailable_estimator"
        assert native_spy.count(f"{family}_{kind}_global") == 1
        with pytest.raises(UnsupportedOperation):
            estimator.local_vals()
    assert native_spy.count(f"{family}_{kind}_global") == 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_structural_prep_guard_catches_reintroduced_renyi_tsallis_transfer_python_path(
    strict_prep_guard,
):
    guard = strict_prep_guard()
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        te_estimator = te_renyi_module.RenyiTEEstimator(
            KSG_X, KSG_Y, k=2, alpha=1.5, noise_level=0
        )
        cte_estimator = te_renyi_module.RenyiCTEEstimator(
            KSG_X, KSG_Y, cond=KSG_Z, k=2, alpha=1.5, noise_level=0
        )
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: _generic_te_from_entropy",
    ):
        te_estimator._calculate()
    assert "_generic_te_from_entropy" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: _generic_cte_from_entropy",
    ):
        cte_estimator._calculate()
    assert "_generic_cte_from_entropy" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: RenyiEntropyEstimator",
    ):
        te_renyi_module.RenyiEntropyEstimator(None, alpha=1.5)
    assert "RenyiEntropyEstimator" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: TsallisEntropyEstimator",
    ):
        te_tsallis_module.TsallisEntropyEstimator(None, q=1.5)
    assert "TsallisEntropyEstimator" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: te_observations",
    ):
        estimator_base.te_observations(KSG_X, KSG_Y)
    assert "te_observations" in guard.calls
    guard.calls.clear()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: cte_observations",
    ):
        estimator_base.cte_observations(KSG_X, KSG_Y, KSG_Z)
    assert "cte_observations" in guard.calls
    guard.calls.clear()


# --- Native kernel JSD structure ------------------------------------------


KERNEL_JSD_CASES = (
    (KERNEL_DATA, KERNEL_OTHER),
    (KERNEL_MATRIX_1, KERNEL_MATRIX_2),
)


def _python_kernel_jsd(data, *, kernel, base="e"):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.jsd(
            *data,
            approach="kernel",
            bandwidth=0.6,
            kernel=kernel,
            base=base,
        )


@pytest.mark.parametrize("kernel", ["box", "gaussian"])
@pytest.mark.parametrize("data", KERNEL_JSD_CASES, ids=["1d", "2d"])
def test_native_kernel_jsd_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    forbid_local_allocation,
    monkeypatch,
    kernel,
    data,
):
    expected = _python_kernel_jsd(data, kernel=kernel, base=2)
    guard = strict_prep_guard()
    native_spy.reset()
    monkeypatch.setattr(
        estimator_base.Estimator,
        "global_val",
        lambda self: pytest.fail("native JSD must not call global_val"),
    )
    monkeypatch.setattr(
        entropy_module.KernelEntropyEstimator,
        "_simple_entropy",
        lambda self: pytest.fail("native JSD must not calculate in Python"),
    )

    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(*data, approach="kernel", bandwidth=0.6, kernel=kernel, base=2)

    assert_allclose(value, expected)
    assert native_spy.count_suffix("_global") == len(data) + 1
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []


def test_structural_prep_guard_catches_reintroduced_kernel_jsd_python_path(
    strict_prep_guard,
):
    guard = strict_prep_guard()
    with pytest.raises(
        AssertionError,
        match="unexpected Python preparation call: kde_probability_density_function",
    ):
        from infomeasure.estimators.utils import kde as kde_module

        kde_module.kde_probability_density_function(
            KERNEL_DATA[:, None], 0.6, kernel="box"
        )
    assert "kde_probability_density_function" in guard.calls
    guard.calls.clear()


# --- Native ordinal JSD structure -----------------------------------------


def _python_ordinal_jsd(data, *, base="e", **kwargs):
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return im.jsd(
            *data,
            approach="ordinal",
            base=base,
            **kwargs,
        )


def test_native_ordinal_jsd_global_paths_avoid_prep_and_locals(
    require_native,
    native_spy,
    strict_prep_guard,
    monkeypatch,
):
    data = (ORDINAL_DATA, ORDINAL_CROSS_Q)
    expected = _python_ordinal_jsd(data, embedding_dim=3, stable=True, base=2)
    guard = strict_prep_guard()
    native_spy.reset()
    ordinal_estimator = entropy_module.OrdinalEntropyEstimator
    monkeypatch.setattr(
        estimator_base.Estimator,
        "global_val",
        lambda self: pytest.fail("native ordinal JSD must not call global_val"),
    )
    for name in (
        "_simple_entropy",
        "_joint_entropy",
        "_ensure_metadata",
        "_estimate_probabilities",
    ):
        monkeypatch.setattr(
            ordinal_estimator,
            name,
            lambda self, *args, _name=name, **kwargs: pytest.fail(
                f"native ordinal JSD must not call {_name}"
            ),
        )
    monkeypatch.setattr(
        ordinal_estimator,
        "dist_dict",
        property(
            lambda self: pytest.fail("native ordinal JSD must not read dist_dict")
        ),
    )
    monkeypatch.setattr(
        ordinal_estimator,
        "patterns",
        property(lambda self: pytest.fail("native ordinal JSD must not read patterns")),
    )

    with warnings.catch_warnings(), im.backend("rust"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(
            *data,
            approach="ordinal",
            embedding_dim=3,
            stable=True,
            base=2,
        )

    assert_allclose(value, expected)
    assert native_spy.calls == ["ordinal_jsd_global"]
    assert native_spy.count_suffix("_local") == 0
    assert guard.calls == []
