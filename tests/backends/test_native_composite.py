"""Contract tests for two-phase all-or-nothing native composites."""

from contextlib import nullcontext
from io import UnsupportedOperation
import warnings

import pytest
from numpy import array, int64
from numpy.testing import assert_allclose

import infomeasure as im
from infomeasure.backends import common, registry
from infomeasure.backends import composite as composite_module
from infomeasure.backends.composite import (
    NativeComponent,
    PreparedNativeComposite,
    execute_native_composite,
    prepare_native_composite,
    run_native_composite,
)
from infomeasure.backends.descriptors import DescriptorRejection
from infomeasure.backends.models import (
    NOT_APPLICABLE,
    LocalResult,
    ResultRequest,
)
from infomeasure.backends.protocol import NativeOperation, register_operation
from infomeasure.estimators.base import Estimator
from infomeasure.utils.exceptions import (
    BackendUnavailableError,
    UnsupportedBackendOperationError,
)
from tests.backends.fake_native import FakeLazyNative

DISCRETE_P = array([1, 1, 2, 2, 3, 3, 3, 4], dtype=int64)
DISCRETE_Q = array([1, 2, 2, 3, 4, 4, 4, 5], dtype=int64)
KERNEL_P = array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
KERNEL_Q = array([0.2, 0.7, 1.1, 1.6, 2.2, 2.7, 3.1, 3.6])


@pytest.fixture(autouse=True)
def isolate_registry():
    """Restore registry mutations made by synthetic operation tests."""
    registry.load_adapters()
    adapters = list(registry._ADAPTERS)
    loaded = registry._LOADED
    yield
    registry._ADAPTERS[:] = adapters
    registry._LOADED = loaded


class _SyntheticEstimator(Estimator):
    def __init__(self, name="a", *, value=2.0, base="e"):
        self.name = name
        self.value = value
        super().__init__(base=base)

    def _calculate(self):
        return 0.0


class _UnsupportedEstimator(Estimator):
    def _calculate(self):
        return 0.0


class _FakeNative:
    def __init__(self, *capabilities):
        self.CAPABILITIES = tuple(capabilities)


def _register_operation(
    name,
    *,
    prepare,
    invoke_global,
    invoke_local=None,
    predicate=None,
    validate=None,
    local_unavailable_error=None,
    native_scales_global=False,
):
    capability = f"test.composite.{name}"
    register_operation(
        NativeOperation(
            estimator_type=_SyntheticEstimator,
            capability=capability,
            prepare=prepare,
            invoke_global=invoke_global,
            invoke_local=invoke_local,
            global_capability=f"{capability}.global",
            local_capability=f"{capability}.local"
            if invoke_local is not None
            else None,
            predicate=predicate,
            validate=validate,
            local_unavailable_error=local_unavailable_error,
            native_scales_global=native_scales_global,
        )
    )
    return capability


def _register_success_operation(
    name,
    records,
    *,
    predicate=None,
    with_local=True,
    local_unavailable_error=None,
):
    def prepare(estimator):
        records.append(("prepare", estimator.name))
        return estimator.name

    def invoke_global(native, prepared, estimator):
        records.append(("global", prepared))
        return estimator.value

    def invoke_local(native, prepared, estimator, scale):
        records.append(("local", prepared, scale))
        return LocalResult(
            array([estimator.value - 1.0, estimator.value + 1.0]) * scale,
            estimator.value * scale,
        )

    return _register_operation(
        name,
        prepare=prepare,
        invoke_global=invoke_global,
        invoke_local=invoke_local if with_local else None,
        predicate=predicate,
        local_unavailable_error=local_unavailable_error,
    )


def _install_native(monkeypatch, *capabilities):
    native = _FakeNative(*capabilities)
    monkeypatch.setattr(common, "load_native", lambda: native)
    return native


def _optional_raises(expected_error):
    if expected_error is None:
        return nullcontext()
    error_type, match = expected_error
    return pytest.raises(error_type, match=match)


def test_all_components_prepare_before_any_invoke(monkeypatch):
    records = []
    capability = _register_success_operation("shared", records)
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
    )
    first = _SyntheticEstimator("a", value=2.0)
    second = _SyntheticEstimator("b", value=4.0)

    prepared = prepare_native_composite(
        [NativeComponent(first), NativeComponent(second)],
        selected_backend="auto",
    )

    assert isinstance(prepared, PreparedNativeComposite)
    assert len(prepared) == 2
    assert records == [("prepare", "a"), ("prepare", "b")]

    results = prepared.execute()

    assert records == [
        ("prepare", "a"),
        ("prepare", "b"),
        ("global", "a"),
        ("global", "b"),
    ]
    assert [result.global_value for result in results] == [
        pytest.approx(2.0),
        pytest.approx(4.0),
    ]


@pytest.mark.parametrize(
    "prepare_result,expected_warnings",
    [
        (
            DescriptorRejection(
                "soft composite rejection", "composite soft fallback warning"
            ),
            ["composite soft fallback warning"],
        ),
        (None, []),
        (NOT_APPLICABLE, []),
    ],
    ids=["soft-rejection", "prepared-none", "not-applicable"],
)
def test_auto_ineligible_component_prevents_all_invokes(
    monkeypatch, caplog, prepare_result, expected_warnings
):
    records = []
    capability = _register_success_operation(
        "good", records, predicate=lambda estimator: estimator.name == "good"
    )

    def prepare_bad(estimator):
        records.append(("prepare", estimator.name))
        return prepare_result

    def invoke_bad(native, prepared, estimator):
        records.append(("global", estimator.name))
        return 1.0

    _register_operation(
        "bad",
        prepare=prepare_bad,
        invoke_global=invoke_bad,
        predicate=lambda estimator: estimator.name == "bad",
    )
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
        "test.composite.bad.global",
    )
    good = _SyntheticEstimator("good")
    bad = _SyntheticEstimator("bad")

    caplog.clear()
    with caplog.at_level("WARNING"):
        prepared = prepare_native_composite(
            [NativeComponent(good), NativeComponent(bad)],
            selected_backend="auto",
        )

    assert prepared is None
    assert records == [("prepare", "good"), ("prepare", "bad")]
    warning_messages = [
        record.message
        for record in caplog.records
        if "composite soft fallback warning" in record.message
    ]
    assert warning_messages == expected_warnings


def test_soft_descriptor_rejection_stops_later_operation_search(monkeypatch):
    records = []

    def prepare_first(estimator):
        records.append(("first", estimator.name))
        return DescriptorRejection("first rejection", "first warning")

    def prepare_second(estimator):
        records.append(("second", estimator.name))  # pragma: no cover
        return estimator.name

    first_capability = _register_operation(
        "first",
        prepare=prepare_first,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    second_capability = _register_operation(
        "second",
        prepare=prepare_second,
        invoke_global=lambda native, prepared, estimator: 2.0,
    )
    _install_native(
        monkeypatch,
        f"{first_capability}.global",
        f"{second_capability}.global",
    )

    prepared = prepare_native_composite(
        [NativeComponent(_SyntheticEstimator("x"))],
        selected_backend="auto",
    )

    assert prepared is None
    assert records == [("first", "x")]


@pytest.mark.parametrize(
    "selected_backend,expected_error",
    [
        ("auto", None),
        (
            "rust",
            (
                UnsupportedBackendOperationError,
                "The Rust backend does not support _SyntheticEstimator",
            ),
        ),
    ],
    ids=["auto", "rust"],
)
def test_raw_register_adapter_component_is_ineligible(
    monkeypatch, selected_backend, expected_error
):
    raw_calls = []

    def raw_adapter(estimator, backend, request):
        raw_calls.append((type(estimator).__name__, backend, request))

    registry.register_adapter(_SyntheticEstimator, raw_adapter)
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("raw adapter ineligibility must not load native"),
    )
    prepared = None
    with _optional_raises(expected_error):
        prepared = prepare_native_composite(
            [NativeComponent(_SyntheticEstimator("raw"))],
            selected_backend=selected_backend,
        )

    assert prepared is None
    assert raw_calls == []


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_hard_descriptor_rejection_raises_first_without_invoke_or_fallback(
    monkeypatch, caplog, selected_backend
):
    records = []

    def prepare_hard(estimator):
        records.append(("hard", estimator.name))
        return DescriptorRejection(
            "hard composite rejection",
            "hard warning must not fallback",
            hard=True,
        )

    def prepare_second(estimator):
        records.append(("second", estimator.name))  # pragma: no cover
        return estimator.name

    hard_capability = _register_operation(
        "hard",
        prepare=prepare_hard,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    second_capability = _register_operation(
        "second",
        prepare=prepare_second,
        invoke_global=lambda native, prepared, estimator: 2.0,
    )
    _install_native(
        monkeypatch,
        f"{hard_capability}.global",
        f"{second_capability}.global",
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        with pytest.raises(
            UnsupportedBackendOperationError, match="hard composite rejection"
        ):
            prepare_native_composite(
                [NativeComponent(_SyntheticEstimator("x"))],
                selected_backend=selected_backend,
            )

    assert records == [("hard", "x")]
    assert [
        record.message
        for record in caplog.records
        if "hard warning must not fallback" in record.message
    ] == []


def test_prepare_native_composite_consumes_components_lazily(monkeypatch):
    records = []

    def components():
        records.append(("construct", "first"))
        yield NativeComponent(_UnsupportedEstimator())
        records.append(("construct", "second"))  # pragma: no cover
        yield NativeComponent(_SyntheticEstimator("second"))

    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("ineligible first component must not load native"),
    )

    prepared = prepare_native_composite(components(), selected_backend="auto")

    assert prepared is None
    assert records == [("construct", "first")]


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_prepare_native_composite_rejects_non_component(monkeypatch, selected_backend):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("invalid component must fail before native loading"),
    )

    with pytest.raises(
        TypeError, match="Composite components must be NativeComponent instances"
    ):
        prepare_native_composite([object()], selected_backend=selected_backend)


@pytest.mark.parametrize(
    "invalid_prepared",
    [None, (), object()],
    ids=["none", "tuple", "object"],
)
def test_execute_native_composite_rejects_non_prepared(invalid_prepared):
    with pytest.raises(TypeError, match="Expected a PreparedNativeComposite"):
        execute_native_composite(invalid_prepared)


@pytest.mark.parametrize("selected_backend", ["python", "auto", "rust"])
def test_empty_component_list_returns_none_for_all_backends(
    monkeypatch, selected_backend
):
    monkeypatch.setattr(
        composite_module,
        "load_adapters",
        lambda: pytest.fail("empty composite must not load adapters"),
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("empty composite must not load native"),
    )

    assert prepare_native_composite((), selected_backend=selected_backend) is None
    assert run_native_composite((), selected_backend=selected_backend) is None


def test_explicit_rust_validation_error_precedes_prepare_and_missing_native(
    monkeypatch,
):
    records = []

    def validate(estimator):
        records.append(("validate", estimator.name))
        return "validation rejected"

    def prepare(estimator):
        records.append(("prepare", estimator.name))  # pragma: no cover
        return estimator.name

    _register_operation(
        "validated",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: 1.0,
        validate=validate,
    )
    monkeypatch.setattr(common, "load_native", lambda: None)

    with pytest.raises(UnsupportedBackendOperationError, match="validation rejected"):
        prepare_native_composite(
            [NativeComponent(_SyntheticEstimator("x"))],
            selected_backend="rust",
        )
    assert records == [("validate", "x")]


def test_auto_descriptor_rejection_precedes_invalid_base_scaling(monkeypatch, caplog):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))
        return DescriptorRejection("descriptor rejected", "descriptor warning")

    _register_operation(
        "rejected",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    _install_native(monkeypatch, "test.composite.rejected.global")
    estimator = _SyntheticEstimator("x", base=-1)

    caplog.clear()
    with caplog.at_level("WARNING"):
        prepared = prepare_native_composite(
            [NativeComponent(estimator)],
            selected_backend="auto",
        )

    assert prepared is None
    assert records == [("prepare", "x")]
    assert [
        record.message
        for record in caplog.records
        if "descriptor warning" in record.message
    ] == ["descriptor warning"]


def test_explicit_rust_descriptor_rejection_precedes_invalid_base_scaling(
    monkeypatch,
):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))
        return DescriptorRejection("descriptor rejected", "descriptor warning")

    _register_operation(
        "rejected",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    _install_native(monkeypatch, "test.composite.rejected.global")
    estimator = _SyntheticEstimator("x", base=-1)

    with pytest.raises(UnsupportedBackendOperationError, match="descriptor rejected"):
        prepare_native_composite(
            [NativeComponent(estimator)],
            selected_backend="rust",
        )

    assert records == [("prepare", "x")]


def test_missing_native_falls_back_whole_composite_before_prepare(monkeypatch):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))  # pragma: no cover
        return estimator.name

    _register_operation(
        "shared",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: estimator.value,
    )
    monkeypatch.setattr(common, "load_native", lambda: None)

    prepared = prepare_native_composite(
        [
            NativeComponent(_SyntheticEstimator("a")),
            NativeComponent(_SyntheticEstimator("b")),
        ],
        selected_backend="auto",
    )

    assert prepared is None
    assert records == []


def test_explicit_rust_missing_native_raises_before_prepare(monkeypatch):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))  # pragma: no cover
        return estimator.name

    _register_operation(
        "shared",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: estimator.value,
    )
    monkeypatch.setattr(common, "load_native", lambda: None)

    with pytest.raises(BackendUnavailableError, match="not installed"):
        prepare_native_composite(
            [
                NativeComponent(_SyntheticEstimator("a")),
                NativeComponent(_SyntheticEstimator("b")),
            ],
            selected_backend="rust",
        )

    assert records == []


def test_explicit_rust_soft_rejection_raises_before_invokes(monkeypatch):
    records = []
    good_capability = _register_success_operation(
        "good", records, predicate=lambda estimator: estimator.name == "good"
    )

    def prepare_bad(estimator):
        records.append(("prepare", estimator.name))
        return DescriptorRejection("rust descriptor rejection", "fallback warning")

    bad_capability = _register_operation(
        "bad",
        prepare=prepare_bad,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "bad",
    )
    _install_native(
        monkeypatch,
        f"{good_capability}.global",
        f"{good_capability}.local",
        f"{bad_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("good")),
        NativeComponent(_SyntheticEstimator("bad")),
    ]

    with pytest.raises(
        UnsupportedBackendOperationError, match="rust descriptor rejection"
    ):
        prepare_native_composite(components, selected_backend="rust")

    assert records == [("prepare", "good"), ("prepare", "bad")]


def test_explicit_rust_unregistered_component_raises_generic_error(monkeypatch):
    records = []
    capability = _register_success_operation("good", records)
    _install_native(monkeypatch, f"{capability}.global", f"{capability}.local")
    components = [
        NativeComponent(_SyntheticEstimator("good")),
        NativeComponent(_UnsupportedEstimator()),
    ]

    with pytest.raises(
        UnsupportedBackendOperationError,
        match="The Rust backend does not support _UnsupportedEstimator",
    ):
        prepare_native_composite(components, selected_backend="rust")

    assert records == [("prepare", "good")]


def test_explicit_rust_not_applicable_component_raises_generic_error(monkeypatch):
    records = []
    good_capability = _register_success_operation(
        "good", records, predicate=lambda estimator: estimator.name == "good"
    )

    def prepare_not_applicable(estimator):
        records.append(("prepare", estimator.name))
        return NOT_APPLICABLE

    bad_capability = _register_operation(
        "bad",
        prepare=prepare_not_applicable,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "bad",
    )
    _install_native(
        monkeypatch,
        f"{good_capability}.global",
        f"{good_capability}.local",
        f"{bad_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("good")),
        NativeComponent(_SyntheticEstimator("bad")),
    ]

    with pytest.raises(
        UnsupportedBackendOperationError,
        match="The Rust backend does not support _SyntheticEstimator",
    ):
        prepare_native_composite(components, selected_backend="rust")

    assert records == [("prepare", "good"), ("prepare", "bad")]


def test_global_request_lazy_loader_and_estimator_cache_preserved(monkeypatch):
    records = []
    capability = _register_success_operation("shared", records)
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
    )
    estimator = _SyntheticEstimator("a", value=2.0, base=2)
    scale = common.entropy_scale(2)

    prepared = prepare_native_composite(
        [NativeComponent(estimator)], selected_backend="auto"
    )
    (result,) = execute_native_composite(prepared)

    assert result.backend == "rust"
    assert result.global_value == pytest.approx(2.0 * scale)
    assert result.local_values is None
    assert result.local_state == "lazy"
    assert callable(result.local_loader)
    assert records == [("prepare", "a"), ("global", "a")]

    estimator._install_backend_result(result)
    assert estimator.backend_used == "rust"
    assert estimator.global_val() == result.global_value
    assert estimator.global_val() == result.global_value
    assert records == [("prepare", "a"), ("global", "a")]

    locals_first = estimator.local_vals()
    locals_second = estimator.local_vals()

    assert locals_first is locals_second
    assert_allclose(locals_first, array([1.0, 3.0]) * scale)
    assert estimator.global_val() == result.global_value
    assert records == [
        ("prepare", "a"),
        ("global", "a"),
        ("local", "a", scale),
    ]


def test_local_request_executes_local_entry_once_and_preserves_cache(monkeypatch):
    records = []
    capability = _register_success_operation("shared", records)
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
    )
    estimator = _SyntheticEstimator("a", value=2.0, base=10)
    scale = common.entropy_scale(10)

    prepared = prepare_native_composite(
        [NativeComponent(estimator, ResultRequest.LOCAL)],
        selected_backend="auto",
    )
    assert records == [("prepare", "a")]
    (result,) = execute_native_composite(prepared)

    assert result.backend == "rust"
    assert result.global_value == pytest.approx(2.0 * scale)
    assert_allclose(result.local_values, array([1.0, 3.0]) * scale)
    assert result.local_loader is None
    assert result.local_state == "lazy"
    assert records == [
        ("prepare", "a"),
        ("local", "a", scale),
    ]

    estimator._install_backend_result(result)
    assert estimator.local_vals() is result.local_values
    assert estimator.local_vals() is result.local_values
    assert estimator.global_val() == result.global_value
    assert records == [
        ("prepare", "a"),
        ("local", "a", scale),
    ]


def test_global_request_without_local_capability_reports_unavailable_backend(
    monkeypatch,
):
    records = []
    capability = _register_success_operation("shared", records)
    _install_native(monkeypatch, f"{capability}.global")
    estimator = _SyntheticEstimator("a", value=2.0)

    prepared = prepare_native_composite(
        [NativeComponent(estimator)], selected_backend="auto"
    )
    (result,) = execute_native_composite(prepared)

    assert result.global_value == pytest.approx(2.0)
    assert result.local_values is None
    assert result.local_loader is None
    assert result.local_state == "unavailable_backend"
    assert records == [("prepare", "a"), ("global", "a")]


def test_missing_global_entry_point_is_rejected_before_invoke(monkeypatch):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))
        return estimator.name

    capability = _register_operation(
        "missing_global",
        prepare=prepare,
        invoke_global=None,
    )
    _install_native(monkeypatch, f"{capability}.global")

    prepared = prepare_native_composite(
        [NativeComponent(_SyntheticEstimator("a"))],
        selected_backend="auto",
    )

    assert prepared is None
    assert records == [("prepare", "a")]

    with pytest.raises(UnsupportedBackendOperationError, match="no global entry point"):
        prepare_native_composite(
            [NativeComponent(_SyntheticEstimator("a"))],
            selected_backend="rust",
        )
    assert records == [("prepare", "a"), ("prepare", "a")]


def test_global_only_component_preserves_unavailable_local_metadata(monkeypatch):
    records = []
    capability = _register_success_operation(
        "global_only",
        records,
        with_local=False,
        local_unavailable_error=lambda: UnsupportedOperation("synthetic no locals"),
    )
    _install_native(monkeypatch, f"{capability}.global")
    estimator = _SyntheticEstimator("a", value=2.0)

    prepared = prepare_native_composite(
        [NativeComponent(estimator)], selected_backend="auto"
    )
    (result,) = execute_native_composite(prepared)

    assert result.global_value == pytest.approx(2.0)
    assert result.local_values is None
    assert result.local_loader is None
    assert result.local_state == "unavailable_estimator"
    assert records == [("prepare", "a"), ("global", "a")]

    estimator._install_backend_result(result)
    with pytest.raises(UnsupportedOperation, match="synthetic no locals"):
        estimator.local_vals()
    assert records == [("prepare", "a"), ("global", "a")]


def test_mixed_global_and_local_requests_use_per_estimator_scales(monkeypatch):
    records = []
    capability = _register_success_operation("shared", records)
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
    )
    global_estimator = _SyntheticEstimator("global", value=3.0, base=2)
    local_estimator = _SyntheticEstimator("local", value=2.0, base=10)
    global_scale = common.entropy_scale(2)
    local_scale = common.entropy_scale(10)

    prepared = prepare_native_composite(
        [
            NativeComponent(global_estimator, ResultRequest.GLOBAL),
            NativeComponent(local_estimator, ResultRequest.LOCAL),
        ],
        selected_backend="auto",
    )
    assert records == [("prepare", "global"), ("prepare", "local")]

    global_result, local_result = execute_native_composite(prepared)

    assert records == [
        ("prepare", "global"),
        ("prepare", "local"),
        ("global", "global"),
        ("local", "local", local_scale),
    ]
    assert global_result.global_value == pytest.approx(3.0 * global_scale)
    assert global_result.local_values is None
    assert callable(global_result.local_loader)
    assert local_result.global_value == pytest.approx(2.0 * local_scale)
    assert_allclose(local_result.local_values, array([1.0, 3.0]) * local_scale)

    loaded = global_result.local_loader()

    assert records == [
        ("prepare", "global"),
        ("prepare", "local"),
        ("global", "global"),
        ("local", "local", local_scale),
        ("local", "global", global_scale),
    ]
    assert_allclose(loaded.local_values, array([2.0, 4.0]) * global_scale)
    assert loaded.global_value is None


def test_operation_selection_prepares_each_candidate_once(monkeypatch):
    records = []

    def prepare_first(estimator):
        records.append(("first", estimator.name))
        return NOT_APPLICABLE

    def prepare_second(estimator):
        records.append(("second", estimator.name))
        return estimator.name

    first_capability = _register_operation(
        "first",
        prepare=prepare_first,
        invoke_global=lambda native, prepared, estimator: 0.0,
    )
    second_capability = _register_operation(
        "second",
        prepare=prepare_second,
        invoke_global=lambda native, prepared, estimator: estimator.value,
    )
    _install_native(
        monkeypatch,
        f"{first_capability}.global",
        f"{second_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("a", value=2.0)),
        NativeComponent(_SyntheticEstimator("b", value=3.0)),
    ]

    prepared = prepare_native_composite(components, selected_backend="auto")

    assert records == [
        ("first", "a"),
        ("second", "a"),
        ("first", "b"),
        ("second", "b"),
    ]
    results = execute_native_composite(prepared)

    assert [result.global_value for result in results] == [
        pytest.approx(2.0),
        pytest.approx(3.0),
    ]
    assert records == [
        ("first", "a"),
        ("second", "a"),
        ("first", "b"),
        ("second", "b"),
    ]
    assert [record for record in records if record[0] == "second"] == [
        ("second", "a"),
        ("second", "b"),
    ]


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_prepare_exception_propagates_without_any_invoke(monkeypatch, selected_backend):
    records = []
    good_capability = _register_success_operation(
        "good", records, predicate=lambda estimator: estimator.name == "good"
    )

    def prepare_bad(estimator):
        records.append(("prepare", estimator.name))
        raise RuntimeError("prepare failure")

    bad_capability = _register_operation(
        "bad",
        prepare=prepare_bad,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "bad",
    )
    _install_native(
        monkeypatch,
        f"{good_capability}.global",
        f"{good_capability}.local",
        f"{bad_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("good")),
        NativeComponent(_SyntheticEstimator("bad")),
    ]

    with pytest.raises(RuntimeError, match="prepare failure"):
        prepare_native_composite(components, selected_backend=selected_backend)

    assert records == [("prepare", "good"), ("prepare", "bad")]


@pytest.mark.parametrize("selected_backend", ["auto", "rust"])
def test_native_execute_exception_propagates_without_fallback(
    monkeypatch, selected_backend
):
    records = []
    good_capability = _register_success_operation(
        "good", records, predicate=lambda estimator: estimator.name == "good"
    )

    def prepare_bad(estimator):
        records.append(("prepare", estimator.name))
        return estimator.name

    def invoke_bad(native, prepared, estimator):
        records.append(("global", estimator.name))
        raise RuntimeError("native runtime failure")

    bad_capability = _register_operation(
        "bad",
        prepare=prepare_bad,
        invoke_global=invoke_bad,
        predicate=lambda estimator: estimator.name == "bad",
    )
    _install_native(
        monkeypatch,
        f"{good_capability}.global",
        f"{good_capability}.local",
        f"{bad_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("good", value=2.0)),
        NativeComponent(_SyntheticEstimator("bad", value=3.0)),
    ]
    prepared = prepare_native_composite(components, selected_backend=selected_backend)
    assert records == [("prepare", "good"), ("prepare", "bad")]

    with pytest.raises(RuntimeError, match="native runtime failure"):
        execute_native_composite(prepared)

    assert records == [
        ("prepare", "good"),
        ("prepare", "bad"),
        ("global", "good"),
        ("global", "bad"),
    ]


def test_lazy_loader_native_failure_propagates_without_reprepare(monkeypatch):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))
        return estimator.name

    def invoke_global(native, prepared, estimator):
        records.append(("global", estimator.name))
        return estimator.value

    def failing_invoke_local(native, prepared, estimator, scale):
        records.append(("local", estimator.name, scale))
        raise RuntimeError("native local failure")

    capability = _register_operation(
        "failing_local",
        prepare=prepare,
        invoke_global=invoke_global,
        invoke_local=failing_invoke_local,
    )
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
    )
    estimator = _SyntheticEstimator("failing", value=2.0, base=2)
    scale = common.entropy_scale(2)

    prepared = prepare_native_composite(
        [NativeComponent(estimator)], selected_backend="auto"
    )
    (result,) = execute_native_composite(prepared)
    assert records == [("prepare", "failing"), ("global", "failing")]

    with pytest.raises(RuntimeError, match="native local failure"):
        result.local_loader()

    assert records == [
        ("prepare", "failing"),
        ("global", "failing"),
        ("local", "failing", scale),
    ]


def test_fake_native_discrete_composite_keeps_python_preparation_lazy(
    monkeypatch, prep_guard
):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with (
        im.backend("python"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected_cross = im.cross_entropy(DISCRETE_P, DISCRETE_Q, approach="discrete")
        expected_entropy = im.entropy(DISCRETE_P, approach="discrete")

    guard = prep_guard()
    cross_estimator = im.estimator(
        DISCRETE_P, DISCRETE_Q, measure="cross_entropy", approach="discrete"
    )
    entropy_estimator = im.estimator(DISCRETE_P, measure="h", approach="discrete")
    prepared = prepare_native_composite(
        [
            NativeComponent(cross_estimator),
            NativeComponent(entropy_estimator),
        ],
        selected_backend="auto",
    )

    assert prepared is not None
    assert native.cross_global_calls == 0
    assert native.global_calls == 0
    assert guard.calls == []
    results = execute_native_composite(prepared)

    assert native.cross_global_calls == 1
    assert native.global_calls == 1
    assert native.local_calls == 0
    assert results[0].global_value == pytest.approx(expected_cross)
    assert results[1].global_value == pytest.approx(expected_entropy)
    assert results[1].local_values is None
    assert results[1].local_state == "lazy"


def test_python_selection_short_circuits_without_native_or_prepare(monkeypatch):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))  # pragma: no cover
        return estimator.name

    _register_operation(
        "unused",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("native must not load under python backend"),
    )

    prepared = prepare_native_composite(
        [NativeComponent(_SyntheticEstimator("x"))],
        selected_backend="python",
    )

    assert prepared is None
    assert records == []


def test_run_native_composite_convenience_returns_results(monkeypatch):
    records = []
    capability = _register_success_operation("shared", records)
    _install_native(
        monkeypatch,
        f"{capability}.global",
        f"{capability}.local",
    )
    components = [
        NativeComponent(_SyntheticEstimator("a", value=2.0)),
        NativeComponent(_SyntheticEstimator("b", value=3.0)),
    ]

    results = run_native_composite(components, selected_backend="auto")

    assert results is not None
    assert [result.global_value for result in results] == [
        pytest.approx(2.0),
        pytest.approx(3.0),
    ]
    assert records == [
        ("prepare", "a"),
        ("prepare", "b"),
        ("global", "a"),
        ("global", "b"),
    ]


def test_existing_estimator_dispatch_path_is_unchanged(monkeypatch, prep_guard):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    with im.backend("python"):
        expected_global = im.entropy(DISCRETE_P, approach="discrete")
        expected_local = im.estimator(
            DISCRETE_P, measure="h", approach="discrete"
        ).local_vals()

    def fail_composite(*args, **kwargs):
        pytest.fail("existing estimator path must not use composite helper")

    monkeypatch.setattr(composite_module, "prepare_native_composite", fail_composite)
    monkeypatch.setattr(composite_module, "run_native_composite", fail_composite)
    guard = prep_guard()
    with im.backend("auto"):
        estimator = im.estimator(DISCRETE_P, measure="h", approach="discrete")
        global_value = estimator.global_val()
        local_values = estimator.local_vals()

    assert estimator.backend_used == "rust"
    assert global_value == pytest.approx(expected_global)
    assert_allclose(local_values, expected_local)
    assert native.global_calls == 1
    assert native.local_calls == 1
    assert guard.calls == []


@pytest.mark.parametrize(
    "approach,kwargs,p,q",
    [
        ("discrete", {}, DISCRETE_P, DISCRETE_Q),
        (
            "kernel",
            {"bandwidth": 0.5, "kernel": "gaussian"},
            KERNEL_P,
            KERNEL_Q,
        ),
    ],
    ids=["discrete", "kernel"],
)
def test_real_native_composite_two_component_global(
    require_native, prep_guard, approach, kwargs, p, q
):
    with (
        im.backend("python"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected_cross = im.cross_entropy(p, q, approach=approach, **kwargs)
        expected_entropy = im.entropy(p, approach=approach, **kwargs)

    guard = prep_guard()
    with im.backend("rust"):
        cross_estimator = im.estimator(
            p, q, measure="cross_entropy", approach=approach, **kwargs
        )
        entropy_estimator = im.estimator(p, measure="h", approach=approach, **kwargs)
        prepared = prepare_native_composite(
            [
                NativeComponent(cross_estimator),
                NativeComponent(entropy_estimator),
            ]
        )
        assert prepared is not None
        results = execute_native_composite(prepared)

    assert results[0].backend == "rust"
    assert results[1].backend == "rust"
    assert results[0].global_value == pytest.approx(expected_cross)
    assert results[1].global_value == pytest.approx(expected_entropy)
    assert results[0].local_values is None
    assert results[1].local_values is None
    assert guard.calls == []


@pytest.mark.parametrize(
    "approach,kwargs,p",
    [
        ("discrete", {}, DISCRETE_P),
        ("kernel", {"bandwidth": 0.5, "kernel": "gaussian"}, KERNEL_P),
    ],
    ids=["discrete", "kernel"],
)
def test_real_native_composite_local_request(
    require_native, prep_guard, approach, kwargs, p
):
    with (
        im.backend("python"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected_global = im.entropy(p, approach=approach, **kwargs)
        expected_local = im.estimator(
            p, measure="h", approach=approach, **kwargs
        ).local_vals()

    guard = prep_guard()
    with im.backend("rust"):
        estimator = im.estimator(p, measure="h", approach=approach, **kwargs)
        prepared = prepare_native_composite(
            [NativeComponent(estimator, ResultRequest.LOCAL)]
        )
        assert prepared is not None
        (result,) = execute_native_composite(prepared)

    assert result.backend == "rust"
    assert result.global_value == pytest.approx(expected_global)
    assert_allclose(result.local_values, expected_local, rtol=1e-9, atol=1e-10)
    assert result.local_state == "lazy"
    assert result.local_loader is None
    assert guard.calls == []


def test_native_scales_global_flag_is_preserved(monkeypatch):
    records = []

    def prepare(estimator):
        records.append(("prepare", estimator.name))
        return estimator.name

    def invoke_global(native, prepared, estimator):
        records.append(("global", prepared))
        return 3.5

    capability = _register_operation(
        "scaled",
        prepare=prepare,
        invoke_global=invoke_global,
        native_scales_global=True,
    )
    _install_native(monkeypatch, f"{capability}.global")
    estimator = _SyntheticEstimator("scaled", base=2)

    prepared = prepare_native_composite(
        [NativeComponent(estimator)], selected_backend="auto"
    )
    (result,) = execute_native_composite(prepared)

    assert result.global_value == pytest.approx(3.5)
    assert result.local_state == "unavailable_estimator"
    assert records == [("prepare", "scaled"), ("global", "scaled")]


@pytest.mark.parametrize(
    "order", ("soft-hard", "hard-soft"), ids=("soft-then-hard", "hard-then-soft")
)
@pytest.mark.parametrize("selected_backend", ("auto", "rust"))
def test_deferred_hard_descriptor_rejection_precedes_earlier_soft(
    monkeypatch, caplog, order, selected_backend
):
    records = []

    def prepare(estimator):
        records.append(estimator.name)
        if estimator.name == "soft":
            return DescriptorRejection(
                "soft deferred rejection", "soft deferred warning"
            )
        return DescriptorRejection("hard deferred rejection", hard=True)

    capability = _register_operation(
        "deferred_hard",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    _install_native(monkeypatch, f"{capability}.global")
    names = ("soft", "hard") if order == "soft-hard" else ("hard", "soft")
    components = [NativeComponent(_SyntheticEstimator(name)) for name in names]
    caplog.clear()

    with (
        caplog.at_level("WARNING"),
        pytest.raises(
            UnsupportedBackendOperationError, match="hard deferred rejection"
        ),
    ):
        prepare_native_composite(
            components,
            selected_backend=selected_backend,
            defer_descriptor_rejections=True,
        )

    assert records == list(names)
    assert not any(
        "soft deferred warning" in record.message for record in caplog.records
    )


def test_deferred_soft_descriptor_rejections_fallback_with_one_warning(
    monkeypatch, caplog
):
    records = []

    def prepare(estimator):
        records.append(estimator.name)
        return DescriptorRejection(
            f"soft {estimator.name} rejection", f"warning {estimator.name}"
        )

    capability = _register_operation(
        "deferred_soft",
        prepare=prepare,
        invoke_global=lambda native, prepared, estimator: 1.0,
    )
    _install_native(monkeypatch, f"{capability}.global")
    components = [
        NativeComponent(_SyntheticEstimator("a")),
        NativeComponent(_SyntheticEstimator("b")),
    ]
    caplog.clear()

    with caplog.at_level("WARNING"):
        prepared = prepare_native_composite(
            components,
            selected_backend="auto",
            defer_descriptor_rejections=True,
        )

    assert prepared is None
    assert records == ["a", "b"]
    assert [
        record.message for record in caplog.records if "warning" in record.message
    ] == ["warning a"]

    records.clear()
    caplog.clear()
    with (
        caplog.at_level("WARNING"),
        pytest.raises(UnsupportedBackendOperationError, match="soft a rejection"),
    ):
        prepare_native_composite(
            components,
            selected_backend="rust",
            defer_descriptor_rejections=True,
        )

    assert records == ["a", "b"]
    assert not any(record.levelname == "WARNING" for record in caplog.records)


def test_deferred_pending_rejection_precedes_later_validation_failure(
    monkeypatch, caplog
):
    records = []

    def prepare_soft(estimator):
        records.append(("prepare", estimator.name))
        return DescriptorRejection("soft deferred rejection", "soft deferred warning")

    def validate_late(estimator):
        records.append(("validate", estimator.name))
        return "late validation rejection"

    soft_capability = _register_operation(
        "deferred_soft_late",
        prepare=prepare_soft,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "soft",
    )
    late_capability = _register_operation(
        "deferred_late_validation",
        prepare=lambda estimator: estimator.name,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "late",
        validate=validate_late,
    )
    _install_native(
        monkeypatch,
        f"{soft_capability}.global",
        f"{late_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("soft")),
        NativeComponent(_SyntheticEstimator("late")),
    ]
    caplog.clear()

    with caplog.at_level("WARNING"):
        prepared = prepare_native_composite(
            components,
            selected_backend="auto",
            defer_descriptor_rejections=True,
        )

    assert prepared is None
    assert records == [("prepare", "soft"), ("validate", "late")]
    assert [
        record.message
        for record in caplog.records
        if "soft deferred warning" in record.message
    ] == ["soft deferred warning"]

    caplog.clear()
    with (
        caplog.at_level("WARNING"),
        pytest.raises(
            UnsupportedBackendOperationError, match="soft deferred rejection"
        ),
    ):
        prepare_native_composite(
            components,
            selected_backend="rust",
            defer_descriptor_rejections=True,
        )
    assert not any(record.levelname == "WARNING" for record in caplog.records)

    late_only = [NativeComponent(_SyntheticEstimator("late"))]
    assert (
        prepare_native_composite(
            late_only,
            selected_backend="auto",
            defer_descriptor_rejections=True,
        )
        is None
    )
    with pytest.raises(
        UnsupportedBackendOperationError, match="late validation rejection"
    ):
        prepare_native_composite(
            late_only,
            selected_backend="rust",
            defer_descriptor_rejections=True,
        )


def test_deferred_pending_rejection_preserves_fallback_on_later_prepare_error(
    monkeypatch, caplog
):
    def prepare_soft(estimator):
        return DescriptorRejection("soft deferred rejection", "soft deferred warning")

    def prepare_boom(estimator):
        raise ValueError("boom prepare failure")

    soft_capability = _register_operation(
        "deferred_soft_boom",
        prepare=prepare_soft,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "soft",
    )
    boom_capability = _register_operation(
        "deferred_boom_prepare",
        prepare=prepare_boom,
        invoke_global=lambda native, prepared, estimator: 1.0,
        predicate=lambda estimator: estimator.name == "boom",
    )
    _install_native(
        monkeypatch,
        f"{soft_capability}.global",
        f"{boom_capability}.global",
    )
    components = [
        NativeComponent(_SyntheticEstimator("soft")),
        NativeComponent(_SyntheticEstimator("boom")),
    ]
    caplog.clear()

    with caplog.at_level("WARNING"):
        prepared = prepare_native_composite(
            components,
            selected_backend="auto",
            defer_descriptor_rejections=True,
        )

    assert prepared is None
    assert [
        record.message
        for record in caplog.records
        if "soft deferred warning" in record.message
    ] == ["soft deferred warning"]

    caplog.clear()
    with (
        caplog.at_level("WARNING"),
        pytest.raises(
            UnsupportedBackendOperationError, match="soft deferred rejection"
        ),
    ):
        prepare_native_composite(
            components,
            selected_backend="rust",
            defer_descriptor_rejections=True,
        )
    assert not any(record.levelname == "WARNING" for record in caplog.records)


def test_ordinal_jsd_uses_single_native_operation(monkeypatch):
    native = FakeLazyNative()
    monkeypatch.setattr(common, "load_native", lambda: native)
    p = array([1.0, 3.0, 2.0, 4.0, 1.0, 2.0, 3.0, 2.0], dtype=float)
    q = array([2.0, 1.0, 4.0, 2.0, 3.0, 1.0, 2.0, 4.0], dtype=float)
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = im.jsd(p, q, approach="ordinal", embedding_dim=3, stable=True)
    monkeypatch.setattr(
        composite_module,
        "prepare_native_composite",
        lambda *args, **kwargs: pytest.fail(
            "ordinal JSD must use its single native operation"
        ),
    )
    with warnings.catch_warnings(), im.backend("auto"):
        warnings.simplefilter("ignore", RuntimeWarning)
        value = im.jsd(p, q, approach="ordinal", embedding_dim=3, stable=True)
    assert_allclose(value, expected)
    assert native.jsd_ordinal_global_calls == 1
