"""Pure helper tests for the manual native-discrete benchmark harness."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "native_discrete.py"
)


@pytest.fixture(scope="module")
def benchmark():
    if not BENCHMARK_PATH.exists():
        pytest.skip("benchmark harness is not present in this test layout")
    spec = importlib.util.spec_from_file_location(
        "infomeasure_native_discrete_benchmark", BENCHMARK_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _baseline(median_s):
    return {
        "status": "ok",
        "median_s": median_s,
        "p10_s": median_s * 0.9,
        "p90_s": median_s * 1.1,
    }


def _case_result(benchmark, n, *, direct_s, native_s, python_s):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="mle",
        intent="global",
        n=n,
        dtype="int64",
        alphabet=8,
    )
    baselines = {
        "estimator_python": _baseline(python_s),
        "estimator_native": _baseline(native_s),
        "binding_direct": _baseline(direct_s),
    }
    return {
        "case_id": case.case_id(),
        "case": case.to_meta(),
        "status": "ok",
        "baselines": baselines,
        "ratios": benchmark.build_ratios(baselines),
    }


def _scaling_results(benchmark, sizes, overheads):
    results = []
    for n, overhead in zip(sizes, overheads):
        direct_s = n * 1e-7
        results.append(
            _case_result(
                benchmark,
                n,
                python_s=n * 1e-6,
                direct_s=direct_s,
                native_s=direct_s + overhead,
            )
        )
    return results


class _RecordingDirectNative:
    def __init__(self):
        self.calls = []

    def discrete_entropy_mle_global(self, data):
        self.calls.append(("global", data))
        return 1.5

    def discrete_entropy_mle_local(self, data, local_ptr, scale):
        self.calls.append(("local", data, local_ptr, scale))
        return 2.5


def test_summarize_timings_reports_median_and_percentiles(benchmark):
    samples = [0.5, 1.0, 2.0, 3.0, 10.0]
    summary = benchmark.summarize_timings(samples)

    assert summary["median_s"] == pytest.approx(2.0)
    assert summary["p10_s"] == pytest.approx(0.7)
    assert summary["p90_s"] == pytest.approx(7.2)
    assert summary["mean_s"] == pytest.approx(3.3)
    assert summary["min_s"] == 0.5
    assert summary["max_s"] == 10.0
    assert summary["samples_s"] == samples
    with pytest.raises(ValueError):
        benchmark.summarize_timings([])


def test_ratio_and_build_ratios_handle_available_and_skipped_baselines(benchmark):
    assert benchmark.ratio(4.0, 2.0) == pytest.approx(2.0)
    assert benchmark.ratio(None, 2.0) is None
    assert benchmark.ratio(2.0, 0.0) is None
    assert benchmark.ratio(float("nan"), 2.0) is None

    ratios = benchmark.build_ratios(
        {
            "estimator_python": {"status": "ok", "median_s": 8.0},
            "estimator_native": {"status": "ok", "median_s": 4.0},
            "binding_direct": {"status": "skipped", "reason": "not available"},
        }
    )
    assert ratios == {
        "native_vs_python": 0.5,
        "native_vs_direct": None,
        "python_vs_direct": None,
    }


def test_entry_length_match_distinguishes_missing_and_mismatched_locals(benchmark):
    assert benchmark.entry_length_match(None, None) is True
    assert benchmark.entry_length_match(4, 4) is True
    assert benchmark.entry_length_match(4, 5) is False
    assert benchmark.entry_length_match(None, 4) is None
    assert benchmark.entry_length_match(4, None) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_quick_stats_compares_raw_nonfinite_global_values(benchmark, value):
    estimators = {
        "estimator_python": SimpleNamespace(
            res_global=value, res_local=None, backend_used="python"
        ),
        "estimator_native": SimpleNamespace(
            res_global=value, res_local=None, backend_used="rust"
        ),
    }

    stats = benchmark._quick_stats(estimators)

    assert stats["comparison"]["global_values_match"] is True
    assert stats["estimator_python"]["global_value"] is None
    assert stats["estimator_native"]["global_value"] is None


@pytest.mark.parametrize(
    "measure",
    [
        "entropy",
        "cross_entropy",
        "mutual_information",
        "conditional_mutual_information",
    ],
)
def test_build_direct_callable_requires_global_method_at_build_time(benchmark, measure):
    case = benchmark.BenchmarkCase(
        measure=measure,
        approach="mle",
        intent="global",
        n=8,
        dtype="int64",
        alphabet=4,
    )
    arrays = benchmark.make_arrays(case)

    with pytest.raises(benchmark.DirectBaselineUnavailable):
        benchmark.build_direct_callable(object(), case, arrays)


def test_descriptor_group_wire_matches_final_canonical_shape(benchmark):
    from infomeasure.backends.descriptors import dtype_code

    values = benchmark.np.array([1, 2, 1, 3], dtype=benchmark.np.int64)
    component = benchmark._descriptor_component(values)
    assert component == (
        int(values.ctypes.data),
        4,
        1,
        int(dtype_code(values.dtype)),
        int(values.strides[0]),
        0,
    )
    assert benchmark._descriptor_group(values) == (component,)

    storage = benchmark.np.array([1, 9, 2, 9, 1, 9, 3, 9], dtype=benchmark.np.int32)
    strided = storage[::2]
    strided_component = benchmark._descriptor_component(strided)
    assert strided_component == (
        int(strided.ctypes.data),
        4,
        1,
        int(dtype_code(strided.dtype)),
        int(strided.strides[0]),
        0,
    )
    with pytest.raises(benchmark.DirectBaselineUnavailable):
        benchmark._descriptor_component(
            benchmark.np.array([1.0, 2.0], dtype=benchmark.np.float64)
        )


@pytest.mark.parametrize(
    "intent,expected_result,call_names",
    [
        ("local_first", 2.5, ("local",)),
        ("global_then_local", 1.5, ("global", "local")),
    ],
)
def test_build_entropy_direct_uses_final_wire_scale_and_returns_values(
    benchmark, intent, expected_result, call_names
):
    values = benchmark.np.array([0, 1, 0, 1], dtype=benchmark.np.int32)
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="mle",
        intent=intent,
        n=len(values),
        dtype="int32",
        alphabet=2,
    )
    native = _RecordingDirectNative()
    direct = benchmark.build_direct_callable(native, case, [values])

    assert direct() == pytest.approx(expected_result)
    assert tuple(call[0] for call in native.calls) == call_names
    group_wire = benchmark._descriptor_group(values)
    assert all(call[1] == group_wire for call in native.calls)
    local_call = next(call for call in native.calls if call[0] == "local")
    assert local_call[3] == 1.0
    assert local_call[2] != 0


class _RecordingMiCmiDirectNative:
    def __init__(self):
        self.calls = []

    def mi_discrete_mle_global(self, series_args):
        self.calls.append(("mi_global", series_args))
        return 1.5

    def mi_discrete_mle_local(self, series_args, local_address, scale):
        self.calls.append(("mi_local", series_args, local_address, scale))
        return 2.5

    def cmi_discrete_mle_global(self, series_args, cond_args):
        self.calls.append(("cmi_global", series_args, cond_args))
        return 3.5

    def cmi_discrete_mle_local(self, series_args, cond_args, local_address, scale):
        self.calls.append(("cmi_local", series_args, cond_args, local_address, scale))
        return 4.5


@pytest.mark.parametrize(
    "intent,expected_result,call_names,local_calls_count",
    [
        ("global", 1.5, ("mi_global",), 0),
        ("local_first", 2.5, ("mi_local",), 1),
        ("global_then_local", 1.5, ("mi_global", "mi_local"), 1),
    ],
)
def test_build_mi_direct_uses_descriptor_abi(
    benchmark, intent, expected_result, call_names, local_calls_count
):
    x = benchmark.np.array([0, 1, 0, 1], dtype=benchmark.np.int32)
    y = benchmark.np.array([0, 1, 1, 0], dtype=benchmark.np.int64)
    arrays = [x, y]
    case = benchmark.BenchmarkCase(
        measure="mutual_information",
        approach="mle",
        intent=intent,
        n=len(x),
        dtype="int32",
        alphabet=2,
    )
    native = _RecordingMiCmiDirectNative()
    direct = benchmark.build_direct_callable(native, case, arrays)

    assert direct() == pytest.approx(expected_result)
    assert tuple(call[0] for call in native.calls) == call_names
    series_wire = tuple(benchmark._descriptor_group(array) for array in arrays)
    assert all(call[1] == series_wire for call in native.calls)
    local_calls = [call for call in native.calls if call[0].endswith("_local")]
    assert len(local_calls) == local_calls_count
    for call in local_calls:
        assert call[-2] != 0
        assert call[-1] == 1.0


@pytest.mark.parametrize(
    "intent,expected_result,call_names,local_calls_count",
    [
        ("global", 3.5, ("cmi_global",), 0),
        ("local_first", 4.5, ("cmi_local",), 1),
        ("global_then_local", 3.5, ("cmi_global", "cmi_local"), 1),
    ],
)
def test_build_cmi_direct_uses_descriptor_abi(
    benchmark, intent, expected_result, call_names, local_calls_count
):
    x = benchmark.np.array([0, 1, 0, 1], dtype=benchmark.np.int32)
    y = benchmark.np.array([0, 1, 1, 0], dtype=benchmark.np.int64)
    cond = benchmark.np.array([0, 0, 1, 1], dtype=benchmark.np.int64)
    arrays = [x, y, cond]
    case = benchmark.BenchmarkCase(
        measure="conditional_mutual_information",
        approach="mle",
        intent=intent,
        n=len(x),
        dtype="int32",
        alphabet=2,
    )
    native = _RecordingMiCmiDirectNative()
    direct = benchmark.build_direct_callable(native, case, arrays)

    assert direct() == pytest.approx(expected_result)
    assert tuple(call[0] for call in native.calls) == call_names
    series_wire = tuple(benchmark._descriptor_group(array) for array in arrays[:2])
    cond_wire = benchmark._descriptor_group(arrays[2])
    assert all(call[1] == series_wire and call[2] == cond_wire for call in native.calls)
    local_calls = [call for call in native.calls if call[0].endswith("_local")]
    assert len(local_calls) == local_calls_count
    for call in local_calls:
        assert call[-2] != 0
        assert call[-1] == 1.0


class _RecordingTransferDirectNative:
    def __init__(self):
        self.calls = []

    def te_discrete_mle_global(self, source_wire, dest_wire, src_hist, dest_hist, step):
        self.calls.append(
            ("te_global", source_wire, dest_wire, src_hist, dest_hist, step)
        )
        return 1.5

    def te_discrete_mle_local(
        self, source_wire, dest_wire, src_hist, dest_hist, step, address, scale
    ):
        self.calls.append(
            (
                "te_local",
                source_wire,
                dest_wire,
                src_hist,
                dest_hist,
                step,
                address,
                scale,
            )
        )
        return 2.5

    def te_discrete_ansb_global(
        self, source_wire, dest_wire, src_hist, dest_hist, step
    ):
        self.calls.append(
            ("te_ansb", source_wire, dest_wire, src_hist, dest_hist, step)
        )
        return 3.5, [(8, 4, 2, 1)] * 4

    def te_discrete_chao_wang_jost_global(
        self, source_wire, dest_wire, src_hist, dest_hist, step
    ):
        self.calls.append(("te_cwj", source_wire, dest_wire, src_hist, dest_hist, step))
        return 4.5, [(8, 4, 0, 0)] * 4

    def te_discrete_bayes_global(
        self,
        source_wire,
        dest_wire,
        src_hist,
        dest_hist,
        step,
        alpha_kind,
        alpha_value,
        k_override,
    ):
        self.calls.append(
            (
                "te_bayes",
                source_wire,
                dest_wire,
                src_hist,
                dest_hist,
                step,
                alpha_kind,
                alpha_value,
                k_override,
            )
        )
        return 5.5

    def cte_discrete_mle_global(
        self,
        source_wire,
        dest_wire,
        cond_wire,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    ):
        self.calls.append(
            (
                "cte_global",
                source_wire,
                dest_wire,
                cond_wire,
                src_hist,
                dest_hist,
                cond_hist,
                step,
            )
        )
        return 6.5

    def cte_discrete_mle_local(
        self,
        source_wire,
        dest_wire,
        cond_wire,
        src_hist,
        dest_hist,
        cond_hist,
        step,
        address,
        scale,
    ):
        self.calls.append(
            (
                "cte_local",
                source_wire,
                dest_wire,
                cond_wire,
                src_hist,
                dest_hist,
                cond_hist,
                step,
                address,
                scale,
            )
        )
        return 7.5


def _assert_te_direct_calls(native, source_wire, dest_wire, expected_calls):
    assert tuple(call[0] for call in native.calls) == expected_calls
    for call in native.calls:
        assert call[1] == source_wire
        assert call[2] == dest_wire
        assert call[3:6] == (2, 3, 2)
    local_calls = [call for call in native.calls if call[0].endswith("_local")]
    for call in local_calls:
        assert call[-2] != 0
        assert call[-1] == 1.0


@pytest.mark.parametrize(
    "intent,expected_result,expected_calls,expected_size_count",
    [
        ("global", 1.5, ("te_global",), 0),
        ("local", 2.5, ("te_local",), 1),
        ("local_first", 2.5, ("te_local",), 1),
        ("global_then_local", 1.5, ("te_global", "te_local"), 1),
    ],
)
def test_build_te_direct_uses_descriptor_abi_and_prop_time(
    benchmark,
    monkeypatch,
    intent,
    expected_result,
    expected_calls,
    expected_size_count,
):
    source = benchmark.np.arange(24, dtype=benchmark.np.int32)
    dest = benchmark.np.arange(24, dtype=benchmark.np.int64) % 3
    case = benchmark.BenchmarkCase(
        measure="transfer_entropy",
        approach="mle",
        intent=intent,
        n=len(source),
        dtype="int32",
        alphabet=3,
        te_params=(
            ("prop_time", 2),
            ("src_hist_len", 2),
            ("dest_hist_len", 3),
            ("step_size", 2),
        ),
    )
    native = _RecordingTransferDirectNative()
    sizes = []
    original_empty = benchmark.np.empty

    def recording_empty(shape, *args, **kwargs):
        sizes.append(int(shape))
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(benchmark.np, "empty", recording_empty)
    direct = benchmark.build_direct_callable(native, case, [source, dest])

    assert direct() == pytest.approx(expected_result)
    effective_source, effective_dest = benchmark._te_arrays_after_prop_time(
        [source, dest], case
    )
    source_wire = benchmark._descriptor_group(effective_source)
    dest_wire = benchmark._descriptor_group(effective_dest)
    expected_local_length = (len(effective_source) - 3 * 2 + 2 - 1) // 2
    _assert_te_direct_calls(native, source_wire, dest_wire, expected_calls)
    assert sizes == [expected_local_length] * expected_size_count


@pytest.mark.parametrize(
    "approach,kwargs,expected_name,expected_tail",
    [
        ("ansb", {"undersampled": 10.0}, "te_ansb", (1, 1, 1)),
        ("chao_wang_jost", {}, "te_cwj", (1, 1, 1)),
        (
            "bayes",
            {"alpha": "jeffrey", "K": 7},
            "te_bayes",
            (1, 1, 1, "jeffrey", 0.0, 7),
        ),
    ],
)
def test_build_te_direct_tuple_unwrap_and_bayes_parameters(
    benchmark, approach, kwargs, expected_name, expected_tail
):
    source = benchmark.np.array([0, 1, 0, 1, 1, 0, 0, 1], dtype=benchmark.np.int32)
    dest = benchmark.np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=benchmark.np.int64)
    case = benchmark.BenchmarkCase(
        measure="transfer_entropy",
        approach=approach,
        intent="global",
        n=len(source),
        dtype="int32",
        alphabet=2,
        kwargs=tuple(kwargs.items()),
        te_params=(("src_hist_len", 1), ("dest_hist_len", 1), ("step_size", 1)),
    )
    native = _RecordingTransferDirectNative()
    direct = benchmark.build_direct_callable(native, case, [source, dest])

    assert direct() == pytest.approx(
        {"te_ansb": 3.5, "te_cwj": 4.5, "te_bayes": 5.5}[expected_name]
    )
    assert len(native.calls) == 1
    call = native.calls[0]
    assert call[0] == expected_name
    assert call[3:] == expected_tail


def _assert_cte_direct_calls(native, wires, expected_calls):
    assert tuple(call[0] for call in native.calls) == expected_calls
    for call in native.calls:
        assert call[1:4] == wires
        assert call[4:8] == (2, 2, 3, 2)
    local_calls = [call for call in native.calls if call[0].endswith("_local")]
    for call in local_calls:
        assert call[-2] != 0
        assert call[-1] == 1.0


@pytest.mark.parametrize(
    "intent,expected_result,expected_calls,expected_size_count",
    [
        ("global", 6.5, ("cte_global",), 0),
        ("local", 7.5, ("cte_local",), 1),
        ("local_first", 7.5, ("cte_local",), 1),
        ("global_then_local", 6.5, ("cte_global", "cte_local"), 1),
    ],
)
def test_build_cte_direct_uses_descriptor_abi_and_local_prefix(
    benchmark,
    monkeypatch,
    intent,
    expected_result,
    expected_calls,
    expected_size_count,
):
    source = benchmark.np.array([0, 1, 0, 1, 1, 0, 0, 1] * 3, dtype=benchmark.np.int32)
    dest = benchmark.np.array([0, 0, 1, 1, 0, 1, 0, 1] * 3, dtype=benchmark.np.int64)
    cond = benchmark.np.array([0, 0, 0, 0, 1, 1, 1, 1] * 3, dtype=benchmark.np.int64)
    case = benchmark.BenchmarkCase(
        measure="conditional_transfer_entropy",
        approach="mle",
        intent=intent,
        n=len(source),
        dtype="int32",
        alphabet=2,
        te_params=(
            ("src_hist_len", 2),
            ("dest_hist_len", 2),
            ("cond_hist_len", 3),
            ("step_size", 2),
        ),
    )
    native = _RecordingTransferDirectNative()
    sizes = []
    original_empty = benchmark.np.empty

    def recording_empty(shape, *args, **kwargs):
        sizes.append(int(shape))
        return original_empty(shape, *args, **kwargs)

    monkeypatch.setattr(benchmark.np, "empty", recording_empty)
    direct = benchmark.build_direct_callable(native, case, [source, dest, cond])

    assert direct() == pytest.approx(expected_result)
    wires = tuple(benchmark._descriptor_group(item) for item in (source, dest, cond))
    expected_local_length = ((len(source) - 3 * 2) + 2 - 1) // 2
    _assert_cte_direct_calls(native, wires, expected_calls)
    assert sizes == [expected_local_length] * expected_size_count


def test_build_cte_direct_rejects_prop_time_and_joint_unsupported_dimensions(benchmark):
    source = benchmark.np.array([0, 1, 0, 1], dtype=benchmark.np.int32)
    dest = benchmark.np.array([0, 0, 1, 1], dtype=benchmark.np.int64)
    cond = benchmark.np.array([0, 0, 0, 0], dtype=benchmark.np.int64)
    base = dict(
        measure="conditional_transfer_entropy",
        approach="mle",
        intent="global",
        n=len(source),
        dtype="int32",
        alphabet=2,
    )
    with_prop = benchmark.BenchmarkCase(**base, te_params=(("prop_time", 1),))
    with pytest.raises(benchmark.DirectBaselineUnavailable, match="prop_time/offset"):
        benchmark.build_direct_callable(
            _RecordingTransferDirectNative(), with_prop, [source, dest, cond]
        )
    matrix_cond = benchmark.np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
    direct_case = benchmark.BenchmarkCase(**base)
    with pytest.raises(benchmark.DirectBaselineUnavailable, match="one-dimensional"):
        benchmark.build_direct_callable(
            _RecordingTransferDirectNative(),
            direct_case,
            [source, dest, matrix_cond],
        )


def test_loglog_slope_fits_power_law_flat_and_invalid_points(benchmark):
    power_law = [
        (1.0, 3.0),
        (2.0, 12.0),
        (4.0, 48.0),
        (8.0, 192.0),
    ]
    fit = benchmark.loglog_slope(power_law)

    assert fit is not None
    assert fit["slope"] == pytest.approx(2.0)
    assert fit["intercept"] == pytest.approx(math.log(3.0))
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["points"] == 4

    flat = benchmark.loglog_slope([(1.0, 5.0), (2.0, 5.0), (4.0, 5.0)])
    assert flat is not None
    assert flat["slope"] == pytest.approx(0.0, abs=1e-12)
    assert flat["r2"] == pytest.approx(1.0)

    assert benchmark.loglog_slope([(1.0, 1.0)]) is None
    assert benchmark.loglog_slope([(1.0, 1.0), (0.0, 2.0)]) is None
    assert benchmark.loglog_slope([(1.0, -1.0), (2.0, 2.0)]) is None


def test_compute_scaling_fits_baselines_and_adapter_overhead(benchmark):
    sizes = (64, 1024, 4096)
    results = _scaling_results(benchmark, sizes, (1e-4, 1e-4, 1e-4))
    scaling = benchmark.compute_scaling(results)

    assert len(scaling) == 1
    group = scaling[0]
    assert group["sizes"] == list(sizes)
    assert group["slopes"]["estimator_python"]["slope"] == pytest.approx(1.0)
    assert group["slopes"]["binding_direct"]["slope"] == pytest.approx(1.0)
    assert group["slopes"]["estimator_native"] is not None
    overhead = group["adapter_overhead"]
    assert overhead["slope"]["slope"] == pytest.approx(0.0, abs=1e-9)
    assert overhead["median_native_minus_direct_s"] == pytest.approx(1e-4)
    assert overhead["points"] == len(sizes)
    assert overhead["total_points"] == len(sizes)
    assert len(overhead["by_size"]) == len(sizes)
    assert benchmark.compute_scaling(results[:1]) == []


def test_compute_scaling_counts_positive_overhead_points_separately(benchmark):
    sizes = (64, 1024, 4096)
    results = _scaling_results(benchmark, sizes, (1e-4, 1e-4, -1e-5))

    scaling = benchmark.compute_scaling(results)
    overhead = scaling[0]["adapter_overhead"]

    assert overhead["points"] == 2
    assert overhead["total_points"] == 3
    assert overhead["slope"]["points"] == 2
    assert len(overhead["by_size"]) == 3


def test_format_json_report_is_strict_and_deterministic(benchmark):
    report = {
        "z": 1,
        "a": {
            "nan": float("nan"),
            "inf": float("inf"),
            "neg_inf": -float("inf"),
            "values": [1.0, float("nan")],
        },
    }
    text = benchmark.format_json_report(report)
    parsed = json.loads(text)

    assert parsed == {
        "a": {
            "inf": None,
            "nan": None,
            "neg_inf": None,
            "values": [1.0, None],
        },
        "z": 1,
    }
    assert "NaN" not in text
    assert text == benchmark.format_json_report(report)


def test_case_matrix_includes_required_scenarios_and_aliases(benchmark):
    initial = benchmark.build_cases("initial")
    smoke = benchmark.build_cases("smoke")
    scaling = benchmark.build_cases("scaling")
    full = benchmark.build_cases("full")

    assert [case.case_id() for case in initial] == [case.case_id() for case in smoke]
    assert [case.case_id() for case in scaling] == [case.case_id() for case in full]
    assert len(smoke) < len(full)
    assert {case.measure for case in smoke} == set(benchmark.MEASURES)
    assert {case.dtype for case in smoke} >= set(benchmark.DTYPE_SCENARIOS)
    assert {case.intent for case in smoke} == set(benchmark.INTENTS)
    assert {case.approach for case in smoke if case.measure == "entropy"} == set(
        benchmark.ENTROPY_APPROACHES
    )
    assert all(
        {case.approach for case in full if case.measure == measure}
        == set(benchmark.ENTROPY_APPROACHES)
        for measure in (
            "entropy",
            "mutual_information",
            "conditional_mutual_information",
            *benchmark.TRANSFER_MEASURES,
            *benchmark.PLANNED_MEASURES,
        )
    )
    assert not any(case.to_meta()["planned"] for case in full)
    assert {case.measure for case in smoke} == set(benchmark.MEASURES)
    assert {
        case.approach for case in smoke if case.measure == "transfer_entropy"
    } == set(benchmark.ENTROPY_APPROACHES)
    assert {
        case.approach
        for case in smoke
        if case.measure == "conditional_transfer_entropy"
    } == set(benchmark.ENTROPY_APPROACHES)
    assert {case.dtype for case in full} >= set(benchmark.DTYPE_SCENARIOS)
    assert benchmark.HIGH_CARDINALITY_ALPHABET in {case.alphabet for case in full}
    assert all(
        any(
            case.measure == measure
            and case.alphabet == benchmark.HIGH_CARDINALITY_ALPHABET
            for case in full
        )
        for measure in benchmark.MEASURES
    )
    assert any(case.warning_case == "disjoint_support" for case in full)
    assert any(case.arity == 4 for case in full)
    assert any(case.te_params for case in full)
    assert all(case.case_id().count("|n=") == 1 for case in full)


def _matching_cases(cases, measure, approach, warning_case):
    return [
        case
        for case in cases
        if case.measure == measure
        and case.approach == approach
        and case.warning_case == warning_case
    ]


@pytest.mark.parametrize(
    "measure", ["transfer_entropy", "conditional_transfer_entropy"]
)
@pytest.mark.parametrize(
    "approach, kwargs, warning_case",
    [
        ("chao_wang_jost", {}, "cwj_no_singletons_doubletons"),
        ("ansb", {"undersampled": 0.1}, "ansb_undersampled"),
    ],
)
def test_smoke_cases_include_te_cte_warning_metadata(
    benchmark, measure, approach, kwargs, warning_case
):
    matching = _matching_cases(
        benchmark.build_cases("smoke"), measure, approach, warning_case
    )
    assert len(matching) == 1
    assert matching[0].kwargs_dict == kwargs
    assert matching[0].input_count == (2 if measure == "transfer_entropy" else 3)


def test_filter_cases_supports_aliases_and_size_limits(benchmark):
    cases = benchmark.build_cases("smoke")
    filtered = benchmark.filter_cases(
        cases,
        measures=["entropy"],
        approaches=["discrete"],
        intents=["global"],
        dtypes=["int32"],
        max_n=1024,
    )

    assert filtered
    assert all(
        case.measure == "entropy"
        and case.approach == "mle"
        and case.intent == "global"
        and case.dtype == "int32"
        and case.n <= 1024
        for case in filtered
    )


def test_make_arrays_covers_bool_mixed_and_disjoint_support(benchmark):
    bool_case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="mle",
        intent="global",
        n=16,
        dtype="bool",
        alphabet=2,
    )
    mixed_case = benchmark.BenchmarkCase(
        measure="cross_entropy",
        approach="mle",
        intent="global",
        n=16,
        dtype="mixed",
        alphabet=4,
    )
    disjoint_case = benchmark.BenchmarkCase(
        measure="cross_entropy",
        approach="mle",
        intent="global",
        n=16,
        dtype="int64",
        alphabet=4,
        warning_case="disjoint_support",
    )

    bool_arrays = benchmark.make_arrays(bool_case)
    mixed_arrays = benchmark.make_arrays(mixed_case)
    disjoint_arrays = benchmark.make_arrays(disjoint_case)

    assert len(bool_arrays) == 1
    assert bool_arrays[0].dtype == bool
    assert bool_arrays[0].shape == (16,)
    assert len(mixed_arrays) == 2
    assert mixed_arrays[0].dtype == benchmark.np.int32
    assert mixed_arrays[1].dtype == benchmark.np.int64
    assert set(disjoint_arrays[0]).isdisjoint(set(disjoint_arrays[1]))

    strided_case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="mle",
        intent="global",
        n=16,
        dtype="strided",
        alphabet=4,
    )
    unsupported_case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="mle",
        intent="global",
        n=16,
        dtype="unsupported",
        alphabet=4,
    )
    strided_arrays = benchmark.make_arrays(strided_case)
    unsupported_arrays = benchmark.make_arrays(unsupported_case)
    assert strided_arrays[0].shape == (16,)
    assert not strided_arrays[0].flags.c_contiguous
    assert strided_arrays[0].strides[0] == 2 * strided_arrays[0].dtype.itemsize
    assert unsupported_arrays[0].dtype == benchmark.np.float64


@pytest.mark.parametrize("option", ["--measure", "--approach", "--intent", "--dtype"])
def test_cli_rejects_unknown_filter_values(benchmark, option):
    with pytest.raises(SystemExit) as error:
        benchmark.main(
            ["--suite", "smoke", "--list-cases", option, "definitely-not-known"]
        )

    assert error.value.code == 2


def test_cli_accepts_filter_aliases(benchmark, capsys):
    status = benchmark.main(
        [
            "--suite",
            "smoke",
            "--list-cases",
            "--measure",
            "h",
            "--approach",
            "discrete",
            "--intent",
            "global",
            "--dtype",
            "int32",
        ]
    )
    output = capsys.readouterr().out

    assert status == 0
    assert output.strip()
    assert all(
        "entropy|mle|global|dtype=int32" in line for line in output.strip().splitlines()
    )


@pytest.mark.skipif(
    os.environ.get("INFOMEASURE_RUN_TIMING_TESTS") != "1",
    reason=("optional timing smoke; set INFOMEASURE_RUN_TIMING_TESTS=1 to enable"),
)
def test_time_callable_timing_smoke(benchmark):
    summary = benchmark.time_callable(
        lambda: None,
        warmup=0,
        repeats=2,
        min_repeat_seconds=0.00001,
        max_batch=1,
    )

    assert summary["repeats"] == 2
    assert summary["batch"] == 1
    assert summary["median_s"] >= 0.0
    assert summary["p10_s"] <= summary["median_s"]
    assert summary["median_s"] <= summary["p90_s"]
    assert len(summary["samples_s"]) == 2


@pytest.mark.parametrize(
    "measure", ["mutual_information", "conditional_mutual_information"]
)
@pytest.mark.parametrize(
    "intent,expected_local_lengths_match,expected_local_values_match",
    [
        ("global", None, None),
        ("global_then_local", True, True),
    ],
)
def test_benchmark_quick_stats_shrink_matches_python(
    benchmark,
    require_native,
    measure,
    intent,
    expected_local_lengths_match,
    expected_local_values_match,
):
    import infomeasure as im

    case = benchmark.BenchmarkCase(
        measure=measure,
        approach="shrink",
        intent=intent,
        n=256,
        dtype="int64",
        alphabet=4,
    )
    result = benchmark.run_case(
        case,
        im_module=im,
        native=require_native,
        capabilities=frozenset(require_native.CAPABILITIES),
        native_backend="rust",
        warmup=0,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
        gc_control=False,
        quick_stats=True,
        use_direct=False,
        seed=benchmark.DEFAULT_SEED,
        skip_exceptions=(),
    )
    assert result["status"] == "ok"
    comparison = result["quick_stats"]["comparison"]
    assert comparison["global_values_match"] is True
    assert comparison["local_lengths_match"] is expected_local_lengths_match
    assert comparison["local_values_match"] is expected_local_values_match


@pytest.mark.parametrize(
    "measure", ["transfer_entropy", "conditional_transfer_entropy"]
)
@pytest.mark.parametrize(
    "intent,expected_local_lengths,expected_local_values",
    [
        ("global", None, None),
        ("local_first", True, True),
        ("global_then_local", True, True),
    ],
)
def test_benchmark_quick_stats_te_cte_matches_python(
    benchmark,
    require_native,
    measure,
    intent,
    expected_local_lengths,
    expected_local_values,
):
    import infomeasure as im

    case = benchmark.BenchmarkCase(
        measure=measure,
        approach="shrink",
        intent=intent,
        n=256,
        dtype="int64",
        alphabet=4,
    )
    result = benchmark.run_case(
        case,
        im_module=im,
        native=require_native,
        capabilities=frozenset(require_native.CAPABILITIES),
        native_backend="rust",
        warmup=0,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
        gc_control=False,
        quick_stats=True,
        use_direct=True,
        seed=benchmark.DEFAULT_SEED,
        skip_exceptions=(),
    )
    assert result["status"] == "ok"
    comparison = result["quick_stats"]["comparison"]
    assert comparison["global_values_match"] is True
    assert comparison["local_lengths_match"] is expected_local_lengths
    assert comparison["local_values_match"] is expected_local_values
