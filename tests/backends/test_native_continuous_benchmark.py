"""Pure helper and real-native tests for the continuous ordinal benchmark."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import numpy as np


BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "native_continuous.py"
)


@pytest.fixture(scope="module")
def benchmark():
    if not BENCHMARK_PATH.exists():
        pytest.skip("continuous benchmark harness is not present")
    spec = importlib.util.spec_from_file_location(
        "infomeasure_native_continuous_benchmark", BENCHMARK_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def test_summarize_timings_reports_summary_statistics(benchmark):
    summary = benchmark.summarize_timings([0.5, 1.0, 2.0, 3.0, 10.0])
    assert summary["median_s"] == pytest.approx(2.0)
    assert summary["p10_s"] == pytest.approx(0.7)
    assert summary["p90_s"] == pytest.approx(7.2)
    assert summary["mean_s"] == pytest.approx(3.3)
    assert summary["min_s"] == 0.5
    assert summary["max_s"] == 10.0
    assert summary["samples_s"] == [0.5, 1.0, 2.0, 3.0, 10.0]
    with pytest.raises(ValueError):
        benchmark.summarize_timings([])


def test_ratio_and_build_ratios_skip_unavailable_baselines(benchmark):
    assert benchmark.ratio(4.0, 2.0) == pytest.approx(2.0)
    assert benchmark.ratio(None, 2.0) is None
    assert benchmark.ratio(2.0, 0.0) is None
    assert benchmark.ratio(float("nan"), 2.0) is None
    ratios = benchmark.build_ratios(
        {
            "estimator_python": {"status": "ok", "median_s": 8.0},
            "estimator_native": {"status": "ok", "median_s": 4.0},
            "binding_direct": {"status": "skipped", "reason": "missing"},
        }
    )
    assert ratios == {
        "native_vs_python": pytest.approx(0.5),
        "native_vs_direct": None,
        "python_vs_direct": None,
    }


@pytest.mark.parametrize(
    "dtype,expected_dtype,stride_multiplier,contiguous",
    [
        ("float64", np.float64, 1, True),
        ("float32", np.float32, 1, True),
        ("int32", np.int32, 1, True),
        ("int64", np.int64, 1, True),
        ("uint64", np.uint64, 1, True),
        ("bool", np.bool_, 1, True),
        ("strided", np.float64, 2, False),
    ],
)
def test_make_arrays_supports_order_dtypes_and_strides(
    benchmark, dtype, expected_dtype, stride_multiplier, contiguous
):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="ordinal",
        intent="global",
        n=32,
        dtype=dtype,
        order=4,
        step_size=2,
        stable=True,
    )
    arrays = benchmark.make_arrays(case)
    assert len(arrays) == 1
    assert arrays[0].shape == (32,)
    assert arrays[0].dtype == expected_dtype
    assert arrays[0].flags.c_contiguous is contiguous
    assert arrays[0].strides[0] == stride_multiplier * np.dtype(expected_dtype).itemsize
    assert case.local_length == 32 - 3 * 2
    assert case.case_id().endswith("|n=32")
    assert case.to_meta()["order"] == 4


def test_make_arrays_cross_entropy_uses_two_inputs(benchmark):
    case = benchmark.BenchmarkCase(
        measure="cross_entropy",
        approach="ordinal",
        intent="global",
        n=16,
        dtype="uint64",
        order=3,
        step_size=1,
    )
    arrays = benchmark.make_arrays(case)
    assert len(arrays) == 2
    assert all(array.dtype == np.uint64 and array.shape == (16,) for array in arrays)
    assert benchmark.required_capabilities(case) == ("cross_entropy.ordinal.global",)


def test_required_capabilities_for_ordinal_intents(benchmark):
    for intent in ("global",):
        case = benchmark.BenchmarkCase(
            measure="entropy", approach="ordinal", intent=intent, n=8
        )
        assert benchmark.required_capabilities(case) == ("entropy.ordinal.global",)
    for intent in ("local", "local_first", "global_then_local"):
        case = benchmark.BenchmarkCase(
            measure="entropy", approach="ordinal", intent=intent, n=8
        )
        assert benchmark.required_capabilities(case) == (
            "entropy.ordinal.global",
            "entropy.ordinal.local",
        )


def test_direct_callable_requires_advertised_capability_and_method(benchmark):
    case = benchmark.BenchmarkCase(
        measure="entropy", approach="ordinal", intent="global", n=8
    )
    arrays = benchmark.make_arrays(case)
    with pytest.raises(benchmark.DirectBaselineUnavailable):
        benchmark._make_direct_callable(SimpleNamespace(CAPABILITIES=()), case, arrays)
    native = SimpleNamespace(
        CAPABILITIES=("entropy.ordinal.global",),
        ordinal_entropy_global=lambda *args: 1.0,
    )
    callable_ = benchmark._make_direct_callable(native, case, arrays)
    assert callable_() == 1.0
    local_case = benchmark.BenchmarkCase(
        measure="entropy", approach="ordinal", intent="local", n=8
    )
    with pytest.raises(benchmark.DirectBaselineUnavailable):
        benchmark._make_direct_callable(native, local_case, arrays)


def test_quick_stats_compares_native_and_python_locals(benchmark, require_native):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="ordinal",
        intent="global_then_local",
        n=64,
        order=3,
        step_size=1,
        stable=True,
    )
    arrays = benchmark.make_arrays(case)
    estimators = {
        "estimator_python": benchmark._python_estimator(case, arrays),
        "estimator_native": benchmark._native_estimator(case, arrays),
    }
    benchmark._evaluate_with_backend(
        estimators["estimator_python"], case.intent, "python"
    )
    benchmark._evaluate_with_backend(
        estimators["estimator_native"], case.intent, "rust"
    )
    stats = benchmark._quick_stats(estimators)
    assert stats["comparison"]["global_values_match"] is True
    assert stats["comparison"]["local_lengths_match"] is True
    assert stats["comparison"]["local_values_match"] is True
    assert stats["estimator_native"]["backend_used"] == "rust"
    assert stats["estimator_python"]["local_length"] == 62


RUN_CASE_CASES = (
    ("entropy", "global", None),
    ("entropy", "local", True),
    ("entropy", "local_first", True),
    ("entropy", "global_then_local", True),
    ("cross_entropy", "global", None),
)


@pytest.mark.parametrize("measure,intent,expected_local", RUN_CASE_CASES)
def test_run_case_quick_stats_parity(
    benchmark, require_native, measure, intent, expected_local
):
    case = benchmark.BenchmarkCase(
        measure=measure,
        approach="ordinal",
        intent=intent,
        n=64,
        dtype="float64",
        order=3,
        step_size=1,
        stable=True,
    )
    result = benchmark.run_case(
        case,
        native=require_native,
        capabilities=frozenset(require_native.CAPABILITIES),
        native_backend="rust",
        warmup=0,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
        quick_stats=True,
        use_direct=True,
    )
    assert result["status"] == "ok", result
    comparison = result["quick_stats"]["comparison"]
    assert comparison["global_values_match"] is True
    assert comparison["native_backend_used"] == "rust"
    assert comparison["local_lengths_match"] is expected_local
    assert comparison["local_values_match"] is expected_local
    assert result["baselines"]["estimator_native"]["status"] == "ok"
    assert result["baselines"]["binding_direct"]["status"] in ("ok", "skipped")


def test_run_case_loads_native_when_native_and_capabilities_omitted(
    benchmark, require_native
):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="ordinal",
        intent="global",
        n=64,
        dtype="float64",
        order=3,
        step_size=1,
        stable=True,
    )
    result = benchmark.run_case(
        case,
        native=None,
        capabilities=None,
        native_backend="rust",
        warmup=0,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
        quick_stats=True,
        use_direct=False,
    )
    assert result["status"] == "ok", result
    assert result["quick_stats"]["comparison"]["global_values_match"] is True
    assert result["quick_stats"]["comparison"]["native_backend_used"] == "rust"


def test_benchmark_cli_list_cases_and_json_smoke(benchmark, capsys):
    status = benchmark.main(
        [
            "--suite",
            "smoke",
            "--list-cases",
            "--measure",
            "h",
            "--intent",
            "global",
            "--dtype",
            "float64",
            "--order",
            "3",
            "--max-n",
            "256",
        ]
    )
    output = capsys.readouterr().out
    assert status == 0
    assert "entropy|ordinal|global|order=3" in output
    assert "dtype=float64" in output

    status = benchmark.main(
        [
            "--suite",
            "smoke",
            "--json",
            "--measure",
            "hx",
            "--dtype",
            "float64",
            "--order",
            "2",
            "--max-n",
            "256",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--min-repeat-ms",
            "0",
            "--max-batch",
            "1",
            "--no-direct",
        ]
    )
    output = capsys.readouterr().out
    assert status == 0
    assert '"schema_version": 1' in output


@pytest.mark.skipif(
    os.environ.get("INFOMEASURE_RUN_TIMING_TESTS") != "1",
    reason="optional timing smoke; set INFOMEASURE_RUN_TIMING_TESTS=1 to enable",
)
def test_timing_smoke(benchmark):
    summary = benchmark.time_callable(
        lambda: None,
        warmup=0,
        repeats=2,
        min_repeat_seconds=0.00001,
        max_batch=1,
    )
    assert summary["repeats"] == 2
    assert summary["median_s"] >= 0.0
    assert summary["p10_s"] <= summary["median_s"] <= summary["p90_s"]
