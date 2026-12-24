"""Pure helper and real-native tests for the continuous ordinal benchmark."""

from __future__ import annotations

import importlib.util
import json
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


def test_make_values_rejects_unknown_dtype_and_short_window(benchmark):
    with pytest.raises(ValueError, match="Unknown dtype scenario"):
        benchmark._make_values(8, 8, "mystery", 1)
    case = benchmark.BenchmarkCase(
        measure="entropy", approach="ordinal", intent="global", n=2, order=4
    )
    with pytest.raises(ValueError, match="do not fit"):
        benchmark.make_arrays(case)


def test_evaluate_estimator_rejects_unknown_intent(benchmark):
    with pytest.raises(ValueError, match="Unknown intent"):
        benchmark._evaluate_estimator(SimpleNamespace(), "mystery")


def test_json_safe_handles_nonfinite_and_numpy_scalars(benchmark):
    result = benchmark._json_safe(
        {
            "nan": float("nan"),
            "inf": float("inf"),
            "np_float": np.float64(1.5),
            "np_int": np.int64(2),
            "sequence": [np.float32(np.nan), 3.0],
        }
    )
    assert result == {
        "nan": None,
        "inf": None,
        "np_float": 1.5,
        "np_int": 2,
        "sequence": [None, 3.0],
    }


def test_time_callable_warmup_and_batch_summary(benchmark):
    summary = benchmark.time_callable(
        lambda: None,
        warmup=1,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
    )
    assert summary["repeats"] == 1
    assert summary["batch"] == 1
    assert summary["median_s"] >= 0.0


@pytest.mark.parametrize(
    "measure,intent,capabilities,methods,missing_method",
    [
        (
            "entropy",
            "global",
            ("entropy.ordinal.global",),
            {},
            "ordinal_entropy_global",
        ),
        (
            "entropy",
            "local",
            ("entropy.ordinal.global", "entropy.ordinal.local"),
            {"ordinal_entropy_global": lambda *args: 1.0},
            "ordinal_entropy_local",
        ),
        (
            "cross_entropy",
            "global",
            ("cross_entropy.ordinal.global",),
            {},
            "ordinal_cross_entropy_global",
        ),
    ],
)
def test_direct_callable_reports_missing_method(
    benchmark, measure, intent, capabilities, methods, missing_method
):
    case = benchmark.BenchmarkCase(
        measure=measure, approach="ordinal", intent=intent, n=8
    )
    arrays = benchmark.make_arrays(case)
    native = SimpleNamespace(CAPABILITIES=capabilities, **methods)
    with pytest.raises(benchmark.DirectBaselineUnavailable, match=missing_method):
        benchmark._make_direct_callable(native, case, arrays)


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


def test_run_case_skips_when_native_is_not_installed(benchmark, monkeypatch):
    import infomeasure.backends.native as native_module

    monkeypatch.setattr(native_module, "load_native", lambda: None)
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="ordinal",
        intent="global",
        n=8,
        order=2,
        step_size=1,
        stable=True,
    )
    result = benchmark.run_case(case, native=None, capabilities=None)
    assert result["status"] == "skipped"
    assert result["reason"] == "native extension is not installed"


def test_run_case_skips_missing_capabilities(benchmark):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="ordinal",
        intent="global",
        n=8,
        order=2,
        step_size=1,
        stable=True,
    )
    result = benchmark.run_case(
        case,
        native=SimpleNamespace(CAPABILITIES=()),
        capabilities=None,
    )
    assert result["status"] == "skipped"
    assert "missing capabilities" in result["reason"]


@pytest.mark.parametrize(
    "skip_exceptions,expected_status,result_key",
    [((ValueError,), "skipped", "reason"), ((), "error", "error")],
)
def test_run_case_skip_exceptions_and_error_status(
    benchmark, skip_exceptions, expected_status, result_key
):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="unknown-approach",
        intent="global",
        n=8,
        order=2,
        step_size=1,
        stable=True,
    )
    fake_native = SimpleNamespace(CAPABILITIES=("entropy.ordinal.global",))
    result = benchmark.run_case(
        case,
        native=fake_native,
        capabilities=None,
        native_backend="python",
        warmup=0,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
        use_direct=False,
        skip_exceptions=skip_exceptions,
    )
    assert result["status"] == expected_status
    assert "ValueError" in result[result_key]


def test_run_case_direct_baseline_unavailable_is_skipped(benchmark):
    case = benchmark.BenchmarkCase(
        measure="entropy",
        approach="ordinal",
        intent="global",
        n=8,
        order=2,
        step_size=1,
        stable=True,
    )
    fake_native = SimpleNamespace(CAPABILITIES=("entropy.ordinal.global",))
    result = benchmark.run_case(
        case,
        native=fake_native,
        capabilities=None,
        native_backend="python",
        warmup=0,
        repeats=1,
        min_repeat_seconds=0.0,
        max_batch=1,
        use_direct=True,
    )
    assert result["status"] == "ok"
    direct = result["baselines"]["binding_direct"]
    assert direct["status"] == "skipped"
    assert "ordinal_entropy_global" in direct["reason"]


def test_build_cases_skips_orders_larger_than_dataset_sizes(benchmark):
    cases = benchmark._build_cases("smoke", orders=(2000,), measures=("entropy",))
    assert cases
    assert all(case.order != 2000 for case in cases)
    assert all(case.local_length >= 1 for case in cases)


def test_benchmark_cli_output_file_and_text_summary(
    benchmark, require_native, tmp_path, capsys
):
    output_path = tmp_path / "continuous.json"
    status = benchmark.main(
        [
            "--suite",
            "smoke",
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
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--min-repeat-ms",
            "0",
            "--max-batch",
            "1",
            "--no-direct",
            "--output",
            str(output_path),
        ]
    )
    output = capsys.readouterr().out
    assert status == 0
    assert output_path.exists()
    report = json.loads(output_path.read_text())
    assert report["schema_version"] == 1
    assert report["results"][0]["status"] == "ok"
    assert "cases: ok=1" in output
    assert "native_vs_python=" in output


@pytest.mark.parametrize(
    "extra_args,expected_fragments",
    [
        (("--max-n", "256"), ("dtype=float64|n=256",)),
        (
            ("--dtype", "float64"),
            ("dtype=float64|n=256", "dtype=float64|n=1024"),
        ),
    ],
    ids=["dtype-omitted", "max-n-omitted"],
)
def test_benchmark_cli_list_cases_optional_filter_branches(
    benchmark, capsys, extra_args, expected_fragments
):
    status = benchmark.main(
        [
            "--suite",
            "smoke",
            "--list-cases",
            "--measure",
            "h",
            "--intent",
            "global",
            "--order",
            "3",
            *extra_args,
        ]
    )
    output = capsys.readouterr().out
    assert status == 0
    assert all(fragment in output for fragment in expected_fragments)


def _fake_skipped_run_case(case, **kwargs):
    return {
        "case_id": case.case_id(),
        "case": case.to_meta(),
        "status": "skipped",
        "reason": "fake skipped result",
    }


def test_benchmark_cli_text_summary_non_ok_result(benchmark, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "run_case", _fake_skipped_run_case)
    status = benchmark.main(
        [
            "--suite",
            "smoke",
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
    assert "1 cases: skipped=1" in output
    assert "native_vs_python=" not in output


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
