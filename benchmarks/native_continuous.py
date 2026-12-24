#!/usr/bin/env python3
"""Benchmark harness for native continuous ordinal entropy operations.

Covers ordinal entropy (global/local/local-first/global-then-local) and ordinal
cross-entropy over orders, dtypes and strided views. Baselines mirror the
discrete harness: Python estimator, native estimator through the public API and
a low-level direct binding baseline using precomputed typed descriptors.

Usage
-----
    python benchmarks/native_continuous.py --suite smoke
    python benchmarks/native_continuous.py --suite full --quick-stats --json
    python benchmarks/native_continuous.py --suite smoke --list-cases
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_SEED = 20261224
APPROACHES = ("ordinal",)
MEASURES = ("entropy", "cross_entropy")
INTENTS = ("global", "local", "local_first", "global_then_local")
LOCAL_INTENTS = ("local", "local_first", "global_then_local")
DEFAULT_ORDERS = (2, 3, 4, 5)
DTYPE_SCENARIOS = (
    "float64",
    "float32",
    "int32",
    "int64",
    "uint64",
    "bool",
    "strided",
)
SINGLE_INPUT_DTYPES = DTYPE_SCENARIOS
MULTI_INPUT_DTYPES = DTYPE_SCENARIOS
SMOKE_SIZES = (256, 1024)
FULL_SIZES = (256, 4096, 65536, 262144)
BASELINE_NAMES = ("estimator_python", "estimator_native", "binding_direct")


class DirectBaselineUnavailable(RuntimeError):
    """Raised when the direct binding entry point is not advertised."""


@dataclass(frozen=True)
class BenchmarkCase:
    """One benchmark case definition."""

    measure: str
    approach: str
    intent: str
    n: int
    dtype: str = "float64"
    order: int = 3
    step_size: int = 1
    stable: bool = True
    alphabet: int = 8

    @property
    def is_cross(self) -> bool:
        return self.measure == "cross_entropy"

    @property
    def local_length(self) -> int:
        return self.n - (self.order - 1) * self.step_size

    def group_id(self) -> str:
        return "|".join(
            (
                self.measure,
                self.approach,
                self.intent,
                f"order={self.order}",
                f"step={self.step_size}",
                f"stable={self.stable}",
                f"dtype={self.dtype}",
            )
        )

    def case_id(self) -> str:
        return f"{self.group_id()}|n={self.n}"

    def to_meta(self) -> dict[str, Any]:
        return {
            "measure": self.measure,
            "approach": self.approach,
            "intent": self.intent,
            "n": self.n,
            "dtype": self.dtype,
            "order": self.order,
            "step_size": self.step_size,
            "stable": self.stable,
            "alphabet": self.alphabet,
        }


def required_capabilities(case: BenchmarkCase) -> tuple[str, ...]:
    """Return native capabilities required for a case."""
    if case.is_cross:
        return ("cross_entropy.ordinal.global",)
    root = "entropy.ordinal"
    if case.intent == "global":
        return (f"{root}.global",)
    return (f"{root}.global", f"{root}.local")


def _make_values(n: int, alphabet: int, dtype: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.integers(0, max(2, alphabet), size=n)
    if dtype == "float64":
        return (values / max(1, alphabet - 1)).astype(np.float64)
    if dtype == "float32":
        return (values / max(1, alphabet - 1)).astype(np.float32)
    if dtype == "int32":
        return values.astype(np.int32)
    if dtype == "int64":
        return (values - alphabet // 2).astype(np.int64)
    if dtype == "uint64":
        return values.astype(np.uint64) * np.uint64(2**40)
    if dtype == "bool":
        return (values % 2).astype(bool)
    if dtype == "strided":
        storage = np.empty(n * 2, dtype=np.float64)
        storage[::2] = values / max(1, alphabet - 1)
        storage[1::2] = -99.0
        return storage[::2]
    raise ValueError(f"Unknown dtype scenario: {dtype!r}")


def make_arrays(
    case: BenchmarkCase, seed: int = DEFAULT_SEED
) -> tuple[np.ndarray, ...]:
    """Create deterministic input arrays for a benchmark case."""
    if case.local_length < 1:
        raise ValueError("order/step_size do not fit the requested length.")
    count = 2 if case.is_cross else 1
    return tuple(
        _make_values(case.n, case.alphabet, case.dtype, seed + index * 101)
        for index in range(count)
    )


def _python_estimator(case: BenchmarkCase, arrays: Sequence[np.ndarray]):
    import infomeasure as im

    kwargs = {
        "embedding_dim": case.order,
        "step_size": case.step_size,
        "stable": case.stable,
    }
    with warnings.catch_warnings(), im.backend("python"):
        warnings.simplefilter("ignore", RuntimeWarning)
        if case.is_cross:
            estimator = im.estimator(
                arrays[0],
                arrays[1],
                measure="cross_entropy",
                approach=case.approach,
                **kwargs,
            )
        else:
            estimator = im.estimator(
                arrays[0],
                measure="h",
                approach=case.approach,
                **kwargs,
            )
        return estimator


def _native_estimator(case: BenchmarkCase, arrays: Sequence[np.ndarray]):
    import infomeasure as im

    kwargs = {
        "embedding_dim": case.order,
        "step_size": case.step_size,
        "stable": case.stable,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if case.is_cross:
            return im.estimator(
                arrays[0],
                arrays[1],
                measure="cross_entropy",
                approach=case.approach,
                **kwargs,
            )
        return im.estimator(
            arrays[0],
            measure="h",
            approach=case.approach,
            **kwargs,
        )


def _evaluate_estimator(estimator, intent: str):
    if intent == "global":
        return {"global": estimator.global_val(), "local": None}
    if intent in ("local", "local_first"):
        local = estimator.local_vals()
        return {"global": estimator.res_global, "local": local}
    if intent == "global_then_local":
        global_value = estimator.global_val()
        local = estimator.local_vals()
        return {"global": global_value, "local": local}
    raise ValueError(f"Unknown intent: {intent!r}")


def _evaluate_with_backend(estimator, intent: str, backend: str):
    import infomeasure as im

    with warnings.catch_warnings(), im.backend(backend):
        warnings.simplefilter("ignore", RuntimeWarning)
        return _evaluate_estimator(estimator, intent)


def _make_direct_callable(
    native,
    case: BenchmarkCase,
    arrays: Sequence[np.ndarray],
) -> Callable[[], Any]:
    from infomeasure.backends.descriptors import continuous_variable_descriptor

    capabilities = frozenset(getattr(native, "CAPABILITIES", ()))
    for capability in required_capabilities(case):
        if capability not in capabilities:
            raise DirectBaselineUnavailable(
                f"native extension does not advertise {capability!r}"
            )
    descriptors = tuple(continuous_variable_descriptor(array).wire for array in arrays)
    if case.is_cross:
        method = getattr(native, "ordinal_cross_entropy_global", None)
        if method is None:
            raise DirectBaselineUnavailable(
                "native extension has no ordinal_cross_entropy_global method"
            )

        def run_cross(
            arrays=arrays,
            descriptors=descriptors,
            method=method,
            order=case.order,
            step_size=case.step_size,
            stable=case.stable,
        ):
            return method(
                descriptors[0],
                descriptors[1],
                order,
                step_size,
                stable,
            )

        return run_cross
    global_method = getattr(native, "ordinal_entropy_global", None)
    local_method = getattr(native, "ordinal_entropy_local", None)
    if global_method is None:
        raise DirectBaselineUnavailable(
            "native extension has no ordinal_entropy_global method"
        )
    if case.intent == "global":

        def run_global(
            arrays=arrays,
            descriptors=descriptors,
            method=global_method,
            order=case.order,
            step_size=case.step_size,
            stable=case.stable,
        ):
            return method(descriptors[0], order, step_size, stable)

        return run_global
    if local_method is None:
        raise DirectBaselineUnavailable(
            "native extension has no ordinal_entropy_local method"
        )
    output = np.empty(case.local_length, dtype=np.float64)
    local_address = int(output.ctypes.data)
    if case.intent in ("local", "local_first"):

        def run_local(
            arrays=arrays,
            descriptors=descriptors,
            method=local_method,
            output=output,
            address=local_address,
            order=case.order,
            step_size=case.step_size,
            stable=case.stable,
        ):
            return method(
                descriptors[0],
                order,
                step_size,
                stable,
                address,
                1.0,
            )

        return run_local

    def run_both(
        arrays=arrays,
        descriptors=descriptors,
        global_method=global_method,
        local_method=local_method,
        output=output,
        address=local_address,
        order=case.order,
        step_size=case.step_size,
        stable=case.stable,
    ):
        global_value = global_method(descriptors[0], order, step_size, stable)
        local_global = local_method(
            descriptors[0],
            order,
            step_size,
            stable,
            address,
            1.0,
        )
        return global_value, local_global

    return run_both


def summarize_timings(samples: Sequence[float]) -> dict[str, Any]:
    """Summarize repeated timing samples as median/percentiles."""
    if not samples:
        raise ValueError("At least one timing sample is required.")
    ordered = sorted(float(sample) for sample in samples)
    count = len(ordered)

    def percentile(fraction: float) -> float:
        if count == 1:
            return ordered[0]
        position = (count - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "median_s": percentile(0.5),
        "p10_s": percentile(0.1),
        "p90_s": percentile(0.9),
        "mean_s": sum(ordered) / count,
        "min_s": ordered[0],
        "max_s": ordered[-1],
        "samples_s": ordered,
        "repeats": count,
    }


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    if not (math.isfinite(numerator) and math.isfinite(denominator)):
        return None
    if denominator <= 0:
        return None
    return numerator / denominator


def build_ratios(baselines: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    def median(name: str):
        value = baselines.get(name)
        if not value or value.get("status") != "ok":
            return None
        return value.get("median_s")

    native = median("estimator_native")
    python = median("estimator_python")
    direct = median("binding_direct")
    return {
        "native_vs_python": ratio(native, python),
        "native_vs_direct": ratio(native, direct),
        "python_vs_direct": ratio(python, direct),
    }


def time_callable(
    callable_: Callable[[], Any],
    *,
    warmup: int = 1,
    repeats: int = 5,
    min_repeat_seconds: float = 0.002,
    max_batch: int = 1024,
) -> dict[str, Any]:
    """Measure a callable, batching tiny calls to reach the repeat target."""
    for _ in range(warmup):
        callable_()
    probe_start = time.perf_counter()
    callable_()
    single = max(time.perf_counter() - probe_start, 1e-9)
    batch = min(max_batch, max(1, math.ceil(min_repeat_seconds / single)))
    samples = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        for _ in range(batch):
            callable_()
        elapsed = (time.perf_counter() - start) / batch
        samples.append(elapsed)
    summary = summarize_timings(samples)
    summary["batch"] = batch
    return summary


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return _json_safe(value.item())
    return value


def _local_stats(estimator) -> dict[str, Any]:
    local = estimator.res_local
    if local is None:
        return {"local_length": None, "local_values": None}
    return {
        "local_length": int(len(local)),
        "local_values": [float(value) for value in local[:256]],
    }


def _quick_stats(estimators: dict[str, Any]) -> dict[str, Any]:
    python = estimators["estimator_python"]
    native = estimators["estimator_native"]
    py_global = python.res_global
    nat_global = native.res_global
    global_match = bool(
        py_global is not None
        and nat_global is not None
        and (
            (
                isinstance(py_global, float)
                and math.isnan(py_global)
                and isinstance(nat_global, float)
                and math.isnan(nat_global)
            )
            or np.isclose(py_global, nat_global, rtol=1e-10, atol=1e-12)
        )
    )
    py_local = python.res_local
    nat_local = native.res_local
    if py_local is None and nat_local is None:
        lengths_match = None
        values_match = None
    else:
        lengths_match = (
            py_local is not None
            and nat_local is not None
            and len(py_local) == len(nat_local)
        )
        values_match = bool(
            lengths_match
            and np.allclose(py_local, nat_local, rtol=1e-10, atol=1e-12, equal_nan=True)
        )
    return {
        "estimator_python": {
            "backend_used": python.backend_used,
            "global_value": (
                None
                if py_global is None or not math.isfinite(py_global)
                else float(py_global)
            ),
            **_local_stats(python),
        },
        "estimator_native": {
            "backend_used": native.backend_used,
            "global_value": None
            if nat_global is None or not math.isfinite(nat_global)
            else float(nat_global),
            "global_nonfinite": None
            if nat_global is None or math.isfinite(nat_global)
            else str(nat_global),
            **_local_stats(native),
        },
        "comparison": {
            "global_values_match": global_match,
            "local_lengths_match": lengths_match,
            "local_values_match": values_match,
            "native_backend_used": native.backend_used,
        },
    }


def _run_baseline(name: str, callable_: Callable[[], Any], **timing_kwargs):
    try:
        timing = time_callable(callable_, **timing_kwargs)
    except Exception as error:  # pragma: no cover - defensive manual harness
        return {"status": "error", "error": f"{type(error).__name__}: {error}"}
    timing["status"] = "ok"
    return timing


def run_case(
    case: BenchmarkCase,
    *,
    native=None,
    capabilities=None,
    native_backend: str = "rust",
    warmup: int = 1,
    repeats: int = 5,
    min_repeat_seconds: float = 0.002,
    max_batch: int = 1024,
    quick_stats: bool = False,
    use_direct: bool = True,
    skip_exceptions: tuple[type[BaseException], ...] = (),
) -> dict[str, Any]:
    """Run one case and return a JSON-friendly result dictionary."""
    if native is None:
        from infomeasure.backends.native import load_native

        native = load_native()
        if native is None:
            return {
                "case_id": case.case_id(),
                "case": case.to_meta(),
                "status": "skipped",
                "reason": "native extension is not installed",
            }
    capabilities = frozenset(
        capabilities
        if capabilities is not None
        else getattr(native, "CAPABILITIES", ())
    )
    required = required_capabilities(case)
    if not set(required) <= capabilities:
        return {
            "case_id": case.case_id(),
            "case": case.to_meta(),
            "status": "skipped",
            "reason": f"missing capabilities: {sorted(set(required) - capabilities)}",
        }
    arrays = make_arrays(case)
    timing_kwargs = {
        "warmup": warmup,
        "repeats": repeats,
        "min_repeat_seconds": min_repeat_seconds,
        "max_batch": max_batch,
    }
    try:
        python_estimator = _python_estimator(case, arrays)
        _evaluate_with_backend(python_estimator, case.intent, "python")
        native_estimator = _native_estimator(case, arrays)
        _evaluate_with_backend(native_estimator, case.intent, native_backend)
    except skip_exceptions as error:
        return {
            "case_id": case.case_id(),
            "case": case.to_meta(),
            "status": "skipped",
            "reason": f"{type(error).__name__}: {error}",
        }
    except Exception as error:
        return {
            "case_id": case.case_id(),
            "case": case.to_meta(),
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }

    results: dict[str, Any] = {}
    estimators = {
        "estimator_python": _python_estimator(case, arrays),
        "estimator_native": _native_estimator(case, arrays),
    }

    def python_call():
        estimator = _python_estimator(case, arrays)
        _evaluate_with_backend(estimator, case.intent, "python")

    def native_call():
        estimator = _native_estimator(case, arrays)
        _evaluate_with_backend(estimator, case.intent, native_backend)

    results["estimator_python"] = _run_baseline(
        "estimator_python", python_call, **timing_kwargs
    )
    results["estimator_native"] = _run_baseline(
        "estimator_native", native_call, **timing_kwargs
    )

    # Evaluate persistent estimator instances once for quick stats/result checks.
    if quick_stats:
        _evaluate_with_backend(estimators["estimator_python"], case.intent, "python")
        _evaluate_with_backend(
            estimators["estimator_native"], case.intent, native_backend
        )

    if use_direct:
        try:
            direct_callable = _make_direct_callable(native, case, arrays)
        except DirectBaselineUnavailable as error:
            results["binding_direct"] = {"status": "skipped", "reason": str(error)}
        else:
            results["binding_direct"] = _run_baseline(
                "binding_direct", direct_callable, **timing_kwargs
            )
    else:
        results["binding_direct"] = {
            "status": "skipped",
            "reason": "disabled by --no-direct",
        }

    payload: dict[str, Any] = {
        "case_id": case.case_id(),
        "case": case.to_meta(),
        "status": "ok",
        "baselines": results,
        "ratios": build_ratios(results),
    }
    if quick_stats:
        payload["quick_stats"] = _quick_stats(estimators)
    return payload


def _build_cases(
    suite: str, *, orders: Sequence[int], measures: Sequence[str]
) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    sizes = SMOKE_SIZES if suite == "smoke" else FULL_SIZES
    for measure in measures:
        for intent in INTENTS:
            if measure == "cross_entropy" and intent != "global":
                continue
            for order in orders:
                for n in sizes:
                    if n - (order - 1) < 1:
                        continue
                    cases.append(
                        BenchmarkCase(
                            measure=measure,
                            approach="ordinal",
                            intent=intent,
                            n=n,
                            dtype="float64",
                            order=order,
                        )
                    )
            for dtype in (
                SINGLE_INPUT_DTYPES if measure == "entropy" else MULTI_INPUT_DTYPES
            ):
                cases.append(
                    BenchmarkCase(
                        measure=measure,
                        approach="ordinal",
                        intent=intent,
                        n=sizes[-1],
                        dtype=dtype,
                        order=3,
                    )
                )
    return cases


def _environment(native) -> dict[str, Any]:
    return {
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "native_available": native is not None,
        "native_capabilities": sorted(getattr(native, "CAPABILITIES", ()))
        if native is not None
        else [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--json", action="store_true", help="Emit JSON only.")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--measure",
        action="append",
        choices=MEASURES + ("h", "hx"),
    )
    parser.add_argument("--intent", action="append", choices=INTENTS)
    parser.add_argument("--dtype", action="append", choices=DTYPE_SCENARIOS)
    parser.add_argument(
        "--order",
        action="append",
        type=int,
    )
    parser.add_argument("--max-n", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--min-repeat-ms", type=float, default=2.0)
    parser.add_argument("--max-batch", type=int, default=1024)
    parser.add_argument("--no-direct", action="store_true")
    parser.add_argument("--quick-stats", action="store_true")
    parser.add_argument("--native-backend", choices=("rust", "auto"), default="rust")
    args = parser.parse_args(list(argv) if argv is not None else None)

    measures = tuple(
        {"h": "entropy", "hx": "cross_entropy"}.get(item, item)
        for item in (args.measure or MEASURES)
    )
    orders = tuple(args.order or DEFAULT_ORDERS)
    cases = _build_cases(args.suite, orders=orders, measures=measures)
    if args.intent:
        cases = [case for case in cases if case.intent in set(args.intent)]
    if args.dtype:
        cases = [case for case in cases if case.dtype in set(args.dtype)]
    if args.max_n is not None:
        cases = [case for case in cases if case.n <= args.max_n]

    if args.list_cases:
        lines = [case.case_id() for case in cases]
        print("\n".join(lines))
        return 0

    from infomeasure.backends.native import load_native

    native = load_native()
    results = []
    for case in cases:
        results.append(
            run_case(
                case,
                native=native,
                native_backend=args.native_backend,
                warmup=args.warmup,
                repeats=args.repeats,
                min_repeat_seconds=args.min_repeat_ms / 1000.0,
                max_batch=args.max_batch,
                quick_stats=args.quick_stats,
                use_direct=not args.no_direct,
                skip_exceptions=(Exception,),
            )
        )
    report = {
        "schema_version": SCHEMA_VERSION,
        "environment": _environment(native),
        "suite": args.suite,
        "results": results,
    }
    report = _json_safe(report)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        statuses = defaultdict(int)
        for result in results:
            statuses[result["status"]] += 1
        print(
            f"{len(results)} cases: "
            + ", ".join(
                f"{status}={count}" for status, count in sorted(statuses.items())
            )
        )
        for result in results[:10]:
            if result["status"] == "ok":
                print(
                    f"{result['case_id']} native_vs_python="
                    f"{result['ratios'].get('native_vs_python')}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
