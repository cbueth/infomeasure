#!/usr/bin/env python3
"""Benchmark harness for native discrete information estimators.

This script is a manual/full-matrix performance harness for the optional native
(Rust) backend.  It intentionally lives outside the Python package and depends
only on NumPy and the standard library.

Usage
-----
Run a small smoke matrix::

    python benchmarks/native_discrete.py --suite smoke

Run the larger scaling/full matrix and write JSON + a human summary::

    python benchmarks/native_discrete.py --suite full --output results.json

Emit only machine-readable JSON (or list selected case IDs)::

    python benchmarks/native_discrete.py --suite smoke --json
    python benchmarks/native_discrete.py --suite full --list-cases

``initial`` is an alias for ``smoke`` and ``scaling`` is an alias for ``full``.
Useful filters and knobs include ``--measure``, ``--approach``, ``--intent``,
``--dtype``, ``--max-n``, ``--repeats``, ``--warmup``, ``--min-repeat-ms``,
``--no-direct``, ``--quick-stats``, and ``--native-backend {rust,auto}``.

Baselines
---------
``estimator_python``
    Public ``infomeasure.estimator`` construction + requested intent with the
    Python backend forced.
``estimator_native``
    The same public API with ``--native-backend`` (forced ``rust`` by default,
    or ``auto``).  A case whose forced call falls back to Python is skipped with
    a recorded reason instead of timing the Python implementation.
``binding_direct``
    Low-level native entry-point calls using precomputed typed descriptors and,
    for local outputs, one preallocated float64 output buffer.  This is the
    lower-bound baseline that exposes Python adapter/estimator overhead.
    Direct baselines are implemented for the migrated entropy, cross-entropy,
    MI, CMI, TE and CTE descriptor entry points.

Matrix
------
The harness covers discrete entropy, cross-entropy, MI, CMI, TE and CTE cases
for all migrated non-NSB approaches.  Cases are skipped gracefully when their
migrated ``.global``/``.local`` capabilities are absent from the installed
native extension.
Dtype scenarios include int32/int64, negative labels, sparse/wide labels,
bool, strided views, unsupported fallback labels, and mixed-dtype multi-input
cases.  Intents are ``global``, ``local``, ``local_first``, and
``global_then_local`` for local-capable approaches; global-only approaches
only run ``global``.  Scaling/full includes a size grid for log-log slope
analysis and adapter-overhead slope analysis.

Timing methodology
------------------
Each baseline gets warmup calls, garbage-collector control, a probe calibration,
and repeated timed batches.  Tiny calls are batched to reach
``--min-repeat-ms``; per-call times are reported as median/p10/p90 plus
min/max/mean and raw repeat samples.  ``--quick-stats`` optionally records
result values/backend used and compares Python/native outputs (still measured
outside the timed region).

Output
------
The JSON report contains environment metadata (git commit, Python, NumPy,
native-extension/wheel availability and capabilities, platform), per-case
timings, ratios, and top-level scaling fits.  Non-finite numbers are encoded
as JSON ``null`` so the report is valid strict JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_SEED = 20261222

LOCAL_APPROACHES = ("mle", "miller_madow", "shrink", "grassberger", "zhang")
ENTROPY_APPROACHES = LOCAL_APPROACHES + (
    "bonachela",
    "chao_shen",
    "chao_wang_jost",
    "bayes",
    "ansb",
)
CROSS_APPROACHES = ("mle", "miller_madow", "bayes")
TRANSFER_MEASURES = (
    "transfer_entropy",
    "conditional_transfer_entropy",
)
# Kept empty: all discrete measure families now use the descriptor ABI.
PLANNED_MEASURES = ()
MEASURES = (
    "entropy",
    "cross_entropy",
    "mutual_information",
    "conditional_mutual_information",
) + TRANSFER_MEASURES
MEASURE_FAMILIES = {
    "entropy": "entropy.discrete",
    "cross_entropy": "cross_entropy.discrete",
    "mutual_information": "mi.discrete",
    "conditional_mutual_information": "cmi.discrete",
    "transfer_entropy": "te.discrete",
    "conditional_transfer_entropy": "cte.discrete",
}
MEASURE_APPROACHES = {
    "entropy": ENTROPY_APPROACHES,
    "cross_entropy": CROSS_APPROACHES,
    "mutual_information": ENTROPY_APPROACHES,
    "conditional_mutual_information": ENTROPY_APPROACHES,
    **{measure: ENTROPY_APPROACHES for measure in TRANSFER_MEASURES},
}
APPROACH_KWARGS = {
    approach: {}
    for approach in (
        "mle",
        "miller_madow",
        "shrink",
        "grassberger",
        "zhang",
        "bonachela",
        "chao_shen",
        "chao_wang_jost",
    )
}
APPROACH_KWARGS["bayes"] = {"alpha": "jeffrey"}
APPROACH_KWARGS["ansb"] = {"undersampled": 10.0}
INTENTS = ("global", "local", "local_first", "global_then_local")
LOCAL_INTENTS = ("local", "local_first", "global_then_local")
DTYPE_SCENARIOS = (
    "int32",
    "int64",
    "negative",
    "sparse",
    "wide",
    "bool",
    "strided",
    "unsupported",
    "mixed",
)
SINGLE_INPUT_DTYPES = (
    "int32",
    "int64",
    "negative",
    "sparse",
    "wide",
    "bool",
    "strided",
    "unsupported",
)
MULTI_INPUT_DTYPES = SINGLE_INPUT_DTYPES + ("mixed",)
SUITE_ALIASES = {
    "smoke": "smoke",
    "initial": "smoke",
    "scaling": "full",
    "full": "full",
}
MEASURE_ALIASES = {
    "h": "entropy",
    "entropy": "entropy",
    "hx": "cross_entropy",
    "cross_entropy": "cross_entropy",
    "mi": "mutual_information",
    "mutual_information": "mutual_information",
    "cmi": "conditional_mutual_information",
    "conditional_mutual_information": "conditional_mutual_information",
    "te": "transfer_entropy",
    "transfer_entropy": "transfer_entropy",
    "cte": "conditional_transfer_entropy",
    "conditional_transfer_entropy": "conditional_transfer_entropy",
}
APPROACH_ALIASES = {"discrete": "mle"}
FULL_SIZES = (64, 1024, 16384, 262144, 1048576)
HIGH_CARDINALITY_ALPHABET = 128
HIGH_CARDINALITY_SIZES = (1024, 16384, 65536)
APPROACH_MAX_N = {
    "zhang": 16384,
    "chao_wang_jost": 8192,
}
BASELINE_NAMES = ("estimator_python", "estimator_native", "binding_direct")


def public_approach(approach: str) -> str:
    """Map the capability approach key to the public estimator approach name."""
    return "discrete" if approach == "mle" else approach


def _freeze_mapping(mapping: dict[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    if not mapping:
        return ()
    return tuple(sorted(mapping.items()))


def _format_kwargs(mapping: dict[str, Any]) -> str:
    if not mapping:
        return ""
    return ",".join(f"{key}={value}" for key, value in sorted(mapping.items()))


@dataclass(frozen=True)
class BenchmarkCase:
    """One benchmark case definition."""

    measure: str
    approach: str
    intent: str
    n: int
    dtype: str = "int64"
    alphabet: int = 8
    kwargs: tuple[tuple[str, Any], ...] = ()
    te_params: tuple[tuple[str, Any], ...] = ()
    arity: int | None = None
    warning_case: str | None = None

    @property
    def public_approach(self) -> str:
        return public_approach(self.approach)

    @property
    def kwargs_dict(self) -> dict[str, Any]:
        return dict(self.kwargs)

    @property
    def te_params_dict(self) -> dict[str, Any]:
        return dict(self.te_params)

    @property
    def input_count(self) -> int:
        if self.measure == "entropy":
            return 1
        if self.measure == "cross_entropy":
            return 2
        if self.measure == "mutual_information":
            return self.arity if self.arity is not None else 2
        if self.measure in (
            "conditional_mutual_information",
            "conditional_transfer_entropy",
        ):
            return 3
        if self.measure == "transfer_entropy":
            return 2
        raise ValueError(f"Unknown measure: {self.measure!r}")

    def _group_parts(self) -> list[str]:
        parts = [
            self.measure,
            self.approach,
            self.intent,
            f"dtype={self.dtype}",
            f"alphabet={self.alphabet}",
        ]
        if self.arity is not None:
            parts.append(f"arity={self.arity}")
        if self.warning_case:
            parts.append(f"warning={self.warning_case}")
        kwargs_text = _format_kwargs(self.kwargs_dict)
        if kwargs_text:
            parts.append(f"kwargs={kwargs_text}")
        te_text = _format_kwargs(self.te_params_dict)
        if te_text:
            parts.append(f"te={te_text}")
        return parts

    def group_id(self) -> str:
        """Stable group identifier used for scaling-slope analysis."""
        return "|".join(self._group_parts())

    def case_id(self) -> str:
        """Stable, human-readable case identifier."""
        return f"{self.group_id()}|n={self.n}"

    def to_meta(self) -> dict[str, Any]:
        return {
            "measure": self.measure,
            "approach": self.approach,
            "public_approach": self.public_approach,
            "intent": self.intent,
            "n": self.n,
            "dtype": self.dtype,
            "alphabet": self.alphabet,
            "kwargs": self.kwargs_dict,
            "te_params": self.te_params_dict,
            "arity": self.arity,
            "warning_case": self.warning_case,
            "planned": self.measure in PLANNED_MEASURES,
        }


def required_capabilities(case: BenchmarkCase) -> tuple[str, ...]:
    """Return the migrated native capabilities required for a case."""
    base = f"{MEASURE_FAMILIES[case.measure]}.{case.approach}"
    if case.intent == "global":
        return (f"{base}.global",)
    if case.intent in ("local", "local_first"):
        return (f"{base}.local",)
    return (f"{base}.global", f"{base}.local")


def _sizes_for(approach: str, alphabet: int) -> list[int]:
    sizes = HIGH_CARDINALITY_SIZES if alphabet >= 64 else FULL_SIZES
    cap = APPROACH_MAX_N.get(approach, 1 << 20)
    return [n for n in sizes if n <= cap]


def _add_case(
    cases: list[BenchmarkCase],
    seen: set[str],
    *,
    measure: str,
    approach: str,
    intent: str,
    n: int,
    dtype: str = "int64",
    alphabet: int = 8,
    kwargs: dict[str, Any] | None = None,
    te_params: dict[str, Any] | None = None,
    arity: int | None = None,
    warning_case: str | None = None,
) -> None:
    if dtype == "mixed" and measure == "entropy":
        return
    if dtype == "bool":
        alphabet = min(alphabet, 2)
    case = BenchmarkCase(
        measure=measure,
        approach=approach,
        intent=intent,
        n=n,
        dtype=dtype,
        alphabet=max(1, alphabet),
        kwargs=_freeze_mapping(kwargs),
        te_params=_freeze_mapping(te_params),
        arity=arity,
        warning_case=warning_case,
    )
    case_id = case.case_id()
    if case_id in seen:
        return
    seen.add(case_id)
    cases.append(case)


def _smoke_cases() -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()

    def add(*args: Any, **kwargs: Any) -> None:
        _add_case(cases, seen, *args, **kwargs)

    for approach in ENTROPY_APPROACHES:
        kwargs = APPROACH_KWARGS[approach]
        add(
            measure="entropy",
            approach=approach,
            intent="global",
            n=256,
            alphabet=8,
            kwargs=kwargs,
        )
        if approach in LOCAL_APPROACHES:
            for intent in LOCAL_INTENTS:
                add(
                    measure="entropy",
                    approach=approach,
                    intent=intent,
                    n=256,
                    alphabet=8,
                    kwargs=kwargs,
                )

    for dtype in SINGLE_INPUT_DTYPES:
        add(
            measure="entropy",
            approach="mle",
            intent="global",
            n=1024,
            dtype=dtype,
            alphabet=2 if dtype == "bool" else 8,
        )
    add(measure="entropy", approach="mle", intent="local_first", n=1024, dtype="int32")
    add(
        measure="entropy",
        approach="mle",
        intent="local_first",
        n=1024,
        dtype="bool",
        alphabet=2,
    )

    for approach in CROSS_APPROACHES:
        add(
            measure="cross_entropy",
            approach=approach,
            intent="global",
            n=256,
            alphabet=8,
            kwargs=APPROACH_KWARGS[approach],
        )
    for dtype in MULTI_INPUT_DTYPES:
        add(
            measure="cross_entropy",
            approach="mle",
            intent="global",
            n=1024,
            dtype=dtype,
            alphabet=2 if dtype == "bool" else 8,
        )

    # Active MI/CMI cases (including all approaches and local intents).
    for measure in ("mutual_information", "conditional_mutual_information"):
        for approach in ENTROPY_APPROACHES:
            kwargs = APPROACH_KWARGS[approach]
            add(
                measure=measure,
                approach=approach,
                intent="global",
                n=256,
                alphabet=4,
                kwargs=kwargs,
            )
            if approach in LOCAL_APPROACHES:
                for intent in LOCAL_INTENTS:
                    add(
                        measure=measure,
                        approach=approach,
                        intent=intent,
                        n=256,
                        alphabet=4,
                        kwargs=kwargs,
                    )
    for dtype in MULTI_INPUT_DTYPES:
        add(
            measure="mutual_information",
            approach="mle",
            intent="global",
            n=1024,
            dtype=dtype,
            alphabet=2 if dtype == "bool" else 8,
        )
        add(
            measure="conditional_mutual_information",
            approach="mle",
            intent="global",
            n=1024,
            dtype=dtype,
            alphabet=2 if dtype == "bool" else 8,
        )
    add(
        measure="mutual_information",
        approach="mle",
        intent="global",
        n=256,
        alphabet=4,
        arity=4,
    )

    # Active TE/CTE cases (all approaches, local intents and dtype matrix).
    for measure in TRANSFER_MEASURES:
        for approach in ENTROPY_APPROACHES:
            kwargs = APPROACH_KWARGS[approach]
            add(
                measure=measure,
                approach=approach,
                intent="global",
                n=256,
                alphabet=4,
                kwargs=kwargs,
            )
            if approach in LOCAL_APPROACHES:
                for intent in LOCAL_INTENTS:
                    add(
                        measure=measure,
                        approach=approach,
                        intent=intent,
                        n=256,
                        alphabet=4,
                        kwargs=kwargs,
                    )
        for dtype in MULTI_INPUT_DTYPES:
            add(
                measure=measure,
                approach="mle",
                intent="global",
                n=1024,
                dtype=dtype,
                alphabet=2 if dtype == "bool" else 8,
            )

    # Warning-metadata / degenerate-input cases.
    add(
        measure="entropy",
        approach="chao_wang_jost",
        intent="global",
        n=64,
        alphabet=1,
        warning_case="cwj_no_singletons_doubletons",
    )
    add(
        measure="entropy",
        approach="ansb",
        intent="global",
        n=64,
        alphabet=4,
        kwargs={"undersampled": 0.1},
        warning_case="ansb_undersampled",
    )
    add(
        measure="cross_entropy",
        approach="mle",
        intent="global",
        n=64,
        alphabet=4,
        warning_case="disjoint_support",
    )
    for measure in (
        "mutual_information",
        "conditional_mutual_information",
        *TRANSFER_MEASURES,
    ):
        add(
            measure=measure,
            approach="chao_wang_jost",
            intent="global",
            n=64,
            alphabet=1,
            warning_case="cwj_no_singletons_doubletons",
        )
        add(
            measure=measure,
            approach="ansb",
            intent="global",
            n=64,
            alphabet=4,
            kwargs={"undersampled": 0.1},
            warning_case="ansb_undersampled",
        )
    return cases


def _full_cases() -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()

    def add(*args: Any, **kwargs: Any) -> None:
        _add_case(cases, seen, *args, **kwargs)

    # Scaling grid: every approach, every applicable intent, default alphabet.
    for measure, approaches in MEASURE_APPROACHES.items():
        for approach in approaches:
            kwargs = APPROACH_KWARGS[approach]
            intents = (
                INTENTS
                if approach in LOCAL_APPROACHES and measure != "cross_entropy"
                else ("global",)
            )
            for intent in intents:
                for n in _sizes_for(approach, 8):
                    add(
                        measure=measure,
                        approach=approach,
                        intent=intent,
                        n=n,
                        alphabet=8,
                        kwargs=kwargs,
                    )

    # Small- and high-cardinality scaling grids for MLE global paths.
    for measure in MEASURES:
        for alphabet in (2, HIGH_CARDINALITY_ALPHABET):
            for n in _sizes_for("mle", alphabet):
                add(
                    measure=measure,
                    approach="mle",
                    intent="global",
                    n=n,
                    alphabet=alphabet,
                )

    # Dtype matrix across measures (including mixed multi-input dtypes).
    for measure in MEASURES:
        dtypes = SINGLE_INPUT_DTYPES if measure == "entropy" else MULTI_INPUT_DTYPES
        for dtype in dtypes:
            add(
                measure=measure,
                approach="mle",
                intent="global",
                n=4096,
                dtype=dtype,
                alphabet=2 if dtype == "bool" else 8,
            )
    for measure in (
        "entropy",
        "mutual_information",
        "conditional_mutual_information",
    ):
        for dtype in ("int32", "int64", "bool", "mixed"):
            add(
                measure=measure,
                approach="mle",
                intent="local_first",
                n=1024,
                dtype=dtype,
                alphabet=2 if dtype == "bool" else 8,
            )

    # MI arity variants (2 default; 3 and 4 extra inputs).
    for arity in (3, 4):
        for n in (64, 1024, 16384):
            add(
                measure="mutual_information",
                approach="mle",
                intent="global",
                n=n,
                alphabet=4,
                arity=arity,
            )

    # TE/CTE history/step/prop_time variants.
    for te_params in (
        {"prop_time": 1},
        {"src_hist_len": 2, "dest_hist_len": 2},
        {"step_size": 2},
    ):
        for n in (1024, 16384):
            add(
                measure="transfer_entropy",
                approach="mle",
                intent="global",
                n=n,
                alphabet=4,
                te_params=te_params,
            )
    for te_params in (
        {"src_hist_len": 2, "dest_hist_len": 2, "cond_hist_len": 2},
        {"step_size": 2},
    ):
        for n in (1024, 16384):
            add(
                measure="conditional_transfer_entropy",
                approach="mle",
                intent="global",
                n=n,
                alphabet=4,
                te_params=te_params,
            )

    # Warning-metadata / degenerate-input cases.
    for measure in (
        "entropy",
        "mutual_information",
        "conditional_mutual_information",
        "transfer_entropy",
        "conditional_transfer_entropy",
    ):
        add(
            measure=measure,
            approach="chao_wang_jost",
            intent="global",
            n=64,
            alphabet=1,
            warning_case="cwj_no_singletons_doubletons",
        )
        add(
            measure=measure,
            approach="ansb",
            intent="global",
            n=64,
            alphabet=4,
            kwargs={"undersampled": 0.1},
            warning_case="ansb_undersampled",
        )
    add(
        measure="cross_entropy",
        approach="mle",
        intent="global",
        n=64,
        alphabet=4,
        warning_case="disjoint_support",
    )
    return cases


def build_cases(suite: str) -> list[BenchmarkCase]:
    """Build the benchmark case matrix for ``smoke`` or ``full``."""
    canonical = SUITE_ALIASES.get(suite, suite)
    if canonical == "smoke":
        return _smoke_cases()
    if canonical == "full":
        return _full_cases()
    raise ValueError(f"Unknown suite: {suite!r}")


def filter_cases(
    cases: Sequence[BenchmarkCase],
    *,
    measures: Sequence[str] | None = None,
    approaches: Sequence[str] | None = None,
    intents: Sequence[str] | None = None,
    dtypes: Sequence[str] | None = None,
    max_n: int | None = None,
    min_n: int | None = None,
) -> list[BenchmarkCase]:
    """Filter cases by CLI-style metadata selections."""
    normalized_approaches = None
    if approaches:
        normalized_approaches = {
            APPROACH_ALIASES.get(approach, approach) for approach in approaches
        }
    selected = []
    for case in cases:
        if measures and case.measure not in measures:
            continue
        if normalized_approaches and case.approach not in normalized_approaches:
            continue
        if intents and case.intent not in intents:
            continue
        if dtypes and case.dtype not in dtypes:
            continue
        if max_n is not None and case.n > max_n:
            continue
        if min_n is not None and case.n < min_n:
            continue
        selected.append(case)
    return selected


# ---------------------------------------------------------------------------
# Deterministic input generation
# ---------------------------------------------------------------------------


def _labels_from_codes(
    codes: np.ndarray,
    scenario: str,
    alphabet: int,
    *,
    input_index: int,
    share_labels: bool = False,
) -> np.ndarray:
    if scenario == "int32":
        return codes.astype(np.int32)
    if scenario == "int64":
        return codes.astype(np.int64)
    if scenario == "negative":
        return (codes - alphabet // 2).astype(np.int64)
    if scenario == "wide":
        return (codes * (1 << 40)).astype(np.int64)
    if scenario == "sparse":
        labels = np.array(
            [
                (-1 if index % 2 else 1) * ((index + 1) ** 3) * 1_000_003
                for index in range(max(1, alphabet))
            ],
            dtype=np.int64,
        )
        return labels[codes % len(labels)]
    if scenario == "bool":
        return (codes % 2).astype(np.bool_)
    if scenario == "strided":
        return codes.astype(np.int64)
    if scenario == "unsupported":
        return codes.astype(np.float64) + 0.5
    if scenario == "mixed":
        if share_labels:
            dtype = np.int32 if input_index == 0 else np.int64
            return codes.astype(dtype)
        if input_index == 0:
            return codes.astype(np.int32)
        if input_index == 1:
            return (codes - alphabet // 2).astype(np.int64)
        return (codes % 2).astype(np.bool_)
    raise ValueError(f"Unknown dtype scenario: {scenario!r}")


def make_arrays(case: BenchmarkCase, seed: int = DEFAULT_SEED) -> list[np.ndarray]:
    """Create deterministic label arrays for a case."""
    rng = np.random.default_rng(seed)
    n = case.n
    alphabet = max(1, case.alphabet)
    inputs = case.input_count

    if case.warning_case == "disjoint_support":
        if case.measure != "cross_entropy" or case.dtype not in ("int64", "int32"):
            raise ValueError("disjoint_support requires integer cross-entropy data")
        p_codes = rng.integers(0, alphabet, size=n, dtype=np.int64)
        q_codes = p_codes + alphabet
        return [
            _labels_from_codes(
                p_codes, case.dtype, alphabet, input_index=0, share_labels=True
            ),
            _labels_from_codes(
                q_codes, case.dtype, alphabet, input_index=1, share_labels=True
            ),
        ]

    if case.warning_case == "cwj_no_singletons_doubletons":
        codes_list = [np.zeros(n, dtype=np.int64) for _ in range(inputs)]
    else:
        first = rng.integers(0, alphabet, size=n, dtype=np.int64)
        codes_list = [first]
        for index in range(1, inputs):
            noise = rng.integers(0, alphabet, size=n, dtype=np.int64)
            codes_list.append((np.roll(codes_list[index - 1], 1) + noise) % alphabet)

    share_labels = case.measure == "cross_entropy"
    arrays = [
        _labels_from_codes(
            codes,
            case.dtype,
            alphabet,
            input_index=index,
            share_labels=share_labels,
        )
        for index, codes in enumerate(codes_list)
    ]
    if case.dtype == "strided":
        strided = []
        for labels in arrays:
            storage = np.zeros(labels.shape[0] * 2, dtype=labels.dtype)
            storage[::2] = labels
            strided.append(storage[::2])
        return strided
    return arrays


# ---------------------------------------------------------------------------
# Estimator and direct-binding baselines
# ---------------------------------------------------------------------------


def build_estimator(im_module: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]):
    """Construct the public estimator for a case."""
    kwargs = case.kwargs_dict
    public = case.public_approach
    base = "e"
    measure = case.measure
    if measure == "entropy":
        return im_module.estimator(
            arrays[0], measure="entropy", approach=public, base=base, **kwargs
        )
    if measure == "cross_entropy":
        return im_module.estimator(
            arrays[0],
            arrays[1],
            measure="cross_entropy",
            approach=public,
            base=base,
            **kwargs,
        )
    if measure == "mutual_information":
        return im_module.estimator(
            *arrays, measure="mutual_information", approach=public, base=base, **kwargs
        )
    if measure == "conditional_mutual_information":
        return im_module.estimator(
            arrays[0],
            arrays[1],
            measure="conditional_mutual_information",
            approach=public,
            cond=arrays[2],
            base=base,
            **kwargs,
        )
    te_defaults = {
        "step_size": 1,
        "prop_time": 0,
        "src_hist_len": 1,
        "dest_hist_len": 1,
        "cond_hist_len": 1,
    }
    te_defaults.update(case.te_params_dict)
    if measure == "transfer_entropy":
        return im_module.estimator(
            arrays[0],
            arrays[1],
            measure="transfer_entropy",
            approach=public,
            base=base,
            **te_defaults,
            **kwargs,
        )
    if measure == "conditional_transfer_entropy":
        return im_module.estimator(
            arrays[0],
            arrays[1],
            measure="conditional_transfer_entropy",
            approach=public,
            cond=arrays[2],
            base=base,
            **te_defaults,
            **kwargs,
        )
    raise ValueError(f"Unknown measure: {measure!r}")


def exercise_estimator(
    im_module: Any,
    case: BenchmarkCase,
    arrays: Sequence[np.ndarray],
    backend_policy: str,
):
    """Construct and exercise one estimator request intent."""
    with im_module.backend(backend_policy):
        estimator = build_estimator(im_module, case, arrays)
        if case.intent == "global":
            estimator.global_val()
        elif case.intent == "local":
            estimator.local_vals()
        elif case.intent == "local_first":
            estimator.local_vals()
            estimator.global_val()
        elif case.intent == "global_then_local":
            estimator.global_val()
            estimator.local_vals()
        else:
            raise ValueError(f"Unknown intent: {case.intent!r}")
        return estimator


class DirectBaselineUnavailable(Exception):
    """Raised when a low-level direct baseline cannot be constructed."""


def _require_direct_method(native: Any, name: str) -> Callable[..., Any]:
    method = getattr(native, name, None)
    if method is None:
        raise DirectBaselineUnavailable(f"native method {name} is absent")
    return method


def _bayes_direct_args(kwargs: dict[str, Any]) -> tuple[str, float, int | None]:
    alpha = kwargs.get("alpha", "jeffrey")
    k_override = kwargs.get("K")
    if isinstance(alpha, str):
        lower = alpha.lower()
        if lower in ("jeffrey", "laplace", "sch-grass", "min-max"):
            return lower, 0.0, k_override
        raise DirectBaselineUnavailable(f"Unsupported Bayes alpha {alpha!r}")
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        return "value", float(alpha), k_override
    raise DirectBaselineUnavailable(f"Unsupported Bayes alpha {alpha!r}")


def _descriptor_component(array: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """Return the canonical 6-field component descriptor wire for a 1D array."""
    if array.ndim != 1:
        raise DirectBaselineUnavailable(
            "direct baseline descriptors require one-dimensional arrays"
        )
    from infomeasure.backends.descriptors import (
        DescriptorRejection,
        discrete_array_descriptor,
    )

    descriptor = discrete_array_descriptor(array)
    if isinstance(descriptor, DescriptorRejection):
        raise DirectBaselineUnavailable(descriptor.reason)
    if descriptor.cols != 1 or descriptor.col_stride != 0:
        raise DirectBaselineUnavailable(
            "direct baseline descriptors require standalone 1D arrays"
        )
    return descriptor.wire


def _descriptor_group(
    array: np.ndarray,
) -> tuple[tuple[int, int, int, int, int, int], ...]:
    """Return one canonical variable-group wire (tuple of component wires)."""
    return (_descriptor_component(array),)


def _local_writer(
    method: Callable[..., Any],
    local_args: tuple[Any, ...],
    local_buffer: np.ndarray,
    *,
    derive_global: bool,
) -> Callable[[], Any]:
    def invoke() -> Any:
        # Keep ``local_buffer`` (and therefore its native pointer) alive for
        # the lifetime of the callable.
        _ = local_buffer
        result = method(*local_args)
        if not derive_global:
            return None
        if result is None:
            raise DirectBaselineUnavailable(
                "native local entry point must return the scaled global value"
            )
        return float(result)

    return invoke


def _build_entropy_direct(
    native: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]
):
    array = arrays[0]
    group_wire = _descriptor_group(array)
    n = len(array)
    kwargs = case.kwargs_dict
    approach = case.approach
    global_name = f"discrete_entropy_{approach}_global"
    local_name = f"discrete_entropy_{approach}_local"

    local_method = getattr(native, local_name, None)
    if case.intent in ("global", "global_then_local"):
        global_method = _require_direct_method(native, global_name)
    else:
        global_method = getattr(native, global_name, None)

    global_args: tuple[Any, ...] = (group_wire,)
    if approach == "bayes":
        alpha_kind, alpha_value, k_override = _bayes_direct_args(kwargs)
        global_args = (
            group_wire,
            alpha_kind,
            alpha_value,
            k_override,
        )
    elif approach == "ansb":
        global_args = (group_wire, kwargs.get("K"))

    def invoke_global() -> Any:
        result = global_method(*global_args)
        if isinstance(result, tuple):
            return result[0]
        return result

    if case.intent == "global":
        return invoke_global
    if local_method is None:
        raise DirectBaselineUnavailable(f"native method {local_name} is absent")
    local_buffer = np.empty(n, dtype=np.float64)
    local_args = (group_wire, int(local_buffer.ctypes.data), 1.0)
    if case.intent == "global_then_local":
        write_only = _local_writer(
            local_method, local_args, local_buffer, derive_global=False
        )

        def both() -> Any:
            global_result = invoke_global()
            write_only()
            return global_result

        return both
    if case.intent in ("local", "local_first"):
        return _local_writer(local_method, local_args, local_buffer, derive_global=True)
    raise DirectBaselineUnavailable(f"unsupported entropy intent {case.intent!r}")


def _build_cross_direct(native: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]):
    if case.intent != "global":
        raise DirectBaselineUnavailable("cross-entropy has no native local entry point")
    method_name = f"discrete_cross_entropy_{case.approach}_global"
    method = _require_direct_method(native, method_name)
    args: tuple[Any, ...] = (
        _descriptor_group(arrays[0]),
        _descriptor_group(arrays[1]),
    )
    if case.approach == "bayes":
        args += _bayes_direct_args(case.kwargs_dict)

    def invoke_global() -> Any:
        result = method(*args)
        if isinstance(result, tuple):
            return result[0]
        return result

    return invoke_global


def _build_mi_cmi_direct(
    native: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]
):
    is_cmi = case.measure == "conditional_mutual_information"
    family = "cmi" if is_cmi else "mi"
    approach = case.approach
    prefix = f"{family}_discrete_{approach}"
    global_name = f"{prefix}_global"
    local_name = f"{prefix}_local"
    if case.intent in ("global", "global_then_local"):
        global_method = _require_direct_method(native, global_name)
    else:
        global_method = getattr(native, global_name, None)
    local_method = getattr(native, local_name, None)

    if is_cmi:
        if len(arrays) != 3:
            raise DirectBaselineUnavailable("CMI direct baseline requires 2+cond")
        series_args = tuple(_descriptor_group(array) for array in arrays[:2])
        cond_args = _descriptor_group(arrays[2])
        call_args: tuple[Any, ...] = (series_args, cond_args)
    else:
        series_args = tuple(_descriptor_group(array) for array in arrays)
        call_args = (series_args,)

    global_args = call_args
    if approach == "bayes":
        global_args = call_args + _bayes_direct_args(case.kwargs_dict)

    def invoke_global() -> Any:
        result = global_method(*global_args)
        if isinstance(result, tuple):
            return result[0]
        return result

    if case.intent == "global":
        return invoke_global
    if local_method is None:
        raise DirectBaselineUnavailable(f"native method {local_name} is absent")
    local_buffer = np.empty(len(arrays[0]), dtype=np.float64)
    local_args = call_args + (int(local_buffer.ctypes.data), 1.0)
    derive = case.intent in ("local", "local_first")
    local_invoke = _local_writer(
        local_method, local_args, local_buffer, derive_global=derive
    )
    if case.intent in ("local", "local_first"):
        return local_invoke

    def both() -> Any:
        global_result = invoke_global()
        local_invoke()
        return global_result

    return both


def _te_arrays_after_prop_time(
    arrays: Sequence[np.ndarray], case: BenchmarkCase
) -> tuple[np.ndarray, ...]:
    """Apply the estimator's prop_time/offset view slicing for direct calls."""
    params = case.te_params_dict
    prop_time = params.get("prop_time", 0)
    step_size = int(params.get("step_size", 1))
    source, dest = arrays[0], arrays[1]
    if prop_time > 0:
        source = source[: -prop_time * step_size or None]
        dest = dest[prop_time * step_size :]
    elif prop_time < 0:
        source = source[-prop_time * step_size :]
        dest = dest[: prop_time * step_size or None]
    return (source, dest, *arrays[2:])


def _transfer_direct_call(
    native: Any,
    case: BenchmarkCase,
    base_args: tuple[Any, ...],
    *,
    family: str,
    local_length: int,
) -> Callable[[], Any]:
    approach = case.approach
    prefix = f"{family}_discrete_{approach}"
    global_name = f"{prefix}_global"
    local_name = f"{prefix}_local"
    if case.intent in ("global", "global_then_local"):
        global_method = _require_direct_method(native, global_name)
    else:
        global_method = getattr(native, global_name, None)
    local_method = getattr(native, local_name, None)

    global_args = base_args
    if approach == "bayes":
        global_args = base_args + _bayes_direct_args(case.kwargs_dict)

    def invoke_global() -> Any:
        result = global_method(*global_args)
        if isinstance(result, tuple):
            return result[0]
        return result

    if case.intent == "global":
        return invoke_global
    if local_method is None:
        raise DirectBaselineUnavailable(f"native method {local_name} is absent")
    if local_length <= 0:
        raise DirectBaselineUnavailable("non-positive direct local output length")
    local_buffer = np.empty(local_length, dtype=np.float64)
    local_args = base_args + (int(local_buffer.ctypes.data), 1.0)
    if case.intent == "global_then_local":
        write_only = _local_writer(
            local_method, local_args, local_buffer, derive_global=False
        )

        def both() -> Any:
            global_result = invoke_global()
            write_only()
            return global_result

        return both
    if case.intent in ("local", "local_first"):
        return _local_writer(local_method, local_args, local_buffer, derive_global=True)
    raise DirectBaselineUnavailable(f"unsupported transfer intent {case.intent!r}")


def _build_te_direct(native: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]):
    if len(arrays) != 2:
        raise DirectBaselineUnavailable("TE direct baseline requires source and dest")
    source, dest = _te_arrays_after_prop_time(arrays, case)
    source_wire = _descriptor_group(source)
    dest_wire = _descriptor_group(dest)
    params = case.te_params_dict
    src_hist = int(params.get("src_hist_len", 1))
    dest_hist = int(params.get("dest_hist_len", 1))
    step = int(params.get("step_size", 1))
    max_delay = max(src_hist, dest_hist) * step
    local_length = (len(source) - max_delay + step - 1) // step
    base_args = (source_wire, dest_wire, src_hist, dest_hist, step)
    return _transfer_direct_call(
        native,
        case,
        base_args,
        family="te",
        local_length=local_length,
    )


def _build_cte_direct(native: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]):
    if len(arrays) != 3:
        raise DirectBaselineUnavailable(
            "CTE direct baseline requires source, dest and cond"
        )
    params = case.te_params_dict
    if params.get("prop_time", 0) not in (0, None) or params.get("offset", 0) not in (
        0,
        None,
    ):
        raise DirectBaselineUnavailable(
            "CTE does not support prop_time/offset view slicing"
        )
    source_wire = _descriptor_group(arrays[0])
    dest_wire = _descriptor_group(arrays[1])
    cond_wire = _descriptor_group(arrays[2])
    src_hist = int(params.get("src_hist_len", 1))
    dest_hist = int(params.get("dest_hist_len", 1))
    cond_hist = int(params.get("cond_hist_len", 1))
    step = int(params.get("step_size", 1))
    max_delay = max(src_hist, dest_hist, cond_hist) * step
    local_length = (len(arrays[0]) - max_delay + step - 1) // step
    base_args = (
        source_wire,
        dest_wire,
        cond_wire,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    )
    return _transfer_direct_call(
        native,
        case,
        base_args,
        family="cte",
        local_length=local_length,
    )


def build_direct_callable(
    native: Any, case: BenchmarkCase, arrays: Sequence[np.ndarray]
) -> Callable[[], Any]:
    """Build a low-level direct native callable with precomputed descriptors."""
    if case.measure == "entropy":
        return _build_entropy_direct(native, case, arrays)
    if case.measure == "cross_entropy":
        return _build_cross_direct(native, case, arrays)
    if case.measure in ("mutual_information", "conditional_mutual_information"):
        return _build_mi_cmi_direct(native, case, arrays)
    if case.measure == "transfer_entropy":
        return _build_te_direct(native, case, arrays)
    if case.measure == "conditional_transfer_entropy":
        return _build_cte_direct(native, case, arrays)
    raise DirectBaselineUnavailable(
        f"binding_direct is not implemented for unsupported measure {case.measure!r}"
    )


# ---------------------------------------------------------------------------
# Timing and analysis helpers
# ---------------------------------------------------------------------------


def _percentile_sorted(ordered: Sequence[float], quantile: float) -> float:
    if not ordered:
        raise ValueError("cannot compute a percentile of an empty sequence")
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def summarize_timings(samples: Sequence[float]) -> dict[str, Any]:
    """Summarize repeat timings (seconds) with median/p10/p90 and min/max/mean."""
    values = [float(sample) for sample in samples]
    if not values:
        raise ValueError("cannot summarize an empty timing sample")
    ordered = sorted(values)
    return {
        "median_s": _percentile_sorted(ordered, 0.5),
        "p10_s": _percentile_sorted(ordered, 0.1),
        "p90_s": _percentile_sorted(ordered, 0.9),
        "mean_s": math.fsum(values) / len(values),
        "min_s": ordered[0],
        "max_s": ordered[-1],
        "samples_s": values,
    }


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Return ``numerator / denominator`` or ``None`` when not defined."""
    if numerator is None or denominator is None:
        return None
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    if not math.isfinite(numerator):
        return None
    return float(numerator) / float(denominator)


def _baseline_median(timings: Any) -> float | None:
    if isinstance(timings, dict):
        if timings.get("status") not in (None, "ok"):
            return None
        value = timings.get("median_s")
    else:
        value = timings
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def build_ratios(timings: dict[str, Any]) -> dict[str, float | None]:
    """Build baseline ratios from a case's ``baselines`` mapping."""
    python_median = _baseline_median(timings.get("estimator_python"))
    native_median = _baseline_median(timings.get("estimator_native"))
    direct_median = _baseline_median(timings.get("binding_direct"))
    return {
        "native_vs_python": ratio(native_median, python_median),
        "native_vs_direct": ratio(native_median, direct_median),
        "python_vs_direct": ratio(python_median, direct_median),
    }


def loglog_slope(points: Sequence[tuple[float, float]]) -> dict[str, Any] | None:
    """Fit ``log(y) = slope * log(x) + intercept``; return fit diagnostics."""
    log_points = []
    for x_value, y_value in points:
        try:
            x = float(x_value)
            y = float(y_value)
        except (TypeError, ValueError):
            continue
        if x <= 0 or y <= 0 or not math.isfinite(x) or not math.isfinite(y):
            continue
        log_points.append((math.log(x), math.log(y)))
    if len(log_points) < 2:
        return None
    count = len(log_points)
    mean_x = math.fsum(x for x, _ in log_points) / count
    mean_y = math.fsum(y for _, y in log_points) / count
    sxx = math.fsum((x - mean_x) ** 2 for x, _ in log_points)
    if sxx == 0:
        return None
    sxy = math.fsum((x - mean_x) * (y - mean_y) for x, y in log_points)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = math.fsum((y - mean_y) ** 2 for _, y in log_points)
    ss_res = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in log_points)
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "points": count,
    }


def time_callable(
    function: Callable[[], Any],
    *,
    warmup: int = 2,
    repeats: int = 5,
    min_repeat_seconds: float = 0.002,
    max_batch: int = 5000,
    gc_control: bool = True,
) -> dict[str, Any]:
    """Measure one callable with warmup, GC control, and adaptive batching."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if max_batch < 1:
        raise ValueError("max_batch must be >= 1")
    for _ in range(warmup):
        function()

    was_enabled = False
    if gc_control:
        gc.collect()
        was_enabled = gc.isenabled()
        if was_enabled:
            gc.disable()
    try:
        probe_start = time.perf_counter_ns()
        function()
        probe_end = time.perf_counter_ns()
        probe_s = max((probe_end - probe_start) / 1e9, 1e-9)
        batch = 1
        if min_repeat_seconds > 0:
            batch = int(math.ceil(min_repeat_seconds / probe_s))
        batch = max(1, min(int(max_batch), batch))
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            for _ in range(batch):
                function()
            end = time.perf_counter_ns()
            samples.append((end - start) / 1e9 / batch)
    finally:
        if gc_control and was_enabled:
            gc.enable()
    summary = summarize_timings(samples)
    summary.update(
        {
            "repeats": repeats,
            "batch": batch,
            "warmup": warmup,
            "probe_s": probe_s,
            "gc_controlled": bool(gc_control and was_enabled),
        }
    )
    return summary


# ---------------------------------------------------------------------------
# Report construction and environment metadata
# ---------------------------------------------------------------------------


def _git_state() -> tuple[str | None, bool | None]:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    commit_value = commit.stdout.strip() if commit.returncode == 0 else None
    dirty_value = bool(status.stdout.strip()) if status.returncode == 0 else None
    return commit_value or None, dirty_value


def collect_environment(native: Any = None) -> dict[str, Any]:
    """Collect environment metadata for the JSON report."""
    import infomeasure as im_module

    commit, dirty = _git_state()
    capabilities = (
        sorted(getattr(native, "CAPABILITIES", ())) if native is not None else []
    )
    return {
        "commit": commit,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "infomeasure_version": getattr(im_module, "__version__", None),
        "infomeasure_file": getattr(im_module, "__file__", None),
        "native_available": native is not None,
        "native_extension_file": (
            getattr(native, "__file__", None) if native is not None else None
        ),
        "native_binding_api_version": (
            getattr(native, "BINDING_API_VERSION", None) if native is not None else None
        ),
        "native_core_version": (
            getattr(native, "CORE_VERSION", None) if native is not None else None
        ),
        "native_capabilities": capabilities,
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
    }


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _values_match(left: Any, right: Any) -> bool | None:
    if left is None or right is None:
        return None
    left_float = float(left)
    right_float = float(right)
    if math.isnan(left_float) and math.isnan(right_float):
        return True
    if math.isinf(left_float) or math.isinf(right_float):
        return left_float == right_float
    return math.isclose(left_float, right_float, rel_tol=1e-9, abs_tol=1e-12)


def _quick_stats(estimators: dict[str, Any]) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    local_arrays: dict[str, np.ndarray] = {}
    raw_globals: dict[str, Any] = {}
    for name, estimator in estimators.items():
        raw_globals[name] = estimator.res_global
        local_values = estimator.res_local
        if local_values is not None:
            local_array = np.asarray(local_values)
            local_arrays[name] = local_array
            local_length = int(local_array.shape[0])
        else:
            local_length = None
        entries[name] = {
            "backend_used": estimator.backend_used,
            "global_value": _finite_float(estimator.res_global),
            "local_length": local_length,
        }
    python_entry = entries.get("estimator_python")
    native_entry = entries.get("estimator_native")
    if python_entry is not None and native_entry is not None:
        python_local = local_arrays.get("estimator_python")
        native_local = local_arrays.get("estimator_native")
        local_match = None
        if (
            python_local is not None
            and native_local is not None
            and python_local.shape == native_local.shape
        ):
            local_match = bool(np.allclose(python_local, native_local, equal_nan=True))
        local_lengths_match = entry_length_match(
            python_entry["local_length"], native_entry["local_length"]
        )
        entries["comparison"] = {
            "global_values_match": _values_match(
                raw_globals.get("estimator_python"),
                raw_globals.get("estimator_native"),
            ),
            "local_lengths_match": local_lengths_match,
            "local_values_match": local_match,
        }
    return entries


def entry_length_match(left: int | None, right: int | None) -> bool | None:
    """Compare optional local lengths, returning ``None`` if not comparable."""
    if left is None and right is None:
        return True
    if left is None or right is None:
        return None
    return left == right


def run_case(
    case: BenchmarkCase,
    *,
    im_module: Any,
    native: Any,
    capabilities: frozenset[str],
    native_backend: str,
    warmup: int,
    repeats: int,
    min_repeat_seconds: float,
    max_batch: int,
    gc_control: bool,
    quick_stats: bool,
    use_direct: bool,
    seed: int,
    skip_exceptions: tuple[type[BaseException], ...],
) -> dict[str, Any]:
    """Run all applicable baselines for one case."""
    meta = case.to_meta()
    result: dict[str, Any] = {
        "case_id": case.case_id(),
        "case": meta,
        "status": "ok",
        "baselines": {},
        "ratios": {},
    }
    if native is not None:
        missing = [
            capability
            for capability in required_capabilities(case)
            if capability not in capabilities
        ]
        if missing:
            result["status"] = "skipped"
            result["skip_reason"] = "missing native capability: " + ", ".join(missing)
            return result

    arrays = make_arrays(case, seed)
    baselines = result["baselines"]
    preflight_estimators: dict[str, Any] = {}

    if use_direct:
        if native is None:
            baselines["binding_direct"] = {
                "status": "skipped",
                "reason": "native extension is not installed",
            }
        else:
            try:
                direct_function = build_direct_callable(native, case, arrays)
            except DirectBaselineUnavailable as error:
                baselines["binding_direct"] = {
                    "status": "skipped",
                    "reason": str(error),
                }
            else:
                try:
                    direct_function()
                    timing = time_callable(
                        direct_function,
                        warmup=warmup,
                        repeats=repeats,
                        min_repeat_seconds=min_repeat_seconds,
                        max_batch=max_batch,
                        gc_control=gc_control,
                    )
                    baselines["binding_direct"] = {"status": "ok", **timing}
                except DirectBaselineUnavailable as error:
                    baselines["binding_direct"] = {
                        "status": "skipped",
                        "reason": str(error),
                    }
                except Exception as error:  # recorded per baseline
                    baselines["binding_direct"] = {
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                    }

    for name, policy in (
        ("estimator_python", "python"),
        ("estimator_native", native_backend),
    ):
        if name == "estimator_native":
            if native is None:
                baselines[name] = {
                    "status": "skipped",
                    "reason": "native extension is not installed",
                }
                continue

        def evaluate(
            pol: str = policy,
        ) -> Any:
            return exercise_estimator(im_module, case, arrays, pol)

        try:
            preflight = evaluate()
        except skip_exceptions as error:
            if name == "estimator_native":
                baselines[name] = {
                    "status": "skipped",
                    "reason": str(error) or type(error).__name__,
                }
            else:
                baselines[name] = {
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            continue
        except Exception as error:
            baselines[name] = {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
            continue

        if name == "estimator_native" and preflight.backend_used != "rust":
            baselines[name] = {
                "status": "skipped",
                "reason": (
                    "native path fell back to Python "
                    f"(backend_used={preflight.backend_used!r})"
                ),
            }
            continue

        preflight_estimators[name] = preflight
        try:
            timing = time_callable(
                evaluate,
                warmup=warmup,
                repeats=repeats,
                min_repeat_seconds=min_repeat_seconds,
                max_batch=max_batch,
                gc_control=gc_control,
            )
            baselines[name] = {"status": "ok", **timing}
        except Exception as error:
            baselines[name] = {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }

    result["ratios"] = build_ratios(baselines)
    errors = {
        name: entry["error"]
        for name, entry in baselines.items()
        if entry.get("status") == "error"
    }
    any_ok = any(entry.get("status") == "ok" for entry in baselines.values())
    if errors:
        result["status"] = "error"
        result["errors"] = errors
    elif any_ok:
        result["status"] = "ok"
    else:
        result["status"] = "skipped"
        reasons = [
            entry["reason"]
            for entry in baselines.values()
            if entry.get("status") == "skipped" and entry.get("reason")
        ]
        result["skip_reason"] = "; ".join(dict.fromkeys(reasons)) or "no baseline ran"
    if quick_stats and preflight_estimators:
        result["quick_stats"] = _quick_stats(preflight_estimators)
    return result


def compute_scaling(case_results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group successful cases by non-N metadata and fit log-log scaling slopes."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in case_results:
        grouped[result["case_id"].rsplit("|n=", 1)[0]].append(result)

    scaling = []
    for group_id in sorted(grouped):
        entries = grouped[group_id]
        by_size: dict[int, dict[str, Any]] = {}
        for result in entries:
            n = int(result["case"]["n"])
            medians = {
                name: _baseline_median(result.get("baselines", {}).get(name))
                for name in BASELINE_NAMES
            }
            ratios = build_ratios(result.get("baselines", {}))
            existing = by_size.get(n)
            if existing is None or result["status"] == "ok":
                by_size[n] = {
                    "n": n,
                    "medians_s": medians,
                    "ratios": ratios,
                }
        if len(by_size) < 2:
            continue
        if not any(
            any(value is not None for value in entry["medians_s"].values())
            for entry in by_size.values()
        ):
            continue
        series = [by_size[n] for n in sorted(by_size)]
        slopes = {
            name: loglog_slope(
                [
                    (entry["n"], entry["medians_s"][name])
                    for entry in series
                    if entry["medians_s"][name] is not None
                ]
            )
            for name in BASELINE_NAMES
        }
        overhead_by_size = []
        overhead_diffs = []
        overhead_points = []
        for entry in series:
            native_median = entry["medians_s"].get("estimator_native")
            direct_median = entry["medians_s"].get("binding_direct")
            if native_median is None or direct_median is None:
                continue
            diff = native_median - direct_median
            overhead_diffs.append(diff)
            overhead_points.append((entry["n"], diff))
            overhead_by_size.append(
                {
                    "n": entry["n"],
                    "native_minus_direct_s": diff,
                    "native_over_direct": ratio(native_median, direct_median),
                }
            )
        positive_overhead_points = [
            (n, diff) for n, diff in overhead_points if diff > 0
        ]
        adapter_overhead = {
            "slope": loglog_slope(positive_overhead_points),
            "median_native_minus_direct_s": (
                summarize_timings(overhead_diffs)["median_s"]
                if overhead_diffs
                else None
            ),
            "points": len(positive_overhead_points),
            "total_points": len(overhead_diffs),
            "by_size": overhead_by_size,
        }
        first_meta = dict(entries[0]["case"])
        first_meta.pop("n", None)
        scaling.append(
            {
                "group_id": group_id,
                "meta": first_meta,
                "sizes": [entry["n"] for entry in series],
                "series": series,
                "slopes": slopes,
                "adapter_overhead": adapter_overhead,
            }
        )
    return scaling


def build_report(
    *,
    suite: str,
    cases: Sequence[BenchmarkCase],
    case_results: Sequence[dict[str, Any]],
    environment: dict[str, Any],
    config: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble the structured JSON report."""
    skipped_reasons = Counter(
        result.get("skip_reason", "unspecified")
        for result in case_results
        if result["status"] == "skipped"
    )
    baseline_counts = {
        name: sum(
            1
            for result in case_results
            if result.get("baselines", {}).get(name, {}).get("status") == "ok"
        )
        for name in BASELINE_NAMES
    }
    summary = {
        "total_cases": len(cases),
        "executed_cases": sum(1 for result in case_results if result["status"] == "ok"),
        "skipped_cases": sum(
            1 for result in case_results if result["status"] == "skipped"
        ),
        "error_cases": sum(1 for result in case_results if result["status"] == "error"),
        "baseline_counts": baseline_counts,
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "elapsed_s": elapsed_s,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_ALIASES.get(suite, suite),
        "config": config,
        "environment": environment,
        "cases": list(case_results),
        "scaling": compute_scaling(case_results),
        "summary": summary,
    }


def run_benchmark(
    *,
    suite: str,
    measures: Sequence[str] | None = None,
    approaches: Sequence[str] | None = None,
    intents: Sequence[str] | None = None,
    dtypes: Sequence[str] | None = None,
    max_n: int | None = None,
    min_n: int | None = None,
    native_backend: str = "rust",
    warmup: int = 2,
    repeats: int = 5,
    min_repeat_seconds: float = 0.002,
    max_batch: int = 5000,
    gc_control: bool = True,
    quick_stats: bool = False,
    use_direct: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run the selected benchmark matrix and return the JSON-ready report."""
    import infomeasure as im_module
    from infomeasure.backends.native import load_native, native_capabilities
    from infomeasure.utils.exceptions import (
        BackendUnavailableError,
        UnsupportedBackendOperationError,
    )

    canonical_suite = SUITE_ALIASES.get(suite, suite)
    cases = filter_cases(
        build_cases(canonical_suite),
        measures=measures,
        approaches=approaches,
        intents=intents,
        dtypes=dtypes,
        max_n=max_n,
        min_n=min_n,
    )
    native = load_native()
    capabilities = native_capabilities(native) if native is not None else frozenset()
    environment = collect_environment(native)
    config = {
        "native_backend": native_backend,
        "warmup": warmup,
        "repeats": repeats,
        "min_repeat_seconds": min_repeat_seconds,
        "max_batch": max_batch,
        "gc_control": gc_control,
        "quick_stats": quick_stats,
        "use_direct": use_direct,
        "seed": seed,
        "measures": list(measures) if measures else None,
        "approaches": list(approaches) if approaches else None,
        "intents": list(intents) if intents else None,
        "dtypes": list(dtypes) if dtypes else None,
        "min_n": min_n,
        "max_n": max_n,
    }
    logger = logging.getLogger("infomeasure")
    previous_level = logger.level
    logger.setLevel(logging.ERROR)
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = [
                run_case(
                    case,
                    im_module=im_module,
                    native=native,
                    capabilities=capabilities,
                    native_backend=native_backend,
                    warmup=warmup,
                    repeats=repeats,
                    min_repeat_seconds=min_repeat_seconds,
                    max_batch=max_batch,
                    gc_control=gc_control,
                    quick_stats=quick_stats,
                    use_direct=use_direct,
                    seed=seed,
                    skip_exceptions=(
                        UnsupportedBackendOperationError,
                        BackendUnavailableError,
                    ),
                )
                for case in cases
            ]
    finally:
        logger.setLevel(previous_level)
    elapsed_s = time.perf_counter() - start
    return build_report(
        suite=canonical_suite,
        cases=cases,
        case_results=results,
        environment=environment,
        config=config,
        elapsed_s=elapsed_s,
    )


# ---------------------------------------------------------------------------
# Formatting and CLI
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value


def format_json_report(report: dict[str, Any]) -> str:
    """Serialize a report as strict, stable, indented JSON."""
    return json.dumps(
        _json_safe(report),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )


def _format_time(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    if value >= 1.0:
        return f"{value:.3f} s"
    if value >= 1e-3:
        return f"{value * 1e3:.3f} ms"
    if value >= 1e-6:
        return f"{value * 1e6:.2f} us"
    return f"{value * 1e9:.1f} ns"


def _format_ratio(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.3f}"


def format_human_summary(report: dict[str, Any]) -> str:
    """Render a compact human-readable summary of a report."""
    environment = report.get("environment", {})
    summary = report.get("summary", {})
    lines = [
        f"Suite: {report.get('suite')} | cases: {summary.get('total_cases', 0)} "
        f"(ok={summary.get('executed_cases', 0)}, "
        f"skipped={summary.get('skipped_cases', 0)}, "
        f"errors={summary.get('error_cases', 0)}) "
        f"| elapsed: {_format_time(summary.get('elapsed_s'))}",
        "Environment: "
        f"python={environment.get('python')} "
        f"numpy={environment.get('numpy')} "
        f"commit={environment.get('commit')} "
        f"native={environment.get('native_available')} "
        f"capabilities={len(environment.get('native_capabilities', []))}",
        "",
    ]
    header = (
        f"{'case_id':<88} {'python':>12} {'native':>12} "
        f"{'direct':>12} {'nat/py':>8} {'nat/dir':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for result in report.get("cases", []):
        if result.get("status") != "ok":
            continue
        baselines = result.get("baselines", {})
        ratios = result.get("ratios", {})
        lines.append(
            f"{result['case_id']:<88} "
            f"{_format_time(_baseline_median(baselines.get('estimator_python'))):>12} "
            f"{_format_time(_baseline_median(baselines.get('estimator_native'))):>12} "
            f"{_format_time(_baseline_median(baselines.get('binding_direct'))):>12} "
            f"{_format_ratio(ratios.get('native_vs_python')):>8} "
            f"{_format_ratio(ratios.get('native_vs_direct')):>8}"
        )
    skipped = summary.get("skipped_reasons") or {}
    if skipped:
        lines.append("")
        lines.append("Skipped cases by reason:")
        for reason, count in skipped.items():
            lines.append(f"  {count:>4}x {reason}")
    scaling = report.get("scaling", [])
    if scaling:
        lines.append("")
        lines.append("Scaling slopes (log-log time vs N):")
        for group in scaling:
            lines.append(f"  {group['group_id']} sizes={group['sizes']}")
            for name in BASELINE_NAMES:
                fit = (group.get("slopes") or {}).get(name)
                if fit is not None:
                    lines.append(
                        f"    {name:<18} slope={fit['slope']:.4f} "
                        f"r2={fit['r2']:.4f} points={fit['points']}"
                    )
            overhead = group.get("adapter_overhead") or {}
            fit = overhead.get("slope")
            if fit is not None:
                lines.append(
                    "    adapter_overhead   "
                    f"slope={fit['slope']:.4f} r2={fit['r2']:.4f} "
                    f"median={_format_time(overhead.get('median_native_minus_direct_s'))}"
                )
    return "\n".join(lines)


def _split_csv(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    flattened: list[str] = []
    for value in values:
        flattened.extend(part.strip() for part in value.split(",") if part.strip())
    return flattened or None


def _normalize_cli_filter(
    parser: argparse.ArgumentParser,
    option: str,
    values: Sequence[str] | None,
    allowed: set[str],
    aliases: dict[str, str] | None = None,
) -> list[str] | None:
    if not values:
        return None
    aliases = aliases or {}
    normalized: list[str] = []
    unknown: list[str] = []
    for value in values:
        canonical = aliases.get(value, value)
        if canonical not in allowed:
            unknown.append(value)
        else:
            normalized.append(canonical)
    if unknown:
        expected = ", ".join(sorted(allowed))
        if aliases:
            expected += f" (aliases: {', '.join(sorted(aliases))})"
        parser.error(
            f"unknown {option} value(s): {', '.join(sorted(set(unknown)))}; "
            f"expected one of: {expected}"
        )
    return normalized


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark native discrete estimators against Python and direct "
            "binding baselines."
        )
    )
    parser.add_argument(
        "--suite",
        default="smoke",
        choices=tuple(SUITE_ALIASES),
        help="smoke/initial (small) or scaling/full (full matrix + scaling grid)",
    )
    parser.add_argument(
        "--measure",
        action="append",
        help="Comma-separated measure names to include (repeatable)",
    )
    parser.add_argument(
        "--approach",
        action="append",
        help="Comma-separated approach names; 'discrete' aliases 'mle'",
    )
    parser.add_argument(
        "--intent",
        action="append",
        help="Comma-separated intents: global,local,local_first,global_then_local",
    )
    parser.add_argument(
        "--dtype",
        action="append",
        help=f"Comma-separated dtype scenarios: {', '.join(DTYPE_SCENARIOS)}",
    )
    parser.add_argument("--min-n", type=int, default=None)
    parser.add_argument("--max-n", type=int, default=None)
    parser.add_argument(
        "--native-backend",
        choices=("rust", "auto"),
        default="rust",
        help="Backend policy used for estimator_native",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--min-repeat-ms", type=float, default=2.0)
    parser.add_argument("--max-batch", type=int, default=5000)
    parser.add_argument(
        "--no-gc-control",
        action="store_true",
        help="Leave Python garbage collection enabled during timing",
    )
    parser.add_argument(
        "--no-direct",
        action="store_true",
        help="Skip the binding_direct baseline",
    )
    parser.add_argument(
        "--quick-stats",
        action="store_true",
        help="Record result summaries and Python/native value comparison",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the JSON report to stdout instead of the human summary",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the JSON report to this path",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List selected case IDs and exit without timing",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.min_repeat_ms < 0:
        parser.error("--min-repeat-ms must be >= 0")
    if args.max_batch < 1:
        parser.error("--max-batch must be >= 1")

    suite = SUITE_ALIASES[args.suite]
    measures = _normalize_cli_filter(
        parser,
        "--measure",
        _split_csv(args.measure),
        set(MEASURES),
        MEASURE_ALIASES,
    )
    approaches = _normalize_cli_filter(
        parser,
        "--approach",
        _split_csv(args.approach),
        set(ENTROPY_APPROACHES),
        APPROACH_ALIASES,
    )
    intents = _normalize_cli_filter(
        parser,
        "--intent",
        _split_csv(args.intent),
        set(INTENTS),
    )
    dtypes = _normalize_cli_filter(
        parser,
        "--dtype",
        _split_csv(args.dtype),
        set(DTYPE_SCENARIOS),
    )

    if args.list_cases:
        cases = filter_cases(
            build_cases(suite),
            measures=measures,
            approaches=approaches,
            intents=intents,
            dtypes=dtypes,
            max_n=args.max_n,
            min_n=args.min_n,
        )
        for case in cases:
            print(case.case_id())
        return 0

    report = run_benchmark(
        suite=suite,
        measures=measures,
        approaches=approaches,
        intents=intents,
        dtypes=dtypes,
        max_n=args.max_n,
        min_n=args.min_n,
        native_backend=args.native_backend,
        warmup=args.warmup,
        repeats=args.repeats,
        min_repeat_seconds=args.min_repeat_ms / 1000.0,
        max_batch=args.max_batch,
        gc_control=not args.no_gc_control,
        quick_stats=args.quick_stats,
        use_direct=not args.no_direct,
        seed=args.seed,
    )
    json_text = format_json_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_text + "\n", encoding="utf-8")
    if args.json:
        print(json_text)
    else:
        print(format_human_summary(report))
    return 1 if report["summary"]["error_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
