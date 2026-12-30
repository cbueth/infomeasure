"""Native preparation and execution for kernel Jensen-Shannon divergence.

Kernel JSD is orchestrated in Python over the existing native kernel entropy
primitives. The composite consists of one pooled entropy component followed by
one marginal entropy component per input dataset. Phase 1 prepares every
component before any native call starts, so an ineligible component makes the
whole expression fall back to Python under ``auto`` while explicit ``rust``
raises before any native calculation begins. Hard descriptor rejections take
precedence over earlier soft fallbacks, and soft fallbacks emit one
Python-owned warning. Once native execution starts, runtime errors propagate
without fallback.

The pooled and marginal estimators are constructed by the caller using the
historical Python reference shapes. Input conversion, concatenation and shape
errors therefore keep their existing precedence before this adapter runs.
"""

from dataclasses import dataclass

from .common import unsupported
from .composite import (
    NativeComponent,
    PreparedNativeComposite,
    prepare_native_composite,
)
from .dispatch import _validate_backend, resolve_backend
from .kernel_entropy import _input_count

_SINGLE_INPUT_REASON = (
    "Native kernel Jensen-Shannon divergence requires single-input kernel "
    "entropy estimators."
)


@dataclass(frozen=True, slots=True)
class PreparedKernelJSD:
    """All-or-nothing prepared kernel JSD ready for native execution."""

    composite: PreparedNativeComposite
    marginal_count: int

    def execute(self) -> float:
        """Execute pooled and marginal entropy components in order."""
        results = self.composite.execute()
        pooled = results[0].global_value
        marginal = (
            sum(result.global_value for result in results[1:]) / self.marginal_count
        )
        return pooled - marginal


def prepare_kernel_jsd(
    estimators,
    *,
    selected_backend: str | None = None,
) -> PreparedKernelJSD | None:
    """Prepare pooled and marginal kernel estimators without invoking native.

    ``estimators`` contains the pooled kernel entropy estimator first, followed
    by every marginal estimator. Returns ``None`` when Python must evaluate the
    whole expression or when any component is ineligible under ``auto``.
    Explicit ``rust`` unsupported errors raise before any native call starts.
    """
    selected = (
        resolve_backend()
        if selected_backend is None
        else _validate_backend(selected_backend)
    )
    if selected == "python":
        return None

    estimators = tuple(estimators)
    if len(estimators) < 2:
        raise ValueError(
            "Kernel Jensen-Shannon divergence requires a pooled estimator and "
            "at least one marginal estimator."
        )
    from ..estimators.entropy.kernel import KernelEntropyEstimator

    if any(type(estimator) is not KernelEntropyEstimator for estimator in estimators):
        raise TypeError(
            "Native kernel Jensen-Shannon divergence requires KernelEntropyEstimator "
            "components."
        )
    if any(_input_count(estimator) != 1 for estimator in estimators):
        return unsupported(selected, _SINGLE_INPUT_REASON)

    prepared = prepare_native_composite(
        (NativeComponent(estimator) for estimator in estimators),
        selected_backend=selected,
        defer_descriptor_rejections=True,
    )
    if prepared is None:
        return None
    return PreparedKernelJSD(prepared, len(estimators) - 1)
