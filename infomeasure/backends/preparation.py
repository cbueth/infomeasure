"""Shared pure O(1) preparation helpers for native discrete adapters.

Preparation returns descriptors or rejections only; warning/raise/fallback
policy is centralized in the protocol layer.
"""

from dataclasses import dataclass

from .descriptors import (
    DescriptorRejection,
    NativeGroup,
    continuous_variable_descriptor,
    discrete_variable_descriptor,
)

__all__ = [
    "DescriptorRejection",
    "PreparedVariable",
    "prepare_continuous_variable",
    "prepare_variable",
    "prepare_variables",
]


@dataclass(frozen=True, slots=True)
class PreparedVariable:
    """One prepared discrete variable group (1D, joint tuple or 2D)."""

    group: NativeGroup

    @property
    def wire(self):
        return self.group.wire

    @property
    def rows(self) -> int:
        return self.group.rows

    @property
    def length(self) -> int:
        return self.group.rows


def prepare_variable(value) -> PreparedVariable | DescriptorRejection:
    """Prepare one discrete variable/group or return a pre-call rejection."""
    descriptor = discrete_variable_descriptor(value)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    return PreparedVariable(descriptor)


def prepare_continuous_variable(value) -> PreparedVariable | DescriptorRejection:
    """Prepare one continuous numeric variable/group or return a pre-call rejection."""
    descriptor = continuous_variable_descriptor(value)
    if isinstance(descriptor, DescriptorRejection):
        return descriptor
    return PreparedVariable(descriptor)


def prepare_variables(
    values,
) -> tuple[tuple[PreparedVariable, ...], None] | tuple[None, DescriptorRejection]:
    """Prepare variables in order, returning the first descriptor rejection."""
    prepared = []
    for value in values:
        item = prepare_variable(value)
        if isinstance(item, DescriptorRejection):
            return None, item
        prepared.append(item)
    return tuple(prepared), None
