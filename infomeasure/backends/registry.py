"""Registry of native estimator adapters."""

_ADAPTERS = []
_LOADED = False


def register_adapter(estimator_type, adapter, predicate=None):
    """Register an adapter for an estimator class and optional request predicate."""
    _ADAPTERS.append((estimator_type, predicate, adapter))


def load_adapters():
    """Import all adapter modules and let them register their operations."""
    global _LOADED
    if _LOADED:
        return
    from . import (
        discrete_cross_entropy,
        discrete_entropy,
        discrete_mi_cmi,
        discrete_te_cte,
    )

    # More specific operations must be registered before general ones. In
    # particular, cross-entropy shares estimator classes with simple entropy.
    discrete_cross_entropy.register()
    discrete_mi_cmi.register()
    discrete_te_cte.register()
    discrete_entropy.register()
    _LOADED = True


def adapters_for(estimator):
    """Yield all registered adapters matching this estimator in priority order.

    Request-aware protocol adapters are always yielded before legacy adapters
    for the same estimator.  This prevents a legacy adapter returning ``None``
    (Python fallback) from silently shadowing a protocol adapter that may
    either handle the request or explicitly defer to legacy via
    ``NOT_APPLICABLE``.  Ordering within each group remains registration order.
    """
    protocol_adapters = []
    legacy_adapters = []
    for estimator_type, predicate, adapter in _ADAPTERS:
        if type(estimator) is estimator_type and (
            predicate is None or predicate(estimator)
        ):
            if getattr(adapter, "accepts_request", False):
                protocol_adapters.append(adapter)
            else:
                legacy_adapters.append(adapter)
    yield from protocol_adapters
    yield from legacy_adapters


def adapter_for(estimator):
    """Return the first registered adapter matching this estimator request."""
    return next(adapters_for(estimator), None)
