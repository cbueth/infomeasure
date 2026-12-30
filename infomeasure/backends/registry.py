"""Registry of request-aware native estimator adapters."""

_ADAPTERS = []
_LOADED = False


def register_adapter(estimator_type, adapter, predicate=None):
    """Register a request-aware adapter for an estimator class and predicate."""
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
        expfam_kl,
        expfam_ksg,
        expfam_renyi_tsallis,
        expfam_renyi_tsallis_mi_cmi,
        expfam_renyi_tsallis_te_cte,
        kernel_entropy,
        kernel_mi_cmi,
        kernel_te_cte,
        ordinal_entropy,
    )

    # More specific operations must be registered before general ones. In
    # particular, cross-entropy shares estimator classes with simple entropy.
    discrete_cross_entropy.register()
    expfam_kl.register()
    expfam_ksg.register()
    expfam_renyi_tsallis.register()
    expfam_renyi_tsallis_mi_cmi.register()
    expfam_renyi_tsallis_te_cte.register()
    kernel_entropy.register()
    kernel_mi_cmi.register()
    kernel_te_cte.register()
    ordinal_entropy.register()
    discrete_mi_cmi.register()
    discrete_te_cte.register()
    discrete_entropy.register()
    _LOADED = True


def adapters_for(estimator):
    """Yield registered adapters matching this estimator in registration order."""
    for estimator_type, predicate, adapter in _ADAPTERS:
        if type(estimator) is estimator_type and (
            predicate is None or predicate(estimator)
        ):
            yield adapter


def operations_for(estimator):
    """Yield registered native operations matching this estimator in order.

    Entries registered through :func:`register_adapter` without a
    ``NativeOperation`` yield ``None`` so callers can refuse to mix an
    uninspectable adapter with two-phase preparation.
    """
    for estimator_type, predicate, adapter in _ADAPTERS:
        if type(estimator) is estimator_type and (
            predicate is None or predicate(estimator)
        ):
            yield getattr(adapter, "_native_operation", None)
