"""Jensen-Shannon Divergence (JSD)."""

from numpy import sum as np_sum, concatenate, ndarray

from ..backends import backend, resolve_backend
from ..backends.discrete_jsd import prepare_discrete_jsd
from ..backends.kernel_jsd import prepare_kernel_jsd
from ..backends.ordinal_jsd import prepare_ordinal_jsd
from ..estimators.entropy import (
    RenyiEntropyEstimator,
    TsallisEntropyEstimator,
    KozachenkoLeonenkoEntropyEstimator,
    KernelEntropyEstimator,
    OrdinalEntropyEstimator,
    BayesEntropyEstimator,
    DiscreteEntropyEstimator,
    ShrinkEntropyEstimator,
)
from ..estimators.functional import get_estimator_class


def _distribution_jsd_from_estimators(estimators):
    marginal = sum(estimator.global_val() for estimator in estimators) / len(estimators)
    # the distributions have some matching and some unique keys, create a new dict
    # with the sum of the values of union of keys
    dists = [estimator.dist_dict for estimator in estimators]
    # dict(
    #   m_i: (p(x_i) + q(x_i) + ... + r(x_i)) / n
    # )
    dists = {
        key: sum(dist.get(key, 0) for dist in dists) / len(dists)
        for key in set().union(*dists)
    }
    mixture = list(dists.values())
    mixture = -np_sum(mixture * estimators[0]._log_base(mixture))
    return mixture - marginal


def jensen_shannon_divergence(*data, approach: str | None = None, **kwargs):
    r"""Calculate the Jensen-Shannon Divergence between two or more distributions.

    The Jensen-Shannon Divergence is a symmetrized and smoothed version of the
    Kullback-Leibler Divergence. It is calculated as the average of the
    Kullback-Leibler Divergence between each distribution and the average
    distribution.

    .. math::

        JSD(P \| Q) = \frac{1}{2} KL(P \| M) + \frac{1}{2} KL(Q \| M)

    where :math:`M = \frac{1}{2} (P + Q)`.

    Parameters
    ----------
    p : array-like
        The first data.
    q : array-like
        The second data.
    ... : array-like
        Further data to compare.
    approach : str
        The name of the entropy estimator to use.
    **kwargs : dict
        Additional keyword arguments to pass to the entropy estimator.

    Returns
    -------
    float
        The Jensen-Shannon Divergence.

    Raises
    ------
    ValueError
        If the approach is not supported or the entropy estimator is not
        compatible with the Jensen-Shannon Divergence.
    ValueError
        If any of the given data is not an array-like object.
    ValueError
        If no dataset is provided.
    UnsupportedBackendOperationError
        If explicit Rust selection does not support the approach, base,
        parameters or descriptor input.
    """
    if approach is None:
        raise ValueError("The approach must be specified.")
    if not all(isinstance(var, (list, ndarray)) for var in data):
        raise ValueError("All data must be array-like objects.")
    estimator_class = get_estimator_class(measure="entropy", approach=approach)
    if issubclass(
        estimator_class,
        (
            RenyiEntropyEstimator,
            TsallisEntropyEstimator,
            KozachenkoLeonenkoEntropyEstimator,
        ),
    ):
        raise ValueError(
            "The Jensen-Shannon Divergence is not supported for the "
            f"{estimator_class.__name__} estimator."
        )
    if not issubclass(
        estimator_class,
        (
            OrdinalEntropyEstimator,
            BayesEntropyEstimator,
            DiscreteEntropyEstimator,
            ShrinkEntropyEstimator,
            KernelEntropyEstimator,
        ),
    ):
        raise ValueError(f"The approach {approach} is not supported.")
    if not data:
        raise ValueError("Jensen-Shannon divergence requires at least one dataset.")
    if issubclass(estimator_class, OrdinalEntropyEstimator):
        # Construct every ordinal estimator once so an all-or-nothing Python
        # fallback can reuse them without duplicate warnings or symbolization.
        estimators = tuple(estimator_class(var, **kwargs) for var in data)
        selected_backend = resolve_backend()
        if selected_backend == "python":
            with backend("python"):
                return _distribution_jsd_from_estimators(estimators)
        prepared = prepare_ordinal_jsd(estimators, selected_backend=selected_backend)
        if prepared is None:
            # All-or-nothing fallback reuses the constructed estimators under
            # Python so no component can run natively beside the fallback.
            with backend("python"):
                return _distribution_jsd_from_estimators(estimators)
        return prepared.execute()
    if issubclass(
        estimator_class,
        (
            BayesEntropyEstimator,
            DiscreteEntropyEstimator,
            ShrinkEntropyEstimator,
        ),
    ):
        estimators = tuple(estimator_class(var, **kwargs) for var in data)
        selected_backend = resolve_backend()
        if selected_backend == "python":
            with backend("python"):
                return _distribution_jsd_from_estimators(estimators)
        prepared = prepare_discrete_jsd(estimators, selected_backend=selected_backend)
        if prepared is None:
            # All-or-nothing fallback: reuse the constructed estimators under
            # Python so no component can run natively beside the fallback.
            with backend("python"):
                return _distribution_jsd_from_estimators(estimators)
        return prepared.execute()
    if issubclass(estimator_class, KernelEntropyEstimator):
        # The mixture distribution is the union of the data, as the kernel density
        # estimation is applied afterward. Construct every estimator once so an
        # all-or-nothing Python fallback can reuse them without duplicate work.
        pooled_estimator = estimator_class(concatenate(data, axis=0), **kwargs)
        marginal_estimators = tuple(estimator_class(var, **kwargs) for var in data)
        selected_backend = resolve_backend()
        if selected_backend == "python":
            with backend("python"):
                return pooled_estimator.global_val() - sum(
                    estimator.global_val() for estimator in marginal_estimators
                ) / len(marginal_estimators)
        prepared = prepare_kernel_jsd(
            (pooled_estimator, *marginal_estimators),
            selected_backend=selected_backend,
        )
        if prepared is None:
            # All-or-nothing fallback reuses the constructed estimators under
            # Python so no component can run natively beside the fallback.
            with backend("python"):
                return pooled_estimator.global_val() - sum(
                    estimator.global_val() for estimator in marginal_estimators
                ) / len(marginal_estimators)
        return prepared.execute()
    else:
        raise ValueError(  # pragma: no cover
            f"The approach {approach} is not supported."
        )
