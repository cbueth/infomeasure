"""Kullback-Leibler divergence."""

from ..backends import backend, resolve_backend
from ..backends.composite import NativeComponent, prepare_native_composite
from ..estimators.functional import get_estimator_class
from ..utils.config import logger


def kullback_leiber_divergence(data_p, data_q, approach: str = "", **kwargs):
    r"""Calculate the Kullback-Leibler Divergence between two distributions.

    The Kullback-Leibler Divergence is a measure of the difference between two
    probability distributions. It is calculated as the expectation of the
    logarithm of the ratio of the probability of two events.
    To calculate, we use the identity of combining the joint and marginal
    entropies:

    .. math::

        KL(P \| Q) = \sum_{x \in X} P(x) \log \left( \frac{P(x)}{Q(x)} \right)
                = H_Q(P) - H(P)

    Parameters
    ----------
    data_p : array-like
        The first data.
    data_q : array-like
        The second data.
    approach : str
        The name of the entropy estimator to use.
    **kwargs : dict
        Additional keyword arguments to pass to the entropy estimator.

    Returns
    -------
    float
        The Kullback-Leibler Divergence.

    Raises
    ------
    ValueError
        If the approach is not supported or the entropy estimator is not
        compatible with the Kullback-Leibler Divergence.
    """
    if approach is None:
        raise ValueError("The approach must be specified.")
    estimator_class = get_estimator_class(measure="entropy", approach=approach)
    cross_estimator = estimator_class(data_p, data_q, **kwargs)
    selected_backend = resolve_backend()

    if selected_backend == "python":
        # Preserve the historical sequential Python path and its constructor /
        # calculation warning interleaving exactly.
        h_qp = cross_estimator.global_val()
        entropy_estimator = estimator_class(data_p, **kwargs)
        h_p = entropy_estimator.global_val()
    else:
        entropy_estimator = None

        def components():
            nonlocal entropy_estimator
            yield NativeComponent(cross_estimator)
            entropy_estimator = estimator_class(data_p, **kwargs)
            yield NativeComponent(entropy_estimator)

        # Phase 1 prepares the cross component first and only constructs the
        # entropy component once that component is eligible. If the whole
        # composite falls back, the entropy component is constructed in the
        # historical order after the cross Python calculation when possible.
        prepared = prepare_native_composite(
            components(), selected_backend=selected_backend
        )
        if prepared is None:
            # All-or-nothing fallback: force both components through Python so
            # an eligible component cannot run natively beside an ineligible one.
            with backend("python"):
                h_qp = cross_estimator.global_val()
                if entropy_estimator is None:
                    entropy_estimator = estimator_class(data_p, **kwargs)
                h_p = entropy_estimator.global_val()
        else:
            cross_result, entropy_result = prepared.execute()
            h_qp = cross_result.global_value
            h_p = entropy_result.global_value
    logger.debug(f"KLD: H_Q(P)= {h_qp}, H(P) = {h_p}")
    return h_qp - h_p
