"""Module for the mixed discrete/continuous mutual information estimator."""

from numpy import (
    asarray,
    floating,
    integer,
    isfinite,
    issubdtype,
    number,
    unique,
)

from numpy.random import default_rng

from ..base import MutualInformationEstimator
from ..utils.array import assure_2d_data
from ... import Config
from ...utils.config import logger
from ...utils.types import LogBaseType

_CONTINUOUS_ENTROPY_APPROACHES = {
    "kl": (
        "infomeasure.estimators.entropy.kozachenko_leonenko."
        "KozachenkoLeonenkoEntropyEstimator"
    ),
    "metric": (
        "infomeasure.estimators.entropy.kozachenko_leonenko."
        "KozachenkoLeonenkoEntropyEstimator"
    ),
    "kernel": "infomeasure.estimators.entropy.kernel.KernelEntropyEstimator",
}


def _import_class(class_path: str):
    """Dynamically import a class from its dotted module path."""
    module_path, class_name = class_path.rsplit(".", 1)
    module = __import__(module_path, fromlist=[class_name])
    return getattr(module, class_name)


class MixedMIEstimator(MutualInformationEstimator):
    r"""Mutual information estimator for one discrete and one continuous variable.

    Uses the chain-rule decomposition of mutual information into marginal and
    conditional differential entropies of the continuous variable :math:`C`
    conditioned on the discrete variable :math:`D`:

    .. math::

        I(C; D) = H(C) - H(C \mid D) = H(C) - \sum_{k=1}^{K} \hat{p}_k H(C \mid D = d_k)

    where :math:`d_1, \dots, d_K` are the unique discrete values and
    :math:`\hat{p}_k = N_k / N` are their empirical frequencies. Both
    :math:`H(C)` and each :math:`H(C \mid D = d_k)` are estimated on the same
    continuous space using the same continuous differential entropy estimator
    and logarithm base, keeping constants and measures consistent.

    Parameters
    ----------
    *data : array-like
        Two data arrays: one continuous (1D or 2D for multivariate :math:`C`)
        and one discrete (1D).
    discrete : {"x", "y", 0, 1}, default="y"
        Which positional argument is the discrete variable :math:`D`.
        ``"x"`` or ``0`` selects the first argument; ``"y"`` or ``1`` selects
        the second argument.
    continuous_approach : {"kl", "metric", "kernel"}, default="kl"
        Continuous differential entropy estimator used for :math:`H(C)` and
        :math:`H(C \mid D = d_k)`.
    min_samples_per_bin : int, optional
        Minimum number of samples :math:`N_k` required in a discrete bin to
        estimate :math:`H(C \mid D = d_k)`. If ``None``, defaults to
        ``max(d + 1, k + 1)`` for k-NN estimators (where ``d`` is the dimension
        of :math:`C` and ``k`` is the neighbor count) or ``max(d + 1, 2)`` for
        kernel estimators. Bins with fewer samples than ``min_samples_per_bin``
        are imputed with :math:`H(C)` (contributing zero MI) with a warning;
        if no bin meets the threshold, a ``ValueError`` is raised.
    offset : int, default=0
        Number of positions to shift the data arrays relative to each other.
    normalize : bool, default=False
        Not supported for mixed discrete/continuous data; passing ``True``
        raises a ``ValueError``.
    base : LogBaseType, default=Config.get("base")
        The logarithm base for the mutual information calculation.
    seed : int, optional
        Random seed forwarded to the underlying continuous entropy estimator
        and statistical testing mixin.
    **kwargs : dict
        Additional keyword arguments forwarded to the continuous entropy
        estimator (e.g., ``k``, ``noise_level``, ``minkowski_p``, ``ksg_id``
        for ``"kl"``).

    Raises
    ------
    ValueError
        If the number of data arrays is not 2, ``discrete`` is invalid,
        ``normalize=True``, ``continuous_approach`` is unsupported, data
        contains NaN/Inf, or no discrete bin has enough samples.
    """

    def __init__(
        self,
        *data,
        discrete: str | int = "y",
        continuous_approach: str = "kl",
        min_samples_per_bin: int | None = None,
        offset: int = 0,
        normalize: bool = False,
        base: LogBaseType = Config.get("base"),
        seed=None,
        **kwargs,
    ):
        """Initialize the MixedMIEstimator."""
        if len(data) != 2:
            raise ValueError(
                "MixedMIEstimator requires exactly two data arrays "
                f"(one continuous, one discrete), got {len(data)}."
            )
        if normalize:
            raise ValueError(
                "Normalization is not supported for MixedMIEstimator because "
                "normalizing a discrete variable is not meaningful."
            )
        self.discrete_idx, self.continuous_idx = self._parse_discrete_side(discrete)

        if (
            not isinstance(continuous_approach, str)
            or continuous_approach.lower() not in _CONTINUOUS_ENTROPY_APPROACHES
        ):
            available = ", ".join(sorted(_CONTINUOUS_ENTROPY_APPROACHES))
            raise ValueError(
                f"Unsupported continuous_approach: {continuous_approach!r}. "
                f"Available continuous approaches: {available}."
            )
        self.continuous_approach = continuous_approach.lower()

        if min_samples_per_bin is not None and (
            isinstance(min_samples_per_bin, bool)
            or not issubdtype(type(min_samples_per_bin), integer)
            or min_samples_per_bin < 1
        ):
            raise ValueError(
                "min_samples_per_bin must be a positive integer or None, "
                f"got {min_samples_per_bin!r}."
            )
        self.min_samples_per_bin = min_samples_per_bin
        self._seed = seed
        self.entropy_kwargs = kwargs

        super().__init__(
            *data,
            offset=offset,
            normalize=False,
            base=base,
            seed=seed,
        )

        # Validate data after offset slicing in MutualInformationEstimator.__init__
        self._validate_inputs(
            self.data[self.continuous_idx], self.data[self.discrete_idx]
        )

    @staticmethod
    def _parse_discrete_side(discrete: str | int) -> tuple[int, int]:
        """Resolve ``discrete`` into ``(discrete_idx, continuous_idx)``."""
        if isinstance(discrete, str):
            key = discrete.lower()
            if key == "x":
                return 0, 1
            if key == "y":
                return 1, 0
        elif not isinstance(discrete, bool) and issubdtype(type(discrete), integer):
            if int(discrete) == 0:
                return 0, 1
            if int(discrete) == 1:
                return 1, 0
        raise ValueError(f"discrete must be 'x', 'y', 0, or 1, got {discrete!r}.")

    @staticmethod
    def _validate_inputs(c_raw, d_raw) -> tuple:
        """Validate and normalize continuous and discrete arrays."""
        c_data = assure_2d_data(c_raw)
        if not issubdtype(c_data.dtype, number):
            raise ValueError(
                f"Continuous data must be numeric, got dtype {c_data.dtype}."
            )
        if not isfinite(c_data).all():
            raise ValueError("Continuous data must not contain NaN or infinite values.")

        d_data = asarray(d_raw)
        if d_data.ndim == 2 and d_data.shape[1] == 1:
            d_data = d_data.ravel()
        elif d_data.ndim != 1:
            raise ValueError(
                f"Discrete variable must be 1-dimensional, got shape {d_data.shape}."
            )
        if issubdtype(d_data.dtype, floating):
            if not isfinite(d_data).all():
                raise ValueError(
                    "Discrete data must not contain NaN or infinite values."
                )
            logger.warning(
                "Discrete variable has floating-point dtype; ensure values "
                "represent discrete categories."
            )
        return c_data, d_data

    def _resolve_min_samples(self, dim: int) -> int:
        """Return the minimum sample count required per discrete bin."""
        if self.min_samples_per_bin is not None:
            return int(self.min_samples_per_bin)
        if self.continuous_approach in {"kl", "metric"}:
            k = self.entropy_kwargs.get("k", 4)
            if isinstance(k, bool) or not issubdtype(type(k), integer) or k <= 0:
                raise ValueError(
                    "The number of nearest neighbors (k) must be a positive "
                    f"integer, got {k!r}."
                )
            return max(dim + 1, int(k) + 1)
        return max(dim + 1, 2)

    def _calculate(self) -> float:
        """Calculate the mixed discrete/continuous mutual information."""
        c_data, d_data = self._validate_inputs(
            self.data[self.continuous_idx], self.data[self.discrete_idx]
        )
        n_samples, dim = c_data.shape
        min_samples = self._resolve_min_samples(dim)

        if n_samples < min_samples:
            raise ValueError(
                f"Not enough samples ({n_samples}) to estimate continuous entropy "
                f"(require at least {min_samples})."
            )

        estimator_cls = _import_class(
            _CONTINUOUS_ENTROPY_APPROACHES[self.continuous_approach]
        )
        ent_kwargs = dict(self.entropy_kwargs)
        ent_kwargs["base"] = self.base

        h_c_est = estimator_cls(c_data, **ent_kwargs)
        if self._seed is not None and hasattr(h_c_est, "rng"):
            h_c_est.rng = default_rng(self._seed)
        h_c = h_c_est.global_val()

        uniq, counts = unique(d_data, return_counts=True)
        conditional_entropy = 0.0
        n_valid_bins = 0

        for val, count in zip(uniq, counts):
            p_k = count / n_samples
            if count < min_samples:
                logger.warning(
                    f"Discrete bin {val!r} has only {count} samples "
                    f"(< {min_samples}); imputing H(C|D={val!r}) = H(C) "
                    "so it contributes 0 MI."
                )
                conditional_entropy += p_k * h_c
            else:
                mask = d_data == val
                h_cond_est = estimator_cls(c_data[mask], **ent_kwargs)
                if self._seed is not None and hasattr(h_cond_est, "rng"):
                    h_cond_est.rng = default_rng(self._seed)
                h_c_given_k = h_cond_est.global_val()
                conditional_entropy += p_k * h_c_given_k
                n_valid_bins += 1

        if n_valid_bins == 0:
            raise ValueError(
                f"No discrete bin has at least {min_samples} samples "
                f"(got {len(uniq)} bins across {n_samples} samples). "
                "Cannot estimate conditional entropy."
            )

        return float(h_c - conditional_entropy)
