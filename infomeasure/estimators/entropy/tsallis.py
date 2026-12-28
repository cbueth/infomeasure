"""Module for Tsallis entropy estimator."""

from numpy import column_stack, inf, issubdtype, integer, ndarray

from ..base import EntropyEstimator
from ..utils.array import assure_2d_data
from ..utils.exponential_family import (
    calculate_common_entropy_components,
    exponential_family_iq,
    exponential_family_i1,
)
from ... import Config
from ...utils.types import LogBaseType

_MISSING_DATA = object()


def _ndarray_metadata_key(value):
    return (
        int(value.ctypes.data),
        value.shape,
        value.strides,
        value.dtype,
    )


def _snapshot_raw_lookup(snapshot, raw):
    """Map every snapshot ndarray view metadata key to its raw descriptor."""
    lookup = {}

    def visit(snapshot_item, raw_item):
        if isinstance(snapshot_item, ndarray):
            if isinstance(raw_item, ndarray):
                lookup[_ndarray_metadata_key(snapshot_item)] = raw_item
            return
        if isinstance(snapshot_item, (tuple, list)):
            raw_items = raw_item if isinstance(raw_item, (tuple, list)) else ()
            for index, item in enumerate(snapshot_item):
                if index < len(raw_items):
                    visit(item, raw_items[index])

    if isinstance(snapshot, (tuple, list)):
        raw_items = raw if isinstance(raw, (tuple, list)) else ()
        for index, item in enumerate(snapshot):
            if index < len(raw_items):
                visit(item, raw_items[index])
    return lookup


class TsallisEntropyEstimator(EntropyEstimator):
    r"""Estimator for the Tsallis entropy.

    Attributes
    ----------
    *data : array-like
        The data used to estimate the entropy.
    k : int
        The number of nearest neighbors used in the estimation.
    q : float
        The Tsallis parameter, order or exponent.
        Sometimes denoted as :math:`q`, analogous to the Rényi parameter :math:`\alpha`.
    minkowski_p : float
        The power parameter for the Minkowski metric used in distance calculations.

    Raises
    ------
    ValueError
        If the Tsallis parameter is not a positive number.
    ValueError
        If the number of nearest neighbors is not a positive integer.

    Notes
    -----
    In the :math:`q \to 1` limit, the Jackson sum (q-additivity) reduces to
    ordinary summation,
    and the Tallis entropy reduces to Shannon Entropy.
    This class of entropy measure is in particularly useful in the study in connection
    with long-range correlated systems and with non-equilibrium phenomena.
    """

    def __init__(
        self,
        *data,
        k: int = 4,
        q: float | int = None,
        base: LogBaseType = Config.get("base"),
        minkowski_p=2,
    ):
        r"""Initialize the TsallisMIEstimator.

        Parameters
        ----------
        k : int
            The number of nearest neighbors to consider.
        q : float | int
            The Tsallis parameter, order or exponent.
            Sometimes denoted as :math:`q`, analogous to the Rényi parameter :math:`\alpha`.
        minkowski_p : float, default=2
            The power parameter for the Minkowski metric used in distance calculations.
        """
        super().__init__(*data, base=base)
        if not isinstance(q, (int, float)) or q <= 0:
            raise ValueError("The Tsallis parameter ``q`` must be a positive number.")
        if not issubdtype(type(k), integer) or k <= 0:
            raise ValueError(
                "The number of nearest neighbors must be a positive integer."
            )
        if not (1 <= minkowski_p <= inf):
            raise ValueError(
                "The Minkowski power parameter must be positive, "
                f"but got {minkowski_p}."
            )
        self.k = k
        self.q = q
        self.minkowski_p = minkowski_p
        raw_data = self.data
        # Capture raw inputs before eager 2D view conversion so native adapters
        # can describe strided 1D views without copying values.
        self._native_raw_data = raw_data
        self.data = tuple(assure_2d_data(var) for var in raw_data)
        self._native_data_snapshot = self.data

    def _native_raw_inputs(self):
        """Raw observation arrays for zero-copy native Tsallis adapters.

        Public ``self.data`` keeps normal attribute semantics. Construction
        snapshots raw inputs before eager 2D view conversion. A metadata
        lookup over all snapshot elements and joint components maps any
        current ndarray matching a snapshot view (including slice/``view()``
        wrappers, reordered, duplicated, or arity-changed snapshot views) to
        its original raw descriptor regardless of position. Other ndarrays are
        accepted only as new 2D-assured assignments for the current context.

        Simple/joint data requires one 2D ndarray or a non-empty tuple of 2D
        ndarrays. Cross-entropy requires two top-level 2D ndarrays. Bare
        arrays, tuple/list cross variables, list-valued joint variables,
        unassured 1D variables, invalid lengths and missing attributes return
        ``None`` so the shared protocol falls back to Python under ``auto``
        and raises an unsupported error under explicit Rust. Snapshot-mapped
        original elements keep their raw descriptors even for shapes that the
        descriptors reject deterministically.
        """
        current = getattr(self, "data", _MISSING_DATA)
        if current is _MISSING_DATA or current is None:
            return None
        if not isinstance(current, (tuple, list)):
            return None
        length = len(current)
        if length not in (1, 2):
            return None
        snapshot = getattr(self, "_native_data_snapshot", None)
        raw = getattr(self, "_native_raw_data", None)
        lookup = _snapshot_raw_lookup(snapshot, raw)
        if length == 1:
            value = current[0]
            if isinstance(value, ndarray):
                raw_value = lookup.get(_ndarray_metadata_key(value), _MISSING_DATA)
                if raw_value is not _MISSING_DATA:
                    return (raw_value,)
                if value.ndim == 2:
                    return (value,)
                return None
            if isinstance(value, tuple):
                if not value:
                    return (value,)
                mapped_components = []
                for component in value:
                    if isinstance(component, ndarray):
                        raw_component = lookup.get(
                            _ndarray_metadata_key(component), _MISSING_DATA
                        )
                        if raw_component is not _MISSING_DATA:
                            mapped_components.append(raw_component)
                            continue
                        if component.ndim == 2:
                            mapped_components.append(component)
                            continue
                    return None
                return (tuple(mapped_components),)
            return None
        mapped = []
        for value in current:
            if not isinstance(value, ndarray):
                return None
            raw_value = lookup.get(_ndarray_metadata_key(value), _MISSING_DATA)
            if raw_value is not _MISSING_DATA:
                mapped.append(raw_value)
                continue
            if value.ndim == 2:
                mapped.append(value)
                continue
            return None
        return tuple(mapped)

    def _simple_entropy(self):
        """Calculate the entropy of the data.

        Returns
        -------
        float
            The Tsallis entropy.
        """
        V_m, rho_k, N, m = calculate_common_entropy_components(
            self.data[0], self.k, minkowski_p=self.minkowski_p
        )

        if self.q != 1:
            # Tsallis entropy for q != 1
            I_N_k_q = exponential_family_iq(self.k, self.q, V_m, rho_k, N - 1, m)
            if I_N_k_q == 0:
                return 0.0
            return (1 - I_N_k_q) / (self.q - 1)
        else:
            # Shannon entropy (limes for alpha = 1)
            return exponential_family_i1(self.k, V_m, rho_k, N - 1, m, self._log_base)

    def _joint_entropy(self):
        """Calculate the joint Tsallis entropy of the data.

        This is done by joining the variables into one space
        and calculating the entropy.

        Returns
        -------
        float
            The joint Tsallis entropy.
        """
        self.data = (column_stack(self.data[0]),)
        return self._simple_entropy()

    def _cross_entropy(self) -> float:
        """Calculate the cross-entropy between two distributions.

        Returns
        -------
        float
            The calculated cross-entropy.
        """
        V_m, rho_k, M, m = calculate_common_entropy_components(
            self.data[1], self.k, at=self.data[0], minkowski_p=self.minkowski_p
        )

        if self.q != 1:
            # Renyi cross-entropy for q != 1
            I_N_k_q = exponential_family_iq(self.k, self.q, V_m, rho_k, M, m)
            if I_N_k_q == 0:
                return 0.0
            return (1 - I_N_k_q) / (self.q - 1)
        else:
            # Shannon cross-entropy (limes for q = 1)
            return exponential_family_i1(self.k, V_m, rho_k, M, m, self._log_base)
