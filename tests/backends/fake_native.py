"""Stub native extension for lazy preparation protocol tests.

It deliberately does not use NumPy's ``unique`` or the production
``factorize_discrete`` helper: the stub stands in for Rust calculation work and
reads borrowed buffers directly.  Production Python preparation is therefore
observable separately (and must remain O(1)).
"""

import ctypes
import math

from scipy.special import digamma

_EULER_GAMMA = 0.5772156649015329
_CTYPES = {
    "<i8": ctypes.c_int64,
    "=i8": ctypes.c_int64,
    "|i1": ctypes.c_int8,
    "<i1": ctypes.c_int8,
    "<i2": ctypes.c_int16,
    "<i4": ctypes.c_int32,
    "<u1": ctypes.c_uint8,
    "<u2": ctypes.c_uint16,
    "<u4": ctypes.c_uint32,
    "<u8": ctypes.c_uint64,
    "<f4": ctypes.c_float,
    "<f8": ctypes.c_double,
    "=f8": ctypes.c_double,
}


def _counts(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _entropy_nats(values):
    n = len(values)
    counts = _counts(values)
    return -sum((c / n) * math.log(c / n) for c in counts.values())


def _local_entropy_nats(values):
    n = len(values)
    counts = _counts(values)
    return [-math.log(counts[value] / n) for value in values]


def _cross_entropy_nats(p_values, q_values):
    p_counts = _counts(p_values)
    q_counts = _counts(q_values)
    common = set(p_counts).intersection(q_counts)
    if not common:
        return 0.0, False
    value = -sum(
        (p_counts[label] / len(p_values)) * math.log(q_counts[label] / len(q_values))
        for label in common
    )
    return value, True


def _mi_nats(series):
    n = len(series[0])
    joint = {}
    marginals = [{} for _ in series]
    for index in range(n):
        key = tuple(array[index] for array in series)
        joint[key] = joint.get(key, 0) + 1
        for position, value in enumerate(key):
            marginals[position][value] = marginals[position].get(value, 0) + 1
    value = 0.0
    for key, count in joint.items():
        p_joint = count / n
        p_product = 1.0
        for position, part in enumerate(key):
            p_product *= marginals[position][part] / n
        value += p_joint * math.log(p_joint / p_product)
    return value


def _mi_local_nats(series):
    n = len(series[0])
    joint = {}
    marginals = [{} for _ in series]
    for index in range(n):
        key = tuple(array[index] for array in series)
        joint[key] = joint.get(key, 0) + 1
        for position, value in enumerate(key):
            marginals[position][value] = marginals[position].get(value, 0) + 1
    local = []
    for index in range(n):
        key = tuple(array[index] for array in series)
        p_joint = joint[key] / n
        p_product = 1.0
        for position, part in enumerate(key):
            p_product *= marginals[position][part] / n
        local.append(math.log(p_joint / p_product))
    return local


def _cmi_counts(series, cond):
    n = len(series[0])
    joint = {}
    xz = {}
    yz = {}
    z_counts = {}
    for index in range(n):
        x, y = series[0][index], series[1][index]
        z = cond[index]
        joint[(x, y, z)] = joint.get((x, y, z), 0) + 1
        xz[(x, z)] = xz.get((x, z), 0) + 1
        yz[(y, z)] = yz.get((y, z), 0) + 1
        z_counts[z] = z_counts.get(z, 0) + 1
    return joint, xz, yz, z_counts


def _cmi_nats(series, cond):
    joint, xz, yz, z_counts = _cmi_counts(series, cond)
    n = len(series[0])
    value = 0.0
    for (x, y, z), count in joint.items():
        p_xyz = count / n
        p_z = z_counts[z] / n
        p_xz = xz[(x, z)] / n
        p_yz = yz[(y, z)] / n
        value += p_xyz * math.log(p_xyz * p_z / (p_xz * p_yz))
    return value


def _cmi_local_nats(series, cond):
    joint, xz, yz, z_counts = _cmi_counts(series, cond)
    local = []
    for index in range(len(cond)):
        x, y = series[0][index], series[1][index]
        z = cond[index]
        local.append(
            math.log(joint[(x, y, z)] * z_counts[z] / (xz[(x, z)] * yz[(y, z)]))
        )
    return local


def _cwj_entropy_nats(values):
    n = len(values)
    counts = _counts(values)
    f1 = sum(1 for count in counts.values() if count == 1)
    f2 = sum(1 for count in counts.values() if count == 2)
    if f2 > 0:
        a_value = 2 * f2 / ((n - 1) * f1 + 2 * f2)
    elif f1 > 0:
        a_value = 2 / ((n - 1) * (f1 - 1) + 2)
    else:
        a_value = 1
    cwj = sum(count * (digamma(n) - digamma(count)) for count in counts.values()) / n
    if a_value != 1 and f1 > 0:
        p2 = sum((1 / r) * (1 - a_value) ** r for r in range(1, n))
        cwj += f1 / n * (1 - a_value) ** (1 - n) * (-math.log(a_value) - p2)
    return cwj, f1, f2


def _ansb_entropy_nats(n, k_effective):
    coincidences = n - k_effective
    if coincidences <= 0:
        return float("nan")
    return (_EULER_GAMMA - math.log(2)) + 2 * math.log(n) - digamma(coincidences)


def _shrink_probs(values):
    n = len(values)
    counts = _counts(values)
    k = len(counts)
    target = 1.0 / k
    if n <= 1:
        lam = 1.0
    else:
        probs = {label: count / n for label, count in counts.items()}
        var_sum = sum(p * (1.0 - p) / (n - 1.0) for p in probs.values())
        msp = sum((p - target) ** 2 for p in probs.values())
        lam = 1.0 if msp == 0 else max(0.0, min(1.0, var_sum / msp))
    return {
        label: lam * target + (1.0 - lam) * (count / n)
        for label, count in counts.items()
    }


def _shrink_entropy_nats(values):
    probs = _shrink_probs(values)
    return -sum(p * math.log(p) for p in probs.values() if p > 0.0)


def _shrink_local_nats(values):
    probs = _shrink_probs(values)
    return [-math.log(probs[value]) for value in values]


def _grassberger_local_nats(values):
    n = len(values)
    counts = _counts(values)
    log_n = math.log(n)
    return [
        log_n - digamma(counts[value]) - ((-1) ** counts[value]) / (counts[value] + 1)
        for value in values
    ]


def _grassberger_entropy_nats(values):
    return sum(_grassberger_local_nats(values)) / len(values)


def _zhang_t2(count, n):
    if count == 0 or count >= n:
        return 0.0
    t1 = 1.0
    total = 0.0
    for k in range(1, n - count + 1):
        factor = 1.0 - (count - 1.0) / (n - k)
        t1 *= factor
        total += t1 / k
    return total


def _zhang_contributions(values):
    n = len(values)
    counts = _counts(values)
    return {label: _zhang_t2(count, n) for label, count in counts.items()}


def _zhang_entropy_nats(values):
    n = len(values)
    counts = _counts(values)
    return sum((count / n) * _zhang_t2(count, n) for count in counts.values())


def _zhang_local_nats(values):
    contributions = _zhang_contributions(values)
    return [contributions[value] for value in values]


def _chao_shen_entropy_nats(values):
    n = len(values)
    counts = _counts(values)
    f1 = sum(1 for count in counts.values() if count == 1)
    if f1 == n:
        f1 -= 1
    coverage = 1.0 - f1 / n
    total = 0.0
    for count in counts.values():
        pa = coverage * (count / n)
        if pa <= 0.0:
            continue
        la = 1.0 - (1.0 - pa) ** n
        if la <= 0.0:
            continue
        total -= pa * math.log(pa) / la
    return total


def _space_counts(series, cond=None):
    n = len(series[0])
    if cond is None:
        spaces = [*((values,) for values in series), tuple(series)]
    else:
        spaces = [*((values, cond) for values in series), (*series, cond), (cond,)]
    return [
        _counts([tuple(items[index] for items in space) for index in range(n)])
        for space in spaces
    ]


def _space_unique_counts(series, cond=None):
    return tuple(len(rows) for rows in _space_counts(series, cond))


def _space_singleton_stats(series, cond=None):
    return tuple(
        (
            sum(1 for count in rows.values() if count == 1),
            sum(1 for count in rows.values() if count == 2),
        )
        for rows in _space_counts(series, cond)
    )


class _FakeNativeBase:
    def _values(self, address, n, dtype):
        ctype = _CTYPES[dtype]
        buf = (ctype * n).from_address(address)
        return list(buf)

    def _descriptor_values(self, descriptor):
        address, length, dtype = descriptor
        return self._values(address, length, dtype)

    def _series_values(self, series_args):
        return [self._descriptor_values(descriptor) for descriptor in series_args]

    def _codes(self, address, n):
        return list((ctypes.c_int32 * n).from_address(address))

    def _write_local(self, local_address, n, local_nats):
        out = (ctypes.c_double * n).from_address(local_address)
        for index, value in enumerate(local_nats):
            out[index] = value


class FakeLazyNative(_FakeNativeBase):
    """Fake binding: descriptor entropy/cross APIs plus legacy flat MI/CMI."""

    CAPABILITIES = (
        "entropy.discrete.mle.global",
        "entropy.discrete.mle.local",
        "entropy.discrete.miller_madow.global",
        "entropy.discrete.miller_madow.local",
        "entropy.discrete.shrink.global",
        "entropy.discrete.shrink.local",
        "entropy.discrete.grassberger.global",
        "entropy.discrete.grassberger.local",
        "entropy.discrete.zhang.global",
        "entropy.discrete.zhang.local",
        "entropy.discrete.bonachela.global",
        "entropy.discrete.chao_shen.global",
        "entropy.discrete.bayes.global",
        "entropy.discrete.ansb.global",
        "entropy.discrete.chao_wang_jost.global",
        "cross_entropy.discrete.mle.global",
        "cross_entropy.discrete.miller_madow.global",
        "cross_entropy.discrete.bayes.global",
        "mi.discrete.mle.global",
        "mi.discrete.mle.local",
        "mi.discrete.bonachela.global",
        "mi.discrete.ansb.global",
        "mi.discrete.chao_wang_jost.global",
        "mi.discrete.bayes.global",
        "cmi.discrete.mle.global",
        "cmi.discrete.mle.local",
        "cmi.discrete.ansb.global",
        "cmi.discrete.chao_wang_jost.global",
        "cmi.discrete.bayes.global",
        # Flat MI/CMI adapter capabilities.
        "mi.discrete.mle",
        "cmi.discrete.mle",
    )

    def __init__(self):
        self.reset_calls()

    def reset_calls(self):
        self.global_calls = 0
        self.local_calls = 0
        self.mm_global_calls = 0
        self.mm_local_calls = 0
        self.shrink_global_calls = 0
        self.shrink_local_calls = 0
        self.grassberger_global_calls = 0
        self.grassberger_local_calls = 0
        self.zhang_global_calls = 0
        self.zhang_local_calls = 0
        self.chao_shen_global_calls = 0
        self.bayes_entropy_calls = 0
        self.bayes_entropy_args = None
        self.ansb_global_calls = 0
        self.cwj_global_calls = 0
        self.cross_global_calls = 0
        self.cross_mm_global_calls = 0
        self.cross_bayes_global_calls = 0
        self.bayes_cross_args = None
        self.mi_global_calls = 0
        self.mi_local_calls = 0
        self.mi_ansb_calls = 0
        self.mi_cwj_calls = 0
        self.mi_bayes_calls = 0
        self.mi_bayes_args = None
        self.cmi_global_calls = 0
        self.cmi_local_calls = 0
        self.cmi_ansb_calls = 0
        self.cmi_cwj_calls = 0
        self.cmi_bayes_calls = 0
        self.cmi_bayes_args = None
        self.legacy_mi_calls = 0
        self.legacy_cmi_calls = 0

    # --- New descriptor entropy API ---
    def discrete_entropy_mle_global(self, address, n, dtype):
        self.global_calls += 1
        return _entropy_nats(self._values(address, n, dtype))

    def discrete_entropy_mle_local(self, address, local_address, n, dtype):
        self.local_calls += 1
        values = self._values(address, n, dtype)
        self._write_local(local_address, n, _local_entropy_nats(values))
        # Return None: the protocol must derive global from locals.
        return None

    def discrete_entropy_miller_madow_global(self, address, n, dtype):
        self.mm_global_calls += 1
        values = self._values(address, n, dtype)
        counts = _counts(values)
        correction = (len(counts) - 1) / (2 * n)
        return _entropy_nats(values) + correction

    def discrete_entropy_miller_madow_local(self, address, local_address, n, dtype):
        self.mm_local_calls += 1
        values = self._values(address, n, dtype)
        counts = _counts(values)
        correction = (len(counts) - 1) / (2 * n)
        local = [value + correction for value in _local_entropy_nats(values)]
        self._write_local(local_address, n, local)
        return None

    def discrete_entropy_shrink_global(self, address, n, dtype):
        self.shrink_global_calls += 1
        return _shrink_entropy_nats(self._values(address, n, dtype))

    def discrete_entropy_shrink_local(self, address, local_address, n, dtype):
        self.shrink_local_calls += 1
        values = self._values(address, n, dtype)
        self._write_local(local_address, n, _shrink_local_nats(values))
        return None

    def discrete_entropy_grassberger_global(self, address, n, dtype):
        self.grassberger_global_calls += 1
        return _grassberger_entropy_nats(self._values(address, n, dtype))

    def discrete_entropy_grassberger_local(self, address, local_address, n, dtype):
        self.grassberger_local_calls += 1
        values = self._values(address, n, dtype)
        self._write_local(local_address, n, _grassberger_local_nats(values))
        return None

    def discrete_entropy_zhang_global(self, address, n, dtype):
        self.zhang_global_calls += 1
        return _zhang_entropy_nats(self._values(address, n, dtype))

    def discrete_entropy_zhang_local(self, address, local_address, n, dtype):
        self.zhang_local_calls += 1
        values = self._values(address, n, dtype)
        self._write_local(local_address, n, _zhang_local_nats(values))
        return None

    def discrete_entropy_bonachela_global(self, address, n, dtype):
        self.global_calls += 1
        return 1.0

    def discrete_entropy_chao_shen_global(self, address, n, dtype):
        self.chao_shen_global_calls += 1
        return _chao_shen_entropy_nats(self._values(address, n, dtype))

    def discrete_entropy_bayes_global(
        self, address, n, dtype, alpha_kind, alpha_value, k_override
    ):
        self.bayes_entropy_calls += 1
        self.bayes_entropy_args = (alpha_kind, alpha_value, k_override)
        return 1.25

    def discrete_entropy_ansb_global(self, address, n, dtype, k_override):
        """Returns (global_nats, n_unique); safe (NaN) for no coincidences."""
        self.ansb_global_calls += 1
        values = self._values(address, n, dtype)
        n_unique = len(_counts(values))
        k_effective = k_override if k_override is not None else n_unique
        return _ansb_entropy_nats(n, k_effective), n_unique

    def discrete_entropy_chao_wang_jost_global(self, address, n, dtype):
        """Returns (global_nats, n_singletons, n_doubletons)."""
        self.cwj_global_calls += 1
        return _cwj_entropy_nats(self._values(address, n, dtype))

    # --- New descriptor cross-entropy API ---
    def discrete_cross_entropy_mle_global(
        self, p_address, p_n, p_dtype, q_address, q_n, q_dtype
    ):
        self.cross_global_calls += 1
        return _cross_entropy_nats(
            self._values(p_address, p_n, p_dtype),
            self._values(q_address, q_n, q_dtype),
        )

    def discrete_cross_entropy_miller_madow_global(
        self, p_address, p_n, p_dtype, q_address, q_n, q_dtype
    ):
        self.cross_mm_global_calls += 1
        p_values = self._values(p_address, p_n, p_dtype)
        q_values = self._values(q_address, q_n, q_dtype)
        value, common_support = _cross_entropy_nats(p_values, q_values)
        if not common_support:
            return 0.0, False
        correction = (
            ((len(_counts(p_values)) + len(_counts(q_values))) / 2.0) - 1.0
        ) / (len(p_values) + len(q_values))
        return value + correction, True

    def discrete_cross_entropy_bayes_global(
        self,
        p_address,
        p_n,
        p_dtype,
        q_address,
        q_n,
        q_dtype,
        alpha_kind,
        alpha_value,
        k_override,
    ):
        self.cross_bayes_global_calls += 1
        self.bayes_cross_args = (alpha_kind, alpha_value, k_override)
        return 0.75, True

    # --- New descriptor MI/CMI API ---
    def mi_discrete_mle_global(self, series_args, n):
        self.mi_global_calls += 1
        return _mi_nats(self._series_values(series_args))

    def mi_discrete_mle_local(self, series_args, n, local_address):
        self.mi_local_calls += 1
        local = _mi_local_nats(self._series_values(series_args))
        self._write_local(local_address, n, local)
        return None

    def mi_discrete_bonachela_global(self, series_args, n):
        self.mi_global_calls += 1
        return 1.0

    def mi_discrete_ansb_global(self, series_args, n):
        self.mi_ansb_calls += 1
        series = self._series_values(series_args)
        return 0.75, _space_unique_counts(series)

    def mi_discrete_chao_wang_jost_global(self, series_args, n):
        self.mi_cwj_calls += 1
        series = self._series_values(series_args)
        return 1.5, _space_singleton_stats(series)

    def mi_discrete_bayes_global(
        self, series_args, n, alpha_kind, alpha_value, k_override
    ):
        self.mi_bayes_calls += 1
        self.mi_bayes_args = (alpha_kind, alpha_value, k_override)
        return 2.25

    def cmi_discrete_mle_global(self, series_args, cond_args, n):
        self.cmi_global_calls += 1
        series = self._series_values(series_args)
        cond = self._descriptor_values(cond_args)
        return _cmi_nats(series, cond)

    def cmi_discrete_mle_local(self, series_args, cond_args, n, local_address):
        self.cmi_local_calls += 1
        series = self._series_values(series_args)
        cond = self._descriptor_values(cond_args)
        self._write_local(local_address, n, _cmi_local_nats(series, cond))
        return None

    def cmi_discrete_ansb_global(self, series_args, cond_args, n):
        self.cmi_ansb_calls += 1
        series = self._series_values(series_args)
        cond = self._descriptor_values(cond_args)
        return 0.5, _space_unique_counts(series, cond)

    def cmi_discrete_chao_wang_jost_global(self, series_args, cond_args, n):
        self.cmi_cwj_calls += 1
        series = self._series_values(series_args)
        cond = self._descriptor_values(cond_args)
        return 1.75, _space_singleton_stats(series, cond)

    def cmi_discrete_bayes_global(
        self, series_args, cond_args, n, alpha_kind, alpha_value, k_override
    ):
        self.cmi_bayes_calls += 1
        self.cmi_bayes_args = (alpha_kind, alpha_value, k_override)
        return 2.5

    # --- Flat MI/CMI adapter API ---
    def mi_discrete_mle(self, data_ptrs, n, local_ptr):
        self.legacy_mi_calls += 1
        series = [self._codes(ptr, n) for ptr in data_ptrs]
        self._write_local(local_ptr, n, _mi_local_nats(series))
        return _mi_nats(series)

    def cmi_discrete_mle(self, data_ptrs, cond_ptr, n, local_ptr):
        self.legacy_cmi_calls += 1
        series = [self._codes(ptr, n) for ptr in data_ptrs]
        cond = self._codes(cond_ptr, n)
        self._write_local(local_ptr, n, _cmi_local_nats(series, cond))
        return _cmi_nats(series, cond)
