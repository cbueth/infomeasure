"""Stub native extension for lazy preparation protocol tests.

The stub stands in for Rust calculation work and reads borrowed typed
descriptors directly. Production Python preparation stays observable separately
and must remain O(1).
"""

import ctypes
import math

from scipy.special import digamma

from infomeasure.backends.descriptors import DTypeCode, FOREIGN_ENDIAN_FLAG

_EULER_GAMMA = 0.5772156649015329
_CTYPES = {
    int(DTypeCode.BOOL): ctypes.c_uint8,
    int(DTypeCode.INT8): ctypes.c_int8,
    int(DTypeCode.INT16): ctypes.c_int16,
    int(DTypeCode.INT32): ctypes.c_int32,
    int(DTypeCode.INT64): ctypes.c_int64,
    int(DTypeCode.UINT8): ctypes.c_uint8,
    int(DTypeCode.UINT16): ctypes.c_uint16,
    int(DTypeCode.UINT32): ctypes.c_uint32,
    int(DTypeCode.UINT64): ctypes.c_uint64,
    int(DTypeCode.FLOAT32): ctypes.c_float,
    int(DTypeCode.FLOAT64): ctypes.c_double,
}


def _counts(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _space_stats(values):
    counts = _counts(values)
    n = len(values)
    k = len(counts)
    f1 = sum(1 for count in counts.values() if count == 1)
    f2 = sum(1 for count in counts.values() if count == 2)
    return (n, k, f1, f2)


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


def _jsd_entropy_from_probs(probs):
    return -sum(p * math.log(p) for p in probs.values() if p > 0.0)


def _jsd_from_pmfs(pmfs):
    count = len(pmfs)
    marginal = sum(_jsd_entropy_from_probs(probs) for probs in pmfs) / count
    mixture = {}
    for probs in pmfs:
        for label, probability in probs.items():
            mixture[label] = mixture.get(label, 0.0) + probability / count
    mixture_entropy = -sum(
        mass * math.log(mass) for mass in mixture.values() if mass > 0.0
    )
    return mixture_entropy - marginal


def _shrink_probs_from_counts(counts, n):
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


def _bayes_alpha(alpha_kind, alpha_value, k, n):
    if alpha_kind == "value":
        return alpha_value
    if alpha_kind == "jeffrey":
        return 0.5
    if alpha_kind == "laplace":
        return 1.0
    if alpha_kind == "sch-grass":
        return 1.0 / k
    if alpha_kind == "min-max":
        return math.sqrt(n) / k
    raise ValueError(f"Unknown fake Bayes alpha kind: {alpha_kind!r}")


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


def _entropy_global_for_approach(values, approach):
    counts = _counts(values)
    if approach == "miller_madow":
        correction = (len(counts) - 1) / (2 * len(values))
        return _entropy_nats(values) + correction
    if approach == "shrink":
        return _shrink_entropy_nats(values)
    if approach == "grassberger":
        return _grassberger_entropy_nats(values)
    if approach == "zhang":
        return _zhang_entropy_nats(values)
    if approach == "chao_shen":
        return _chao_shen_entropy_nats(values)
    if approach == "chao_wang_jost":
        return _cwj_entropy_nats(values)[0]
    raise ValueError(f"Unknown fake entropy approach: {approach!r}")


def _entropy_local_for_approach(values, approach):
    if approach == "miller_madow":
        counts = _counts(values)
        correction = (len(counts) - 1) / (2 * len(values))
        return [value + correction for value in _local_entropy_nats(values)]
    if approach == "shrink":
        return _shrink_local_nats(values)
    if approach == "grassberger":
        return _grassberger_local_nats(values)
    if approach == "zhang":
        return _zhang_local_nats(values)
    raise ValueError(f"Unknown fake local entropy approach: {approach!r}")


def _mi_generic_global_nats(series, approach):
    joint = [
        tuple(values[index] for values in series) for index in range(len(series[0]))
    ]
    return sum(
        _entropy_global_for_approach(values, approach) for values in series
    ) - _entropy_global_for_approach(joint, approach)


def _mi_generic_local_nats(series, approach):
    n = len(series[0])
    marginal = [_entropy_local_for_approach(values, approach) for values in series]
    joint_labels = [tuple(values[index] for values in series) for index in range(n)]
    joint = _entropy_local_for_approach(joint_labels, approach)
    return [
        sum(values[index] for values in marginal) - joint[index] for index in range(n)
    ]


def _cmi_generic_global_nats(series, cond, approach):
    def joint_labels(columns):
        return [
            tuple(column[index] for column in columns)
            for index in range(len(columns[0]))
        ]

    x, y = series
    return (
        _entropy_global_for_approach(joint_labels([x, cond]), approach)
        + _entropy_global_for_approach(joint_labels([y, cond]), approach)
        - _entropy_global_for_approach(joint_labels([x, y, cond]), approach)
        - _entropy_global_for_approach(cond, approach)
    )


def _cmi_generic_local_nats(series, cond, approach):
    n = len(cond)
    x, y = series

    def joint_labels(columns):
        return [tuple(column[index] for column in columns) for index in range(n)]

    xz = _entropy_local_for_approach(joint_labels([x, cond]), approach)
    yz = _entropy_local_for_approach(joint_labels([y, cond]), approach)
    xyz = _entropy_local_for_approach(joint_labels([x, y, cond]), approach)
    z = _entropy_local_for_approach(cond, approach)
    return [xz[index] + yz[index] - xyz[index] - z[index] for index in range(n)]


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


def _ordinal_permutation(values, order, step_size, start):
    window = [values[start + index * step_size] for index in range(order)]
    return tuple(sorted(range(order), key=lambda index: (window[index], index)))


def _ordinal_lehmer(perm):
    order = len(perm)
    fact = [1]
    for value in range(1, order):
        fact.append(fact[-1] * value)
    code = 0
    for index in range(order):
        greater = sum(
            1 for other in range(index + 1, order) if perm[index] > perm[other]
        )
        code += greater * fact[order - 1 - index]
    return code


def _ordinal_codes(values, order, step_size, stable, *, simple):
    n = len(values)
    if order == 1:
        return [0] * n
    span = (order - 1) * step_size
    windows = n - span
    if simple and order == 2 and step_size == 1:
        return [
            0 if values[index] < values[index + 1] else 1 for index in range(windows)
        ]
    codes = []
    for start in range(windows):
        if simple and order == 3 and step_size == 1:
            x0, x1, x2 = values[start], values[start + 1], values[start + 2]
            gt1, gt2, gt3 = x0 < x1, x1 < x2, x0 < x2
            mapping = {
                (True, True, True): (0, 1, 2),
                (True, False, True): (0, 2, 1),
                (False, True, True): (1, 0, 2),
                (True, False, False): (1, 2, 0),
                (False, True, False): (2, 0, 1),
                (False, False, False): (2, 1, 0),
            }
            perm = mapping.get(
                (gt1, gt2, gt3),
                _ordinal_permutation(values, order, step_size, start),
            )
        else:
            perm = _ordinal_permutation(values, order, step_size, start)
        codes.append(_ordinal_lehmer(perm))
    return codes


def _ordinal_entropy_nats(codes):
    n = len(codes)
    counts = _counts(codes)
    return -sum((count / n) * math.log(count / n) for count in counts.values())


def _ordinal_simple_keys(values, order, step_size, stable):
    n = len(values)
    if order == 1:
        return [(1, 0)] * n
    span = (order - 1) * step_size
    if n == span + 1:
        permutation = tuple(sorted(range(n), key=lambda index: (values[index], index)))
        return [(n, permutation)]
    if order == 2 and step_size == 1:
        return [
            (2, (0, 1)) if values[index] < values[index + 1] else (2, (1, 0))
            for index in range(n - 1)
        ]
    if order == 3 and step_size == 1:
        mapping = {
            (True, True, True): (0, 1, 2),
            (True, False, True): (0, 2, 1),
            (False, True, True): (1, 0, 2),
            (True, False, False): (1, 2, 0),
            (False, True, False): (2, 0, 1),
            (False, False, False): (2, 1, 0),
        }
        keys = []
        for start in range(n - 2):
            x0, x1, x2 = values[start], values[start + 1], values[start + 2]
            key = (x0 < x1, x1 < x2, x0 < x2)
            permutation = mapping.get(
                key, _ordinal_permutation(values, order, step_size, start)
            )
            keys.append((3, tuple(permutation)))
        return keys
    return [
        (order, _ordinal_permutation(values, order, step_size, start))
        for start in range(n - span)
    ]


def _ordinal_jsd_nats(series, order, step_size, stable):
    pmfs = []
    for values in series:
        keys = _ordinal_simple_keys(values, order, step_size, stable)
        counts = _counts(keys)
        total = len(keys)
        pmfs.append({key: count / total for key, count in counts.items()})
    return _jsd_from_pmfs(pmfs)


def _ordinal_local_nats(codes):
    n = len(codes)
    counts = _counts(codes)
    return [-math.log(counts[code] / n) for code in codes]


def _ordinal_joint_codes(series, order, step_size, stable):
    code_arrays = [
        _ordinal_codes(values, order, step_size, stable, simple=False)
        for values in series
    ]
    joint = []
    mapping = {}
    for row in zip(*code_arrays):
        if row not in mapping:
            mapping[row] = len(mapping)
        joint.append(mapping[row])
    return joint


def _ordinal_cross_nats(p_codes, q_codes):
    p_counts = _counts(p_codes)
    q_counts = _counts(q_codes)
    common = set(p_counts).intersection(q_counts)
    if not common:
        return 0.0, False
    value = -sum(
        (p_counts[label] / len(p_codes)) * math.log(q_counts[label] / len(q_codes))
        for label in common
    )
    return value, True


def _ordinal_log_function(log_kind, log_base=0.0):
    if log_kind == 0:
        return math.log
    if log_kind == 1:
        return math.log2
    if log_kind == 2:
        return math.log10
    if log_kind == 3:
        return lambda value: math.log(value) / log_base
    raise ValueError(f"Unknown ordinal log kind {log_kind}.")


def _ordinal_entropy(codes, log_kind=0, log_base=0.0):
    if log_kind == 0:
        return _ordinal_entropy_nats(codes)
    n = len(codes)
    counts = _counts(codes)
    log = _ordinal_log_function(log_kind, log_base)
    return -sum((count / n) * log(count / n) for count in counts.values())


def _ordinal_local_values(codes, log_kind=0, log_base=0.0):
    if log_kind == 0:
        return _ordinal_local_nats(codes)
    n = len(codes)
    counts = _counts(codes)
    log = _ordinal_log_function(log_kind, log_base)
    return [-log(counts[code] / n) for code in codes]


def _ordinal_cross(p_codes, q_codes, log_kind=0, log_base=0.0):
    if log_kind == 0:
        return _ordinal_cross_nats(p_codes, q_codes)
    p_counts = _counts(p_codes)
    q_counts = _counts(q_codes)
    common = set(p_counts).intersection(q_counts)
    if not common:
        return 0.0, False
    log = _ordinal_log_function(log_kind, log_base)
    value = -sum(
        (p_counts[label] / len(p_codes)) * log(q_counts[label] / len(q_codes))
        for label in common
    )
    return value, True


def _scaled_values(values, scale):
    if scale == 1.0:
        return list(values)
    if scale == 0.0:
        return [value if not math.isfinite(value) else 0.0 for value in values]
    return [value * scale for value in values]


class _FakeNativeBase:
    @staticmethod
    def _is_descriptor(value):
        return (
            isinstance(value, tuple) and len(value) == 6 and isinstance(value[0], int)
        )

    @staticmethod
    def _group_descriptors(group):
        if _FakeNativeBase._is_descriptor(group):
            return [group]
        return list(group)

    def _group_rows(self, group):
        descriptors = self._group_descriptors(group)
        rows = descriptors[0][1]
        total_cols = sum(descriptor[2] for descriptor in descriptors)
        if total_cols == 1:
            address, _, _, dtype_code, row_stride, _ = descriptors[0]
            ctype = _CTYPES[dtype_code & ~FOREIGN_ENDIAN_FLAG]
            return [
                ctype.from_address(address + index * row_stride).value
                for index in range(rows)
            ]
        result = []
        for index in range(rows):
            row = []
            for descriptor in descriptors:
                address, _, cols, dtype_code, row_stride, col_stride = descriptor
                ctype = _CTYPES[dtype_code & ~FOREIGN_ENDIAN_FLAG]
                for col in range(cols):
                    row.append(
                        ctype.from_address(
                            address + index * row_stride + col * col_stride
                        ).value
                    )
            result.append(tuple(row))
        return result

    def _series_values(self, series_args):
        return [self._group_rows(group) for group in series_args]

    def _write_local(self, local_address, n, local_nats):
        out = (ctypes.c_double * n).from_address(local_address)
        for index, value in enumerate(local_nats):
            out[index] = value

    def _write_scaled_local(self, local_address, local_nats, scale):
        if hasattr(self, "local_scales"):
            self.local_scales.append(scale)
        scaled = _scaled_values(local_nats, scale)
        self._write_local(local_address, len(scaled), scaled)
        count = len(local_nats)
        if scale == 0.0:
            return sum(scaled) / count if count else float("nan")
        if scale == 1.0:
            return sum(local_nats) / count if count else float("nan")
        return sum(local_nats) / count * scale if count else float("nan")


class FakeLazyNative(_FakeNativeBase):
    """Fake binding for descriptor entropy/cross APIs and MI/CMI descriptors."""

    BINDING_API_VERSION = 2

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
        "jsd.discrete.mle.global",
        "jsd.discrete.bayes.global",
        "jsd.discrete.shrink.global",
        "mi.discrete.mle.global",
        "mi.discrete.mle.local",
        "mi.discrete.miller_madow.global",
        "mi.discrete.miller_madow.local",
        "mi.discrete.shrink.global",
        "mi.discrete.shrink.local",
        "mi.discrete.grassberger.global",
        "mi.discrete.grassberger.local",
        "mi.discrete.zhang.global",
        "mi.discrete.zhang.local",
        "mi.discrete.ansb.global",
        "mi.discrete.bonachela.global",
        "mi.discrete.chao_shen.global",
        "mi.discrete.chao_wang_jost.global",
        "mi.discrete.bayes.global",
        "cmi.discrete.mle.global",
        "cmi.discrete.mle.local",
        "cmi.discrete.miller_madow.global",
        "cmi.discrete.miller_madow.local",
        "cmi.discrete.shrink.global",
        "cmi.discrete.shrink.local",
        "cmi.discrete.grassberger.global",
        "cmi.discrete.grassberger.local",
        "cmi.discrete.zhang.global",
        "cmi.discrete.zhang.local",
        "cmi.discrete.ansb.global",
        "cmi.discrete.bonachela.global",
        "cmi.discrete.chao_shen.global",
        "cmi.discrete.chao_wang_jost.global",
        "cmi.discrete.bayes.global",
        "entropy.kernel.global",
        "entropy.kernel.local",
        "cross_entropy.kernel.global",
        "mi.kernel.global",
        "mi.kernel.local",
        "cmi.kernel.global",
        "cmi.kernel.local",
        "te.kernel.global",
        "te.kernel.local",
        "cte.kernel.global",
        "cte.kernel.local",
        "entropy.kl.global",
        "entropy.kl.local",
        "cross_entropy.kl.global",
        "entropy.renyi.global",
        "cross_entropy.renyi.global",
        "entropy.tsallis.global",
        "cross_entropy.tsallis.global",
        "mi.ksg.global",
        "mi.ksg.local",
        "cmi.ksg.global",
        "cmi.ksg.local",
        "te.ksg.global",
        "te.ksg.local",
        "cte.ksg.global",
        "cte.ksg.local",
        "mi.renyi.global",
        "cmi.renyi.global",
        "mi.tsallis.global",
        "cmi.tsallis.global",
        "te.renyi.global",
        "cte.renyi.global",
        "te.tsallis.global",
        "cte.tsallis.global",
        "entropy.ordinal.global",
        "entropy.ordinal.local",
        "cross_entropy.ordinal.global",
        "jsd.ordinal.global",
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
        self.jsd_calls = 0
        self.jsd_global_calls = 0
        self.jsd_mle_global_calls = 0
        self.jsd_bayes_global_calls = 0
        self.jsd_shrink_global_calls = 0
        self.jsd_bayes_args = None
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
        self.kernel_global_calls = 0
        self.kernel_local_calls = 0
        self.kernel_cross_global_calls = 0
        self.kernel_call_rows = []
        self.kernel_args = None
        self.kernel_mi_global_calls = 0
        self.kernel_mi_local_calls = 0
        self.kernel_cmi_global_calls = 0
        self.kernel_cmi_local_calls = 0
        self.kernel_mi_args = None
        self.kernel_cmi_args = None
        self.kernel_te_global_calls = 0
        self.kernel_te_local_calls = 0
        self.kernel_cte_global_calls = 0
        self.kernel_cte_local_calls = 0
        self.kernel_te_args = None
        self.kernel_cte_args = None
        self.kl_global_calls = 0
        self.kl_local_calls = 0
        self.kl_cross_global_calls = 0
        self.kl_args = None
        self.renyi_global_calls = 0
        self.renyi_cross_global_calls = 0
        self.renyi_mi_global_calls = 0
        self.renyi_cmi_global_calls = 0
        self.renyi_args = None
        self.renyi_mi_args = None
        self.renyi_cmi_args = None
        self.tsallis_global_calls = 0
        self.tsallis_cross_global_calls = 0
        self.tsallis_mi_global_calls = 0
        self.tsallis_cmi_global_calls = 0
        self.tsallis_args = None
        self.tsallis_mi_args = None
        self.tsallis_cmi_args = None
        self.renyi_te_global_calls = 0
        self.renyi_cte_global_calls = 0
        self.renyi_te_args = None
        self.renyi_cte_args = None
        self.tsallis_te_global_calls = 0
        self.tsallis_cte_global_calls = 0
        self.tsallis_te_args = None
        self.tsallis_cte_args = None
        self.ksg_mi_global_calls = 0
        self.ksg_mi_local_calls = 0
        self.ksg_cmi_global_calls = 0
        self.ksg_cmi_local_calls = 0
        self.ksg_mi_args = None
        self.ksg_cmi_args = None
        self.ksg_te_global_calls = 0
        self.ksg_te_local_calls = 0
        self.ksg_cte_global_calls = 0
        self.ksg_cte_local_calls = 0
        self.ksg_te_args = None
        self.ksg_cte_args = None
        self.ordinal_global_calls = 0
        self.ordinal_local_calls = 0
        self.ordinal_cross_global_calls = 0
        self.ordinal_args = None
        self.jsd_ordinal_global_calls = 0
        self.ordinal_jsd_args = None
        self.local_scales = []

    # --- Descriptor entropy API ---
    def discrete_entropy_mle_global(self, data):
        self.global_calls += 1
        return _entropy_nats(self._group_rows(data))

    def discrete_entropy_mle_local(self, data, local_address, scale):
        self.local_calls += 1
        values = self._group_rows(data)
        return self._write_scaled_local(
            local_address, _local_entropy_nats(values), scale
        )

    def discrete_entropy_miller_madow_global(self, data):
        self.mm_global_calls += 1
        values = self._group_rows(data)
        counts = _counts(values)
        correction = (len(counts) - 1) / (2 * len(values))
        return _entropy_nats(values) + correction

    def discrete_entropy_miller_madow_local(self, data, local_address, scale):
        self.mm_local_calls += 1
        values = self._group_rows(data)
        counts = _counts(values)
        correction = (len(counts) - 1) / (2 * len(values))
        local = [value + correction for value in _local_entropy_nats(values)]
        return self._write_scaled_local(local_address, local, scale)

    def discrete_entropy_shrink_global(self, data):
        self.shrink_global_calls += 1
        return _shrink_entropy_nats(self._group_rows(data))

    def discrete_entropy_shrink_local(self, data, local_address, scale):
        self.shrink_local_calls += 1
        values = self._group_rows(data)
        return self._write_scaled_local(
            local_address, _shrink_local_nats(values), scale
        )

    def discrete_entropy_grassberger_global(self, data):
        self.grassberger_global_calls += 1
        return _grassberger_entropy_nats(self._group_rows(data))

    def discrete_entropy_grassberger_local(self, data, local_address, scale):
        self.grassberger_local_calls += 1
        values = self._group_rows(data)
        return self._write_scaled_local(
            local_address, _grassberger_local_nats(values), scale
        )

    def discrete_entropy_zhang_global(self, data):
        self.zhang_global_calls += 1
        return _zhang_entropy_nats(self._group_rows(data))

    def discrete_entropy_zhang_local(self, data, local_address, scale):
        self.zhang_local_calls += 1
        values = self._group_rows(data)
        return self._write_scaled_local(local_address, _zhang_local_nats(values), scale)

    def discrete_entropy_bonachela_global(self, data):
        self.global_calls += 1
        return 1.0

    def discrete_entropy_chao_shen_global(self, data):
        self.chao_shen_global_calls += 1
        return _chao_shen_entropy_nats(self._group_rows(data))

    def discrete_entropy_bayes_global(self, data, alpha_kind, alpha_value, k_override):
        self.bayes_entropy_calls += 1
        self.bayes_entropy_args = (alpha_kind, alpha_value, k_override)
        return 1.25

    def discrete_entropy_ansb_global(self, data, k_override):
        """Returns (global_nats, (n, k, f1, f2)); safe (NaN) for no coincidences."""
        self.ansb_global_calls += 1
        values = self._group_rows(data)
        stats = _space_stats(values)
        n, n_unique = stats[0], stats[1]
        k_effective = k_override if k_override is not None else n_unique
        return _ansb_entropy_nats(n, k_effective), stats

    def discrete_entropy_chao_wang_jost_global(self, data):
        """Returns (global_nats, (n, k, f1, f2))."""
        self.cwj_global_calls += 1
        values = self._group_rows(data)
        value, _, _ = _cwj_entropy_nats(values)
        return value, _space_stats(values)

    # --- Descriptor cross-entropy API ---
    def discrete_cross_entropy_mle_global(self, p_data, q_data):
        self.cross_global_calls += 1
        return _cross_entropy_nats(
            self._group_rows(p_data),
            self._group_rows(q_data),
        )

    def discrete_cross_entropy_miller_madow_global(self, p_data, q_data):
        self.cross_mm_global_calls += 1
        p_values = self._group_rows(p_data)
        q_values = self._group_rows(q_data)
        value, common_support = _cross_entropy_nats(p_values, q_values)
        if not common_support:
            return 0.0, False
        correction = (
            ((len(_counts(p_values)) + len(_counts(q_values))) / 2.0) - 1.0
        ) / (len(p_values) + len(q_values))
        return value + correction, True

    def discrete_cross_entropy_bayes_global(
        self,
        p_data,
        q_data,
        alpha_kind,
        alpha_value,
        k_override,
    ):
        self.cross_bayes_global_calls += 1
        self.bayes_cross_args = (alpha_kind, alpha_value, k_override)
        return 0.75, True

    # --- Descriptor JSD API ---
    def _jsd_distribution_counts(self, group):
        descriptors = self._group_descriptors(group)
        rows = self._group_rows(group)
        standalone = (
            len(descriptors) == 1 and descriptors[0][2] == 1 and descriptors[0][5] == 0
        )
        if standalone:
            return rows
        if rows and not isinstance(rows[0], tuple):
            rows = [(value,) for value in rows]
        ordered = sorted(set(rows))
        mapping = {row: index for index, row in enumerate(ordered)}
        return [mapping[row] for row in rows]

    def _jsd_shared_counts(self, groups):
        shared = {}
        distributions = []
        for group in groups:
            counts = {}
            for label in self._jsd_distribution_counts(group):
                canonical = int(label)
                if canonical not in shared:
                    shared[canonical] = len(shared)
                code = shared[canonical]
                counts[code] = counts.get(code, 0) + 1
            distributions.append(counts)
        return distributions

    def _jsd_pmfs(
        self, groups, approach, *, alpha_kind=None, alpha_value=0.0, k_override=None
    ):
        pmfs = []
        for counts in self._jsd_shared_counts(groups):
            n = sum(counts.values())
            if approach == "mle":
                probs = {label: count / n for label, count in counts.items()}
            elif approach == "shrink":
                probs = _shrink_probs_from_counts(counts, n)
            elif approach == "bayes":
                k_observed = len(counts)
                k = k_override if k_override is not None else k_observed
                alpha = _bayes_alpha(alpha_kind, alpha_value, k, n)
                weight = n + k * alpha
                probs = {
                    label: (count + alpha) / weight for label, count in counts.items()
                }
            else:
                raise ValueError(f"Unknown fake JSD approach: {approach!r}")
            pmfs.append(probs)
        return pmfs

    def discrete_jsd_mle_global(self, groups):
        self.jsd_calls += 1
        self.jsd_global_calls += 1
        self.jsd_mle_global_calls += 1
        return _jsd_from_pmfs(self._jsd_pmfs(groups, "mle"))

    def discrete_jsd_bayes_global(self, groups, alpha_kind, alpha_value, k_override):
        self.jsd_calls += 1
        self.jsd_bayes_global_calls += 1
        self.jsd_bayes_args = (alpha_kind, alpha_value, k_override)
        pmfs = self._jsd_pmfs(
            groups,
            "bayes",
            alpha_kind=alpha_kind,
            alpha_value=alpha_value,
            k_override=k_override,
        )
        return _jsd_from_pmfs(pmfs)

    def discrete_jsd_shrink_global(self, groups):
        self.jsd_calls += 1
        self.jsd_shrink_global_calls += 1
        return _jsd_from_pmfs(self._jsd_pmfs(groups, "shrink"))

    # --- Descriptor MI/CMI API ---
    def _write_mi_local(self, series, local_address, scale, approach):
        local = _mi_generic_local_nats(series, approach)
        return self._write_scaled_local(local_address, local, scale)

    def _write_cmi_local(self, series, cond, local_address, scale, approach):
        local = _cmi_generic_local_nats(series, cond, approach)
        return self._write_scaled_local(local_address, local, scale)

    def mi_discrete_mle_global(self, series_args):
        self.mi_global_calls += 1
        return _mi_nats(self._series_values(series_args))

    def mi_discrete_mle_local(self, series_args, local_address, scale):
        self.mi_local_calls += 1
        series = self._series_values(series_args)
        return self._write_scaled_local(local_address, _mi_local_nats(series), scale)

    def mi_discrete_miller_madow_global(self, series_args):
        series = self._series_values(series_args)
        return _mi_generic_global_nats(series, "miller_madow")

    def mi_discrete_miller_madow_local(self, series_args, local_address, scale):
        series = self._series_values(series_args)
        return self._write_mi_local(series, local_address, scale, "miller_madow")

    def mi_discrete_shrink_global(self, series_args):
        series = self._series_values(series_args)
        local = _mi_generic_local_nats(series, "shrink")
        return sum(local) / len(local)

    def mi_discrete_shrink_local(self, series_args, local_address, scale):
        series = self._series_values(series_args)
        return self._write_mi_local(series, local_address, scale, "shrink")

    def mi_discrete_grassberger_global(self, series_args):
        series = self._series_values(series_args)
        return _mi_generic_global_nats(series, "grassberger")

    def mi_discrete_grassberger_local(self, series_args, local_address, scale):
        series = self._series_values(series_args)
        return self._write_mi_local(series, local_address, scale, "grassberger")

    def mi_discrete_zhang_global(self, series_args):
        series = self._series_values(series_args)
        return _mi_generic_global_nats(series, "zhang")

    def mi_discrete_zhang_local(self, series_args, local_address, scale):
        series = self._series_values(series_args)
        return self._write_mi_local(series, local_address, scale, "zhang")

    def mi_discrete_bonachela_global(self, series_args):
        self.mi_global_calls += 1
        return 1.0

    def mi_discrete_chao_shen_global(self, series_args):
        series = self._series_values(series_args)
        return _mi_generic_global_nats(series, "chao_shen")

    def mi_discrete_ansb_global(self, series_args):
        self.mi_ansb_calls += 1
        series = self._series_values(series_args)
        return 0.75, _space_unique_counts(series)

    def mi_discrete_chao_wang_jost_global(self, series_args):
        self.mi_cwj_calls += 1
        series = self._series_values(series_args)
        return 1.5, _space_singleton_stats(series)

    def mi_discrete_bayes_global(
        self, series_args, alpha_kind, alpha_value, k_override
    ):
        self.mi_bayes_calls += 1
        self.mi_bayes_args = (alpha_kind, alpha_value, k_override)
        return 2.25

    def cmi_discrete_mle_global(self, series_args, cond_args):
        self.cmi_global_calls += 1
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return _cmi_nats(series, cond)

    def cmi_discrete_mle_local(self, series_args, cond_args, local_address, scale):
        self.cmi_local_calls += 1
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return self._write_scaled_local(
            local_address, _cmi_local_nats(series, cond), scale
        )

    def cmi_discrete_miller_madow_global(self, series_args, cond_args):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return _cmi_generic_global_nats(series, cond, "miller_madow")

    def cmi_discrete_miller_madow_local(
        self, series_args, cond_args, local_address, scale
    ):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return self._write_cmi_local(series, cond, local_address, scale, "miller_madow")

    def cmi_discrete_shrink_global(self, series_args, cond_args):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        local = _cmi_generic_local_nats(series, cond, "shrink")
        return sum(local) / len(local)

    def cmi_discrete_shrink_local(self, series_args, cond_args, local_address, scale):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return self._write_cmi_local(series, cond, local_address, scale, "shrink")

    def cmi_discrete_grassberger_global(self, series_args, cond_args):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return _cmi_generic_global_nats(series, cond, "grassberger")

    def cmi_discrete_grassberger_local(
        self, series_args, cond_args, local_address, scale
    ):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return self._write_cmi_local(series, cond, local_address, scale, "grassberger")

    def cmi_discrete_zhang_global(self, series_args, cond_args):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return _cmi_generic_global_nats(series, cond, "zhang")

    def cmi_discrete_zhang_local(self, series_args, cond_args, local_address, scale):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return self._write_cmi_local(series, cond, local_address, scale, "zhang")

    def cmi_discrete_bonachela_global(self, series_args, cond_args):
        return 1.0

    def cmi_discrete_chao_shen_global(self, series_args, cond_args):
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return _cmi_generic_global_nats(series, cond, "chao_shen")

    def cmi_discrete_ansb_global(self, series_args, cond_args):
        self.cmi_ansb_calls += 1
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return 0.5, _space_unique_counts(series, cond)

    def cmi_discrete_chao_wang_jost_global(self, series_args, cond_args):
        self.cmi_cwj_calls += 1
        series = self._series_values(series_args)
        cond = self._group_rows(cond_args)
        return 1.75, _space_singleton_stats(series, cond)

    def cmi_discrete_bayes_global(
        self, series_args, cond_args, alpha_kind, alpha_value, k_override
    ):
        self.cmi_bayes_calls += 1
        self.cmi_bayes_args = (alpha_kind, alpha_value, k_override)
        return 2.5

    # --- KL continuous descriptor API ---
    def _kl_matrix(self, group):
        import numpy as np

        return np.asarray(self._kernel_matrix(group), dtype=float)

    @staticmethod
    def _kl_noise(matrix, noise_level, rng=None):
        import numpy as np

        if noise_level and noise_level != 0:
            return matrix + rng.normal(0.0, noise_level, matrix.shape)
        return matrix

    @staticmethod
    def _kl_entropy_local_nats(matrix, k, ksg_id, minkowski_p):
        import numpy as np
        from scipy.spatial import KDTree

        from infomeasure.estimators.utils.unit_ball_volume import unit_ball_volume

        n_samples, dimension = matrix.shape
        distances, _ = KDTree(matrix).query(matrix, k + 1, p=minkowski_p)
        distances = distances[:, -1]
        c_d = unit_ball_volume(dimension, r=0.5, p=minkowski_p)
        psi_k = digamma(k)
        if ksg_id == 2:
            psi_k -= 1.0 / k
        with np.errstate(divide="ignore", invalid="ignore"):
            local = (
                -psi_k
                + digamma(n_samples)
                + math.log(c_d)
                + dimension * np.log(2.0 * distances)
            )
        local[np.isnan(local)] = 0.0
        return local

    @staticmethod
    def _kl_cross_nats(matrix_p, matrix_q, k, ksg_id, minkowski_p):
        import numpy as np
        from scipy.spatial import KDTree

        from infomeasure.estimators.utils.unit_ball_volume import unit_ball_volume

        n_p, dimension = matrix_p.shape
        n_q = matrix_q.shape[0]
        if n_p == 0 or n_q == 0:
            return float("nan")
        distances, _ = KDTree(matrix_q).query(matrix_p, k, p=minkowski_p)
        if distances.ndim > 1:
            distances = distances[:, -1]
        c_d = unit_ball_volume(dimension, r=0.5, p=minkowski_p)
        psi_k = digamma(k)
        if ksg_id == 2:
            psi_k -= 1.0 / k
        hx = (
            -psi_k
            + digamma(n_q)
            + math.log(c_d)
            + dimension * np.sum(np.log(2.0 * distances[distances > 0])) / n_p
        )
        return float(hx)

    def kl_entropy_global(
        self,
        data,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        import numpy as np

        self.kl_global_calls += 1
        self.kl_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        matrix = self._kl_matrix(data)
        if noise_level:
            rng = np.random.default_rng(noise_seed)
            matrix = self._kl_noise(matrix, noise_level, rng)
        local = self._kl_entropy_local_nats(matrix, k, ksg_id, minkowski_p)
        return float(sum(local) / len(local)) if len(local) else float("nan")

    def kl_entropy_local(
        self,
        data,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        import numpy as np

        self.kl_local_calls += 1
        self.kl_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        matrix = self._kl_matrix(data)
        if noise_level:
            rng = np.random.default_rng(noise_seed)
            matrix = self._kl_noise(matrix, noise_level, rng)
        local = self._kl_entropy_local_nats(matrix, k, ksg_id, minkowski_p)
        return self._write_scaled_local(local_address, list(local), scale)

    def kl_cross_entropy_global(
        self,
        p_data,
        q_data,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        import numpy as np

        self.kl_cross_global_calls += 1
        self.kl_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        p_matrix = self._kl_matrix(p_data)
        q_matrix = self._kl_matrix(q_data)
        if noise_level:
            rng = np.random.default_rng(noise_seed)
            p_matrix = self._kl_noise(p_matrix, noise_level, rng)
            q_matrix = self._kl_noise(q_matrix, noise_level, rng)
        return self._kl_cross_nats(p_matrix, q_matrix, k, ksg_id, minkowski_p)

    # --- Rényi / Tsallis continuous descriptor API ---
    @staticmethod
    def _expfam_log_function(base):
        import numpy as np

        if base == math.e:
            return np.log
        ln_base = math.log(base)
        return lambda value: np.log(value) / ln_base

    @staticmethod
    def _expfam_components(matrix, k, at, minkowski_p):
        from scipy.spatial import KDTree

        from infomeasure.estimators.utils.unit_ball_volume import unit_ball_volume

        n_samples, dimension = matrix.shape
        query_k = k if at is not None else k + 1
        rho = KDTree(matrix).query(
            matrix if at is None else at, k=query_k, p=minkowski_p
        )[0]
        if rho.ndim == 1:
            rho = rho[:, None]
        rho_k = rho[:, query_k - 1]
        volume = unit_ball_volume(dimension, r=1, p=minkowski_p)
        return volume, rho_k, n_samples, dimension

    @staticmethod
    def _expfam_iq(k, q, volume, rho_k, count, dimension):
        import numpy as np
        from scipy.special import gamma

        if q == k + 1:
            return 0.0
        correction = (gamma(k) / gamma(k + 1 - q)) ** (1 / (1 - q))
        positive = rho_k[rho_k > 0]
        return (
            (count * correction * volume) ** (1 - q)
            * np.sum((positive**dimension) ** (1 - q))
            / len(rho_k)
        )

    @staticmethod
    def _expfam_i1(k, volume, rho_k, count, dimension, log_function):
        import numpy as np

        zeta = count * np.exp(-digamma(k)) * volume * rho_k**dimension
        positive = zeta[zeta > 0]
        return np.sum(log_function(positive)) / len(zeta)

    def _expfam_self_components(self, data, k, minkowski_p):
        return self._expfam_components(self._kl_matrix(data), k, None, minkowski_p)

    def _expfam_cross_components(self, p_data, q_data, k, minkowski_p):
        return self._expfam_components(
            self._kl_matrix(q_data),
            k,
            self._kl_matrix(p_data),
            minkowski_p,
        )

    def _renyi_value(self, components, k, alpha, base, *, self_query):
        volume, rho_k, n_samples, dimension = components
        count = n_samples - 1 if self_query else n_samples
        log_base = self._expfam_log_function(base)
        if alpha != 1:
            i_q = self._expfam_iq(k, alpha, volume, rho_k, count, dimension)
            if i_q == 0:
                return 0.0
            return float(log_base(i_q) / (1 - alpha))
        return float(self._expfam_i1(k, volume, rho_k, count, dimension, log_base))

    def _tsallis_value(self, components, k, q, base, *, self_query):
        volume, rho_k, n_samples, dimension = components
        count = n_samples - 1 if self_query else n_samples
        if q != 1:
            i_q = self._expfam_iq(k, q, volume, rho_k, count, dimension)
            if i_q == 0:
                return 0.0
            return float((1 - i_q) / (q - 1))
        log_base = self._expfam_log_function(base)
        return float(self._expfam_i1(k, volume, rho_k, count, dimension, log_base))

    def renyi_entropy_global(
        self,
        data,
        k,
        alpha,
        base,
        minkowski_p,
        workers=None,
        force_cpu=False,
    ):
        self.renyi_global_calls += 1
        self.renyi_args = (k, alpha, base, minkowski_p, workers, force_cpu)
        components = self._expfam_self_components(data, k, minkowski_p)
        return self._renyi_value(components, k, alpha, base, self_query=True)

    def renyi_cross_entropy_global(
        self,
        p_data,
        q_data,
        k,
        alpha,
        base,
        minkowski_p,
        workers=None,
        force_cpu=False,
    ):
        self.renyi_cross_global_calls += 1
        self.renyi_args = (k, alpha, base, minkowski_p, workers, force_cpu)
        components = self._expfam_cross_components(p_data, q_data, k, minkowski_p)
        return self._renyi_value(components, k, alpha, base, self_query=False)

    def tsallis_entropy_global(
        self,
        data,
        k,
        q,
        base,
        minkowski_p,
        workers=None,
        force_cpu=False,
    ):
        self.tsallis_global_calls += 1
        self.tsallis_args = (k, q, base, minkowski_p, workers, force_cpu)
        components = self._expfam_self_components(data, k, minkowski_p)
        return self._tsallis_value(components, k, q, base, self_query=True)

    def tsallis_cross_entropy_global(
        self,
        p_data,
        q_data,
        k,
        q,
        base,
        minkowski_p,
        workers=None,
        force_cpu=False,
    ):
        self.tsallis_cross_global_calls += 1
        self.tsallis_args = (k, q, base, minkowski_p, workers, force_cpu)
        components = self._expfam_cross_components(p_data, q_data, k, minkowski_p)
        return self._tsallis_value(components, k, q, base, self_query=False)

    def _expfam_entropy_value(self, family, matrix, k, parameter, base, minkowski_p):
        components = self._expfam_components(matrix, k, None, minkowski_p)
        value = self._renyi_value if family == "renyi" else self._tsallis_value
        return value(components, k, parameter, base, self_query=True)

    def _expfam_mi_value(
        self,
        family,
        variable_groups,
        k,
        parameter,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
    ):
        import numpy as np

        matrices = [self._kl_matrix(group) for group in variable_groups]
        matrices = self._ksg_mi_noise(matrices, noise_level, noise_seed)
        marginal = sum(
            self._expfam_entropy_value(family, matrix, k, parameter, base, minkowski_p)
            for matrix in matrices
        )
        joint = self._expfam_entropy_value(
            family,
            np.column_stack(matrices),
            k,
            parameter,
            base,
            minkowski_p,
        )
        return float(marginal - joint)

    def _expfam_cmi_value(
        self,
        family,
        data_groups,
        cond_group,
        k,
        parameter,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
    ):
        import numpy as np

        matrices = [self._kl_matrix(group) for group in data_groups]
        cond_matrix = self._kl_matrix(cond_group)
        matrices, cond_matrix = self._ksg_cmi_noise(
            matrices, cond_matrix, noise_level, noise_seed
        )
        marginal = sum(
            self._expfam_entropy_value(
                family,
                np.column_stack((matrix, cond_matrix)),
                k,
                parameter,
                base,
                minkowski_p,
            )
            for matrix in matrices
        )
        joint = self._expfam_entropy_value(
            family,
            np.column_stack((*matrices, cond_matrix)),
            k,
            parameter,
            base,
            minkowski_p,
        )
        cond_entropy = self._expfam_entropy_value(
            family, cond_matrix, k, parameter, base, minkowski_p
        )
        return float(marginal - joint - cond_entropy)

    def renyi_mi_global(
        self,
        variables,
        k,
        alpha,
        base,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.renyi_mi_global_calls += 1
        self.renyi_mi_args = (
            k,
            alpha,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_mi_value(
            "renyi",
            variables,
            k,
            alpha,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
        )

    def renyi_cmi_global(
        self,
        data,
        cond,
        k,
        alpha,
        base,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.renyi_cmi_global_calls += 1
        self.renyi_cmi_args = (
            k,
            alpha,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_cmi_value(
            "renyi",
            data,
            cond,
            k,
            alpha,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
        )

    def tsallis_mi_global(
        self,
        variables,
        k,
        q,
        base,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.tsallis_mi_global_calls += 1
        self.tsallis_mi_args = (
            k,
            q,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_mi_value(
            "tsallis",
            variables,
            k,
            q,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
        )

    def tsallis_cmi_global(
        self,
        data,
        cond,
        k,
        q,
        base,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.tsallis_cmi_global_calls += 1
        self.tsallis_cmi_args = (
            k,
            q,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_cmi_value(
            "tsallis",
            data,
            cond,
            k,
            q,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
        )

    def _expfam_transfer_spaces(
        self,
        source,
        dest,
        cond,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    ):
        import numpy as np

        n = source.shape[0]
        max_hist = max(
            src_hist_len,
            dest_hist_len,
            cond_hist_len if cond is not None else 1,
        )
        max_delay = max_hist * step_size
        base = np.arange(max_delay, n, step_size)

        def history(matrix, hist_len):
            offsets = np.arange(step_size, (hist_len + 1) * step_size, step_size)[::-1]
            return matrix[base[:, None] - offsets].reshape(len(base), -1)

        src_history = history(source, src_hist_len)
        dest_history = history(dest, dest_hist_len)
        dest_future = dest[base].reshape(len(base), -1)
        if cond is None:
            joint = np.concatenate((src_history, dest_history, dest_future), axis=1)
            dest_past = dest_history
            marginal_1 = np.concatenate((src_history, dest_history), axis=1)
            marginal_2 = np.concatenate((dest_history, dest_future), axis=1)
        else:
            cond_history = history(cond, cond_hist_len)
            joint = np.concatenate(
                (src_history, dest_history, dest_future, cond_history), axis=1
            )
            dest_past = np.concatenate((dest_history, cond_history), axis=1)
            marginal_1 = np.concatenate(
                (src_history, dest_history, cond_history), axis=1
            )
            marginal_2 = np.concatenate(
                (dest_history, dest_future, cond_history), axis=1
            )
        return marginal_2, marginal_1, joint, dest_past

    def _expfam_transfer_value(
        self,
        family,
        source_args,
        dest_args,
        cond_args,
        k,
        parameter,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    ):
        matrices = [self._kl_matrix(source_args), self._kl_matrix(dest_args)]
        if cond_args is not None:
            matrices.append(self._kl_matrix(cond_args))
        matrices = self._ksg_transfer_noise(matrices, noise_level, noise_seed)
        if cond_args is None:
            source, dest = matrices
            cond = None
        else:
            source, dest, cond = matrices
        spaces = self._expfam_transfer_spaces(
            source,
            dest,
            cond,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        )
        entropies = [
            self._expfam_entropy_value(family, space, k, parameter, base, minkowski_p)
            for space in spaces
        ]
        return float(entropies[0] + entropies[1] - entropies[2] - entropies[3])

    def renyi_te_global(
        self,
        source,
        destination,
        k,
        alpha,
        base,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        step_size,
        noise_level,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.renyi_te_global_calls += 1
        self.renyi_te_args = (
            k,
            alpha,
            base,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            step_size,
            noise_level,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_transfer_value(
            "renyi",
            source,
            destination,
            None,
            k,
            alpha,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            1,
            step_size,
        )

    def renyi_cte_global(
        self,
        source,
        destination,
        condition,
        k,
        alpha,
        base,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        noise_level,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.renyi_cte_global_calls += 1
        self.renyi_cte_args = (
            k,
            alpha,
            base,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            noise_level,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_transfer_value(
            "renyi",
            source,
            destination,
            condition,
            k,
            alpha,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        )

    def tsallis_te_global(
        self,
        source,
        destination,
        k,
        q,
        base,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        step_size,
        noise_level,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.tsallis_te_global_calls += 1
        self.tsallis_te_args = (
            k,
            q,
            base,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            step_size,
            noise_level,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_transfer_value(
            "tsallis",
            source,
            destination,
            None,
            k,
            q,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            1,
            step_size,
        )

    def tsallis_cte_global(
        self,
        source,
        destination,
        condition,
        k,
        q,
        base,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        noise_level,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.tsallis_cte_global_calls += 1
        self.tsallis_cte_args = (
            k,
            q,
            base,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            noise_level,
            noise_seed,
            workers,
            force_cpu,
        )
        return self._expfam_transfer_value(
            "tsallis",
            source,
            destination,
            condition,
            k,
            q,
            base,
            noise_level,
            minkowski_p,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        )

    # --- KSG continuous descriptor API ---
    @staticmethod
    def _ksg_mi_local_nats(matrices, k, ksg_id, minkowski_p):
        import numpy as np
        from scipy.spatial import KDTree

        joint = np.column_stack(matrices)
        distances, _ = KDTree(joint).query(joint, k=k + 1, p=minkowski_p)
        kth = distances[:, -1]
        trees = [KDTree(matrix) for matrix in matrices]
        n_samples = matrices[0].shape[0]
        variables = len(matrices)
        if ksg_id == 1:
            counts = [
                tree.query_ball_point(
                    matrix,
                    r=np.nextafter(kth, -np.inf),
                    p=minkowski_p,
                    return_length=True,
                )
                - (kth > 0).astype(int)
                for tree, matrix in zip(trees, matrices)
            ]
            local = np.array(
                [
                    digamma(k)
                    - sum(digamma(count + 1) for count in values)
                    + (variables - 1) * digamma(n_samples)
                    for values in zip(*counts)
                ]
            )
        else:
            counts = [
                tree.query_ball_point(
                    matrix,
                    r=kth,
                    p=minkowski_p,
                    return_length=True,
                )
                for tree, matrix in zip(trees, matrices)
            ]
            local = np.array(
                [
                    digamma(k)
                    - 1.0 / k
                    - sum(digamma(count) for count in values)
                    + (variables - 1) * digamma(n_samples)
                    for values in zip(*counts)
                ]
            )
        return local

    @staticmethod
    def _ksg_cmi_local_nats(matrices, cond, k, ksg_id, minkowski_p):
        import numpy as np
        from scipy.spatial import KDTree

        joint = np.column_stack((*matrices, cond))
        distances, _ = KDTree(joint).query(joint, k=k + 1, p=minkowski_p)
        kth = distances[:, -1]
        trees_xz = [KDTree(np.column_stack((matrix, cond))) for matrix in matrices]
        tree_z = KDTree(cond)
        if ksg_id == 1:
            radius = np.nextafter(kth, -np.inf)
            self_terms = [tree_z] + trees_xz
            queries = [cond] + [np.column_stack((matrix, cond)) for matrix in matrices]
            counts = [
                tree.query_ball_point(
                    query,
                    r=radius,
                    p=minkowski_p,
                    return_length=True,
                )
                - (kth > 0).astype(int)
                for tree, query in zip(self_terms, queries)
            ]
            count_z, *count_data = counts
            local = digamma(k) + np.array(
                [
                    digamma(cz + 1) - sum(digamma(count + 1) for count in values)
                    for cz, *values in zip(count_z, *count_data)
                ]
            )
        else:
            self_terms = [tree_z] + trees_xz
            queries = [cond] + [np.column_stack((matrix, cond)) for matrix in matrices]
            counts = [
                tree.query_ball_point(
                    query,
                    r=kth,
                    p=minkowski_p,
                    return_length=True,
                )
                for tree, query in zip(self_terms, queries)
            ]
            count_z, *count_data = counts
            local = (
                digamma(k)
                - 1.0 / k
                + np.array(
                    [
                        digamma(cz) - sum(digamma(count) for count in values)
                        for cz, *values in zip(count_z, *count_data)
                    ]
                )
            )
        return local

    @staticmethod
    def _ksg_mi_noise(matrices, noise_level, noise_seed):
        import numpy as np

        if not noise_level:
            return matrices
        rng = np.random.default_rng(noise_seed)
        noisy = []
        for matrix in matrices:
            values = matrix.astype(float).copy()
            for row in range(values.shape[0]):
                values[row] += rng.normal(0.0, noise_level, values[row].shape)
            noisy.append(values)
        return noisy

    @staticmethod
    def _ksg_cmi_noise(matrices, cond, noise_level, noise_seed):
        import numpy as np

        if not noise_level:
            return matrices, cond
        rng = np.random.default_rng(noise_seed)
        noisy = [
            matrix.astype(float).copy() + rng.normal(0.0, noise_level, matrix.shape)
            for matrix in matrices
        ]
        noisy_cond = cond.astype(float).copy() + rng.normal(
            0.0, noise_level, cond.shape
        )
        return noisy, noisy_cond

    def ksg_mi_global(
        self,
        variables,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_mi_global_calls += 1
        self.ksg_mi_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        matrices = [self._kl_matrix(group) for group in variables]
        matrices = self._ksg_mi_noise(matrices, noise_level, noise_seed)
        local = self._ksg_mi_local_nats(matrices, k, ksg_id, minkowski_p)
        return float(sum(local) / len(local)) if len(local) else float("nan")

    def ksg_mi_local(
        self,
        variables,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_mi_local_calls += 1
        self.ksg_mi_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        matrices = [self._kl_matrix(group) for group in variables]
        matrices = self._ksg_mi_noise(matrices, noise_level, noise_seed)
        local = self._ksg_mi_local_nats(matrices, k, ksg_id, minkowski_p)
        return self._write_scaled_local(local_address, list(local), scale)

    def ksg_cmi_global(
        self,
        data,
        cond,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_cmi_global_calls += 1
        self.ksg_cmi_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        matrices = [self._kl_matrix(group) for group in data]
        cond_matrix = self._kl_matrix(cond)
        matrices, cond_matrix = self._ksg_cmi_noise(
            matrices, cond_matrix, noise_level, noise_seed
        )
        local = self._ksg_cmi_local_nats(matrices, cond_matrix, k, ksg_id, minkowski_p)
        return float(sum(local) / len(local)) if len(local) else float("nan")

    def ksg_cmi_local(
        self,
        data,
        cond,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_cmi_local_calls += 1
        self.ksg_cmi_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            noise_seed,
            workers,
            force_cpu,
        )
        matrices = [self._kl_matrix(group) for group in data]
        cond_matrix = self._kl_matrix(cond)
        matrices, cond_matrix = self._ksg_cmi_noise(
            matrices, cond_matrix, noise_level, noise_seed
        )
        local = self._ksg_cmi_local_nats(matrices, cond_matrix, k, ksg_id, minkowski_p)
        return self._write_scaled_local(local_address, list(local), scale)

    @staticmethod
    def _ksg_transfer_noise(matrices, noise_level, noise_seed):
        import numpy as np

        if not noise_level:
            return matrices
        rng = np.random.default_rng(noise_seed)
        return [
            matrix.astype(float).copy() + rng.normal(0.0, noise_level, matrix.shape)
            for matrix in matrices
        ]

    @staticmethod
    def _ksg_transfer_spaces(
        source,
        dest,
        cond,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    ):
        import numpy as np

        n = source.shape[0]
        max_hist = max(
            src_hist_len,
            dest_hist_len,
            cond_hist_len if cond is not None else 1,
        )
        max_delay = max_hist * step_size
        base = np.arange(max_delay, n, step_size)
        src_offsets = np.arange(step_size, (src_hist_len + 1) * step_size, step_size)[
            ::-1
        ]
        dest_offsets = np.arange(step_size, (dest_hist_len + 1) * step_size, step_size)[
            ::-1
        ]
        src_history = source[base[:, None] - src_offsets].reshape(len(base), -1)
        dest_history = dest[base[:, None] - dest_offsets].reshape(len(base), -1)
        dest_future = dest[base].reshape(len(base), -1)
        if cond is None:
            condition = dest_history
        else:
            cond_offsets = np.arange(
                step_size, (cond_hist_len + 1) * step_size, step_size
            )[::-1]
            cond_history = cond[base[:, None] - cond_offsets].reshape(len(base), -1)
            condition = np.column_stack((dest_history, cond_history))
        return [src_history, dest_future], condition

    def _ksg_te_cte_local(
        self,
        source_args,
        dest_args,
        cond_args,
        k,
        ksg_id,
        minkowski_p,
        noise_level,
        noise_seed,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    ):
        source = self._kl_matrix(source_args)
        dest = self._kl_matrix(dest_args)
        if cond_args is None:
            matrices = self._ksg_transfer_noise([source, dest], noise_level, noise_seed)
            source, dest = matrices
            cond = None
        else:
            cond = self._kl_matrix(cond_args)
            matrices = self._ksg_transfer_noise(
                [source, dest, cond], noise_level, noise_seed
            )
            source, dest, cond = matrices
        variables, condition = self._ksg_transfer_spaces(
            source,
            dest,
            cond,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        )
        return self._ksg_cmi_local_nats(variables, condition, k, ksg_id, minkowski_p)

    def ksg_te_global(
        self,
        source_args,
        dest_args,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        step_size,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_te_global_calls += 1
        self.ksg_te_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            step_size,
            noise_seed,
            workers,
            force_cpu,
        )
        local = self._ksg_te_cte_local(
            source_args,
            dest_args,
            None,
            k,
            ksg_id,
            minkowski_p,
            noise_level,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            1,
            step_size,
        )
        return float(sum(local) / len(local)) if len(local) else float("nan")

    def ksg_te_local(
        self,
        source_args,
        dest_args,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        step_size,
        noise_seed,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_te_local_calls += 1
        self.ksg_te_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            step_size,
            noise_seed,
            workers,
            force_cpu,
        )
        local = self._ksg_te_cte_local(
            source_args,
            dest_args,
            None,
            k,
            ksg_id,
            minkowski_p,
            noise_level,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            1,
            step_size,
        )
        return self._write_scaled_local(local_address, list(local), scale)

    def ksg_cte_global(
        self,
        source_args,
        dest_args,
        cond_args,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        noise_seed=None,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_cte_global_calls += 1
        self.ksg_cte_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            noise_seed,
            workers,
            force_cpu,
        )
        local = self._ksg_te_cte_local(
            source_args,
            dest_args,
            cond_args,
            k,
            ksg_id,
            minkowski_p,
            noise_level,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        )
        return float(sum(local) / len(local)) if len(local) else float("nan")

    def ksg_cte_local(
        self,
        source_args,
        dest_args,
        cond_args,
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        noise_seed,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.ksg_cte_local_calls += 1
        self.ksg_cte_args = (
            k,
            ksg_id,
            noise_level,
            minkowski_p,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            noise_seed,
            workers,
            force_cpu,
        )
        local = self._ksg_te_cte_local(
            source_args,
            dest_args,
            cond_args,
            k,
            ksg_id,
            minkowski_p,
            noise_level,
            noise_seed,
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
        )
        return self._write_scaled_local(local_address, list(local), scale)

    # --- Ordinal continuous descriptor API ---
    def _ordinal_series(self, group):
        descriptors = self._group_descriptors(group)
        return [self._group_rows(descriptor) for descriptor in descriptors]

    def ordinal_entropy_global(
        self, data, order, step_size, stable, log_kind=0, log_base=0.0
    ):
        self.ordinal_global_calls += 1
        self.ordinal_args = (order, step_size, stable)
        descriptors = self._group_descriptors(data)
        simple = len(descriptors) == 1 and descriptors[0][5] == 0
        if simple:
            values = self._group_rows(descriptors[0])
            codes = _ordinal_codes(values, order, step_size, stable, simple=True)
        else:
            series = self._ordinal_series(data)
            codes = _ordinal_joint_codes(series, order, step_size, stable)
        return _ordinal_entropy(codes, log_kind, log_base)

    def ordinal_entropy_local(
        self,
        data,
        order,
        step_size,
        stable,
        local_address,
        scale,
        log_kind=0,
        log_base=0.0,
    ):
        self.ordinal_local_calls += 1
        self.ordinal_args = (order, step_size, stable)
        descriptors = self._group_descriptors(data)
        simple = len(descriptors) == 1 and descriptors[0][5] == 0
        if not simple:
            # Python joint local extraction fails on integer joint codes for
            # every order; mirror the real binding contract.
            raise TypeError("'numpy.int64' object is not iterable")
        if order == 1:
            raise TypeError("'int' object is not iterable")
        values = self._group_rows(descriptors[0])
        codes = _ordinal_codes(values, order, step_size, stable, simple=True)
        if log_kind == 0:
            return self._write_scaled_local(
                local_address, _ordinal_local_nats(codes), scale
            )
        local_values = _ordinal_local_values(codes, log_kind, log_base)
        self._write_local(local_address, len(local_values), local_values)
        return sum(local_values) / len(local_values) if local_values else float("nan")

    def ordinal_cross_entropy_global(
        self, p_data, q_data, order, step_size, stable, log_kind=0, log_base=0.0
    ):
        self.ordinal_cross_global_calls += 1
        self.ordinal_args = (order, step_size, stable)
        p_values = self._ordinal_series(p_data)[0]
        q_values = self._ordinal_series(q_data)[0]
        p_codes = _ordinal_codes(p_values, order, step_size, stable, simple=False)
        q_codes = _ordinal_codes(q_values, order, step_size, stable, simple=False)
        return _ordinal_cross(p_codes, q_codes, log_kind, log_base)

    def ordinal_jsd_global(self, groups, order, step_size, stable):
        self.jsd_ordinal_global_calls += 1
        self.ordinal_jsd_args = (order, step_size, stable)
        series = [self._group_rows(group) for group in groups]
        return _ordinal_jsd_nats(series, order, step_size, stable)

    # --- Kernel continuous descriptor API ---
    def _kernel_matrix(self, group):
        rows = self._group_rows(group)
        return [
            [float(value) for value in row] if isinstance(row, tuple) else [float(row)]
            for row in rows
        ]

    @staticmethod
    def _kernel_local_nats(matrix, bandwidth, kernel):
        import numpy as np
        from infomeasure.estimators.utils.kde import (
            kde_probability_density_function,
        )

        densities = np.asarray(
            kde_probability_density_function(
                np.asarray(matrix, dtype=float),
                bandwidth,
                kernel=kernel,
                workers=1,
            ),
            dtype=float,
        )
        return np.where(densities > 0.0, -np.log(densities), 0.0)

    def kernel_entropy_global(
        self, data, bandwidth, kernel, workers=None, force_cpu=False
    ):
        self.kernel_global_calls += 1
        self.kernel_args = (bandwidth, kernel, workers, force_cpu)
        rows = self._group_rows(data)
        self.kernel_call_rows.append(len(rows))
        local = self._kernel_local_nats(self._kernel_matrix(data), bandwidth, kernel)
        return float(sum(local) / len(local))

    def kernel_entropy_local(
        self,
        data,
        bandwidth,
        kernel,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_local_calls += 1
        self.kernel_args = (bandwidth, kernel, workers, force_cpu)
        local = self._kernel_local_nats(self._kernel_matrix(data), bandwidth, kernel)
        return self._write_scaled_local(local_address, list(local), scale)

    def kernel_cross_entropy_global(
        self, p_data, q_data, bandwidth, kernel, workers=None, force_cpu=False
    ):
        import numpy as np
        from infomeasure.estimators.utils.kde import (
            kde_probability_density_function,
        )

        self.kernel_cross_global_calls += 1
        self.kernel_args = (bandwidth, kernel, workers, force_cpu)
        p_matrix = self._kernel_matrix(p_data)
        q_matrix = self._kernel_matrix(q_data)
        densities = np.asarray(
            kde_probability_density_function(
                np.asarray(q_matrix, dtype=float),
                bandwidth,
                at=np.asarray(p_matrix, dtype=float),
                kernel=kernel,
                workers=1,
            ),
            dtype=float,
        )
        positive = densities[densities > 0.0]
        return float(-np.sum(np.log(positive)) / len(p_matrix))

    def _kernel_density(self, matrix, bandwidth, kernel):
        import numpy as np
        from infomeasure.estimators.utils.kde import (
            kde_probability_density_function,
        )

        return np.asarray(
            kde_probability_density_function(
                np.asarray(matrix, dtype=float),
                bandwidth,
                kernel=kernel,
                workers=1,
            ),
            dtype=float,
        )

    def _kernel_mi_local(self, matrices, bandwidth, kernel):
        import numpy as np

        blocks = [np.asarray(matrix, dtype=float) for matrix in matrices]
        joint = np.column_stack(blocks)
        joint_density = self._kernel_density(joint, bandwidth, kernel)
        product = np.ones(len(joint_density), dtype=float)
        for block in blocks:
            product = product * self._kernel_density(block, bandwidth, kernel)
        return np.log(joint_density / product)

    def _kernel_cmi_local(self, matrices, cond_matrix, bandwidth, kernel):
        import numpy as np

        blocks = [np.asarray(matrix, dtype=float) for matrix in matrices]
        cond = np.asarray(cond_matrix, dtype=float)
        joint = np.column_stack([*blocks, cond])
        p_all = self._kernel_density(joint, bandwidth, kernel)
        p_cond = self._kernel_density(cond, bandwidth, kernel)
        product = np.ones(len(p_all), dtype=float)
        for block in blocks:
            product = product * self._kernel_density(
                np.column_stack((block, cond)), bandwidth, kernel
            )
        return np.log((p_all * p_cond) / product)

    def kernel_mi_global(
        self, series_args, bandwidth, kernel, workers=None, force_cpu=False
    ):
        self.kernel_mi_global_calls += 1
        self.kernel_mi_args = (bandwidth, kernel, workers, force_cpu)
        matrices = [self._kernel_matrix(group) for group in series_args]
        local = self._kernel_mi_local(matrices, bandwidth, kernel)
        return float(sum(local) / len(local))

    def kernel_mi_local(
        self,
        series_args,
        bandwidth,
        kernel,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_mi_local_calls += 1
        self.kernel_mi_args = (bandwidth, kernel, workers, force_cpu)
        matrices = [self._kernel_matrix(group) for group in series_args]
        local = self._kernel_mi_local(matrices, bandwidth, kernel)
        return self._write_scaled_local(local_address, list(local), scale)

    def kernel_cmi_global(
        self,
        series_args,
        cond_args,
        bandwidth,
        kernel,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_cmi_global_calls += 1
        self.kernel_cmi_args = (bandwidth, kernel, workers, force_cpu)
        matrices = [self._kernel_matrix(group) for group in series_args]
        cond_matrix = self._kernel_matrix(cond_args)
        local = self._kernel_cmi_local(matrices, cond_matrix, bandwidth, kernel)
        return float(sum(local) / len(local))

    def kernel_cmi_local(
        self,
        series_args,
        cond_args,
        bandwidth,
        kernel,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_cmi_local_calls += 1
        self.kernel_cmi_args = (bandwidth, kernel, workers, force_cpu)
        matrices = [self._kernel_matrix(group) for group in series_args]
        cond_matrix = self._kernel_matrix(cond_args)
        local = self._kernel_cmi_local(matrices, cond_matrix, bandwidth, kernel)
        return self._write_scaled_local(local_address, list(local), scale)

    def _kernel_te_cte_local(
        self,
        source_matrix,
        dest_matrix,
        cond_matrix,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        bandwidth,
        kernel,
    ):
        import numpy as np
        from infomeasure.estimators.utils.te_slicing import (
            cte_observations,
            te_observations,
        )

        source = np.asarray(source_matrix, dtype=float)
        dest = np.asarray(dest_matrix, dtype=float)
        if cond_matrix is None:
            spaces = te_observations(
                source,
                dest,
                src_hist_len=src_hist_len,
                dest_hist_len=dest_hist_len,
                step_size=step_size,
            )
        else:
            cond = np.asarray(cond_matrix, dtype=float)
            spaces = cte_observations(
                source,
                dest,
                cond,
                src_hist_len=src_hist_len,
                dest_hist_len=dest_hist_len,
                cond_hist_len=cond_hist_len,
                step_size=step_size,
            )
        joint, past, marginal_1, marginal_2 = spaces
        p_joint = self._kernel_density(joint, bandwidth, kernel)
        p_past = self._kernel_density(past, bandwidth, kernel)
        p_marginal_1 = self._kernel_density(marginal_1, bandwidth, kernel)
        p_marginal_2 = self._kernel_density(marginal_2, bandwidth, kernel)
        with np.errstate(divide="ignore", invalid="ignore"):
            local = np.log((p_joint * p_past) / (p_marginal_1 * p_marginal_2))
        local[~np.isfinite(local)] = 0.0
        return local

    def kernel_te_global(
        self,
        source_args,
        dest_args,
        src_hist_len,
        dest_hist_len,
        step_size,
        bandwidth,
        kernel,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_te_global_calls += 1
        self.kernel_te_args = (bandwidth, kernel, workers, force_cpu)
        local = self._kernel_te_cte_local(
            self._kernel_matrix(source_args),
            self._kernel_matrix(dest_args),
            None,
            src_hist_len,
            dest_hist_len,
            1,
            step_size,
            bandwidth,
            kernel,
        )
        return float(sum(local) / len(local))

    def kernel_te_local(
        self,
        source_args,
        dest_args,
        src_hist_len,
        dest_hist_len,
        step_size,
        bandwidth,
        kernel,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_te_local_calls += 1
        self.kernel_te_args = (bandwidth, kernel, workers, force_cpu)
        local = self._kernel_te_cte_local(
            self._kernel_matrix(source_args),
            self._kernel_matrix(dest_args),
            None,
            src_hist_len,
            dest_hist_len,
            1,
            step_size,
            bandwidth,
            kernel,
        )
        return self._write_scaled_local(local_address, list(local), scale)

    def kernel_cte_global(
        self,
        source_args,
        dest_args,
        cond_args,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        bandwidth,
        kernel,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_cte_global_calls += 1
        self.kernel_cte_args = (bandwidth, kernel, workers, force_cpu)
        local = self._kernel_te_cte_local(
            self._kernel_matrix(source_args),
            self._kernel_matrix(dest_args),
            self._kernel_matrix(cond_args),
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            bandwidth,
            kernel,
        )
        return float(sum(local) / len(local))

    def kernel_cte_local(
        self,
        source_args,
        dest_args,
        cond_args,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
        bandwidth,
        kernel,
        local_address,
        scale,
        workers=None,
        force_cpu=False,
    ):
        self.kernel_cte_local_calls += 1
        self.kernel_cte_args = (bandwidth, kernel, workers, force_cpu)
        local = self._kernel_te_cte_local(
            self._kernel_matrix(source_args),
            self._kernel_matrix(dest_args),
            self._kernel_matrix(cond_args),
            src_hist_len,
            dest_hist_len,
            cond_hist_len,
            step_size,
            bandwidth,
            kernel,
        )
        return self._write_scaled_local(local_address, list(local), scale)
