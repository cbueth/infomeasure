// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native ordinal (permutation) entropy and cross-entropy operations.
//!
//! Python passes compact typed continuous descriptors (1D strided views and
//! joint tuples of 1D arrays). The binding reads integer/bool descriptors into
//! exact `i128` values and float descriptors into `f64`, so integer ordering
//! and ties are preserved beyond the exact `f64` integer range (2^53).
//! Symbolization mirrors Python's deterministic order-2/order-3 step-1 fast
//! paths and uses a deterministic stable sort for generic windows, feeding the
//! existing core discrete estimators and joint-space reduction. Optional
//! log-base modes reproduce Python's direct per-term log semantics for base
//! 2/10 and general bases instead of multiplying natural-log results by a
//! scale. Local scaling and the scaled global value are written in one pass by
//! the shared output helpers.

use std::cmp::Ordering;
use std::collections::HashMap;

use infomeasure::estimators::approaches::discrete::discrete_utils::reduce_joint_space_compact;
use infomeasure::estimators::approaches::discrete::mle::DiscreteEntropy;
use infomeasure::estimators::traits::{CrossEntropy, GlobalValue};
use ndarray::Array1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{buffer_error, output_error, parse_variable_group, write_scaled_locals};
use crate::continuous::{ContinuousSeries, read_continuous_group, read_continuous_single};
use crate::descriptor::BufferError;
use crate::output::write_scaled_local_slice;

pub(crate) const CAPABILITIES: &[&str] = &[
    "entropy.ordinal.global",
    "entropy.ordinal.local",
    "cross_entropy.ordinal.global",
];

const ORDER_LIMIT_MESSAGE: &str = "Native ordinal entropy supports embedding_dim at most 20.";
const TOO_LARGE_MESSAGE: &str = "The embedding_dim and step_size are too large for the given data.";
const NON_FINITE_MESSAGE: &str = "Native ordinal entropy does not support non-finite values (NaN or infinity); \
     use the Python backend instead.";
const SIMPLE_ORDER_ONE_LOCAL_ERROR: &str = "'int' object is not iterable";
const JOINT_LOCAL_ERROR: &str = "'numpy.int64' object is not iterable";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrdinalLog {
    Natural,
    Log2,
    Log10,
    General,
}

impl OrdinalLog {
    fn from_args(log_kind: i64, log_base: f64) -> PyResult<(Self, f64)> {
        match log_kind {
            0 => Ok((Self::Natural, 0.0)),
            1 => Ok((Self::Log2, 0.0)),
            2 => Ok((Self::Log10, 0.0)),
            3 => {
                if !log_base.is_finite() || log_base == 0.0 {
                    return Err(PyValueError::new_err(
                        "Native ordinal general logarithm requires a finite non-zero denominator.",
                    ));
                }
                Ok((Self::General, log_base))
            }
            other => Err(PyValueError::new_err(format!(
                "Unknown native ordinal logarithm mode {other}."
            ))),
        }
    }

    const fn is_natural(self) -> bool {
        matches!(self, Self::Natural)
    }

    fn log(self, value: f64, log_base: f64) -> f64 {
        match self {
            Self::Natural => value.ln(),
            Self::Log2 => value.log2(),
            Self::Log10 => value.log10(),
            Self::General => value.ln() / log_base,
        }
    }
}

struct OrdinalDistribution {
    counts: Vec<usize>,
    n: usize,
}

impl OrdinalDistribution {
    fn from_codes(codes: &Array1<i32>) -> PyResult<Self> {
        let mut max_code: i64 = -1;
        for &code in codes.iter() {
            if code < 0 {
                return Err(PyValueError::new_err(
                    "Native ordinal compact codes must be non-negative.",
                ));
            }
            max_code = max_code.max(i64::from(code));
        }
        let mut counts = vec![0usize; usize::try_from(max_code + 1).unwrap_or(0)];
        for &code in codes.iter() {
            counts[code as usize] += 1;
        }
        Ok(Self {
            counts,
            n: codes.len(),
        })
    }

    fn global_value(&self, log: OrdinalLog, log_base: f64) -> f64 {
        let n_f = self.n as f64;
        let mut entropy = 0.0_f64;
        for &count in &self.counts {
            if count != 0 {
                let probability = count as f64 / n_f;
                entropy -= probability * log.log(probability, log_base);
            }
        }
        entropy
    }

    fn local_values(&self, codes: &Array1<i32>, log: OrdinalLog, log_base: f64) -> Vec<f64> {
        let n_f = self.n as f64;
        codes
            .iter()
            .map(|&code| {
                let probability = self.counts[code as usize] as f64 / n_f;
                -log.log(probability, log_base)
            })
            .collect()
    }
}

fn validate_parameters(order: i64, step_size: i64) -> PyResult<(usize, usize)> {
    if order < 1 {
        return Err(PyValueError::new_err(
            "The embedding_dim must be a positive integer.",
        ));
    }
    if step_size < 1 {
        return Err(PyValueError::new_err(
            "The step_size must be a positive integer.",
        ));
    }
    let order = usize::try_from(order).map_err(|_| PyValueError::new_err(ORDER_LIMIT_MESSAGE))?;
    let step_size =
        usize::try_from(step_size).map_err(|_| PyValueError::new_err(TOO_LARGE_MESSAGE))?;
    if order > 20 {
        return Err(PyValueError::new_err(ORDER_LIMIT_MESSAGE));
    }
    Ok((order, step_size))
}

fn window_span(order: usize, step_size: usize) -> PyResult<usize> {
    (order - 1)
        .checked_mul(step_size)
        .ok_or_else(|| PyValueError::new_err(TOO_LARGE_MESSAGE))
}

fn local_length(n: usize, span: usize) -> PyResult<usize> {
    if n <= span {
        return Err(PyValueError::new_err(TOO_LARGE_MESSAGE));
    }
    Ok(n - span)
}

fn ensure_finite(series: &[ContinuousSeries]) -> PyResult<()> {
    if series.iter().any(|item| !item.is_finite()) {
        return Err(PyValueError::new_err(NON_FINITE_MESSAGE));
    }
    Ok(())
}

trait OrdinalScalar: Copy {
    fn cmp_ordinal(self, other: Self) -> Ordering;
    fn lt_bool(self, other: Self) -> bool;
}

impl OrdinalScalar for i128 {
    fn cmp_ordinal(self, other: Self) -> Ordering {
        self.cmp(&other)
    }

    fn lt_bool(self, other: Self) -> bool {
        self < other
    }
}

impl OrdinalScalar for f64 {
    fn cmp_ordinal(self, other: Self) -> Ordering {
        match self.partial_cmp(&other) {
            Some(order) => order,
            None => {
                if self.is_nan() {
                    if other.is_nan() {
                        Ordering::Equal
                    } else {
                        Ordering::Greater
                    }
                } else {
                    Ordering::Less
                }
            }
        }
    }

    fn lt_bool(self, other: Self) -> bool {
        self < other
    }
}

fn factorials(order: usize) -> Vec<u128> {
    let mut fact = vec![1u128; order];
    for index in 1..order {
        fact[index] = fact[index - 1] * (index as u128);
    }
    fact
}

fn lehmer_code(perm: &[usize], fact: &[u128]) -> u64 {
    let order = perm.len();
    let mut acc: u128 = 0;
    for index in 0..order {
        let mut greater: u128 = 0;
        for other in (index + 1)..order {
            if perm[index] > perm[other] {
                greater += 1;
            }
        }
        acc += greater * fact[order - 1 - index];
    }
    acc as u64
}

/// Deterministic generic ordinal symbolization with stable tie ordering.
///
/// Stable tie ordering matches Python's `stable=True` argsort and, for the
/// common window lengths where NumPy's default argsort uses insertion sort,
/// also matches Python's default symbolization. The `stable` flag is accepted
/// as a compatibility test option; tie-order differences for unstable sorting
/// of larger windows are explicitly not part of the Python contract.
fn symbolize_generic<T: OrdinalScalar>(values: &[T], order: usize, step_size: usize) -> Vec<u64> {
    let n = values.len();
    if order == 1 {
        return vec![0; n];
    }
    let span = (order - 1) * step_size;
    let windows = n.saturating_sub(span);
    let fact = factorials(order);
    let mut indices: Vec<usize> = (0..order).collect();
    let mut out = Vec::with_capacity(windows);
    for start in 0..windows {
        for (position, slot) in indices.iter_mut().enumerate() {
            *slot = position;
        }
        indices.sort_by(|&left, &right| {
            values[start + left * step_size].cmp_ordinal(values[start + right * step_size])
        });
        out.push(lehmer_code(&indices, &fact));
    }
    out
}

fn order2_fast_codes<T: OrdinalScalar>(values: &[T]) -> Vec<u64> {
    let mut codes = Vec::with_capacity(values.len().saturating_sub(1));
    for pair in values.windows(2) {
        // Python fast path: gt = x0 < x1; pattern (not gt, gt) -> 0 for
        // ascending and 1 for descending/equal (ties map to (1, 0)).
        codes.push(u64::from(!pair[0].lt_bool(pair[1])));
    }
    codes
}

fn order3_fast_codes<T: OrdinalScalar>(values: &[T]) -> Vec<u64> {
    if values.len() < 3 {
        return Vec::new();
    }
    let fact = [1u128, 1, 2];
    let mut out = Vec::with_capacity(values.len() - 2);
    for start in 0..(values.len() - 2) {
        let x0 = values[start];
        let x1 = values[start + 1];
        let x2 = values[start + 2];
        let gt1 = x0.lt_bool(x1);
        let gt2 = x1.lt_bool(x2);
        let gt3 = x0.lt_bool(x2);
        let perm: [usize; 3] = match (gt1, gt2, gt3) {
            (true, true, true) => [0, 1, 2],
            (true, false, true) => [0, 2, 1],
            (false, true, true) => [1, 0, 2],
            (true, false, false) => [1, 2, 0],
            (false, true, false) => [2, 0, 1],
            (false, false, false) => [2, 1, 0],
            _ => {
                let window = [x0, x1, x2];
                let mut indices = [0usize, 1, 2];
                indices.sort_by(|&left, &right| window[left].cmp_ordinal(window[right]));
                indices
            }
        };
        out.push(lehmer_code(&perm, &fact));
    }
    out
}

fn symbolize_raw(
    series: &ContinuousSeries,
    order: usize,
    step_size: usize,
    _stable: bool,
    simple_fast_paths: bool,
) -> Vec<u64> {
    match series {
        ContinuousSeries::Integers(values) => {
            if simple_fast_paths && order == 2 && step_size == 1 {
                order2_fast_codes(values)
            } else if simple_fast_paths && order == 3 && step_size == 1 {
                order3_fast_codes(values)
            } else {
                symbolize_generic(values, order, step_size)
            }
        }
        ContinuousSeries::Floats(values) => {
            if simple_fast_paths && order == 2 && step_size == 1 {
                order2_fast_codes(values)
            } else if simple_fast_paths && order == 3 && step_size == 1 {
                order3_fast_codes(values)
            } else {
                symbolize_generic(values, order, step_size)
            }
        }
    }
}

fn compact_codes(raw: &[u64]) -> PyResult<Array1<i32>> {
    let mut labels: HashMap<u64, i32> = HashMap::with_capacity(raw.len());
    let mut next: i64 = 0;
    let mut codes = Vec::with_capacity(raw.len());
    for &label in raw {
        if let Some(&code) = labels.get(&label) {
            codes.push(code);
        } else {
            if next > i64::from(i32::MAX) {
                return Err(buffer_error(BufferError::TooManyLabels));
            }
            let code = next as i32;
            next += 1;
            labels.insert(label, code);
            codes.push(code);
        }
    }
    Ok(Array1::from(codes))
}

fn simple_codes(
    series: &ContinuousSeries,
    order: usize,
    step_size: usize,
    span: usize,
    stable: bool,
) -> PyResult<Array1<i32>> {
    let local_len = local_length(series.len(), span)?;
    let raw = symbolize_raw(series, order, step_size, stable, true);
    debug_assert_eq!(raw.len(), local_len);
    compact_codes(&raw)
}

fn simple_global(
    series: ContinuousSeries,
    order: usize,
    step_size: usize,
    span: usize,
    stable: bool,
    log: OrdinalLog,
    log_base: f64,
) -> PyResult<f64> {
    ensure_finite(std::slice::from_ref(&series))?;
    if order == 1 {
        let _ = local_length(series.len(), span)?;
        return Ok(0.0);
    }
    let codes = simple_codes(&series, order, step_size, span, stable)?;
    if log.is_natural() {
        let estimator = DiscreteEntropy::new(codes);
        Ok(estimator.global_value())
    } else {
        let distribution = OrdinalDistribution::from_codes(&codes)?;
        Ok(distribution.global_value(log, log_base))
    }
}

#[allow(clippy::too_many_arguments)]
fn simple_local(
    series: ContinuousSeries,
    order: usize,
    step_size: usize,
    span: usize,
    stable: bool,
    local_ptr: usize,
    scale: f64,
    log: OrdinalLog,
    log_base: f64,
) -> PyResult<f64> {
    if order == 1 {
        return Err(PyTypeError::new_err(SIMPLE_ORDER_ONE_LOCAL_ERROR));
    }
    ensure_finite(std::slice::from_ref(&series))?;
    let local_len = local_length(series.len(), span)?;
    let codes = simple_codes(&series, order, step_size, span, stable)?;
    if log.is_natural() {
        let estimator = DiscreteEntropy::new(codes);
        let (_, global) =
            write_scaled_locals(&estimator, local_ptr, local_len, scale, Some(local_len))?;
        Ok(global)
    } else {
        let distribution = OrdinalDistribution::from_codes(&codes)?;
        let local_values = distribution.local_values(&codes, log, log_base);
        let (_, global) = unsafe {
            write_scaled_local_slice(&local_values, local_ptr, local_len, 1.0, Some(local_len))
        }
        .map_err(output_error)?;
        Ok(global)
    }
}

fn joint_codes(
    series: &[ContinuousSeries],
    order: usize,
    step_size: usize,
    stable: bool,
) -> PyResult<Array1<i32>> {
    let mut code_arrays = Vec::with_capacity(series.len());
    for item in series {
        let raw = symbolize_raw(item, order, step_size, stable, false);
        code_arrays.push(compact_codes(&raw)?);
    }
    Ok(reduce_joint_space_compact(&code_arrays))
}

fn joint_global(
    series: &[ContinuousSeries],
    order: usize,
    step_size: usize,
    span: usize,
    stable: bool,
    log: OrdinalLog,
    log_base: f64,
) -> PyResult<f64> {
    ensure_finite(series)?;
    let n = series.first().map_or(0, ContinuousSeries::len);
    let expected_len = local_length(n, span)?;
    let codes = joint_codes(series, order, step_size, stable)?;
    if codes.len() != expected_len {
        return Err(PyValueError::new_err(
            "The ordinal joint code length does not match the requested window length.",
        ));
    }
    if log.is_natural() {
        let estimator = DiscreteEntropy::new(codes);
        Ok(estimator.global_value())
    } else {
        let distribution = OrdinalDistribution::from_codes(&codes)?;
        Ok(distribution.global_value(log, log_base))
    }
}

fn encode_shared_label(
    label: u64,
    labels: &mut HashMap<u64, i32>,
    next: &mut i64,
) -> PyResult<i32> {
    if let Some(&code) = labels.get(&label) {
        return Ok(code);
    }
    if *next > i64::from(i32::MAX) {
        return Err(buffer_error(BufferError::TooManyLabels));
    }
    let code = *next as i32;
    *next += 1;
    labels.insert(label, code);
    Ok(code)
}

fn encode_shared_codes(p: &[u64], q: &[u64]) -> PyResult<(Array1<i32>, Array1<i32>, bool)> {
    let mut labels: HashMap<u64, i32> = HashMap::with_capacity(p.len().saturating_add(q.len()));
    let mut next: i64 = 0;
    let mut p_codes = Vec::with_capacity(p.len());
    for &label in p {
        p_codes.push(encode_shared_label(label, &mut labels, &mut next)?);
    }
    let p_code_count = next;
    let mut q_codes = Vec::with_capacity(q.len());
    let mut common_support = false;
    for &label in q {
        let code = encode_shared_label(label, &mut labels, &mut next)?;
        if i64::from(code) < p_code_count {
            common_support = true;
        }
        q_codes.push(code);
    }
    Ok((Array1::from(p_codes), Array1::from(q_codes), common_support))
}

#[allow(clippy::too_many_arguments)]
fn cross_global(
    p: &ContinuousSeries,
    q: &ContinuousSeries,
    order: usize,
    step_size: usize,
    span: usize,
    stable: bool,
    log: OrdinalLog,
    log_base: f64,
) -> PyResult<(f64, bool)> {
    if !p.is_finite() || !q.is_finite() {
        return Err(PyValueError::new_err(NON_FINITE_MESSAGE));
    }
    let _ = local_length(p.len(), span)?;
    let _ = local_length(q.len(), span)?;
    let p_symbols = symbolize_raw(p, order, step_size, stable, false);
    let q_symbols = symbolize_raw(q, order, step_size, stable, false);
    let (p_codes, q_codes, common_support) = encode_shared_codes(&p_symbols, &q_symbols)?;
    if log.is_natural() {
        let p_estimator = DiscreteEntropy::new(p_codes);
        let q_estimator = DiscreteEntropy::new(q_codes);
        let value = p_estimator.cross_entropy(&q_estimator);
        return Ok((value, common_support));
    }
    let p_distribution = OrdinalDistribution::from_codes(&p_codes)?;
    let q_distribution = OrdinalDistribution::from_codes(&q_codes)?;
    let n_p = p_distribution.n as f64;
    let n_q = q_distribution.n as f64;
    let mut value = 0.0_f64;
    let mut any_common = false;
    for (code, &p_count) in p_distribution.counts.iter().enumerate() {
        if p_count == 0 {
            continue;
        }
        let q_count = q_distribution.counts.get(code).copied().unwrap_or(0);
        if q_count == 0 {
            continue;
        }
        any_common = true;
        let probability_p = p_count as f64 / n_p;
        let probability_q = q_count as f64 / n_q;
        value -= probability_p * log.log(probability_q, log_base);
    }
    if any_common {
        Ok((value, true))
    } else {
        Ok((0.0, false))
    }
}

/// Calculate global ordinal entropy for a 1D series or joint tuple of 1D
/// series descriptors.
///
/// Optional ``log_kind``/``log_base`` select Python-compatible log semantics
/// (0 natural, 1 log2, 2 log10, 3 ln(value)/log_base).
#[pyfunction]
#[pyo3(signature = (data, order, step_size, stable, log_kind=0, log_base=0.0))]
fn ordinal_entropy_global(
    data: &Bound<'_, PyAny>,
    order: i64,
    step_size: i64,
    stable: bool,
    log_kind: i64,
    log_base: f64,
) -> PyResult<f64> {
    let (order, step_size) = validate_parameters(order, step_size)?;
    let (log, log_base) = OrdinalLog::from_args(log_kind, log_base)?;
    let group = parse_variable_group(data)?;
    let span = window_span(order, step_size)?;
    let simple = group.is_single_1d();
    let series = unsafe { read_continuous_group(&group) }.map_err(buffer_error)?;
    if simple {
        let values = series.into_iter().next().ok_or_else(|| {
            PyValueError::new_err("A variable group requires at least one array.")
        })?;
        simple_global(values, order, step_size, span, stable, log, log_base)
    } else {
        joint_global(&series, order, step_size, span, stable, log, log_base)
    }
}

/// Calculate scaled local ordinal entropy values into the caller-provided
/// output buffer in one pass and return the scaled global value.
///
/// Optional ``log_kind``/``log_base`` select Python-compatible log semantics
/// (0 natural, 1 log2, 2 log10, 3 ln(value)/log_base). When a non-natural log
/// mode is selected, values are produced directly in that base and ``scale`` is
/// ignored.
#[pyfunction]
#[pyo3(signature = (data, order, step_size, stable, local_ptr, scale, log_kind=0, log_base=0.0))]
#[allow(clippy::too_many_arguments)]
fn ordinal_entropy_local(
    data: &Bound<'_, PyAny>,
    order: i64,
    step_size: i64,
    stable: bool,
    local_ptr: usize,
    scale: f64,
    log_kind: i64,
    log_base: f64,
) -> PyResult<f64> {
    let (order, step_size) = validate_parameters(order, step_size)?;
    let (log, log_base) = OrdinalLog::from_args(log_kind, log_base)?;
    let group = parse_variable_group(data)?;
    let span = window_span(order, step_size)?;
    let simple = group.is_single_1d();
    let series = unsafe { read_continuous_group(&group) }.map_err(buffer_error)?;
    if simple {
        let values = series.into_iter().next().ok_or_else(|| {
            PyValueError::new_err("A variable group requires at least one array.")
        })?;
        simple_local(
            values, order, step_size, span, stable, local_ptr, scale, log, log_base,
        )
    } else {
        // Python joint local extraction raises TypeError for integer joint
        // codes; keep the direct binding contract aligned for every order.
        Err(PyTypeError::new_err(JOINT_LOCAL_ERROR))
    }
}

/// Calculate ordinal cross-entropy (natural log or requested base) and report
/// whether the two symbolic distributions have a non-empty common support.
#[pyfunction]
#[pyo3(signature = (p_data, q_data, order, step_size, stable, log_kind=0, log_base=0.0))]
fn ordinal_cross_entropy_global(
    p_data: &Bound<'_, PyAny>,
    q_data: &Bound<'_, PyAny>,
    order: i64,
    step_size: i64,
    stable: bool,
    log_kind: i64,
    log_base: f64,
) -> PyResult<(f64, bool)> {
    let (order, step_size) = validate_parameters(order, step_size)?;
    let (log, log_base) = OrdinalLog::from_args(log_kind, log_base)?;
    let p_group = parse_variable_group(p_data)?;
    let q_group = parse_variable_group(q_data)?;
    let span = window_span(order, step_size)?;
    let p = unsafe { read_continuous_single(&p_group) }.map_err(buffer_error)?;
    let q = unsafe { read_continuous_single(&q_group) }.map_err(buffer_error)?;
    cross_global(&p, &q, order, step_size, span, stable, log, log_base)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ordinal_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(ordinal_entropy_local, module)?)?;
    module.add_function(wrap_pyfunction!(ordinal_cross_entropy_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_integer_symbolization_preserves_2p53_distinctions() {
        let a = 1i128 << 53;
        let b = a + 1;
        let values = [a, b, b, a];
        let raw = symbolize_raw(
            &ContinuousSeries::Integers(values.to_vec()),
            2,
            1,
            true,
            true,
        );
        assert_eq!(raw, vec![0, 1, 1]);
        let generic = symbolize_raw(
            &ContinuousSeries::Integers(vec![a, b, a, b]),
            4,
            1,
            true,
            false,
        );
        assert_eq!(generic, vec![2]);
        let float_fast = symbolize_raw(
            &ContinuousSeries::Floats(vec![1.0, 2.0, 2.0, 1.0]),
            2,
            1,
            true,
            true,
        );
        assert_eq!(float_fast, vec![0, 1, 1]);
    }

    #[test]
    fn float_scalar_nan_comparison_branches_are_total() {
        assert_eq!(1.5_f64.cmp_ordinal(f64::NAN), Ordering::Less);
        assert_eq!(f64::NAN.cmp_ordinal(1.5), Ordering::Greater);
        assert_eq!(f64::NAN.cmp_ordinal(f64::NAN), Ordering::Equal);
        assert_eq!(1.0_f64.cmp_ordinal(2.0), Ordering::Less);
        assert!(1.0_f64.lt_bool(2.0));
        assert_eq!(3_i128.cmp_ordinal(2), Ordering::Greater);
    }

    #[test]
    fn ordinal_log_mode_parsing_and_distribution_values() {
        assert!(matches!(
            OrdinalLog::from_args(0, 9.0).expect("natural").0,
            OrdinalLog::Natural
        ));
        assert_eq!(
            OrdinalLog::from_args(1, 0.0).expect("log2").0,
            OrdinalLog::Log2
        );
        assert_eq!(
            OrdinalLog::from_args(2, 0.0).expect("log10").0,
            OrdinalLog::Log10
        );
        let (general, base) = OrdinalLog::from_args(3, 2.0).expect("general");
        assert_eq!(general, OrdinalLog::General);
        assert_eq!(base, 2.0);
        assert!(OrdinalLog::from_args(3, 0.0).is_err());
        assert!(OrdinalLog::from_args(3, f64::NAN).is_err());
        assert!(OrdinalLog::from_args(4, 0.0).is_err());

        let codes = Array1::from(vec![0, 0, 1, 1, 1, 2]);
        let distribution = OrdinalDistribution::from_codes(&codes).expect("distribution");
        let log2 = OrdinalLog::from_args(1, 0.0).expect("log2").0;
        assert!((distribution.global_value(log2, 0.0) - 1.4591479170272448).abs() < 1e-15);
        let local = distribution.local_values(&codes, log2, 0.0);
        assert_eq!(local.len(), codes.len());
        assert!(local[0] > local[2]);
        assert!(local[5] > local[0]);
    }
}
