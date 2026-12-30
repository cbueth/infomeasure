// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native ordinal Jensen-Shannon divergence over canonical pattern keys.
//!
//! Each input descriptor group holds one 1D continuous series. The binding
//! symbolizes every series with Python's simple ordinal precedence using exact
//! integer or float comparisons, builds canonical permutation keys that include
//! the pattern length, and passes the resulting probability maps to the core
//! fallible JSD implementation. Uniform weights match the Python composite.
//! Tie-sensitive parameter combinations outside the supported gate are
//! rejected with a clear error and Python owns the pre-call fallback policy.

use infomeasure::estimators::composite_measures::{JsdError, jsd};
use infomeasure::estimators::traits::{GlobalValue, ProbabilityMass};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

use crate::common::{buffer_error, parse_variable_groups};
use crate::continuous::{ContinuousSeries, read_continuous_single};
use crate::ordinal_entropy::{TOO_LARGE_MESSAGE, local_length, window_span};
use crate::ordinal_symbols::{OrdinalPatternKey, symbolize_simple_keys};

pub(crate) const CAPABILITIES: &[&str] = &["jsd.ordinal.global"];

const ORDER_LIMIT_MESSAGE: &str =
    "Native ordinal Jensen-Shannon divergence supports embedding_dim at most 20.";
const NON_FINITE_MESSAGE: &str = "Native ordinal Jensen-Shannon divergence does not support \
    non-finite values (NaN or infinity), use the Python backend instead.";
const STABLE_ORDER_MESSAGE: &str = "Native ordinal Jensen-Shannon divergence supports \
    embedding_dim 17..20 only with stable=True because NumPy's default argsort tie order is not reproduced.";
const SINGLE_WINDOW_MESSAGE: &str = "Native ordinal Jensen-Shannon divergence does not support \
    single-window symbolization with 17 or more elements because NumPy's default argsort tie order is not reproduced.";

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

fn ensure_finite(series: &[ContinuousSeries]) -> PyResult<()> {
    if series.iter().any(|item| !item.is_finite()) {
        return Err(PyValueError::new_err(NON_FINITE_MESSAGE));
    }
    Ok(())
}

struct OrdinalPmf {
    pmf: FxHashMap<OrdinalPatternKey, f64>,
    entropy: f64,
}

impl ProbabilityMass for OrdinalPmf {
    type Key = OrdinalPatternKey;

    fn pmf(&self) -> FxHashMap<OrdinalPatternKey, f64> {
        self.pmf.clone()
    }
}

impl GlobalValue for OrdinalPmf {
    fn global_value(&self) -> f64 {
        self.entropy
    }
}

fn jsd_error(error: JsdError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn pattern_pmf(series: &ContinuousSeries, order: usize, step_size: usize) -> OrdinalPmf {
    let keys = symbolize_simple_keys(series, order, step_size);
    let total = keys.len() as f64;
    let mut counts: FxHashMap<OrdinalPatternKey, usize> = FxHashMap::default();
    for key in keys {
        *counts.entry(key).or_insert(0) += 1;
    }
    let mut pmf: FxHashMap<OrdinalPatternKey, f64> =
        FxHashMap::with_capacity_and_hasher(counts.len(), Default::default());
    for (key, count) in counts {
        pmf.insert(key, count as f64 / total);
    }
    let mut terms: Vec<f64> = pmf.values().map(|&mass| mass * mass.ln()).collect();
    terms.sort_unstable_by(|left, right| left.total_cmp(right));
    let entropy = -terms.into_iter().sum::<f64>();
    OrdinalPmf { pmf, entropy }
}

fn validate_policy(
    order: usize,
    span: usize,
    stable: bool,
    series: &[ContinuousSeries],
) -> PyResult<()> {
    if order > 16 && !stable {
        return Err(PyValueError::new_err(STABLE_ORDER_MESSAGE));
    }
    if order == 1 {
        return Ok(());
    }
    for item in series {
        let n = item.len();
        if n == span + 1 && n >= 17 {
            return Err(PyValueError::new_err(SINGLE_WINDOW_MESSAGE));
        }
    }
    Ok(())
}

fn compute_ordinal_jsd(
    series: &[ContinuousSeries],
    order: usize,
    step_size: usize,
    stable: bool,
) -> PyResult<f64> {
    if order > 20 {
        return Err(PyValueError::new_err(ORDER_LIMIT_MESSAGE));
    }
    ensure_finite(series)?;
    let span = window_span(order, step_size)?;
    for item in series {
        let _ = local_length(item.len(), span)?;
    }
    validate_policy(order, span, stable, series)?;
    let dists: Vec<OrdinalPmf> = series
        .iter()
        .map(|item| pattern_pmf(item, order, step_size))
        .collect();
    jsd(&dists, None).map_err(jsd_error)
}

/// Calculate uniform-weight ordinal Jensen-Shannon divergence in nats for one
/// or more descriptor groups. Each group must hold one 1D continuous series.
#[pyfunction]
fn ordinal_jsd_global(
    groups: &Bound<'_, PyAny>,
    order: i64,
    step_size: i64,
    stable: bool,
) -> PyResult<f64> {
    let (order, step_size) = validate_parameters(order, step_size)?;
    let raw_groups = parse_variable_groups(groups)?;
    let mut series = Vec::with_capacity(raw_groups.len());
    for group in &raw_groups {
        series.push(unsafe { read_continuous_single(group) }.map_err(buffer_error)?);
    }
    compute_ordinal_jsd(&series, order, step_size, stable)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ordinal_jsd_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(values: &[f64]) -> ContinuousSeries {
        ContinuousSeries::Floats(values.to_vec())
    }

    fn integers(values: &[i128]) -> ContinuousSeries {
        ContinuousSeries::Integers(values.to_vec())
    }

    #[test]
    fn canonical_keys_merge_equal_patterns_across_first_occurrence_orders() {
        let p = floats(&[1.0, 2.0, 1.0, 2.0]);
        let q = floats(&[3.0, 1.0, 2.0, 3.0]);
        let value = compute_ordinal_jsd(&[p, q], 2, 1, true).expect("valid ordinal JSD");
        assert!(value.abs() < 1e-15, "expected zero JSD, got {value}");
    }

    #[test]
    fn one_dataset_is_zero_and_disjoint_single_windows_are_ln_two() {
        let one =
            compute_ordinal_jsd(&[floats(&[1.0, 2.0, 3.0])], 2, 1, true).expect("one dataset");
        assert_eq!(one, 0.0);

        let ascending = floats(&[1.0, 2.0, 3.0]);
        let descending = floats(&[3.0, 2.0, 1.0]);
        let value =
            compute_ordinal_jsd(&[ascending, descending], 3, 1, true).expect("single window JSD");
        assert!((value - 2.0_f64.ln()).abs() < 1e-15);
    }

    #[test]
    fn exact_wide_integers_keep_distinct_patterns() {
        let base = 1i128 << 53;
        let p = integers(&[base, base + 1]);
        let q = integers(&[base + 1, base]);
        let value = compute_ordinal_jsd(&[p, q], 2, 1, true).expect("wide integer JSD");
        assert!((value - 2.0_f64.ln()).abs() < 1e-12);

        let same = integers(&[base, base + 1]);
        let zero = compute_ordinal_jsd(&[same.clone(), same], 2, 1, false)
            .expect("identical wide integer JSD");
        assert!(zero.abs() < 1e-15);
    }

    #[test]
    fn gate_rejects_unstable_high_orders_and_long_single_windows() {
        let long = floats(&(0..25).map(|value| value as f64).collect::<Vec<_>>());
        assert!(compute_ordinal_jsd(std::slice::from_ref(&long), 17, 1, false).is_err());
        assert!(compute_ordinal_jsd(std::slice::from_ref(&long), 17, 1, true).is_ok());
        assert!(compute_ordinal_jsd(&[long], 21, 1, true).is_err());

        let single = floats(&(0..17).map(|value| value as f64).collect::<Vec<_>>());
        assert!(compute_ordinal_jsd(std::slice::from_ref(&single), 17, 1, true).is_err());
        assert!(compute_ordinal_jsd(std::slice::from_ref(&single), 2, 16, true).is_err());
        assert!(compute_ordinal_jsd(&[single], 2, 1, true).is_ok());
    }

    #[test]
    fn validation_rejects_non_finite_and_short_series() {
        assert!(compute_ordinal_jsd(&[floats(&[1.0, f64::NAN, 2.0])], 2, 1, true).is_err());
        assert!(compute_ordinal_jsd(&[floats(&[1.0, 2.0])], 4, 1, true).is_err());
        assert!(compute_ordinal_jsd(&[], 2, 1, true).is_err());
    }

    #[test]
    fn validation_accepts_ties_fast_paths_and_steps() {
        let ties = floats(&[1.0, 1.0, 2.0, 1.0, 2.0]);
        assert!(compute_ordinal_jsd(&[ties.clone(), ties], 3, 1, true).is_ok());
        assert!(compute_ordinal_jsd(&[floats(&[1.0, 2.0, 3.0, 4.0])], 1, 1, false).is_ok());
        assert!(compute_ordinal_jsd(&[floats(&[1.0, 2.0, 3.0, 4.0])], 2, 2, false).is_ok());
        assert!(compute_ordinal_jsd(&[integers(&[1, 1, 2, 1, 2])], 2, 1, false).is_ok());
    }
}
