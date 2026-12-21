// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete mutual and conditional mutual information operations.
//!
//! Core limitations and follow-ups recorded here:
//! - The general MI/CMI entry points do not expose the ANSB threshold; the
//!   Python adapter owns ANSB warning text/emission for every accepted Python
//!   threshold and calls the core MI/CMI operations with an infinite threshold
//!   to suppress core warnings.
//! - The core generalized CMI conditioning term differs from Python for more
//!   than two data arrays, so that Python case intentionally falls back.
//! - Core Bayes skips non-positive probabilities while Python yields NaN for
//!   non-finite or negative numeric alpha; those and out-of-range f64/usize
//!   parameter values intentionally fall back to Python.

use infomeasure::estimators::approaches::discrete::ansb::AnsbEntropy;
use infomeasure::estimators::approaches::discrete::bayes::{AlphaParam, BayesEntropy};
use infomeasure::estimators::approaches::discrete::{
    DiscreteConditionalMutualInformation, DiscreteMutualInformation,
};
use infomeasure::estimators::mutual_information::MutualInformation;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::Array1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::{read_data, write_locals};

pub(crate) const CAPABILITIES: &[&str] = &[
    "mi.discrete.mle",
    "mi.discrete.miller_madow",
    "mi.discrete.shrink",
    "mi.discrete.grassberger",
    "mi.discrete.zhang",
    "mi.discrete.ansb",
    "mi.discrete.bonachela",
    "mi.discrete.chao_shen",
    "mi.discrete.chao_wang_jost",
    "mi.discrete.bayes",
    "cmi.discrete.mle",
    "cmi.discrete.miller_madow",
    "cmi.discrete.shrink",
    "cmi.discrete.grassberger",
    "cmi.discrete.zhang",
    "cmi.discrete.ansb",
    "cmi.discrete.bonachela",
    "cmi.discrete.chao_shen",
    "cmi.discrete.chao_wang_jost",
    "cmi.discrete.bayes",
];

/// Read every series pointer as its own contiguous code column.
///
/// The Python adapter keeps all arrays alive for the duration of the call and
/// supplies the shared length `n`.
fn parse_bayes_alpha(alpha_kind: &str, alpha_value: f64) -> PyResult<AlphaParam> {
    match alpha_kind {
        "value" => Ok(AlphaParam::Value(alpha_value)),
        "jeffrey" => Ok(AlphaParam::Jeffrey),
        "laplace" => Ok(AlphaParam::Laplace),
        "sch-grass" => Ok(AlphaParam::SchGrass),
        "min-max" => Ok(AlphaParam::MinMax),
        _ => Err(PyValueError::new_err(format!(
            "Unknown Bayes alpha kind {alpha_kind:?}."
        ))),
    }
}

fn read_series(data_ptrs: &[usize], n: usize) -> PyResult<Vec<Array1<i32>>> {
    if data_ptrs.is_empty() {
        return Err(PyValueError::new_err(
            "At least one data array is required.",
        ));
    }
    data_ptrs.iter().map(|&ptr| read_data(ptr, n)).collect()
}

// --- Mutual information (MI) -------------------------------------------------

#[pyfunction]
fn mi_discrete_mle(data_ptrs: Vec<usize>, n: usize, local_ptr: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let estimator = MutualInformation::new_discrete_mle(&series);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn mi_discrete_miller_madow(data_ptrs: Vec<usize>, n: usize, local_ptr: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let estimator = MutualInformation::new_discrete_miller_madow(&series);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn mi_discrete_shrink(data_ptrs: Vec<usize>, n: usize, local_ptr: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let estimator = MutualInformation::new_discrete_shrink(&series);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn mi_discrete_grassberger(data_ptrs: Vec<usize>, n: usize, local_ptr: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let estimator = MutualInformation::new_discrete_grassberger(&series);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn mi_discrete_zhang(data_ptrs: Vec<usize>, n: usize, local_ptr: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let estimator = MutualInformation::new_discrete_zhang(&series);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn mi_discrete_ansb(data_ptrs: Vec<usize>, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    // The Python adapter owns the exact warning text and per-space threshold
    // handling for every Python-accepted threshold. Always suppress the
    // process-wide core warning latch; threshold only affects warnings, not the
    // numeric estimate.
    let estimator =
        DiscreteMutualInformation::new(&series, |data| AnsbEntropy::new(data, None, f64::INFINITY));
    Ok(estimator.global_value())
}

#[pyfunction]
fn mi_discrete_bonachela(data_ptrs: Vec<usize>, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    Ok(MutualInformation::new_discrete_bonachela(&series).global_value())
}

#[pyfunction]
fn mi_discrete_chao_shen(data_ptrs: Vec<usize>, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    Ok(MutualInformation::new_discrete_chao_shen(&series).global_value())
}

#[pyfunction]
fn mi_discrete_chao_wang_jost(data_ptrs: Vec<usize>, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    Ok(MutualInformation::new_discrete_chao_wang_jost(&series).global_value())
}

#[pyfunction]
fn mi_discrete_bayes(
    data_ptrs: Vec<usize>,
    n: usize,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let alpha = parse_bayes_alpha(alpha_kind, alpha_value)?;
    let estimator = DiscreteMutualInformation::new(&series, move |data| {
        BayesEntropy::new(data, alpha.clone(), k_override)
    });
    Ok(estimator.global_value())
}

// --- Conditional mutual information (CMI) ------------------------------------

#[pyfunction]
fn cmi_discrete_mle(
    data_ptrs: Vec<usize>,
    cond_ptr: usize,
    n: usize,
    local_ptr: usize,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    let estimator = MutualInformation::new_cmi_discrete_mle(&series, &cond);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_miller_madow(
    data_ptrs: Vec<usize>,
    cond_ptr: usize,
    n: usize,
    local_ptr: usize,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    let estimator = MutualInformation::new_cmi_discrete_miller_madow(&series, &cond);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_shrink(
    data_ptrs: Vec<usize>,
    cond_ptr: usize,
    n: usize,
    local_ptr: usize,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    let estimator = MutualInformation::new_cmi_discrete_shrink(&series, &cond);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_grassberger(
    data_ptrs: Vec<usize>,
    cond_ptr: usize,
    n: usize,
    local_ptr: usize,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    let estimator = MutualInformation::new_cmi_discrete_grassberger(&series, &cond);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_zhang(
    data_ptrs: Vec<usize>,
    cond_ptr: usize,
    n: usize,
    local_ptr: usize,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    let estimator = MutualInformation::new_cmi_discrete_zhang(&series, &cond);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_ansb(data_ptrs: Vec<usize>, cond_ptr: usize, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    // The Python adapter owns the exact warning text and per-space threshold
    // handling for every Python-accepted threshold. Always suppress the
    // process-wide core warning latch; threshold only affects warnings, not the
    // numeric estimate.
    let estimator = DiscreteConditionalMutualInformation::new(&series, &cond, |data| {
        AnsbEntropy::new(data, None, f64::INFINITY)
    });
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_bonachela(data_ptrs: Vec<usize>, cond_ptr: usize, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    Ok(MutualInformation::new_cmi_discrete_bonachela(&series, &cond).global_value())
}

#[pyfunction]
fn cmi_discrete_chao_shen(data_ptrs: Vec<usize>, cond_ptr: usize, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    Ok(MutualInformation::new_cmi_discrete_chao_shen(&series, &cond).global_value())
}

#[pyfunction]
fn cmi_discrete_chao_wang_jost(data_ptrs: Vec<usize>, cond_ptr: usize, n: usize) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    Ok(MutualInformation::new_cmi_discrete_chao_wang_jost(&series, &cond).global_value())
}

#[pyfunction]
fn cmi_discrete_bayes(
    data_ptrs: Vec<usize>,
    cond_ptr: usize,
    n: usize,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let series = read_series(&data_ptrs, n)?;
    let cond = read_data(cond_ptr, n)?;
    let alpha = parse_bayes_alpha(alpha_kind, alpha_value)?;
    let estimator = DiscreteConditionalMutualInformation::new(&series, &cond, move |data| {
        BayesEntropy::new(data, alpha.clone(), k_override)
    });
    Ok(estimator.global_value())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(mi_discrete_mle, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_miller_madow, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_shrink, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_grassberger, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_zhang, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_ansb, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_bonachela, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_chao_shen, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_chao_wang_jost, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_bayes, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_mle, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_miller_madow, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_shrink, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_grassberger, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_zhang, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_ansb, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_bonachela, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_chao_shen, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_chao_wang_jost, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_bayes, module)?)?;
    Ok(())
}
