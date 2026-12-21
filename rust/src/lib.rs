// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin, stateless binding for the `infomeasure` Python package.
//!
//! Python owns public validation, input preparation and logarithmic-unit
//! conversion. The core owns estimator calculations. Buffers passed across
//! this boundary are contiguous, primitive arrays owned by the caller; NumPy
//! is deliberately not a Rust dependency.

use std::slice;

use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::{GlobalValue, LocalValues};
use ndarray::Array1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

const BINDING_API_VERSION: u32 = 1;
const CORE_VERSION: &str = "0.7.0";
const CAPABILITIES: &[&str] = &[
    "entropy.discrete.mle",
    "entropy.discrete.miller_madow",
    "entropy.discrete.shrink",
    "entropy.discrete.grassberger",
    "entropy.discrete.zhang",
    "entropy.discrete.ansb",
    "entropy.discrete.bonachela",
    "entropy.discrete.chao_shen",
    "entropy.discrete.chao_wang_jost",
    "entropy.discrete.bayes",
];

fn require_buffer(ptr: usize, what: &str) -> PyResult<()> {
    if ptr == 0 {
        return Err(PyValueError::new_err(format!(
            "The {what} buffer pointer must not be null."
        )));
    }
    Ok(())
}

fn read_data(data_ptr: usize, n: usize) -> PyResult<Array1<i32>> {
    if n == 0 {
        return Err(PyValueError::new_err("The data array must not be empty."));
    }
    require_buffer(data_ptr, "data")?;

    // The Python adapter keeps the array alive and non-resizable for the
    // duration of this call.
    let input = unsafe { slice::from_raw_parts(data_ptr as *const i32, n) };
    Ok(Array1::from_iter(input.iter().copied()))
}

fn write_locals<E: LocalValues>(estimator: &E, local_ptr: usize, n: usize) -> PyResult<()> {
    require_buffer(local_ptr, "local")?;
    let output = unsafe { slice::from_raw_parts_mut(local_ptr as *mut f64, n) };
    let local_values = estimator.local_values();
    let local_slice = local_values.as_slice().ok_or_else(|| {
        PyRuntimeError::new_err("The core returned non-contiguous local values.")
    })?;
    if local_slice.len() != n {
        return Err(PyRuntimeError::new_err(
            "The core returned a local-value array of the wrong length.",
        ));
    }
    output.copy_from_slice(local_slice);
    Ok(())
}

/// Calculate discrete maximum-likelihood entropy and its local values.
///
/// Returned values are in natural-log units; the Python adapter applies the
/// requested logarithmic base.
#[pyfunction]
fn discrete_entropy_mle(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_discrete(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_miller_madow(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_miller_madow(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_shrink(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_shrink(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_grassberger(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_grassberger(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_zhang(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_zhang(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_bonachela(data_ptr: usize, n: usize) -> PyResult<f64> {
    Ok(Entropy::new_bonachela(read_data(data_ptr, n)?).global_value())
}

#[pyfunction]
fn discrete_entropy_chao_shen(data_ptr: usize, n: usize) -> PyResult<f64> {
    Ok(Entropy::new_chao_shen(read_data(data_ptr, n)?).global_value())
}

#[pyfunction]
fn discrete_entropy_chao_wang_jost(data_ptr: usize, n: usize) -> PyResult<f64> {
    Ok(Entropy::new_chao_wang_jost(read_data(data_ptr, n)?).global_value())
}

#[pyfunction]
fn discrete_entropy_bayes(
    data_ptr: usize,
    n: usize,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = match alpha_kind {
        "value" => AlphaParam::Value(alpha_value),
        "jeffrey" => AlphaParam::Jeffrey,
        "laplace" => AlphaParam::Laplace,
        "sch-grass" => AlphaParam::SchGrass,
        "min-max" => AlphaParam::MinMax,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown Bayes alpha kind {alpha_kind:?}."
            )));
        }
    };
    Ok(Entropy::new_bayes(read_data(data_ptr, n)?, alpha, k_override).global_value())
}

#[pyfunction]
fn discrete_entropy_ansb(
    data_ptr: usize,
    n: usize,
    k_override: Option<usize>,
    undersampled_threshold: f64,
) -> PyResult<f64> {
    Ok(
        Entropy::new_ansb_with_threshold(
            read_data(data_ptr, n)?,
            k_override,
            undersampled_threshold,
        )
        .global_value(),
    )
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("BINDING_API_VERSION", BINDING_API_VERSION)?;
    module.add("CORE_VERSION", CORE_VERSION)?;
    module.add("CAPABILITIES", CAPABILITIES)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_mle, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_miller_madow, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_shrink, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_grassberger, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_zhang, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_ansb, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_bonachela, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_chao_shen, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_chao_wang_jost, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_bayes, module)?)?;
    Ok(())
}
