// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin, stateless binding for the `infomeasure` Python package.
//!
//! Python owns public validation, input preparation and logarithmic-unit
//! conversion. The core owns estimator calculations. Buffers passed across
//! this boundary are contiguous, primitive arrays owned by the caller; NumPy
//! is deliberately not a Rust dependency.

use std::slice;

use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::{GlobalValue, LocalValues};
use ndarray::Array1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

const BINDING_API_VERSION: u32 = 1;
const CORE_VERSION: &str = "0.7.0";
const CAPABILITIES: &[&str] = &["entropy.discrete.mle"];

fn require_buffer(ptr: usize, what: &str) -> PyResult<()> {
    if ptr == 0 {
        return Err(PyValueError::new_err(format!(
            "The {what} buffer pointer must not be null."
        )));
    }
    Ok(())
}

/// Calculate discrete maximum-likelihood entropy and its local values.
///
/// `data_ptr` points to `n` contiguous `i32` codes. `local_ptr` points to
/// `n` writable contiguous `f64` values. Returned values are in natural-log
/// units; the Python adapter applies the requested logarithmic base.
#[pyfunction]
fn discrete_entropy_mle(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    if n == 0 {
        return Err(PyValueError::new_err("The data array must not be empty."));
    }
    require_buffer(data_ptr, "data")?;
    require_buffer(local_ptr, "local")?;

    // The Python adapter keeps both arrays alive and non-resizable for the
    // duration of this call.
    let input = unsafe { slice::from_raw_parts(data_ptr as *const i32, n) };
    let output = unsafe { slice::from_raw_parts_mut(local_ptr as *mut f64, n) };

    let estimator = Entropy::new_discrete(Array1::from_iter(input.iter().copied()));
    let local_values = estimator.local_values();
    let local_slice = local_values.as_slice().ok_or_else(|| {
        PyRuntimeError::new_err("The core returned non-contiguous local values.")
    })?;
    output.copy_from_slice(local_slice);

    Ok(estimator.global_value())
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("BINDING_API_VERSION", BINDING_API_VERSION)?;
    module.add("CORE_VERSION", CORE_VERSION)?;
    module.add("CAPABILITIES", CAPABILITIES)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_mle, module)?)?;
    Ok(())
}
