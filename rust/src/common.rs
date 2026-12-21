// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

use std::slice;

use ndarray::Array1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use infomeasure::estimators::traits::LocalValues;

pub(crate) fn require_buffer(ptr: usize, what: &str) -> PyResult<()> {
    if ptr == 0 {
        return Err(PyValueError::new_err(format!(
            "The {what} buffer pointer must not be null."
        )));
    }
    Ok(())
}

pub(crate) fn read_data(data_ptr: usize, n: usize) -> PyResult<Array1<i32>> {
    if n == 0 {
        return Err(PyValueError::new_err("The data array must not be empty."));
    }
    require_buffer(data_ptr, "data")?;

    // The Python adapter keeps the array alive and non-resizable for the
    // duration of this call.
    let input = unsafe { slice::from_raw_parts(data_ptr as *const i32, n) };
    Ok(Array1::from_iter(input.iter().copied()))
}

pub(crate) fn write_locals<E: LocalValues>(
    estimator: &E,
    local_ptr: usize,
    n: usize,
) -> PyResult<()> {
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
