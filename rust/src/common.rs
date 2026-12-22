// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

use std::slice;

use infomeasure::estimators::approaches::discrete::DiscreteCounts;
use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
use infomeasure::estimators::traits::LocalValues;
use ndarray::Array1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::raw_buffer::{
    BufferError, EncodeOptions, IntDType, NormalizedBatch, NormalizedCodes, RawIntBuffer,
    normalize_one, normalize_shared,
};

pub(crate) fn buffer_error(error: BufferError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

pub(crate) fn parse_raw_buffer(ptr: usize, n: usize, dtype: &str) -> PyResult<RawIntBuffer> {
    let dtype = IntDType::from_numpy_descriptor(dtype).map_err(buffer_error)?;
    Ok(RawIntBuffer::new(ptr, n, dtype))
}

pub(crate) fn normalize_raw_buffer(
    ptr: usize,
    n: usize,
    dtype: &str,
) -> PyResult<NormalizedCodes<'static>> {
    let buffer = parse_raw_buffer(ptr, n, dtype)?;
    // The Python adapter keeps the caller-owned array alive and non-resizable
    // for the duration of this synchronous call (the GIL is held throughout).
    unsafe { normalize_one(&buffer, EncodeOptions::default()) }.map_err(buffer_error)
}

pub(crate) fn normalize_raw_buffers(
    buffers: &[RawIntBuffer],
) -> PyResult<NormalizedBatch<'static>> {
    // See `normalize_raw_buffer` for the caller-owned lifetime contract.
    unsafe { normalize_shared(buffers, EncodeOptions::default()) }.map_err(buffer_error)
}

pub(crate) fn parse_alpha(alpha_kind: &str, alpha_value: f64) -> PyResult<AlphaParam> {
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

/// Build validated support counts from an owned label-frequency map.
pub(crate) fn counts_from_frequencies<I>(frequencies: I, label: &str) -> PyResult<DiscreteCounts>
where
    I: IntoIterator<Item = (i32, usize)>,
{
    let (labels, counts): (Vec<i32>, Vec<usize>) = frequencies.into_iter().unzip();
    DiscreteCounts::try_from_vec(labels, counts).map_err(|error| {
        PyRuntimeError::new_err(format!("Failed to build {label} support counts: {error}."))
    })
}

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
    let local_slice = local_values
        .as_slice()
        .ok_or_else(|| PyRuntimeError::new_err("The core returned non-contiguous local values."))?;
    if local_slice.len() != n {
        return Err(PyRuntimeError::new_err(
            "The core returned a local-value array of the wrong length.",
        ));
    }
    output.copy_from_slice(local_slice);
    Ok(())
}
