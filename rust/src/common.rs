// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

use std::slice;

use infomeasure::estimators::approaches::discrete::DiscreteCounts;
use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
use infomeasure::estimators::traits::LocalValues;
use ndarray::Array1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::descriptor::{BufferError, NumericDType, RawDescriptor, RawGroup};
use crate::output::{OutputError, mean_or_nan, write_scaled_local_slice};
use crate::raw_buffer::{
    EncodeOptions, NormalizedCodes, normalize_groups_independent, normalize_groups_shared,
};

pub(crate) fn buffer_error(error: BufferError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn descriptor_int_error(index: usize, expected: &str) -> PyErr {
    PyValueError::new_err(format!(
        "Native descriptor field {index} must be a non-negative {expected}."
    ))
}

fn parse_descriptor_items(items: &[Bound<'_, PyAny>]) -> PyResult<RawDescriptor> {
    if items.len() != 6 {
        return Err(PyValueError::new_err(format!(
            "Native descriptor must have 6 fields, got {}.",
            items.len()
        )));
    }
    let address: usize = items[0]
        .extract()
        .map_err(|_| descriptor_int_error(0, "integer address"))?;
    let rows: usize = items[1]
        .extract()
        .map_err(|_| descriptor_int_error(1, "integer row count"))?;
    let cols: usize = items[2]
        .extract()
        .map_err(|_| descriptor_int_error(2, "integer column count"))?;
    let dtype_code: u64 = items[3]
        .extract()
        .map_err(|_| descriptor_int_error(3, "integer dtype code"))?;
    let row_stride: isize = items[4]
        .extract()
        .map_err(|_| descriptor_int_error(4, "integer row stride"))?;
    let col_stride: isize = items[5]
        .extract()
        .map_err(|_| descriptor_int_error(5, "integer column stride"))?;
    let dtype = NumericDType::from_code(dtype_code).map_err(buffer_error)?;
    Ok(RawDescriptor::new(
        address, rows, cols, dtype, row_stride, col_stride,
    ))
}

fn parse_descriptor_tuple(tuple: &Bound<'_, PyTuple>) -> PyResult<RawDescriptor> {
    let items: Vec<Bound<'_, PyAny>> = (0..tuple.len())
        .map(|index| tuple.get_item(index))
        .collect::<PyResult<_>>()?;
    parse_descriptor_items(&items)
}

pub(crate) fn parse_variable_group(object: &Bound<'_, PyAny>) -> PyResult<RawGroup> {
    if let Ok(tuple) = object.cast::<PyTuple>() {
        if tuple.len() == 6 && tuple.get_item(0)?.extract::<usize>().is_ok() {
            let descriptor = parse_descriptor_tuple(tuple)?;
            return RawGroup::new(vec![descriptor]).map_err(buffer_error);
        }
        let mut descriptors = Vec::with_capacity(tuple.len());
        for index in 0..tuple.len() {
            let item = tuple.get_item(index)?;
            let inner = item.cast::<PyTuple>().map_err(|_| {
                PyValueError::new_err(
                    "Native variable group entries must be descriptor tuples of 6 integers.",
                )
            })?;
            descriptors.push(parse_descriptor_tuple(inner)?);
        }
        return RawGroup::new(descriptors).map_err(buffer_error);
    }
    if let Ok(list) = object.cast::<PyList>() {
        let items: Vec<Bound<'_, PyAny>> = (0..list.len())
            .map(|index| list.get_item(index))
            .collect::<PyResult<_>>()?;
        if items.len() == 6 && items[0].extract::<usize>().is_ok() {
            let descriptor = parse_descriptor_items(&items)?;
            return RawGroup::new(vec![descriptor]).map_err(buffer_error);
        }
        let mut descriptors = Vec::with_capacity(items.len());
        for item in &items {
            let inner = item.cast::<PyTuple>().map_err(|_| {
                PyValueError::new_err(
                    "Native variable group entries must be descriptor tuples of 6 integers.",
                )
            })?;
            descriptors.push(parse_descriptor_tuple(inner)?);
        }
        return RawGroup::new(descriptors).map_err(buffer_error);
    }
    Err(PyValueError::new_err(
        "Native descriptor must be a descriptor tuple or a tuple of descriptor tuples.",
    ))
}

/// Parse a sequence of variable-group descriptors (one group per variable).
pub(crate) fn parse_variable_groups(object: &Bound<'_, PyAny>) -> PyResult<Vec<RawGroup>> {
    if let Ok(tuple) = object.cast::<PyTuple>() {
        if tuple.len() == 0 {
            return Err(PyValueError::new_err(
                "At least one data buffer is required.",
            ));
        }
        let mut groups = Vec::with_capacity(tuple.len());
        for index in 0..tuple.len() {
            let item = tuple.get_item(index)?;
            groups.push(parse_variable_group(&item)?);
        }
        return Ok(groups);
    }
    if let Ok(list) = object.cast::<PyList>() {
        if list.len() == 0 {
            return Err(PyValueError::new_err(
                "At least one data buffer is required.",
            ));
        }
        let mut groups = Vec::with_capacity(list.len());
        for index in 0..list.len() {
            let item = list.get_item(index)?;
            groups.push(parse_variable_group(&item)?);
        }
        return Ok(groups);
    }
    Err(PyValueError::new_err(
        "Native variable series must be a tuple or list of variable groups.",
    ))
}

/// Normalize one variable group passed from Python.
pub(crate) fn normalize_variable_group_py(
    object: &Bound<'_, PyAny>,
) -> PyResult<NormalizedCodes<'static>> {
    let group = parse_variable_group(object)?;
    // The Python adapter keeps the caller-owned arrays alive and non-resizable
    // for the duration of this synchronous call (the GIL is held throughout).
    let mut items = unsafe {
        normalize_groups_independent(std::slice::from_ref(&group), EncodeOptions::default())
    }
    .map_err(buffer_error)?;
    Ok(items
        .pop()
        .expect("independent normalization returns one item per group"))
}

/// Normalize two variable groups through one shared label table.
pub(crate) fn normalize_shared_groups_py(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> PyResult<Vec<NormalizedCodes<'static>>> {
    let groups = [parse_variable_group(left)?, parse_variable_group(right)?];
    unsafe { normalize_groups_shared(&groups, EncodeOptions::default()) }.map_err(buffer_error)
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

fn output_error(error: OutputError) -> PyErr {
    match error {
        OutputError::NullPointer
        | OutputError::MisalignedPointer { .. }
        | OutputError::ByteLengthOverflow => PyValueError::new_err(error.to_string()),
        OutputError::WrongLength | OutputError::TooSmall => {
            PyRuntimeError::new_err(error.to_string())
        }
    }
}

pub(crate) fn write_scaled_locals<E: LocalValues>(
    estimator: &E,
    local_ptr: usize,
    capacity: usize,
    scale: f64,
    expected_len: Option<usize>,
) -> PyResult<(usize, f64)> {
    let local_values = estimator.local_values();
    let local_slice = local_values
        .as_slice()
        .ok_or_else(|| PyRuntimeError::new_err("The core returned non-contiguous local values."))?;
    unsafe { write_scaled_local_slice(local_slice, local_ptr, capacity, scale, expected_len) }
        .map_err(output_error)
}

pub(crate) fn mean_local_values<E: LocalValues>(estimator: &E) -> PyResult<f64> {
    let local_values = estimator.local_values();
    let local_slice = local_values
        .as_slice()
        .ok_or_else(|| PyRuntimeError::new_err("The core returned non-contiguous local values."))?;
    Ok(mean_or_nan(local_slice))
}

// --- Flat pointer/length helpers for the remaining TE/CTE binding entries ---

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
