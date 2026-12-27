// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for kernel mutual and conditional mutual information.
//!
//! Python owns descriptor preparation, bandwidth/kernel/worker validation,
//! dimension fallback policy and base scaling. This module decodes borrowed
//! continuous variable-group descriptors into row-major `f64` blocks, calls
//! the core runtime-dimensional MI/CMI APIs and writes scaled locals through
//! the shared output helper. No Python values are scanned, copied or cast.

use infomeasure::estimators::approaches::kernel::runtime::{self, MeasureResult, OutputRequest};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{output_error, parse_variable_group, parse_variable_groups};
use crate::continuous::ContinuousMatrix;
use crate::descriptor::RawGroup;
use crate::kernel_entropy::{build_kernel_config, decode_group, kernel_error, parse_worker_policy};
use crate::output::write_scaled_local_slice;

pub(crate) const CAPABILITIES: &[&str] = &[
    "mi.kernel.global",
    "mi.kernel.local",
    "cmi.kernel.global",
    "cmi.kernel.local",
];

fn decode_variables(groups: &[RawGroup]) -> PyResult<(Vec<ContinuousMatrix>, usize)> {
    let mut matrices = Vec::with_capacity(groups.len());
    for group in groups {
        matrices.push(decode_group(group, false)?);
    }
    let rows = matrices.first().map_or(0, |matrix| matrix.rows);
    Ok((matrices, rows))
}

fn finish_local(result: MeasureResult, rows: usize, local_ptr: usize, scale: f64) -> PyResult<f64> {
    let locals = result
        .local
        .ok_or_else(|| PyRuntimeError::new_err("The core did not return local values."))?;
    if locals.len() != rows {
        return Err(PyRuntimeError::new_err(
            "The core returned a local-value array of the wrong length.",
        ));
    }
    let slice = locals
        .as_slice()
        .ok_or_else(|| PyRuntimeError::new_err("The core returned non-contiguous local values."))?;
    let (_, global) =
        unsafe { write_scaled_local_slice(slice, local_ptr, rows, scale, Some(rows)) }
            .map_err(output_error)?;
    Ok(global)
}

/// Calculate mutual information in nats (global only) for two or more variables.
///
/// ``variables`` is a tuple of continuous variable-group descriptors. Each
/// group may contain one array or joint components concatenated by columns.
#[pyfunction]
#[pyo3(signature = (variables, bandwidth, kernel, workers=None, force_cpu=false))]
fn kernel_mi_global(
    variables: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(variables)?;
    let (matrices, _) = decode_variables(&groups)?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    runtime::mutual_information(&views, &config, OutputRequest::GlobalOnly, policy)
        .map_err(kernel_error)
        .map(|result| result.global)
}

/// Calculate scaled local mutual information values and return the scaled global.
#[pyfunction]
#[pyo3(signature = (variables, bandwidth, kernel, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_mi_local(
    variables: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(variables)?;
    let (matrices, rows) = decode_variables(&groups)?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let result =
        runtime::mutual_information(&views, &config, OutputRequest::LocalAndGlobal, policy)
            .map_err(kernel_error)?;
    finish_local(result, rows, local_ptr, scale)
}

/// Calculate conditional mutual information in nats (global only).
///
/// ``data`` is a tuple of variable-group descriptors and ``cond`` is one
/// condition-group descriptor. All blocks must share the same row count.
#[pyfunction]
#[pyo3(signature = (data, cond, bandwidth, kernel, workers=None, force_cpu=false))]
fn kernel_cmi_global(
    data: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(data)?;
    let cond_group = parse_variable_group(cond)?;
    let (matrices, _) = decode_variables(&groups)?;
    let cond_matrix = decode_group(&cond_group, false)?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let cond_view = cond_matrix.view();
    let cond_views = [cond_view];
    runtime::conditional_mutual_information(
        &views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(kernel_error)
    .map(|result| result.global)
}

/// Calculate scaled local conditional mutual information values and return the
/// scaled global.
#[pyfunction]
#[pyo3(signature = (data, cond, bandwidth, kernel, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_cmi_local(
    data: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(data)?;
    let cond_group = parse_variable_group(cond)?;
    let (matrices, rows) = decode_variables(&groups)?;
    let cond_matrix = decode_group(&cond_group, false)?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let cond_view = cond_matrix.view();
    let cond_views = [cond_view];
    let result = runtime::conditional_mutual_information(
        &views,
        &cond_views,
        &config,
        OutputRequest::LocalAndGlobal,
        policy,
    )
    .map_err(kernel_error)?;
    finish_local(result, rows, local_ptr, scale)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kernel_cmi_global, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_cmi_local, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_mi_global, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_mi_local, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use infomeasure::estimators::approaches::kernel::KernelError;

    #[test]
    fn capabilities_cover_mi_and_cmi_global_and_local() {
        assert_eq!(
            CAPABILITIES,
            &[
                "mi.kernel.global",
                "mi.kernel.local",
                "cmi.kernel.global",
                "cmi.kernel.local",
            ]
        );
    }

    #[test]
    fn kernel_error_mapping_covers_row_and_dimension_errors() {
        let row = KernelError::RowCountMismatch {
            expected: 4,
            actual: 3,
        };
        assert!(crate::kernel_entropy::kernel_error_message(&row).contains("same number of rows"));
        let dimension = KernelError::UnsupportedDimension { dimension: 33 };
        assert!(
            crate::kernel_entropy::kernel_error_message(&dimension)
                .contains("at most 32 dimensions")
        );
    }
}
