// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for KSG mutual and conditional mutual information.
//!
//! Python owns descriptor preparation, parameter validation, noise-seed
//! derivation, logarithmic base scaling, fallback policy and exceptions. This
//! module decodes borrowed continuous descriptors into row-major `f64`
//! matrices, calls the core runtime-dimensional KSG API once per measure and
//! writes scaled local values through the shared output helper. No Python
//! values are scanned, copied or cast.

use infomeasure::estimators::approaches::expfam::runtime::{
    self, ExpfamError, KsgConfig, MeasureResult, OutputRequest,
};
use infomeasure::estimators::approaches::expfam::utils::KsgType;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{buffer_error, output_error, parse_variable_group, parse_variable_groups};
use crate::continuous::{ContinuousMatrix, MatrixError, read_f64_matrix_group};
use crate::descriptor::{BufferError, RawGroup};
use crate::expfam_kl::parse_worker_policy;
use crate::output::write_scaled_local_slice;

pub(crate) const CAPABILITIES: &[&str] = &[
    "mi.ksg.global",
    "mi.ksg.local",
    "cmi.ksg.global",
    "cmi.ksg.local",
];

const FINITE_MESSAGE: &str = "data must be finite, check for nan or inf values";
const EMPTY_MESSAGE: &str = "KSG estimator requires non-empty data";

/// Format a core expfam error as the Python-compatible message.
pub(crate) fn ksg_error_message(error: &ExpfamError) -> String {
    match error {
        ExpfamError::EmptyData => EMPTY_MESSAGE.into(),
        ExpfamError::EmptyColumns { block } => {
            format!("KSG input block {block} has zero columns.")
        }
        ExpfamError::TooFewVariables { minimum, actual } => {
            format!("KSG estimation requires at least {minimum} data array(s), got {actual}.")
        }
        ExpfamError::TooManyVariables { maximum, actual } => {
            format!("KSG estimation accepts at most {maximum} data array(s), got {actual}.")
        }
        ExpfamError::TooFewConditionBlocks { minimum, actual } => {
            format!(
                "KSG conditional estimation requires at least {minimum} condition block(s), \
                 got {actual}."
            )
        }
        ExpfamError::RowCountMismatch { expected, actual } => {
            format!(
                "KSG input arrays must have the same number of rows: expected {expected}, \
                 got {actual}."
            )
        }
        ExpfamError::DimensionMismatch { expected, actual } => {
            format!("expected {expected} dimensions, got {actual} columns")
        }
        ExpfamError::UnsupportedDimension { dimension } => {
            format!(
                "Native KSG operations support at most 32 dimensions per density space \
                 (1..=32 dimensions per space), got {dimension}."
            )
        }
        ExpfamError::NonFiniteInput { .. } => FINITE_MESSAGE.into(),
        ExpfamError::InvalidK { k } => {
            format!("The number of nearest neighbors (k) must be a positive integer, but got {k}.")
        }
        ExpfamError::InsufficientSelfSamples { k, n_samples } => {
            format!("KSG self-queries require k < number of samples (k={k}, samples={n_samples}).")
        }
        ExpfamError::InsufficientReferenceSamples { k, n_samples } => {
            format!(
                "KSG cross-queries require k <= reference sample count \
                 (k={k}, samples={n_samples})."
            )
        }
        ExpfamError::InvalidBase { base } => {
            format!("Logarithm base must be finite, positive and not 1, got {base}")
        }
        ExpfamError::InvalidNoise { noise_level } => {
            format!("The noise level must be finite and non-negative, got {noise_level}.")
        }
        ExpfamError::InvalidMetric { p } => {
            format!("The Minkowski power parameter must be positive, but got {p}.")
        }
        ExpfamError::InvalidWorkers { workers } => {
            format!("Invalid number of workers {workers}, must be -1 or > 0")
        }
        ExpfamError::WorkerPoolFailed { workers, detail } => {
            format!("failed to create scoped worker pool with {workers} workers: {detail}")
        }
        ExpfamError::RandomSourceFailed { detail } => {
            format!("failed to initialize native random source: {detail}")
        }
        _ => error.to_string(),
    }
}

/// Convert a core expfam error into a Python exception.
pub(crate) fn ksg_error(error: ExpfamError) -> PyErr {
    let message = ksg_error_message(&error);
    match error {
        ExpfamError::WorkerPoolFailed { .. } | ExpfamError::RandomSourceFailed { .. } => {
            PyRuntimeError::new_err(message)
        }
        _ => PyValueError::new_err(message),
    }
}

fn decode_ksg_group(group: &RawGroup) -> PyResult<ContinuousMatrix> {
    match unsafe { read_f64_matrix_group(group) } {
        Ok(matrix) => Ok(matrix),
        Err(MatrixError::NonFinite { .. }) => Err(PyValueError::new_err(FINITE_MESSAGE)),
        Err(MatrixError::Buffer(BufferError::Empty)) => Err(PyValueError::new_err(EMPTY_MESSAGE)),
        Err(MatrixError::Buffer(error)) => Err(buffer_error(error)),
    }
}

fn decode_variables(groups: &[RawGroup]) -> PyResult<Vec<ContinuousMatrix>> {
    let mut matrices = Vec::with_capacity(groups.len());
    for group in groups {
        matrices.push(decode_ksg_group(group)?);
    }
    Ok(matrices)
}

fn build_ksg_config(
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
) -> PyResult<KsgConfig> {
    let ksg_type = match ksg_id {
        1 => KsgType::Type1,
        2 => KsgType::Type2,
        other => {
            return Err(PyValueError::new_err(format!(
                "ksg_id must be 1 or 2, but got {other}."
            )));
        }
    };
    let config = KsgConfig::new(k).map_err(ksg_error)?;
    let config = config.with_type(ksg_type);
    let config = config
        .with_noise(noise_level, noise_seed)
        .map_err(ksg_error)?;
    let config = config.with_minkowski_p(minkowski_p).map_err(ksg_error)?;
    Ok(config.with_force_cpu(force_cpu))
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

/// Calculate KSG mutual information in nats (global only) for two or more
/// variable blocks.
///
/// ``variables`` is a tuple of continuous variable-group descriptors. Each
/// group is one variable and may contain a single array or joint components
/// concatenated by columns.
#[pyfunction]
#[pyo3(signature = (variables, k, ksg_id, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_mi_global(
    variables: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_ksg_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(variables)?;
    let matrices = decode_variables(&groups)?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    runtime::ksg_mi(&views, &config, OutputRequest::GlobalOnly, policy)
        .map_err(ksg_error)
        .map(|result| result.global)
}

/// Calculate scaled local KSG mutual information values and return the scaled
/// global value.
#[pyfunction]
#[pyo3(signature = (variables, k, ksg_id, noise_level, minkowski_p, noise_seed, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_mi_local(
    variables: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_ksg_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(variables)?;
    let matrices = decode_variables(&groups)?;
    let rows = matrices.first().map_or(0, |matrix| matrix.rows);
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let result = runtime::ksg_mi(&views, &config, OutputRequest::LocalAndGlobal, policy)
        .map_err(ksg_error)?;
    finish_local(result, rows, local_ptr, scale)
}

/// Calculate KSG conditional mutual information in nats (global only).
///
/// ``data`` is a tuple of exactly two variable-group descriptors and ``cond``
/// is one condition-group descriptor. All blocks must share the same row count.
#[pyfunction]
#[pyo3(signature = (data, cond, k, ksg_id, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_cmi_global(
    data: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_ksg_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(data)?;
    let cond_group = parse_variable_group(cond)?;
    let matrices = decode_variables(&groups)?;
    let cond_matrix = decode_ksg_group(&cond_group)?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let cond_view = cond_matrix.view();
    let cond_views = [cond_view];
    runtime::ksg_cmi(
        &views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(ksg_error)
    .map(|result| result.global)
}

/// Calculate scaled local KSG conditional mutual information values and return
/// the scaled global value.
#[pyfunction]
#[pyo3(signature = (data, cond, k, ksg_id, noise_level, minkowski_p, noise_seed, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_cmi_local(
    data: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_ksg_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(data)?;
    let cond_group = parse_variable_group(cond)?;
    let matrices = decode_variables(&groups)?;
    let cond_matrix = decode_ksg_group(&cond_group)?;
    let rows = matrices.first().map_or(0, |matrix| matrix.rows);
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let cond_view = cond_matrix.view();
    let cond_views = [cond_view];
    let result = runtime::ksg_cmi(
        &views,
        &cond_views,
        &config,
        OutputRequest::LocalAndGlobal,
        policy,
    )
    .map_err(ksg_error)?;
    finish_local(result, rows, local_ptr, scale)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ksg_cmi_global, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_cmi_local, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_mi_global, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_mi_local, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_cover_ksg_mi_and_cmi_global_and_local() {
        assert_eq!(
            CAPABILITIES,
            &[
                "mi.ksg.global",
                "mi.ksg.local",
                "cmi.ksg.global",
                "cmi.ksg.local",
            ]
        );
    }

    #[test]
    fn error_messages_match_python_parameters() {
        assert_eq!(
            ksg_error_message(&ExpfamError::InvalidK { k: 0 }),
            "The number of nearest neighbors (k) must be a positive integer, but got 0."
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::InvalidMetric { p: 0.5 }),
            "The Minkowski power parameter must be positive, but got 0.5."
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::InvalidNoise { noise_level: -0.1 }),
            "The noise level must be finite and non-negative, got -0.1."
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::InvalidWorkers { workers: 0 }),
            "Invalid number of workers 0, must be -1 or > 0"
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::NonFiniteInput { row: 1, column: 2 }),
            FINITE_MESSAGE
        );
    }
}
