// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for Kozachenko-Leonenko entropy and cross-entropy.
//!
//! Python owns descriptor preparation, parameter validation, noise-seed
//! derivation, logarithmic base scaling, fallback policy and exceptions. This
//! module decodes borrowed continuous descriptors into row-major `f64`
//! matrices, calls the core runtime-dimensional KL API once per measure and
//! writes scaled local values through the shared output helper. No Python
//! values are scanned, copied or cast.

use infomeasure::estimators::approaches::expfam::runtime::{
    self, ExpfamError, KlConfig, MeasureResult, OutputRequest, WorkerPolicy,
};
use infomeasure::estimators::approaches::expfam::utils::KsgType;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{buffer_error, output_error, parse_variable_group};
use crate::continuous::{ContinuousMatrix, MatrixError, read_f64_matrix_group};
use crate::descriptor::{BufferError, RawGroup};
use crate::output::write_scaled_local_slice;

pub(crate) const CAPABILITIES: &[&str] = &[
    "entropy.kl.global",
    "entropy.kl.local",
    "cross_entropy.kl.global",
];

const FINITE_MESSAGE: &str = "data must be finite, check for nan or inf values";
const QUERY_FINITE_MESSAGE: &str = "'x' must be finite, check for nan or inf values";
const EMPTY_MESSAGE: &str = "KL estimator requires non-empty data";

/// Format a core expfam error as the Python-compatible message.
pub(crate) fn kl_error_message(error: &ExpfamError) -> String {
    match error {
        ExpfamError::EmptyData => EMPTY_MESSAGE.into(),
        ExpfamError::EmptyColumns { block } => {
            format!("KL input block {block} has zero columns.")
        }
        ExpfamError::TooFewVariables { minimum, actual } => {
            format!("KL estimation requires at least {minimum} data array(s), got {actual}.")
        }
        ExpfamError::RowCountMismatch { expected, actual } => {
            format!(
                "KL input arrays must have the same number of rows: expected {expected}, got {actual}."
            )
        }
        ExpfamError::DimensionMismatch { expected, actual } => {
            format!("expected {expected} dimensions, got {actual} columns")
        }
        ExpfamError::UnsupportedDimension { dimension } => {
            format!(
                "Native KL operations support at most 32 dimensions per density space \
                 (1..=32 dimensions per space), got {dimension}."
            )
        }
        ExpfamError::NonFiniteInput { .. } => FINITE_MESSAGE.into(),
        ExpfamError::InvalidK { k } => {
            format!("The number of nearest neighbors (k) must be a positive integer, but got {k}.")
        }
        ExpfamError::InsufficientSelfSamples { k, n_samples } => {
            format!(
                "Native KL entropy self-queries require k < number of samples \
                 (k={k}, samples={n_samples})."
            )
        }
        ExpfamError::InsufficientReferenceSamples { k, n_samples } => {
            format!(
                "Native KL cross-entropy requires k <= reference sample count \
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
pub(crate) fn kl_error(error: ExpfamError) -> PyErr {
    let message = kl_error_message(&error);
    match error {
        ExpfamError::WorkerPoolFailed { .. } | ExpfamError::RandomSourceFailed { .. } => {
            PyRuntimeError::new_err(message)
        }
        _ => PyValueError::new_err(message),
    }
}

/// Map the Python requested worker count to the core worker policy.
///
/// `None` and `-1` use the default/global pool, `1` forces serial evaluation,
/// and `n >= 2` selects a cached scoped pool of `n` threads. The KL Python
/// estimators do not expose a public `workers` parameter yet, but the binding
/// accepts the same policy surface as the runtime core API.
pub(crate) fn parse_worker_policy(workers: Option<i64>) -> Result<WorkerPolicy, String> {
    match workers {
        None | Some(-1) => Ok(WorkerPolicy::Default),
        Some(value) if value > 0 => {
            let threads = usize::try_from(value)
                .map_err(|_| format!("Invalid number of workers {value}, must be -1 or > 0"))?;
            WorkerPolicy::from_requested(Some(threads)).map_err(|error| kl_error_message(&error))
        }
        Some(value) => Err(format!(
            "Invalid number of workers {value}, must be -1 or > 0"
        )),
    }
}

#[derive(Clone, Copy)]
enum KlInputRole {
    Entropy,
    CrossQuery,
    CrossReference,
}

fn decode_kl_group(group: &RawGroup, role: KlInputRole) -> PyResult<ContinuousMatrix> {
    match unsafe { read_f64_matrix_group(group) } {
        Ok(matrix) => Ok(matrix),
        Err(MatrixError::NonFinite { .. }) => {
            let message = match role {
                KlInputRole::CrossQuery => QUERY_FINITE_MESSAGE,
                KlInputRole::Entropy | KlInputRole::CrossReference => FINITE_MESSAGE,
            };
            Err(PyValueError::new_err(message))
        }
        Err(MatrixError::Buffer(BufferError::Empty)) => Err(PyValueError::new_err(EMPTY_MESSAGE)),
        Err(MatrixError::Buffer(error)) => Err(buffer_error(error)),
    }
}

fn build_kl_config(
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
) -> PyResult<KlConfig> {
    let ksg_type = match ksg_id {
        1 => KsgType::Type1,
        2 => KsgType::Type2,
        other => {
            return Err(PyValueError::new_err(format!(
                "ksg_id must be 1 or 2, but got {other}."
            )));
        }
    };
    let config = KlConfig::new(k).map_err(kl_error)?;
    let config = config.with_type(ksg_type);
    let config = config
        .with_noise(noise_level, noise_seed)
        .map_err(kl_error)?;
    let config = config.with_minkowski_p(minkowski_p).map_err(kl_error)?;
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

/// Calculate Kozachenko-Leonenko entropy/joint entropy in nats (global only).
///
/// ``data`` is one continuous variable-group descriptor: a single 1D/2D array
/// or a tuple of joint components concatenated by columns.
#[pyfunction]
#[pyo3(signature = (data, k, ksg_id, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kl_entropy_global(
    data: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kl_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let group = parse_variable_group(data)?;
    let matrix = decode_kl_group(&group, KlInputRole::Entropy)?;
    let view = matrix.view();
    runtime::kl_entropy(&[view], &config, OutputRequest::GlobalOnly, policy)
        .map_err(kl_error)
        .map(|result| result.global)
}

/// Calculate scaled local Kozachenko-Leonenko entropy values and return the
/// scaled global.
#[pyfunction]
#[pyo3(signature = (data, k, ksg_id, noise_level, minkowski_p, noise_seed, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kl_entropy_local(
    data: &Bound<'_, PyAny>,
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
    let config = build_kl_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let group = parse_variable_group(data)?;
    let matrix = decode_kl_group(&group, KlInputRole::Entropy)?;
    let rows = matrix.rows;
    let view = matrix.view();
    let result = runtime::kl_entropy(&[view], &config, OutputRequest::LocalAndGlobal, policy)
        .map_err(kl_error)?;
    finish_local(result, rows, local_ptr, scale)
}

/// Calculate Kozachenko-Leonenko cross-entropy in nats (global only).
///
/// ``p_data`` supplies query points and may have a different row count from
/// ``q_data``. Both groups must have the same total column count. Python
/// applies noise in P-then-Q order and the core noise stage receives both
/// blocks in that same order.
#[pyfunction]
#[pyo3(signature = (p_data, q_data, k, ksg_id, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kl_cross_entropy_global(
    p_data: &Bound<'_, PyAny>,
    q_data: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kl_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let p_group = parse_variable_group(p_data)?;
    let q_group = parse_variable_group(q_data)?;
    // Python builds the Q reference tree before querying P, so decoding Q
    // first preserves Q structural and non-finite error precedence.
    let q_matrix = decode_kl_group(&q_group, KlInputRole::CrossReference)?;
    let p_columns = p_group.column_count();
    if p_columns != q_matrix.cols {
        return Err(PyValueError::new_err(format!(
            "x must consist of vectors of length {} but has shape ({}, {})",
            q_matrix.cols, p_group.rows, p_columns
        )));
    }
    let p_matrix = decode_kl_group(&p_group, KlInputRole::CrossQuery)?;
    let p_view = p_matrix.view();
    let q_view = q_matrix.view();
    runtime::kl_cross_entropy(&[p_view], &[q_view], &config, policy)
        .map_err(kl_error)
        .map(|result| result.global)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kl_cross_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(kl_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(kl_entropy_local, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_cover_kl_entropy_and_cross_entropy() {
        assert_eq!(
            CAPABILITIES,
            &[
                "entropy.kl.global",
                "entropy.kl.local",
                "cross_entropy.kl.global",
            ]
        );
    }

    #[test]
    fn kl_error_messages_match_python_parameters() {
        assert_eq!(
            kl_error_message(&ExpfamError::InvalidK { k: 0 }),
            "The number of nearest neighbors (k) must be a positive integer, but got 0."
        );
        assert_eq!(
            kl_error_message(&ExpfamError::InvalidMetric { p: 0.5 }),
            "The Minkowski power parameter must be positive, but got 0.5."
        );
        assert_eq!(
            kl_error_message(&ExpfamError::InvalidNoise { noise_level: -0.1 }),
            "The noise level must be finite and non-negative, got -0.1."
        );
        assert_eq!(
            kl_error_message(&ExpfamError::InvalidWorkers { workers: 0 }),
            "Invalid number of workers 0, must be -1 or > 0"
        );
    }
}
