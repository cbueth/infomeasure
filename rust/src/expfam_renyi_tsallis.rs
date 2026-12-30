// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for Rényi and Tsallis entropy and cross-entropy.
//!
//! Python owns descriptor preparation, parameter validation, base policy,
//! worker fallback decisions and exceptions. This module decodes borrowed
//! continuous descriptors into row-major `f64` matrices and calls the core
//! runtime-dimensional exponential-family API once per measure. No estimator
//! formulas live in the binding. All four operations are global only and the
//! core receives `OutputRequest::GlobalOnly`.

use infomeasure::estimators::approaches::expfam::runtime::{
    self, ExpfamError, OutputRequest, RenyiConfig, TsallisConfig,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{buffer_error, parse_variable_group};
use crate::continuous::{ContinuousMatrix, MatrixError, read_f64_matrix_group};
use crate::descriptor::{BufferError, RawGroup};
use crate::expfam_kl::parse_worker_policy;

pub(crate) const CAPABILITIES: &[&str] = &[
    "entropy.renyi.global",
    "cross_entropy.renyi.global",
    "entropy.tsallis.global",
    "cross_entropy.tsallis.global",
];

const FINITE_MESSAGE: &str = "data must be finite, check for nan or inf values";
const QUERY_FINITE_MESSAGE: &str = "'x' must be finite, check for nan or inf values";
const CROSS_DIMENSION_MESSAGE: &str = "The data and parameter at which to evaluate the entropy components must have the same dimensionality.";
const NEIGHBOR_BOUNDS_MESSAGE: &str =
    "The number of nearest neighbors must be smaller than the number of data points.";

/// Format a core expfam error as a Python-compatible message.
pub(crate) fn expfam_error_message(error: &ExpfamError, family: &str) -> String {
    match error {
        ExpfamError::EmptyData => {
            format!("{family} estimator requires non-empty data")
        }
        ExpfamError::EmptyColumns { block } => {
            format!("{family} input block {block} has zero columns.")
        }
        ExpfamError::TooFewVariables { minimum, actual } => {
            format!("{family} estimation requires at least {minimum} data array(s), got {actual}.")
        }
        ExpfamError::RowCountMismatch { expected, actual } => {
            format!(
                "{family} input arrays must have the same number of rows: expected {expected}, got {actual}."
            )
        }
        ExpfamError::DimensionMismatch { .. } => CROSS_DIMENSION_MESSAGE.into(),
        ExpfamError::UnsupportedDimension { dimension } => {
            format!(
                "Native {family} operations support at most 32 dimensions per density space \
                 (1..=32 dimensions per space), got {dimension}."
            )
        }
        ExpfamError::NonFiniteInput { .. } => FINITE_MESSAGE.into(),
        ExpfamError::InvalidK { .. } => {
            "The number of nearest neighbors must be a positive integer.".into()
        }
        ExpfamError::InsufficientSelfSamples { .. }
        | ExpfamError::InsufficientReferenceSamples { .. } => NEIGHBOR_BOUNDS_MESSAGE.into(),
        ExpfamError::InvalidAlpha { alpha } => {
            if alpha.is_finite() && *alpha <= 0.0 {
                "The Renyi parameter must be a positive number.".into()
            } else {
                format!("The Renyi parameter must be finite and positive, got {alpha}.")
            }
        }
        ExpfamError::InvalidQ { q } => {
            if q.is_finite() && *q <= 0.0 {
                "The Tsallis parameter ``q`` must be a positive number.".into()
            } else {
                format!("The Tsallis parameter ``q`` must be finite and positive, got {q}.")
            }
        }
        ExpfamError::InvalidBase { base } => {
            format!("Logarithm base must be finite, positive and not 1, got {base}")
        }
        ExpfamError::TooFewConditionBlocks { minimum, actual } => {
            format!(
                "{family} conditional estimation requires at least {minimum} condition block(s), \
                 got {actual}."
            )
        }
        ExpfamError::InvalidMetric { p } => {
            format!("The Minkowski power parameter must be positive, but got {p}.")
        }
        ExpfamError::InvalidNoise { noise_level } => {
            format!("The noise level must be finite and non-negative, got {noise_level}.")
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
pub(crate) fn expfam_error(error: ExpfamError, family: &str) -> PyErr {
    let message = expfam_error_message(&error, family);
    match error {
        ExpfamError::WorkerPoolFailed { .. } | ExpfamError::RandomSourceFailed { .. } => {
            PyRuntimeError::new_err(message)
        }
        _ => PyValueError::new_err(message),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum InputRole {
    Entropy,
    CrossQuery,
    CrossReference,
}

pub(crate) fn decode_group(
    group: &RawGroup,
    role: InputRole,
    family: &str,
) -> PyResult<ContinuousMatrix> {
    match unsafe { read_f64_matrix_group(group) } {
        Ok(matrix) => Ok(matrix),
        Err(MatrixError::NonFinite { .. }) => {
            let message = match role {
                InputRole::CrossQuery => QUERY_FINITE_MESSAGE,
                InputRole::Entropy | InputRole::CrossReference => FINITE_MESSAGE,
            };
            Err(PyValueError::new_err(message))
        }
        Err(MatrixError::Buffer(BufferError::Empty)) => Err(PyValueError::new_err(format!(
            "{family} estimator requires non-empty data"
        ))),
        Err(MatrixError::Buffer(error)) => Err(buffer_error(error)),
    }
}

fn build_renyi_config(
    k: usize,
    alpha: f64,
    base: f64,
    minkowski_p: f64,
    force_cpu: bool,
) -> PyResult<RenyiConfig> {
    let config = RenyiConfig::new(k, alpha).map_err(|error| expfam_error(error, "Renyi"))?;
    let config = config
        .with_base(base)
        .map_err(|error| expfam_error(error, "Renyi"))?;
    let config = config
        .with_minkowski_p(minkowski_p)
        .map_err(|error| expfam_error(error, "Renyi"))?;
    Ok(config.with_force_cpu(force_cpu))
}

fn build_tsallis_config(
    k: usize,
    q: f64,
    base: f64,
    minkowski_p: f64,
    force_cpu: bool,
) -> PyResult<TsallisConfig> {
    let config = TsallisConfig::new(k, q).map_err(|error| expfam_error(error, "Tsallis"))?;
    let config = config
        .with_base(base)
        .map_err(|error| expfam_error(error, "Tsallis"))?;
    let config = config
        .with_minkowski_p(minkowski_p)
        .map_err(|error| expfam_error(error, "Tsallis"))?;
    Ok(config.with_force_cpu(force_cpu))
}

/// Validate the reference-first cross-entropy structure before value decoding.
fn validate_cross_structure(
    p_group: &RawGroup,
    q_group: &RawGroup,
    k: usize,
    family: &str,
) -> PyResult<()> {
    if p_group.column_count() != q_group.column_count() {
        return Err(PyValueError::new_err(CROSS_DIMENSION_MESSAGE));
    }
    if p_group.rows == 0 || q_group.rows == 0 {
        return Err(PyValueError::new_err(format!(
            "{family} estimator requires non-empty data"
        )));
    }
    if k > q_group.rows {
        return Err(PyValueError::new_err(NEIGHBOR_BOUNDS_MESSAGE));
    }
    Ok(())
}

/// Decode reference Q before query P to preserve Q non-finite error precedence.
fn decode_cross_groups(
    p_group: &RawGroup,
    q_group: &RawGroup,
    family: &str,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix)> {
    let q_matrix = decode_group(q_group, InputRole::CrossReference, family)?;
    let p_matrix = decode_group(p_group, InputRole::CrossQuery, family)?;
    Ok((p_matrix, q_matrix))
}

/// Calculate Rényi entropy or joint entropy using the configured base.
///
/// ``data`` is one continuous variable-group descriptor: a single 1D/2D array
/// or a tuple of joint components concatenated by columns.
#[pyfunction]
#[pyo3(signature = (data, k, alpha, base, minkowski_p, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn renyi_entropy_global(
    data: &Bound<'_, PyAny>,
    k: usize,
    alpha: f64,
    base: f64,
    minkowski_p: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_renyi_config(k, alpha, base, minkowski_p, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let group = parse_variable_group(data)?;
    if group.rows == 0 {
        return Err(PyValueError::new_err(
            "Renyi estimator requires non-empty data",
        ));
    }
    if k >= group.rows {
        return Err(PyValueError::new_err(NEIGHBOR_BOUNDS_MESSAGE));
    }
    let matrix = decode_group(&group, InputRole::Entropy, "Renyi")?;
    let view = matrix.view();
    runtime::renyi_entropy(&[view], &config, OutputRequest::GlobalOnly, policy)
        .map_err(|error| expfam_error(error, "Renyi"))
        .map(|result| result.global)
}

/// Calculate Rényi cross-entropy using the configured base.
///
/// ``p_data`` supplies query points and ``q_data`` supplies reference points.
/// Both groups must have the same total column count and ``k`` may exceed the
/// number of query rows but not the number of reference rows.
#[pyfunction]
#[pyo3(signature = (p_data, q_data, k, alpha, base, minkowski_p, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn renyi_cross_entropy_global(
    p_data: &Bound<'_, PyAny>,
    q_data: &Bound<'_, PyAny>,
    k: usize,
    alpha: f64,
    base: f64,
    minkowski_p: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_renyi_config(k, alpha, base, minkowski_p, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let p_group = parse_variable_group(p_data)?;
    let q_group = parse_variable_group(q_data)?;
    validate_cross_structure(&p_group, &q_group, k, "Renyi")?;
    let (p_matrix, q_matrix) = decode_cross_groups(&p_group, &q_group, "Renyi")?;
    let p_view = p_matrix.view();
    let q_view = q_matrix.view();
    runtime::renyi_cross_entropy(&[p_view], &[q_view], &config, policy)
        .map_err(|error| expfam_error(error, "Renyi"))
        .map(|result| result.global)
}

/// Calculate Tsallis entropy or joint entropy using the configured base.
///
/// For ``q != 1`` the core ignores the base and returns the natural value.
#[pyfunction]
#[pyo3(signature = (data, k, q, base, minkowski_p, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn tsallis_entropy_global(
    data: &Bound<'_, PyAny>,
    k: usize,
    q: f64,
    base: f64,
    minkowski_p: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_tsallis_config(k, q, base, minkowski_p, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let group = parse_variable_group(data)?;
    if group.rows == 0 {
        return Err(PyValueError::new_err(
            "Tsallis estimator requires non-empty data",
        ));
    }
    if k >= group.rows {
        return Err(PyValueError::new_err(NEIGHBOR_BOUNDS_MESSAGE));
    }
    let matrix = decode_group(&group, InputRole::Entropy, "Tsallis")?;
    let view = matrix.view();
    runtime::tsallis_entropy(&[view], &config, OutputRequest::GlobalOnly, policy)
        .map_err(|error| expfam_error(error, "Tsallis"))
        .map(|result| result.global)
}

/// Calculate Tsallis cross-entropy using the configured base.
///
/// For ``q != 1`` the core ignores the base and returns the natural value.
#[pyfunction]
#[pyo3(signature = (p_data, q_data, k, q, base, minkowski_p, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn tsallis_cross_entropy_global(
    p_data: &Bound<'_, PyAny>,
    q_data: &Bound<'_, PyAny>,
    k: usize,
    q: f64,
    base: f64,
    minkowski_p: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_tsallis_config(k, q, base, minkowski_p, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let p_group = parse_variable_group(p_data)?;
    let q_group = parse_variable_group(q_data)?;
    validate_cross_structure(&p_group, &q_group, k, "Tsallis")?;
    let (p_matrix, q_matrix) = decode_cross_groups(&p_group, &q_group, "Tsallis")?;
    let p_view = p_matrix.view();
    let q_view = q_matrix.view();
    runtime::tsallis_cross_entropy(&[p_view], &[q_view], &config, policy)
        .map_err(|error| expfam_error(error, "Tsallis"))
        .map(|result| result.global)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(renyi_cross_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(renyi_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(tsallis_cross_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(tsallis_entropy_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_cover_renyi_and_tsallis_entropy_and_cross_entropy() {
        assert_eq!(
            CAPABILITIES,
            &[
                "entropy.renyi.global",
                "cross_entropy.renyi.global",
                "entropy.tsallis.global",
                "cross_entropy.tsallis.global",
            ]
        );
    }

    #[test]
    fn error_messages_match_python_parameters() {
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidK { k: 0 }, "Renyi"),
            "The number of nearest neighbors must be a positive integer."
        );
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidAlpha { alpha: 0.0 }, "Renyi"),
            "The Renyi parameter must be a positive number."
        );
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidQ { q: -1.0 }, "Tsallis"),
            "The Tsallis parameter ``q`` must be a positive number."
        );
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidMetric { p: 0.5 }, "Renyi"),
            "The Minkowski power parameter must be positive, but got 0.5."
        );
        assert_eq!(
            expfam_error_message(
                &ExpfamError::InsufficientSelfSamples { k: 4, n_samples: 4 },
                "Renyi"
            ),
            NEIGHBOR_BOUNDS_MESSAGE
        );
        assert_eq!(
            expfam_error_message(
                &ExpfamError::DimensionMismatch {
                    expected: 2,
                    actual: 1,
                },
                "Tsallis"
            ),
            CROSS_DIMENSION_MESSAGE
        );
    }
}
