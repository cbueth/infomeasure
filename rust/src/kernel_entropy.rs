// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for kernel entropy and cross-entropy operations.
//!
//! Python owns descriptor preparation, bandwidth/kernel/worker validation,
//! logarithmic base scaling and fallback policy. This module decodes borrowed
//! continuous descriptors into row-major `f64` matrices, calls the core
//! runtime-dimensional kernel API once per requested density space, and maps
//! structured core errors to Python-compatible exceptions. No Python values
//! are scanned, cast or copied.

use infomeasure::estimators::approaches::kernel::KernelError;
use infomeasure::estimators::approaches::kernel::runtime::{
    self, KernelConfig, KernelKind, OutputRequest, WorkerPolicy,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{buffer_error, output_error, parse_variable_group};
use crate::continuous::{ContinuousMatrix, MatrixError, read_f64_matrix_group};
use crate::descriptor::{BufferError, RawGroup};
use crate::output::write_scaled_local_slice;

pub(crate) const CAPABILITIES: &[&str] = &[
    "entropy.kernel.global",
    "entropy.kernel.local",
    "cross_entropy.kernel.global",
];

pub(crate) const EMPTY_DATA_MESSAGE: &str = "kernel estimator requires non-empty data";
const EMPTY_QUERY_MESSAGE: &str = "query points must not be empty";
const NON_FINITE_MESSAGE: &str = "data must be finite, check for nan or inf values";
const DIMENSION_MISMATCH_MESSAGE: &str = "The data and at must have the same number of dimensions.";
const RANK_ZERO_MESSAGE: &str = "Gaussian covariance has effective rank zero \
     (all eigenvalues <= 1e-10), data are constant or degenerate";

/// Format a core kernel error as the Python-compatible message.
pub(crate) fn kernel_error_message(error: &KernelError) -> String {
    match error {
        KernelError::InvalidBandwidth { .. } => "The bandwidth must be a positive number.".into(),
        KernelError::UnsupportedKernel { kernel_type } => {
            format!("Unsupported kernel type: {kernel_type}. Use 'gaussian' or 'box'.")
        }
        KernelError::EmptyData => EMPTY_DATA_MESSAGE.into(),
        KernelError::EmptyQueryPoints => EMPTY_QUERY_MESSAGE.into(),
        KernelError::TooFewSamples { n_samples, minimum } => {
            format!("Gaussian kernel requires at least {minimum} samples, got {n_samples}")
        }
        KernelError::EffectiveRankZero => RANK_ZERO_MESSAGE.into(),
        KernelError::DimensionMismatch { .. } => DIMENSION_MISMATCH_MESSAGE.into(),
        KernelError::NonFiniteInput { .. } => NON_FINITE_MESSAGE.into(),
        KernelError::InvalidWorkers { workers } => {
            format!("Invalid number of workers {workers}, must be -1 or > 0")
        }
        KernelError::TooFewVariables { minimum, actual } => {
            format!("At least {minimum} data arrays are required, got {actual}.")
        }
        KernelError::EmptyColumns { block } => {
            format!("kernel input block {block} has zero columns.")
        }
        KernelError::RowCountMismatch { expected, actual } => {
            format!(
                "Data arrays must have the same number of rows (same first dimension or \
                 same length): expected {expected}, got {actual}."
            )
        }
        KernelError::UnsupportedDimension { dimension } => {
            format!(
                "Native kernel operations support at most 32 dimensions per density space \
                 (1..=32 dimensions per space), got {dimension}."
            )
        }
        _ => error.to_string(),
    }
}

/// Convert a core kernel error into a Python exception.
pub(crate) fn kernel_error(error: KernelError) -> PyErr {
    let message = kernel_error_message(&error);
    match error {
        KernelError::WorkerPoolFailed { .. } => PyRuntimeError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// Validate bandwidth and kernel strings with Python reference precedence.
pub(crate) fn build_kernel_config(
    bandwidth: f64,
    kernel: &str,
    force_cpu: bool,
) -> Result<KernelConfig, KernelError> {
    if !(bandwidth.is_finite() && bandwidth > 0.0) {
        return Err(KernelError::InvalidBandwidth { bandwidth });
    }
    let kind = match kernel {
        "box" => KernelKind::Box,
        "gaussian" => KernelKind::Gaussian,
        _ => {
            return Err(KernelError::UnsupportedKernel {
                kernel_type: kernel.to_string(),
            });
        }
    };
    let config = KernelConfig::new(kind, bandwidth)?;
    Ok(config.with_force_cpu(force_cpu))
}

/// Map the Python requested worker count to the core worker policy.
///
/// `None` and `-1` use the default/global pool, `1` forces serial evaluation,
/// and `n >= 2` selects a cached scoped pool of `n` threads.
pub(crate) fn parse_worker_policy(workers: Option<i64>) -> Result<WorkerPolicy, String> {
    match workers {
        None | Some(-1) => Ok(WorkerPolicy::Default),
        Some(value) if value > 0 => {
            let threads = usize::try_from(value)
                .map_err(|_| format!("Invalid number of workers {value}, must be -1 or > 0"))?;
            WorkerPolicy::from_requested(Some(threads))
                .map_err(|error| kernel_error_message(&error))
        }
        Some(value) => Err(format!(
            "Invalid number of workers {value}, must be -1 or > 0"
        )),
    }
}

pub(crate) fn matrix_error(error: MatrixError, empty_is_query: bool) -> PyErr {
    match error {
        MatrixError::Buffer(BufferError::Empty) => kernel_error(if empty_is_query {
            KernelError::EmptyQueryPoints
        } else {
            KernelError::EmptyData
        }),
        MatrixError::Buffer(error) => buffer_error(error),
        MatrixError::NonFinite { row, column } => {
            kernel_error(KernelError::NonFiniteInput { row, column })
        }
    }
}

pub(crate) fn decode_group(group: &RawGroup, empty_is_query: bool) -> PyResult<ContinuousMatrix> {
    unsafe { read_f64_matrix_group(group) }.map_err(|error| matrix_error(error, empty_is_query))
}

/// Calculate kernel entropy in nats (global only) for a continuous variable.
///
/// ``data`` is a descriptor group (1D strided, C-contiguous 2D or tuple joint
/// components concatenated by columns). ``workers=None`` or ``-1`` uses the
/// default core pool, ``workers=1`` forces serial and ``workers=n`` selects a
/// scoped pool of ``n`` threads. ``force_cpu`` disables GPU eligibility.
#[pyfunction]
#[pyo3(signature = (data, bandwidth, kernel, workers=None, force_cpu=false))]
fn kernel_entropy_global(
    data: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let group = parse_variable_group(data)?;
    let matrix = decode_group(&group, false)?;
    let view = matrix.view();
    runtime::entropy(&[view], &config, OutputRequest::GlobalOnly, policy)
        .map_err(kernel_error)
        .map(|result| result.global)
}

/// Calculate scaled local kernel entropy values and return the scaled global.
///
/// Natural-log local values are computed by the core and scaled in one pass by
/// the shared output helper. ``scale`` is the protocol-decided natural-log
/// conversion factor.
#[pyfunction]
#[pyo3(signature = (data, bandwidth, kernel, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_entropy_local(
    data: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let group = parse_variable_group(data)?;
    let matrix = decode_group(&group, false)?;
    let rows = matrix.rows;
    let view = matrix.view();
    let result = runtime::entropy(&[view], &config, OutputRequest::LocalAndGlobal, policy)
        .map_err(kernel_error)?;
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

/// Calculate kernel cross-entropy in nats (global only).
///
/// ``p_data`` supplies query points and may have a different row count from
/// ``q_data``. Both groups must have the same total column count. Only the Q
/// distribution is modelled.
#[pyfunction]
#[pyo3(signature = (p_data, q_data, bandwidth, kernel, workers=None, force_cpu=false))]
fn kernel_cross_entropy_global(
    p_data: &Bound<'_, PyAny>,
    q_data: &Bound<'_, PyAny>,
    bandwidth: f64,
    kernel: &str,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let p_group = parse_variable_group(p_data)?;
    let q_group = parse_variable_group(q_data)?;
    let p_matrix = decode_group(&p_group, true)?;
    let q_matrix = decode_group(&q_group, false)?;
    let p_view = p_matrix.view();
    let q_view = q_matrix.view();
    runtime::cross_entropy(&[p_view], &[q_view], &config, policy)
        .map_err(kernel_error)
        .map(|result| result.global)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kernel_cross_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_entropy_global, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_entropy_local, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_error_messages_match_python_reference() {
        assert_eq!(
            kernel_error_message(&KernelError::InvalidBandwidth { bandwidth: 0.0 }),
            "The bandwidth must be a positive number."
        );
        assert_eq!(
            kernel_error_message(&KernelError::UnsupportedKernel {
                kernel_type: "tri".into()
            }),
            "Unsupported kernel type: tri. Use 'gaussian' or 'box'."
        );
        assert_eq!(
            kernel_error_message(&KernelError::EmptyData),
            "kernel estimator requires non-empty data"
        );
        assert_eq!(
            kernel_error_message(&KernelError::EmptyQueryPoints),
            "query points must not be empty"
        );
        assert_eq!(
            kernel_error_message(&KernelError::TooFewSamples {
                n_samples: 1,
                minimum: 2
            }),
            "Gaussian kernel requires at least 2 samples, got 1"
        );
        assert_eq!(
            kernel_error_message(&KernelError::EffectiveRankZero),
            "Gaussian covariance has effective rank zero (all eigenvalues <= 1e-10), \
             data are constant or degenerate"
        );
        assert_eq!(
            kernel_error_message(&KernelError::DimensionMismatch {
                expected: 2,
                actual: 1
            }),
            "The data and at must have the same number of dimensions."
        );
        assert_eq!(
            kernel_error_message(&KernelError::NonFiniteInput { row: 3, column: 0 }),
            "data must be finite, check for nan or inf values"
        );
        assert_eq!(
            kernel_error_message(&KernelError::InvalidWorkers { workers: 0 }),
            "Invalid number of workers 0, must be -1 or > 0"
        );
    }

    #[test]
    fn kernel_config_validation_precedes_kernel_parsing() {
        let invalid_bandwidth = build_kernel_config(f64::NAN, "bad", false).unwrap_err();
        assert!(matches!(
            invalid_bandwidth,
            KernelError::InvalidBandwidth { .. }
        ));
        assert_eq!(
            kernel_error_message(&build_kernel_config(1.0, "Box", false).unwrap_err()),
            "Unsupported kernel type: Box. Use 'gaussian' or 'box'."
        );
        let boxed = build_kernel_config(2.5, "box", true).expect("box config");
        assert_eq!(boxed.kernel, KernelKind::Box);
        assert_eq!(boxed.bandwidth, 2.5);
        assert!(boxed.force_cpu);
        let gaussian = build_kernel_config(0.5, "gaussian", false).expect("gaussian config");
        assert_eq!(gaussian.kernel, KernelKind::Gaussian);
        assert!(!gaussian.force_cpu);
    }

    #[test]
    fn worker_policy_maps_requested_counts() {
        assert_eq!(parse_worker_policy(None), Ok(WorkerPolicy::Default));
        assert_eq!(parse_worker_policy(Some(-1)), Ok(WorkerPolicy::Default));
        assert_eq!(parse_worker_policy(Some(1)), Ok(WorkerPolicy::Serial));
        assert_eq!(parse_worker_policy(Some(4)), Ok(WorkerPolicy::Threads(4)));
        assert_eq!(
            parse_worker_policy(Some(0)),
            Err("Invalid number of workers 0, must be -1 or > 0".into())
        );
        assert_eq!(
            parse_worker_policy(Some(-2)),
            Err("Invalid number of workers -2, must be -1 or > 0".into())
        );
    }
}
