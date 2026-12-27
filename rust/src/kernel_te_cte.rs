// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for kernel transfer and conditional transfer entropy.
//!
//! Python owns descriptor preparation, bandwidth/kernel/worker validation,
//! history/max-delay error and warning precedence, `prop_time`/offset slicing,
//! dimension fallback policy and base scaling. This module decodes borrowed
//! continuous variable-group descriptors into row-major `f64` matrices, calls
//! the core runtime-dimensional TE/CTE APIs (dynamic embedding included) and
//! writes scaled locals through the shared output helper. No Python values are
//! scanned, copied or cast, and no TE/CTE formula is duplicated here.

use infomeasure::estimators::approaches::kernel::KernelError;
use infomeasure::estimators::approaches::kernel::runtime::{
    self, EmbeddingSpec, OutputRequest, WorkerPolicy,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{output_error, parse_variable_group};
use crate::continuous::ContinuousMatrix;
use crate::kernel_entropy::{
    build_kernel_config, decode_group, kernel_error, kernel_error_message, parse_worker_policy,
};
use crate::output::write_scaled_local_slice;

pub(crate) const CAPABILITIES: &[&str] = &[
    "te.kernel.global",
    "te.kernel.local",
    "cte.kernel.global",
    "cte.kernel.local",
];

const TE_POSITIVE_MESSAGE: &str =
    "src_hist_len, dest_hist_len, and step_size must be positive integers.";
const CTE_POSITIVE_MESSAGE: &str =
    "src_hist_len, dest_hist_len, cond_hist_len, and step_size must be positive integers.";
const TE_HISTORY_MESSAGE: &str = "The history demanded by the source and destination data \
is greater than the length of the data and results in empty arrays.";
const CTE_HISTORY_MESSAGE: &str = "The history demanded by the source, destination, and \
condition data is greater than the length of the data and results in empty arrays.";

#[derive(Clone, Copy)]
enum TransferKind {
    Te,
    Cte,
}

impl TransferKind {
    const fn positive_message(self) -> &'static str {
        match self {
            Self::Te => TE_POSITIVE_MESSAGE,
            Self::Cte => CTE_POSITIVE_MESSAGE,
        }
    }

    const fn history_message(self) -> &'static str {
        match self {
            Self::Te => TE_HISTORY_MESSAGE,
            Self::Cte => CTE_HISTORY_MESSAGE,
        }
    }
}

/// Format a core kernel error with Python-compatible TE/CTE history messages.
fn transfer_error_message(kind: TransferKind, error: &KernelError) -> String {
    match error {
        KernelError::InvalidHistory { .. } => kind.positive_message().into(),
        KernelError::HistoryOverflow | KernelError::HistoryTooLong { .. } => {
            kind.history_message().into()
        }
        _ => kernel_error_message(error),
    }
}

/// Convert a core kernel error into a Python exception with TE/CTE precedence.
fn transfer_error(kind: TransferKind, error: KernelError) -> PyErr {
    let message = transfer_error_message(kind, &error);
    if matches!(&error, KernelError::WorkerPoolFailed { .. }) {
        PyRuntimeError::new_err(message)
    } else {
        PyValueError::new_err(message)
    }
}

fn positive_history_value(value: i64, message: &'static str) -> Result<usize, &'static str> {
    if value <= 0 {
        return Err(message);
    }
    usize::try_from(value).map_err(|_| message)
}

fn positive_history(value: i64, message: &'static str) -> PyResult<usize> {
    positive_history_value(value, message).map_err(PyValueError::new_err)
}

fn parse_te_embedding(
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<EmbeddingSpec> {
    let src_hist = positive_history(src_hist_len, TE_POSITIVE_MESSAGE)?;
    let dest_hist = positive_history(dest_hist_len, TE_POSITIVE_MESSAGE)?;
    let step = positive_history(step_size, TE_POSITIVE_MESSAGE)?;
    EmbeddingSpec::te(src_hist, dest_hist, step)
        .map_err(|error| transfer_error(TransferKind::Te, error))
}

fn parse_cte_embedding(
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<EmbeddingSpec> {
    let src_hist = positive_history(src_hist_len, CTE_POSITIVE_MESSAGE)?;
    let dest_hist = positive_history(dest_hist_len, CTE_POSITIVE_MESSAGE)?;
    let cond_hist = positive_history(cond_hist_len, CTE_POSITIVE_MESSAGE)?;
    let step = positive_history(step_size, CTE_POSITIVE_MESSAGE)?;
    EmbeddingSpec::cte(src_hist, dest_hist, cond_hist, step)
        .map_err(|error| transfer_error(TransferKind::Cte, error))
}

fn embedded_rows(
    kind: TransferKind,
    rows: usize,
    embedding: EmbeddingSpec,
) -> Result<usize, KernelError> {
    let max_hist = match kind {
        TransferKind::Te => embedding.src_hist.max(embedding.dest_hist),
        TransferKind::Cte => embedding
            .src_hist
            .max(embedding.dest_hist)
            .max(embedding.cond_hist),
    };
    let max_delay = max_hist
        .checked_mul(embedding.step)
        .ok_or(KernelError::HistoryOverflow)?;
    if max_delay >= rows {
        return Err(KernelError::HistoryTooLong {
            n_samples: rows,
            max_delay,
        });
    }
    Ok((rows - max_delay).div_ceil(embedding.step))
}

fn finish_local(
    result: runtime::MeasureResult,
    rows: usize,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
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

fn decode_te(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix)> {
    let source_group = parse_variable_group(source)?;
    let dest_group = parse_variable_group(destination)?;
    let source_matrix = decode_group(&source_group, false)?;
    let dest_matrix = decode_group(&dest_group, false)?;
    Ok((source_matrix, dest_matrix))
}

fn decode_cte(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix, ContinuousMatrix)> {
    let source_group = parse_variable_group(source)?;
    let dest_group = parse_variable_group(destination)?;
    let cond_group = parse_variable_group(condition)?;
    let source_matrix = decode_group(&source_group, false)?;
    let dest_matrix = decode_group(&dest_group, false)?;
    let cond_matrix = decode_group(&cond_group, false)?;
    Ok((source_matrix, dest_matrix, cond_matrix))
}

fn parse_groups_control(
    workers: Option<i64>,
    bandwidth: f64,
    kernel: &str,
    force_cpu: bool,
) -> PyResult<(runtime::KernelConfig, WorkerPolicy)> {
    let config = build_kernel_config(bandwidth, kernel, force_cpu).map_err(kernel_error)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    Ok((config, policy))
}

/// Calculate transfer entropy in nats (global only) with runtime histories.
///
/// ``source`` and ``destination`` are continuous variable-group descriptors;
/// each may be a 1D strided array, a C-contiguous 2D array or a tuple group
/// concatenated by columns. ``workers=None`` or ``-1`` uses the default core
/// pool, ``workers=1`` forces serial evaluation and ``workers=n`` selects a
/// scoped pool of ``n`` threads.
#[pyfunction]
#[pyo3(signature = (source, destination, src_hist_len, dest_hist_len, step_size, bandwidth, kernel, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_te_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    bandwidth: f64,
    kernel: &str,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let (config, policy) = parse_groups_control(workers, bandwidth, kernel, force_cpu)?;
    let embedding = parse_te_embedding(src_hist_len, dest_hist_len, step_size)?;
    let (source_matrix, dest_matrix) = decode_te(source, destination)?;
    runtime::transfer_entropy(
        source_matrix.view(),
        dest_matrix.view(),
        embedding,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Te, error))
    .map(|result| result.global)
}

/// Calculate scaled local transfer entropy values and return the scaled global.
#[pyfunction]
#[pyo3(signature = (source, destination, src_hist_len, dest_hist_len, step_size, bandwidth, kernel, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_te_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    bandwidth: f64,
    kernel: &str,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let (config, policy) = parse_groups_control(workers, bandwidth, kernel, force_cpu)?;
    let embedding = parse_te_embedding(src_hist_len, dest_hist_len, step_size)?;
    let (source_matrix, dest_matrix) = decode_te(source, destination)?;
    let result = runtime::transfer_entropy(
        source_matrix.view(),
        dest_matrix.view(),
        embedding,
        &config,
        OutputRequest::LocalAndGlobal,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Te, error))?;
    let rows = embedded_rows(TransferKind::Te, source_matrix.rows, embedding)
        .map_err(|error| transfer_error(TransferKind::Te, error))?;
    finish_local(result, rows, local_ptr, scale)
}

/// Calculate conditional transfer entropy in nats (global only) with runtime
/// histories.
///
/// ``source``, ``destination`` and ``condition`` are continuous variable-group
/// descriptors. All blocks must share the same row count.
#[pyfunction]
#[pyo3(signature = (source, destination, condition, src_hist_len, dest_hist_len, cond_hist_len, step_size, bandwidth, kernel, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_cte_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    bandwidth: f64,
    kernel: &str,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let (config, policy) = parse_groups_control(workers, bandwidth, kernel, force_cpu)?;
    let embedding = parse_cte_embedding(src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let (source_matrix, dest_matrix, cond_matrix) = decode_cte(source, destination, condition)?;
    runtime::conditional_transfer_entropy(
        source_matrix.view(),
        dest_matrix.view(),
        cond_matrix.view(),
        embedding,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Cte, error))
    .map(|result| result.global)
}

/// Calculate scaled local conditional transfer entropy values and return the
/// scaled global.
#[pyfunction]
#[pyo3(signature = (source, destination, condition, src_hist_len, dest_hist_len, cond_hist_len, step_size, bandwidth, kernel, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn kernel_cte_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    bandwidth: f64,
    kernel: &str,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let (config, policy) = parse_groups_control(workers, bandwidth, kernel, force_cpu)?;
    let embedding = parse_cte_embedding(src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let (source_matrix, dest_matrix, cond_matrix) = decode_cte(source, destination, condition)?;
    let result = runtime::conditional_transfer_entropy(
        source_matrix.view(),
        dest_matrix.view(),
        cond_matrix.view(),
        embedding,
        &config,
        OutputRequest::LocalAndGlobal,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Cte, error))?;
    let rows = embedded_rows(TransferKind::Cte, source_matrix.rows, embedding)
        .map_err(|error| transfer_error(TransferKind::Cte, error))?;
    finish_local(result, rows, local_ptr, scale)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(kernel_cte_global, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_cte_local, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_te_global, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_te_local, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_cover_te_and_cte_global_and_local() {
        assert_eq!(
            CAPABILITIES,
            &[
                "te.kernel.global",
                "te.kernel.local",
                "cte.kernel.global",
                "cte.kernel.local",
            ]
        );
    }

    #[test]
    fn history_error_messages_match_python_reference() {
        let te_too_long = KernelError::HistoryTooLong {
            n_samples: 4,
            max_delay: 4,
        };
        let cte_too_long = te_too_long.clone();
        assert_eq!(
            transfer_error_message(TransferKind::Te, &te_too_long),
            TE_HISTORY_MESSAGE
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, &cte_too_long),
            CTE_HISTORY_MESSAGE
        );
        let overflow = KernelError::HistoryOverflow;
        assert_eq!(
            transfer_error_message(TransferKind::Te, &overflow),
            TE_HISTORY_MESSAGE
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, &overflow),
            CTE_HISTORY_MESSAGE
        );
        let invalid = KernelError::InvalidHistory {
            src_hist: 0,
            dest_hist: 1,
            cond_hist: 0,
            step: 1,
        };
        assert_eq!(
            transfer_error_message(TransferKind::Te, &invalid),
            TE_POSITIVE_MESSAGE
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, &invalid),
            CTE_POSITIVE_MESSAGE
        );
        let nonfinite = KernelError::NonFiniteInput { row: 0, column: 1 };
        assert_eq!(
            transfer_error_message(TransferKind::Cte, &nonfinite),
            "data must be finite, check for nan or inf values"
        );
    }

    #[test]
    fn embedding_parsing_validates_positive_history_and_computes_rows() {
        let te = parse_te_embedding(2, 1, 2).expect("valid TE embedding");
        assert_eq!(
            (te.src_hist, te.dest_hist, te.cond_hist, te.step),
            (2, 1, 0, 2)
        );
        assert_eq!(embedded_rows(TransferKind::Te, 11, te).unwrap(), 4);
        let cte = parse_cte_embedding(1, 2, 3, 2).expect("valid CTE embedding");
        assert_eq!(
            (cte.src_hist, cte.dest_hist, cte.cond_hist, cte.step),
            (1, 2, 3, 2)
        );
        assert_eq!(embedded_rows(TransferKind::Cte, 12, cte).unwrap(), 3);

        for value in [0, -1] {
            assert_eq!(
                positive_history_value(value, TE_POSITIVE_MESSAGE),
                Err(TE_POSITIVE_MESSAGE)
            );
            assert_eq!(
                positive_history_value(value, CTE_POSITIVE_MESSAGE),
                Err(CTE_POSITIVE_MESSAGE)
            );
        }
        assert!(matches!(
            embedded_rows(TransferKind::Te, 4, te),
            Err(KernelError::HistoryTooLong { .. })
        ));
        assert!(matches!(
            embedded_rows(TransferKind::Cte, 5, cte),
            Err(KernelError::HistoryTooLong { .. })
        ));
    }
}
