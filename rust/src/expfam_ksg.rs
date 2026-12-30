// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for KSG mutual, conditional mutual and transfer
//! entropies.
//!
//! Python owns descriptor preparation, parameter validation, history/max-delay
//! errors and warning precedence, `prop_time`/offset slicing, noise-seed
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
    "te.ksg.global",
    "te.ksg.local",
    "cte.ksg.global",
    "cte.ksg.local",
];

const FINITE_MESSAGE: &str = "data must be finite, check for nan or inf values";
const EMPTY_MESSAGE: &str = "KSG estimator requires non-empty data";
const TE_POSITIVE_MESSAGE: &str =
    "src_hist_len, dest_hist_len, and step_size must be positive integers.";
const CTE_POSITIVE_MESSAGE: &str =
    "src_hist_len, dest_hist_len, cond_hist_len, and step_size must be positive integers.";
const TE_HISTORY_MESSAGE: &str = "The history demanded by the source and destination data \
is greater than the length of the data and results in empty arrays.";
const CTE_HISTORY_MESSAGE: &str = "The history demanded by the source, destination, and \
condition data is greater than the length of the data and results in empty arrays.";

#[derive(Clone, Copy)]
pub(crate) enum TransferKind {
    Te,
    Cte,
}

impl TransferKind {
    pub(crate) const fn positive_message(self) -> &'static str {
        match self {
            Self::Te => TE_POSITIVE_MESSAGE,
            Self::Cte => CTE_POSITIVE_MESSAGE,
        }
    }

    pub(crate) const fn history_message(self) -> &'static str {
        match self {
            Self::Te => TE_HISTORY_MESSAGE,
            Self::Cte => CTE_HISTORY_MESSAGE,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TransferEmbedding {
    pub(crate) src_hist_len: usize,
    pub(crate) dest_hist_len: usize,
    pub(crate) cond_hist_len: usize,
    pub(crate) step_size: usize,
}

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
        ExpfamError::DimensionOverflow => "KSG input dimension arithmetic overflowed.".into(),
        ExpfamError::InvalidHistory { field, length } => {
            format!("{field} must be a positive integer, but got {length}.")
        }
        ExpfamError::InvalidStepSize { step_size } => {
            format!("step_size must be a positive integer, but got {step_size}.")
        }
        ExpfamError::MaxDelayExceedsData {
            max_delay,
            n_samples,
        } => {
            format!(
                "The embedding maximum delay {max_delay} must be smaller than \
                 the number of samples {n_samples}."
            )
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

/// Format a core expfam error with Python-compatible KSG TE/CTE history
/// messages.
fn transfer_error_message(kind: TransferKind, error: &ExpfamError) -> String {
    match error {
        ExpfamError::InvalidHistory { .. } | ExpfamError::InvalidStepSize { .. } => {
            kind.positive_message().into()
        }
        ExpfamError::MaxDelayExceedsData { .. } => kind.history_message().into(),
        _ => ksg_error_message(error),
    }
}

/// Convert a core expfam error into a Python exception with TE/CTE precedence.
fn transfer_error(kind: TransferKind, error: ExpfamError) -> PyErr {
    let message = transfer_error_message(kind, &error);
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

fn positive_history_value(value: i64, message: &'static str) -> Result<usize, &'static str> {
    if value <= 0 {
        return Err(message);
    }
    usize::try_from(value).map_err(|_| message)
}

fn positive_history(value: i64, message: &'static str) -> PyResult<usize> {
    positive_history_value(value, message).map_err(PyValueError::new_err)
}

pub(crate) fn parse_transfer_embedding(
    kind: TransferKind,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<TransferEmbedding> {
    let message = kind.positive_message();
    let src_hist_len = positive_history(src_hist_len, message)?;
    let dest_hist_len = positive_history(dest_hist_len, message)?;
    let cond_hist_len = match kind {
        TransferKind::Te => 1,
        TransferKind::Cte => positive_history(cond_hist_len, message)?,
    };
    let step_size = positive_history(step_size, message)?;
    Ok(TransferEmbedding {
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_transfer_config(
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
    kind: TransferKind,
    embedding: TransferEmbedding,
) -> PyResult<KsgConfig> {
    let config = build_ksg_config(k, ksg_id, noise_level, minkowski_p, noise_seed, force_cpu)?;
    config
        .with_embedding(
            embedding.src_hist_len,
            embedding.dest_hist_len,
            embedding.cond_hist_len,
            embedding.step_size,
        )
        .map_err(|error| transfer_error(kind, error))
}

fn embedded_rows(
    kind: TransferKind,
    rows: usize,
    embedding: TransferEmbedding,
) -> Result<usize, ExpfamError> {
    let max_hist = match kind {
        TransferKind::Te => embedding.src_hist_len.max(embedding.dest_hist_len),
        TransferKind::Cte => embedding
            .src_hist_len
            .max(embedding.dest_hist_len)
            .max(embedding.cond_hist_len),
    };
    let max_delay = max_hist
        .checked_mul(embedding.step_size)
        .ok_or(ExpfamError::DimensionOverflow)?;
    if max_delay >= rows {
        return Err(ExpfamError::MaxDelayExceedsData {
            max_delay,
            n_samples: rows,
        });
    }
    Ok((rows - max_delay).div_ceil(embedding.step_size))
}

fn decode_te(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix)> {
    let source_group = parse_variable_group(source)?;
    let dest_group = parse_variable_group(destination)?;
    Ok((
        decode_ksg_group(&source_group)?,
        decode_ksg_group(&dest_group)?,
    ))
}

fn decode_cte(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix, ContinuousMatrix)> {
    let source_group = parse_variable_group(source)?;
    let dest_group = parse_variable_group(destination)?;
    let cond_group = parse_variable_group(condition)?;
    Ok((
        decode_ksg_group(&source_group)?,
        decode_ksg_group(&dest_group)?,
        decode_ksg_group(&cond_group)?,
    ))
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

/// Calculate KSG transfer entropy in nats (global only) with runtime histories.
///
/// ``source`` and ``destination`` are continuous variable-group descriptors.
/// Each may be a 1D strided array, a C-contiguous 2D array or a tuple group
/// concatenated by columns. ``workers=None`` or ``-1`` uses the default core
/// pool, ``workers=1`` forces serial evaluation and ``workers=n`` selects a
/// scoped pool of ``n`` threads.
#[pyfunction]
#[pyo3(signature = (source, destination, k, ksg_id, noise_level, minkowski_p, src_hist_len, dest_hist_len, step_size, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_te_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let embedding =
        parse_transfer_embedding(TransferKind::Te, src_hist_len, dest_hist_len, 1, step_size)?;
    let config = build_transfer_config(
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Te,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix) = decode_te(source, destination)?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    runtime::ksg_te(
        &source_views,
        &dest_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Te, error))
    .map(|result| result.global)
}

/// Calculate scaled local KSG transfer entropy values and return the scaled
/// global value. The local output has ``S = ceil((n - max_delay) / step_size)``
/// entries.
#[pyfunction]
#[pyo3(signature = (source, destination, k, ksg_id, noise_level, minkowski_p, src_hist_len, dest_hist_len, step_size, noise_seed, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_te_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    noise_seed: Option<u64>,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let embedding =
        parse_transfer_embedding(TransferKind::Te, src_hist_len, dest_hist_len, 1, step_size)?;
    let config = build_transfer_config(
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Te,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix) = decode_te(source, destination)?;
    let rows = embedded_rows(TransferKind::Te, source_matrix.rows, embedding)
        .map_err(|error| transfer_error(TransferKind::Te, error))?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    let result = runtime::ksg_te(
        &source_views,
        &dest_views,
        &config,
        OutputRequest::LocalAndGlobal,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Te, error))?;
    finish_local(result, rows, local_ptr, scale)
}

/// Calculate KSG conditional transfer entropy in nats (global only) with
/// runtime histories.
///
/// ``source``, ``destination`` and ``condition`` are continuous variable-group
/// descriptors. All blocks must share the same row count.
#[pyfunction]
#[pyo3(signature = (source, destination, condition, k, ksg_id, noise_level, minkowski_p, src_hist_len, dest_hist_len, cond_hist_len, step_size, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_cte_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let embedding = parse_transfer_embedding(
        TransferKind::Cte,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    )?;
    let config = build_transfer_config(
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Cte,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix, cond_matrix) = decode_cte(source, destination, condition)?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    let cond_views = [cond_matrix.view()];
    runtime::ksg_cte(
        &source_views,
        &dest_views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Cte, error))
    .map(|result| result.global)
}

/// Calculate scaled local KSG conditional transfer entropy values and return
/// the scaled global value. The local output has
/// ``S = ceil((n - max_delay) / step_size)`` entries.
#[pyfunction]
#[pyo3(signature = (source, destination, condition, k, ksg_id, noise_level, minkowski_p, src_hist_len, dest_hist_len, cond_hist_len, step_size, noise_seed, local_ptr, scale, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn ksg_cte_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    k: usize,
    ksg_id: i64,
    noise_level: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    noise_seed: Option<u64>,
    local_ptr: usize,
    scale: f64,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let embedding = parse_transfer_embedding(
        TransferKind::Cte,
        src_hist_len,
        dest_hist_len,
        cond_hist_len,
        step_size,
    )?;
    let config = build_transfer_config(
        k,
        ksg_id,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Cte,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix, cond_matrix) = decode_cte(source, destination, condition)?;
    let rows = embedded_rows(TransferKind::Cte, source_matrix.rows, embedding)
        .map_err(|error| transfer_error(TransferKind::Cte, error))?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    let cond_views = [cond_matrix.view()];
    let result = runtime::ksg_cte(
        &source_views,
        &dest_views,
        &cond_views,
        &config,
        OutputRequest::LocalAndGlobal,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Cte, error))?;
    finish_local(result, rows, local_ptr, scale)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ksg_cmi_global, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_cmi_local, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_cte_global, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_cte_local, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_mi_global, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_mi_local, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_te_global, module)?)?;
    module.add_function(wrap_pyfunction!(ksg_te_local, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capabilities_cover_ksg_mi_cmi_te_and_cte_global_and_local() {
        assert_eq!(
            CAPABILITIES,
            &[
                "mi.ksg.global",
                "mi.ksg.local",
                "cmi.ksg.global",
                "cmi.ksg.local",
                "te.ksg.global",
                "te.ksg.local",
                "cte.ksg.global",
                "cte.ksg.local",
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
        assert_eq!(
            ksg_error_message(&ExpfamError::DimensionOverflow),
            "KSG input dimension arithmetic overflowed."
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::InvalidHistory {
                field: "src_hist_len",
                length: 0,
            }),
            "src_hist_len must be a positive integer, but got 0."
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::InvalidStepSize { step_size: 0 }),
            "step_size must be a positive integer, but got 0."
        );
        assert_eq!(
            ksg_error_message(&ExpfamError::MaxDelayExceedsData {
                max_delay: 4,
                n_samples: 4,
            }),
            "The embedding maximum delay 4 must be smaller than the number of samples 4."
        );
    }

    #[test]
    fn transfer_error_messages_match_python_reference() {
        let invalid = ExpfamError::InvalidHistory {
            field: "src_hist_len",
            length: 0,
        };
        assert_eq!(
            transfer_error_message(TransferKind::Te, &invalid),
            TE_POSITIVE_MESSAGE
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, &invalid),
            CTE_POSITIVE_MESSAGE
        );
        let invalid_step = ExpfamError::InvalidStepSize { step_size: 0 };
        assert_eq!(
            transfer_error_message(TransferKind::Te, &invalid_step),
            TE_POSITIVE_MESSAGE
        );
        let too_long = ExpfamError::MaxDelayExceedsData {
            max_delay: 4,
            n_samples: 4,
        };
        assert_eq!(
            transfer_error_message(TransferKind::Te, &too_long),
            TE_HISTORY_MESSAGE
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, &too_long),
            CTE_HISTORY_MESSAGE
        );
        assert_eq!(
            transfer_error_message(
                TransferKind::Te,
                &ExpfamError::InsufficientSelfSamples { k: 4, n_samples: 4 },
            ),
            "KSG self-queries require k < number of samples (k=4, samples=4)."
        );
    }

    #[test]
    fn embedding_parsing_and_rows_match_core_convention() {
        let te = parse_transfer_embedding(TransferKind::Te, 2, 1, 99, 2).expect("valid TE");
        assert_eq!(
            (
                te.src_hist_len,
                te.dest_hist_len,
                te.cond_hist_len,
                te.step_size,
            ),
            (2, 1, 1, 2)
        );
        assert_eq!(embedded_rows(TransferKind::Te, 11, te).unwrap(), 4);
        let cte = parse_transfer_embedding(TransferKind::Cte, 1, 2, 3, 2).expect("valid CTE");
        assert_eq!(
            (
                cte.src_hist_len,
                cte.dest_hist_len,
                cte.cond_hist_len,
                cte.step_size,
            ),
            (1, 2, 3, 2)
        );
        assert_eq!(embedded_rows(TransferKind::Cte, 12, cte).unwrap(), 3);
        assert_eq!(
            positive_history_value(0, TE_POSITIVE_MESSAGE),
            Err(TE_POSITIVE_MESSAGE)
        );
        assert_eq!(
            positive_history_value(-1, CTE_POSITIVE_MESSAGE),
            Err(CTE_POSITIVE_MESSAGE)
        );
        assert!(matches!(
            embedded_rows(TransferKind::Te, 4, te),
            Err(ExpfamError::MaxDelayExceedsData { .. })
        ));
        assert!(matches!(
            embedded_rows(TransferKind::Cte, 5, cte),
            Err(ExpfamError::MaxDelayExceedsData { .. })
        ));
    }
}
