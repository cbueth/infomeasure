// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for Rényi and Tsallis transfer and conditional
//! transfer entropy.
//!
//! Python owns descriptor preparation, parameter validation, history and
//! max-delay errors, warning precedence, `prop_time`/offset slicing,
//! noise-seed derivation, fallback decisions and exceptions. This module
//! decodes borrowed continuous descriptors into row-major `f64` matrices and
//! calls the core runtime-dimensional exponential-family TE/CTE API once per
//! measure. All four operations are global only and the core receives
//! `OutputRequest::GlobalOnly`. Native noise is configured on the core config
//! and applied once at measure entry before embedding.

use infomeasure::estimators::approaches::expfam::runtime::{
    self, ExpfamError, OutputRequest, RenyiConfig, TsallisConfig,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::parse_variable_group;
use crate::continuous::ContinuousMatrix;
use crate::expfam_kl::parse_worker_policy;
use crate::expfam_ksg::{TransferEmbedding, TransferKind, parse_transfer_embedding};
use crate::expfam_renyi_tsallis::{InputRole, decode_group, expfam_error, expfam_error_message};

pub(crate) const CAPABILITIES: &[&str] = &[
    "te.renyi.global",
    "cte.renyi.global",
    "te.tsallis.global",
    "cte.tsallis.global",
];

fn transfer_error_message(kind: TransferKind, family: &str, error: &ExpfamError) -> String {
    match error {
        ExpfamError::InvalidHistory { .. } | ExpfamError::InvalidStepSize { .. } => {
            kind.positive_message().into()
        }
        ExpfamError::MaxDelayExceedsData { .. } => kind.history_message().into(),
        ExpfamError::DimensionOverflow => {
            format!("{family} input dimension arithmetic overflowed.")
        }
        _ => expfam_error_message(error, family),
    }
}

fn transfer_error(kind: TransferKind, family: &str, error: ExpfamError) -> PyErr {
    let message = transfer_error_message(kind, family, &error);
    match error {
        ExpfamError::WorkerPoolFailed { .. } | ExpfamError::RandomSourceFailed { .. } => {
            PyRuntimeError::new_err(message)
        }
        _ => PyValueError::new_err(message),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_renyi_transfer_config(
    k: usize,
    alpha: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
    kind: TransferKind,
    embedding: TransferEmbedding,
) -> PyResult<RenyiConfig> {
    let family = "Renyi";
    let config = RenyiConfig::new(k, alpha).map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_base(base)
        .map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_noise(noise_level, noise_seed)
        .map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_minkowski_p(minkowski_p)
        .map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_embedding(
            embedding.src_hist_len,
            embedding.dest_hist_len,
            embedding.cond_hist_len,
            embedding.step_size,
        )
        .map_err(|error| transfer_error(kind, family, error))?;
    Ok(config.with_force_cpu(force_cpu))
}

#[allow(clippy::too_many_arguments)]
fn build_tsallis_transfer_config(
    k: usize,
    q: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
    kind: TransferKind,
    embedding: TransferEmbedding,
) -> PyResult<TsallisConfig> {
    let family = "Tsallis";
    let config = TsallisConfig::new(k, q).map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_base(base)
        .map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_noise(noise_level, noise_seed)
        .map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_minkowski_p(minkowski_p)
        .map_err(|error| expfam_error(error, family))?;
    let config = config
        .with_embedding(
            embedding.src_hist_len,
            embedding.dest_hist_len,
            embedding.cond_hist_len,
            embedding.step_size,
        )
        .map_err(|error| transfer_error(kind, family, error))?;
    Ok(config.with_force_cpu(force_cpu))
}

fn decode_te(
    source: &Bound<'_, PyAny>,
    dest: &Bound<'_, PyAny>,
    family: &str,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix)> {
    let source_group = parse_variable_group(source)?;
    let dest_group = parse_variable_group(dest)?;
    let source_matrix = decode_group(&source_group, InputRole::Entropy, family)?;
    let dest_matrix = decode_group(&dest_group, InputRole::Entropy, family)?;
    Ok((source_matrix, dest_matrix))
}

fn decode_cte(
    source: &Bound<'_, PyAny>,
    dest: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    family: &str,
) -> PyResult<(ContinuousMatrix, ContinuousMatrix, ContinuousMatrix)> {
    let source_group = parse_variable_group(source)?;
    let dest_group = parse_variable_group(dest)?;
    let cond_group = parse_variable_group(condition)?;
    let source_matrix = decode_group(&source_group, InputRole::Entropy, family)?;
    let dest_matrix = decode_group(&dest_group, InputRole::Entropy, family)?;
    let cond_matrix = decode_group(&cond_group, InputRole::Entropy, family)?;
    Ok((source_matrix, dest_matrix, cond_matrix))
}

/// Calculate Rényi transfer entropy in the requested base (global only).
///
/// ``source`` and ``destination`` are continuous variable-group descriptors.
/// Native noise is applied once at measure entry before embedding.
#[pyfunction]
#[pyo3(signature = (source, destination, k, alpha, base, minkowski_p, src_hist_len, dest_hist_len, step_size, noise_level, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn renyi_te_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    k: usize,
    alpha: f64,
    base: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    noise_level: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let embedding =
        parse_transfer_embedding(TransferKind::Te, src_hist_len, dest_hist_len, 1, step_size)?;
    let config = build_renyi_transfer_config(
        k,
        alpha,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Te,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix) = decode_te(source, destination, "Renyi")?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    runtime::renyi_te(
        &source_views,
        &dest_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Te, "Renyi", error))
    .map(|result| result.global)
}

/// Calculate Rényi conditional transfer entropy in the requested base
/// (global only).
#[pyfunction]
#[pyo3(signature = (source, destination, condition, k, alpha, base, minkowski_p, src_hist_len, dest_hist_len, cond_hist_len, step_size, noise_level, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn renyi_cte_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    k: usize,
    alpha: f64,
    base: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    noise_level: f64,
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
    let config = build_renyi_transfer_config(
        k,
        alpha,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Cte,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix, cond_matrix) =
        decode_cte(source, destination, condition, "Renyi")?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    let cond_views = [cond_matrix.view()];
    runtime::renyi_cte(
        &source_views,
        &dest_views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Cte, "Renyi", error))
    .map(|result| result.global)
}

/// Calculate Tsallis transfer entropy in the requested base (global only).
///
/// For ``q != 1`` the core ignores the base and returns the natural value.
#[pyfunction]
#[pyo3(signature = (source, destination, k, q, base, minkowski_p, src_hist_len, dest_hist_len, step_size, noise_level, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn tsallis_te_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    k: usize,
    q: f64,
    base: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    noise_level: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let embedding =
        parse_transfer_embedding(TransferKind::Te, src_hist_len, dest_hist_len, 1, step_size)?;
    let config = build_tsallis_transfer_config(
        k,
        q,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Te,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix) = decode_te(source, destination, "Tsallis")?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    runtime::tsallis_te(
        &source_views,
        &dest_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Te, "Tsallis", error))
    .map(|result| result.global)
}

/// Calculate Tsallis conditional transfer entropy in the requested base
/// (global only). For ``q != 1`` the core ignores the base and returns the
/// natural value.
#[pyfunction]
#[pyo3(signature = (source, destination, condition, k, q, base, minkowski_p, src_hist_len, dest_hist_len, cond_hist_len, step_size, noise_level, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn tsallis_cte_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    k: usize,
    q: f64,
    base: f64,
    minkowski_p: f64,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    noise_level: f64,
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
    let config = build_tsallis_transfer_config(
        k,
        q,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
        TransferKind::Cte,
        embedding,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let (source_matrix, dest_matrix, cond_matrix) =
        decode_cte(source, destination, condition, "Tsallis")?;
    let source_views = [source_matrix.view()];
    let dest_views = [dest_matrix.view()];
    let cond_views = [cond_matrix.view()];
    runtime::tsallis_cte(
        &source_views,
        &dest_views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| transfer_error(TransferKind::Cte, "Tsallis", error))
    .map(|result| result.global)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(renyi_cte_global, module)?)?;
    module.add_function(wrap_pyfunction!(renyi_te_global, module)?)?;
    module.add_function(wrap_pyfunction!(tsallis_cte_global, module)?)?;
    module.add_function(wrap_pyfunction!(tsallis_te_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expfam_renyi_tsallis::expfam_error_message;

    #[test]
    fn capabilities_cover_renyi_and_tsallis_transfer_global() {
        assert_eq!(
            CAPABILITIES,
            &[
                "te.renyi.global",
                "cte.renyi.global",
                "te.tsallis.global",
                "cte.tsallis.global",
            ]
        );
    }

    #[test]
    fn transfer_error_messages_match_python_reference() {
        let invalid = ExpfamError::InvalidHistory {
            field: "src_hist_len",
            length: 0,
        };
        assert_eq!(
            transfer_error_message(TransferKind::Te, "Renyi", &invalid),
            TransferKind::Te.positive_message()
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, "Tsallis", &invalid),
            TransferKind::Cte.positive_message()
        );
        let invalid_step = ExpfamError::InvalidStepSize { step_size: 0 };
        assert_eq!(
            transfer_error_message(TransferKind::Te, "Tsallis", &invalid_step),
            TransferKind::Te.positive_message()
        );
        let too_long = ExpfamError::MaxDelayExceedsData {
            max_delay: 4,
            n_samples: 4,
        };
        assert_eq!(
            transfer_error_message(TransferKind::Te, "Renyi", &too_long),
            TransferKind::Te.history_message()
        );
        assert_eq!(
            transfer_error_message(TransferKind::Cte, "Renyi", &too_long),
            TransferKind::Cte.history_message()
        );
        assert_eq!(
            transfer_error_message(TransferKind::Te, "Renyi", &ExpfamError::DimensionOverflow),
            "Renyi input dimension arithmetic overflowed."
        );
        assert_eq!(
            transfer_error_message(
                TransferKind::Te,
                "Tsallis",
                &ExpfamError::InvalidNoise { noise_level: -0.1 },
            ),
            "The noise level must be finite and non-negative, got -0.1."
        );
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidAlpha { alpha: 0.0 }, "Renyi"),
            "The Renyi parameter must be a positive number."
        );
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidQ { q: -1.0 }, "Tsallis"),
            "The Tsallis parameter ``q`` must be a positive number."
        );
    }
}
