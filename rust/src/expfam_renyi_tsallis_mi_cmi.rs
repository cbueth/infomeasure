// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin native binding for Rényi and Tsallis mutual and conditional mutual
//! information.
//!
//! Python owns descriptor preparation, parameter validation, base policy,
//! noise-seed derivation, fallback decisions and exceptions. This module
//! decodes borrowed continuous descriptors into row-major `f64` matrices and
//! calls the core runtime-dimensional exponential-family API once per measure.
//! All four operations are global only and the core receives
//! `OutputRequest::GlobalOnly`. Native noise is configured on the core config
//! and applied once at measure entry by the core.

use infomeasure::estimators::approaches::expfam::runtime::{
    self, OutputRequest, RenyiConfig, TsallisConfig,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::{parse_variable_group, parse_variable_groups};
use crate::continuous::ContinuousMatrix;
use crate::descriptor::RawGroup;
use crate::expfam_kl::parse_worker_policy;
use crate::expfam_renyi_tsallis::{InputRole, decode_group, expfam_error};

pub(crate) const CAPABILITIES: &[&str] = &[
    "mi.renyi.global",
    "cmi.renyi.global",
    "mi.tsallis.global",
    "cmi.tsallis.global",
];

fn build_renyi_measure_config(
    k: usize,
    alpha: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
) -> PyResult<RenyiConfig> {
    let config = RenyiConfig::new(k, alpha).map_err(|error| expfam_error(error, "Renyi"))?;
    let config = config
        .with_base(base)
        .map_err(|error| expfam_error(error, "Renyi"))?;
    let config = config
        .with_noise(noise_level, noise_seed)
        .map_err(|error| expfam_error(error, "Renyi"))?;
    let config = config
        .with_minkowski_p(minkowski_p)
        .map_err(|error| expfam_error(error, "Renyi"))?;
    Ok(config.with_force_cpu(force_cpu))
}

fn build_tsallis_measure_config(
    k: usize,
    q: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    force_cpu: bool,
) -> PyResult<TsallisConfig> {
    let config = TsallisConfig::new(k, q).map_err(|error| expfam_error(error, "Tsallis"))?;
    let config = config
        .with_base(base)
        .map_err(|error| expfam_error(error, "Tsallis"))?;
    let config = config
        .with_noise(noise_level, noise_seed)
        .map_err(|error| expfam_error(error, "Tsallis"))?;
    let config = config
        .with_minkowski_p(minkowski_p)
        .map_err(|error| expfam_error(error, "Tsallis"))?;
    Ok(config.with_force_cpu(force_cpu))
}

fn decode_groups(groups: &[RawGroup], family: &str) -> PyResult<Vec<ContinuousMatrix>> {
    groups
        .iter()
        .map(|group| decode_group(group, InputRole::Entropy, family))
        .collect()
}

/// Calculate Rényi mutual information in nats (global only).
///
/// ``variables`` is a tuple of one descriptor group per data variable. Both
/// the per-variable and joint entropy spaces may use at most 32 dimensions.
#[pyfunction]
#[pyo3(signature = (variables, k, alpha, base, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn renyi_mi_global(
    variables: &Bound<'_, PyAny>,
    k: usize,
    alpha: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_renyi_measure_config(
        k,
        alpha,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(variables)?;
    let matrices = decode_groups(&groups, "Renyi")?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    runtime::renyi_mi(&views, &config, OutputRequest::GlobalOnly, policy)
        .map_err(|error| expfam_error(error, "Renyi"))
        .map(|result| result.global)
}

/// Calculate Rényi conditional mutual information in nats (global only).
///
/// ``data`` is a tuple of one descriptor group per data variable and ``cond``
/// is the conditioning descriptor group. The combined data and conditioning
/// space may use at most 32 dimensions.
#[pyfunction]
#[pyo3(signature = (data, cond, k, alpha, base, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn renyi_cmi_global(
    data: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    k: usize,
    alpha: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config = build_renyi_measure_config(
        k,
        alpha,
        base,
        noise_level,
        minkowski_p,
        noise_seed,
        force_cpu,
    )?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(data)?;
    let cond_group = parse_variable_group(cond)?;
    let matrices = decode_groups(&groups, "Renyi")?;
    let cond_matrix = decode_group(&cond_group, InputRole::Entropy, "Renyi")?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let cond_view = cond_matrix.view();
    let cond_views = [cond_view];
    runtime::renyi_cmi(
        &views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| expfam_error(error, "Renyi"))
    .map(|result| result.global)
}

/// Calculate Tsallis mutual information in nats (global only).
///
/// ``variables`` is a tuple of one descriptor group per data variable. Both
/// the per-variable and joint entropy spaces may use at most 32 dimensions.
/// For ``q != 1`` the core ignores the base and returns the natural value.
#[pyfunction]
#[pyo3(signature = (variables, k, q, base, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn tsallis_mi_global(
    variables: &Bound<'_, PyAny>,
    k: usize,
    q: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config =
        build_tsallis_measure_config(k, q, base, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(variables)?;
    let matrices = decode_groups(&groups, "Tsallis")?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    runtime::tsallis_mi(&views, &config, OutputRequest::GlobalOnly, policy)
        .map_err(|error| expfam_error(error, "Tsallis"))
        .map(|result| result.global)
}

/// Calculate Tsallis conditional mutual information in nats (global only).
///
/// ``data`` is a tuple of one descriptor group per data variable and ``cond``
/// is the conditioning descriptor group. The combined data and conditioning
/// space may use at most 32 dimensions. For ``q != 1`` the core ignores the
/// base and returns the natural value.
#[pyfunction]
#[pyo3(signature = (data, cond, k, q, base, noise_level, minkowski_p, noise_seed=None, workers=None, force_cpu=false))]
#[allow(clippy::too_many_arguments)]
fn tsallis_cmi_global(
    data: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    k: usize,
    q: f64,
    base: f64,
    noise_level: f64,
    minkowski_p: f64,
    noise_seed: Option<u64>,
    workers: Option<i64>,
    force_cpu: bool,
) -> PyResult<f64> {
    let config =
        build_tsallis_measure_config(k, q, base, noise_level, minkowski_p, noise_seed, force_cpu)?;
    let policy = parse_worker_policy(workers).map_err(PyValueError::new_err)?;
    let groups = parse_variable_groups(data)?;
    let cond_group = parse_variable_group(cond)?;
    let matrices = decode_groups(&groups, "Tsallis")?;
    let cond_matrix = decode_group(&cond_group, InputRole::Entropy, "Tsallis")?;
    let views: Vec<_> = matrices.iter().map(ContinuousMatrix::view).collect();
    let cond_view = cond_matrix.view();
    let cond_views = [cond_view];
    runtime::tsallis_cmi(
        &views,
        &cond_views,
        &config,
        OutputRequest::GlobalOnly,
        policy,
    )
    .map_err(|error| expfam_error(error, "Tsallis"))
    .map(|result| result.global)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(renyi_cmi_global, module)?)?;
    module.add_function(wrap_pyfunction!(renyi_mi_global, module)?)?;
    module.add_function(wrap_pyfunction!(tsallis_cmi_global, module)?)?;
    module.add_function(wrap_pyfunction!(tsallis_mi_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expfam_renyi_tsallis::expfam_error_message;
    use infomeasure::estimators::approaches::expfam::runtime::ExpfamError;

    #[test]
    fn capabilities_cover_renyi_and_tsallis_mi_and_cmi_global() {
        assert_eq!(
            CAPABILITIES,
            &[
                "mi.renyi.global",
                "cmi.renyi.global",
                "mi.tsallis.global",
                "cmi.tsallis.global",
            ]
        );
    }

    #[test]
    fn error_messages_cover_conditional_blocks_and_noise() {
        assert_eq!(
            expfam_error_message(
                &ExpfamError::TooFewConditionBlocks {
                    minimum: 1,
                    actual: 0,
                },
                "Renyi"
            ),
            "Renyi conditional estimation requires at least 1 condition block(s), got 0."
        );
        assert_eq!(
            expfam_error_message(&ExpfamError::InvalidNoise { noise_level: -0.1 }, "Tsallis"),
            "The noise level must be finite and non-negative, got -0.1."
        );
    }
}
