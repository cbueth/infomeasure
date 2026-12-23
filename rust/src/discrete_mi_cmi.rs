// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete mutual and conditional mutual information operations.
//!
//! Every entry receives typed variable-group descriptors. The shared
//! binding-side normalization layer maps each variable independently to code
//! columns (borrowing contiguous `int32` buffers and compacting/encoding
//! everything else in Rust), so Python preparation stays O(1).
//!
//! Core limitations and follow-ups recorded here:
//! - The general MI/CMI entry points do not expose the ANSB threshold; Python
//!   owns ANSB warning text/emission for every accepted threshold and this
//!   module calls the core with an infinite threshold to suppress core warnings.
//!   Spaces without coincidences are detected from the same normalized codes
//!   before calling the core, avoiding the process-wide core warning latch.
//! - The core generalized CMI conditioning term differs from Python for more
//!   than two data arrays, so the Python adapter only routes the documented
//!   two-data-array case natively.
//! - Core Bayes skips non-positive probabilities while Python yields NaN for
//!   non-finite or negative numeric alpha; those and out-of-range f64/usize
//!   parameter values fall back to Python before the native call starts.
//! - Non-MLE core constructors require owned `Array1<i32>` code columns; this
//!   is the only unavoidable binding-side copy and lives in Rust.
//! - Python's Shrink MI/CMI uses the local entropy-combination array and
//!   derives the global value as the mean over empirical observations. Core
//!   Shrink entropy's global value is the entropy of the shrunk distribution,
//!   which differs whenever shrinkage lambda < 1. The Shrink global entry
//!   points therefore average the core local MI/CMI array in Rust. This is the
//!   only global entry that materializes a Rust-side local vector; it writes no
//!   Python local buffer and keeps local-first/global-then-local semantics
//!   unchanged.

use infomeasure::estimators::approaches::discrete::ansb::AnsbEntropy;
use infomeasure::estimators::approaches::discrete::bayes::{AlphaParam, BayesEntropy};
use infomeasure::estimators::approaches::discrete::{
    DiscreteConditionalMutualInformation, DiscreteMutualInformation,
};
use infomeasure::estimators::mutual_information::MutualInformation;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::Array1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::{
    buffer_error, mean_local_values, parse_alpha, parse_variable_group, parse_variable_groups,
    write_scaled_locals,
};
use crate::descriptor::RawGroup;
use crate::raw_buffer::{EncodeOptions, NormalizedCodes, normalize_groups_independent};
use crate::stats::{SpaceStats, space_stats, space_stats_columns};

pub(crate) const CAPABILITIES: &[&str] = &[
    "mi.discrete.mle.global",
    "mi.discrete.mle.local",
    "mi.discrete.miller_madow.global",
    "mi.discrete.miller_madow.local",
    "mi.discrete.shrink.global",
    "mi.discrete.shrink.local",
    "mi.discrete.grassberger.global",
    "mi.discrete.grassberger.local",
    "mi.discrete.zhang.global",
    "mi.discrete.zhang.local",
    "mi.discrete.ansb.global",
    "mi.discrete.bonachela.global",
    "mi.discrete.chao_shen.global",
    "mi.discrete.chao_wang_jost.global",
    "mi.discrete.bayes.global",
    "cmi.discrete.mle.global",
    "cmi.discrete.mle.local",
    "cmi.discrete.miller_madow.global",
    "cmi.discrete.miller_madow.local",
    "cmi.discrete.shrink.global",
    "cmi.discrete.shrink.local",
    "cmi.discrete.grassberger.global",
    "cmi.discrete.grassberger.local",
    "cmi.discrete.zhang.global",
    "cmi.discrete.zhang.local",
    "cmi.discrete.ansb.global",
    "cmi.discrete.bonachela.global",
    "cmi.discrete.chao_shen.global",
    "cmi.discrete.chao_wang_jost.global",
    "cmi.discrete.bayes.global",
];

fn normalize_groups(groups: &[RawGroup]) -> PyResult<(Vec<NormalizedCodes<'static>>, usize)> {
    if groups.is_empty() {
        return Err(PyValueError::new_err(
            "At least one data buffer is required.",
        ));
    }
    let rows = groups[0].rows;
    if groups.iter().any(|group| group.rows != rows) {
        return Err(PyValueError::new_err(
            "All data arrays must have the same number of rows.",
        ));
    }
    let normalized = unsafe { normalize_groups_independent(groups, EncodeOptions::default()) }
        .map_err(buffer_error)?;
    Ok((normalized, rows))
}

fn prepare_mi_normalized(
    series: &Bound<'_, PyAny>,
) -> PyResult<(Vec<NormalizedCodes<'static>>, usize)> {
    let groups = parse_variable_groups(series)?;
    normalize_groups(&groups)
}

fn prepare_cmi_normalized(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
) -> PyResult<(Vec<NormalizedCodes<'static>>, usize)> {
    let mut groups = parse_variable_groups(series)?;
    if groups.len() != 2 {
        return Err(PyValueError::new_err(
            "Native discrete conditional mutual information requires exactly two data arrays \
             plus the conditioning data.",
        ));
    }
    groups.push(parse_variable_group(cond)?);
    normalize_groups(&groups)
}

fn into_owned_codes(normalized: Vec<NormalizedCodes<'static>>) -> Vec<Array1<i32>> {
    normalized
        .into_iter()
        .map(|item| Array1::from(item.codes.into_owned()))
        .collect()
}

fn prepare_mi_owned(series: &Bound<'_, PyAny>) -> PyResult<(Vec<Array1<i32>>, usize)> {
    let (normalized, rows) = prepare_mi_normalized(series)?;
    Ok((into_owned_codes(normalized), rows))
}

fn prepare_cmi_owned(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Array1<i32>>, Array1<i32>, usize)> {
    let (normalized, rows) = prepare_cmi_normalized(series, cond)?;
    let mut owned = into_owned_codes(normalized);
    let cond_codes = owned
        .pop()
        .expect("CMI preparation always returns two series and a condition");
    Ok((owned, cond_codes, rows))
}

fn mi_space_stats(normalized: &[NormalizedCodes<'static>]) -> Vec<SpaceStats> {
    let mut stats: Vec<SpaceStats> = normalized
        .iter()
        .map(|item| space_stats(item.as_slice()))
        .collect();
    let columns: Vec<&[i32]> = normalized.iter().map(|item| item.as_slice()).collect();
    stats.push(space_stats_columns(&columns));
    stats
}

fn cmi_space_stats(normalized: &[NormalizedCodes<'static>]) -> Vec<SpaceStats> {
    let x = normalized[0].as_slice();
    let y = normalized[1].as_slice();
    let cond = normalized[2].as_slice();
    vec![
        space_stats_columns(&[x, cond]),
        space_stats_columns(&[y, cond]),
        space_stats_columns(&[x, y, cond]),
        space_stats_columns(&[cond]),
    ]
}

fn any_no_coincidences(stats: &[SpaceStats]) -> bool {
    stats.iter().any(|space| space.n <= space.k)
}

// --- Maximum-likelihood MI/CMI (borrowed dense builders) --------------------

#[pyfunction]
fn mi_discrete_mle_global(series: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (normalized, _rows) = prepare_mi_normalized(series)?;
    let columns: Vec<&[i32]> = normalized.iter().map(|item| item.as_slice()).collect();
    Ok(MutualInformation::mi_discrete_mle(&columns)
        .global_only()
        .global_value())
}

#[pyfunction]
fn mi_discrete_mle_local(series: &Bound<'_, PyAny>, local_ptr: usize, scale: f64) -> PyResult<f64> {
    let (normalized, rows) = prepare_mi_normalized(series)?;
    let columns: Vec<&[i32]> = normalized.iter().map(|item| item.as_slice()).collect();
    let estimator = MutualInformation::mi_discrete_mle(&columns).build();
    let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
    Ok(global)
}

#[pyfunction]
fn cmi_discrete_mle_global(series: &Bound<'_, PyAny>, cond: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (normalized, _rows) = prepare_cmi_normalized(series, cond)?;
    let columns: Vec<&[i32]> = normalized[..2].iter().map(|item| item.as_slice()).collect();
    let cond_codes = normalized[2].as_slice();
    Ok(MutualInformation::cmi_discrete_mle(&columns, cond_codes)
        .global_only()
        .global_value())
}

#[pyfunction]
fn cmi_discrete_mle_local(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (normalized, rows) = prepare_cmi_normalized(series, cond)?;
    let columns: Vec<&[i32]> = normalized[..2].iter().map(|item| item.as_slice()).collect();
    let cond_codes = normalized[2].as_slice();
    let estimator = MutualInformation::cmi_discrete_mle(&columns, cond_codes).build();
    let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
    Ok(global)
}

// --- Non-MLE owned-array MI/CMI constructors --------------------------------

macro_rules! mi_non_mle_local {
    ($global:ident, $local:ident, $builder:ident) => {
        #[pyfunction]
        fn $global(series: &Bound<'_, PyAny>) -> PyResult<f64> {
            let (owned, _rows) = prepare_mi_owned(series)?;
            Ok(MutualInformation::$builder(&owned).global_value())
        }

        #[pyfunction]
        fn $local(series: &Bound<'_, PyAny>, local_ptr: usize, scale: f64) -> PyResult<f64> {
            let (owned, rows) = prepare_mi_owned(series)?;
            let estimator = MutualInformation::$builder(&owned);
            let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
            Ok(global)
        }
    };
}

macro_rules! mi_non_mle_global {
    ($global:ident, $builder:ident) => {
        #[pyfunction]
        fn $global(series: &Bound<'_, PyAny>) -> PyResult<f64> {
            let (owned, _rows) = prepare_mi_owned(series)?;
            Ok(MutualInformation::$builder(&owned).global_value())
        }
    };
}

macro_rules! cmi_non_mle_local {
    ($global:ident, $local:ident, $builder:ident) => {
        #[pyfunction]
        fn $global(series: &Bound<'_, PyAny>, cond: &Bound<'_, PyAny>) -> PyResult<f64> {
            let (owned, cond_codes, _rows) = prepare_cmi_owned(series, cond)?;
            Ok(MutualInformation::$builder(&owned, &cond_codes).global_value())
        }

        #[pyfunction]
        fn $local(
            series: &Bound<'_, PyAny>,
            cond: &Bound<'_, PyAny>,
            local_ptr: usize,
            scale: f64,
        ) -> PyResult<f64> {
            let (owned, cond_codes, rows) = prepare_cmi_owned(series, cond)?;
            let estimator = MutualInformation::$builder(&owned, &cond_codes);
            let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
            Ok(global)
        }
    };
}

macro_rules! cmi_non_mle_global {
    ($global:ident, $builder:ident) => {
        #[pyfunction]
        fn $global(series: &Bound<'_, PyAny>, cond: &Bound<'_, PyAny>) -> PyResult<f64> {
            let (owned, cond_codes, _rows) = prepare_cmi_owned(series, cond)?;
            Ok(MutualInformation::$builder(&owned, &cond_codes).global_value())
        }
    };
}

mi_non_mle_local!(
    mi_discrete_miller_madow_global,
    mi_discrete_miller_madow_local,
    new_discrete_miller_madow
);
mi_non_mle_local!(
    mi_discrete_grassberger_global,
    mi_discrete_grassberger_local,
    new_discrete_grassberger
);
mi_non_mle_local!(
    mi_discrete_zhang_global,
    mi_discrete_zhang_local,
    new_discrete_zhang
);
mi_non_mle_global!(mi_discrete_bonachela_global, new_discrete_bonachela);
mi_non_mle_global!(mi_discrete_chao_shen_global, new_discrete_chao_shen);

cmi_non_mle_local!(
    cmi_discrete_miller_madow_global,
    cmi_discrete_miller_madow_local,
    new_cmi_discrete_miller_madow
);
cmi_non_mle_local!(
    cmi_discrete_grassberger_global,
    cmi_discrete_grassberger_local,
    new_cmi_discrete_grassberger
);
cmi_non_mle_local!(
    cmi_discrete_zhang_global,
    cmi_discrete_zhang_local,
    new_cmi_discrete_zhang
);
cmi_non_mle_global!(cmi_discrete_bonachela_global, new_cmi_discrete_bonachela);
cmi_non_mle_global!(cmi_discrete_chao_shen_global, new_cmi_discrete_chao_shen);

// --- Shrink global parity (mean of core local entropy combination) ----------

#[pyfunction]
fn mi_discrete_shrink_global(series: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (owned, _rows) = prepare_mi_owned(series)?;
    let estimator = MutualInformation::new_discrete_shrink(&owned);
    mean_local_values(&estimator)
}

#[pyfunction]
fn mi_discrete_shrink_local(
    series: &Bound<'_, PyAny>,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (owned, rows) = prepare_mi_owned(series)?;
    let estimator = MutualInformation::new_discrete_shrink(&owned);
    let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
    Ok(global)
}

#[pyfunction]
fn cmi_discrete_shrink_global(series: &Bound<'_, PyAny>, cond: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (owned, cond_codes, _rows) = prepare_cmi_owned(series, cond)?;
    let estimator = MutualInformation::new_cmi_discrete_shrink(&owned, &cond_codes);
    mean_local_values(&estimator)
}

#[pyfunction]
fn cmi_discrete_shrink_local(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (owned, cond_codes, rows) = prepare_cmi_owned(series, cond)?;
    let estimator = MutualInformation::new_cmi_discrete_shrink(&owned, &cond_codes);
    let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
    Ok(global)
}

// --- ANSB with warning metadata ---------------------------------------------

#[pyfunction]
fn mi_discrete_ansb_global(series: &Bound<'_, PyAny>) -> PyResult<(f64, Vec<usize>)> {
    let (normalized, _rows) = prepare_mi_normalized(series)?;
    let stats = mi_space_stats(&normalized);
    let k_values: Vec<usize> = stats.iter().map(|space| space.k).collect();
    if any_no_coincidences(&stats) {
        // Skip the core call so its process-wide stderr warning latch stays
        // untouched; Python emits the per-space warning and returns NaN.
        return Ok((f64::NAN, k_values));
    }
    let owned = into_owned_codes(normalized);
    let estimator =
        DiscreteMutualInformation::new(&owned, |data| AnsbEntropy::new(data, None, f64::INFINITY));
    Ok((estimator.global_value(), k_values))
}

#[pyfunction]
fn cmi_discrete_ansb_global(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
) -> PyResult<(f64, Vec<usize>)> {
    let (normalized, _rows) = prepare_cmi_normalized(series, cond)?;
    let stats = cmi_space_stats(&normalized);
    let k_values: Vec<usize> = stats.iter().map(|space| space.k).collect();
    if any_no_coincidences(&stats) {
        return Ok((f64::NAN, k_values));
    }
    let owned = into_owned_codes(normalized);
    let series_codes = &owned[..2];
    let cond_codes = &owned[2];
    let estimator = DiscreteConditionalMutualInformation::new(series_codes, cond_codes, |data| {
        AnsbEntropy::new(data, None, f64::INFINITY)
    });
    Ok((estimator.global_value(), k_values))
}

// --- Chao-Wang-Jost with warning metadata -----------------------------------

#[pyfunction]
fn mi_discrete_chao_wang_jost_global(
    series: &Bound<'_, PyAny>,
) -> PyResult<(f64, Vec<(usize, usize)>)> {
    let (normalized, _rows) = prepare_mi_normalized(series)?;
    let stats = mi_space_stats(&normalized);
    let group_stats: Vec<(usize, usize)> = stats.iter().map(|space| (space.f1, space.f2)).collect();
    let owned = into_owned_codes(normalized);
    let estimator = MutualInformation::new_discrete_chao_wang_jost(&owned);
    Ok((estimator.global_value(), group_stats))
}

#[pyfunction]
fn cmi_discrete_chao_wang_jost_global(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
) -> PyResult<(f64, Vec<(usize, usize)>)> {
    let (normalized, _rows) = prepare_cmi_normalized(series, cond)?;
    let stats = cmi_space_stats(&normalized);
    let group_stats: Vec<(usize, usize)> = stats.iter().map(|space| (space.f1, space.f2)).collect();
    let owned = into_owned_codes(normalized);
    let series_codes = &owned[..2];
    let cond_codes = &owned[2];
    let estimator = MutualInformation::new_cmi_discrete_chao_wang_jost(series_codes, cond_codes);
    Ok((estimator.global_value(), group_stats))
}

// --- Bayes MI/CMI (parameterized generic constructors) ----------------------

fn parse_bayes_alpha(alpha_kind: &str, alpha_value: f64) -> PyResult<AlphaParam> {
    parse_alpha(alpha_kind, alpha_value)
}

#[pyfunction]
fn mi_discrete_bayes_global(
    series: &Bound<'_, PyAny>,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = parse_bayes_alpha(alpha_kind, alpha_value)?;
    let (owned, _rows) = prepare_mi_owned(series)?;
    let estimator = DiscreteMutualInformation::new(&owned, move |data| {
        BayesEntropy::new(data, alpha.clone(), k_override)
    });
    Ok(estimator.global_value())
}

#[pyfunction]
fn cmi_discrete_bayes_global(
    series: &Bound<'_, PyAny>,
    cond: &Bound<'_, PyAny>,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = parse_bayes_alpha(alpha_kind, alpha_value)?;
    let (owned, cond_codes, _rows) = prepare_cmi_owned(series, cond)?;
    let estimator = DiscreteConditionalMutualInformation::new(&owned, &cond_codes, move |data| {
        BayesEntropy::new(data, alpha.clone(), k_override)
    });
    Ok(estimator.global_value())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(mi_discrete_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_mle_local, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_miller_madow_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_miller_madow_local, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_shrink_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_shrink_local, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_grassberger_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_grassberger_local, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_zhang_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_zhang_local, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_ansb_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_bonachela_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_chao_shen_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_chao_wang_jost_global, module)?)?;
    module.add_function(wrap_pyfunction!(mi_discrete_bayes_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_mle_local, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_miller_madow_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_miller_madow_local, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_shrink_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_shrink_local, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_grassberger_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_grassberger_local, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_zhang_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_zhang_local, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_ansb_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_bonachela_global, module)?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_chao_shen_global, module)?)?;
    module.add_function(wrap_pyfunction!(
        cmi_discrete_chao_wang_jost_global,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(cmi_discrete_bayes_global, module)?)?;
    Ok(())
}
