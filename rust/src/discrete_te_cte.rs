// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete transfer and conditional transfer entropy operations.
//!
//! Every entry receives typed variable-group descriptors. The shared
//! binding-side normalization layer maps source, destination and condition
//! variables independently to code columns (borrowing contiguous `int32`
//! buffers and compacting/encoding everything else in Rust), so Python
//! preparation stays O(1).
//!
//! The core owns history/step embedding and the entropy-summation
//! calculation. Python keeps `prop_time`/offset view slicing, validation,
//! warnings, caching and statistical/resampling ownership. ANSB/CWJ metadata
//! is returned as compact `(n, k, f1, f2)` statistics for the four legacy
//! entropy spaces so Python can emit warnings without Rust warning logic.

use infomeasure::estimators::approaches::discrete::ansb::AnsbEntropy;
use infomeasure::estimators::approaches::discrete::bayes::{AlphaParam, BayesEntropy};
use infomeasure::estimators::approaches::discrete::{
    DiscreteConditionalTransferEntropy, DiscreteTransferEntropy,
};
use infomeasure::estimators::traits::GlobalValue;
use infomeasure::estimators::transfer_entropy::TransferEntropy;
use infomeasure::estimators::utils::te_slicing::{cte_slices, te_slices};
use ndarray::{Array1, ArrayView1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::{
    buffer_error, mean_local_values, parse_alpha, parse_variable_group, write_scaled_locals,
};
use crate::descriptor::RawGroup;
use crate::raw_buffer::{EncodeOptions, NormalizedCodes, normalize_groups_independent};
use crate::stats::{SpaceStats, space_stats_views};

type SpaceStatsTuple = (usize, usize, usize, usize);
type GlobalWithSpaceStats = (f64, Vec<SpaceStatsTuple>);

pub(crate) const CAPABILITIES: &[&str] = &[
    "te.discrete.mle.global",
    "te.discrete.mle.local",
    "te.discrete.miller_madow.global",
    "te.discrete.miller_madow.local",
    "te.discrete.shrink.global",
    "te.discrete.shrink.local",
    "te.discrete.grassberger.global",
    "te.discrete.grassberger.local",
    "te.discrete.zhang.global",
    "te.discrete.zhang.local",
    "te.discrete.chao_shen.global",
    "te.discrete.bonachela.global",
    "te.discrete.chao_wang_jost.global",
    "te.discrete.ansb.global",
    "te.discrete.bayes.global",
    "cte.discrete.mle.global",
    "cte.discrete.mle.local",
    "cte.discrete.miller_madow.global",
    "cte.discrete.miller_madow.local",
    "cte.discrete.shrink.global",
    "cte.discrete.shrink.local",
    "cte.discrete.grassberger.global",
    "cte.discrete.grassberger.local",
    "cte.discrete.zhang.global",
    "cte.discrete.zhang.local",
    "cte.discrete.chao_shen.global",
    "cte.discrete.bonachela.global",
    "cte.discrete.chao_wang_jost.global",
    "cte.discrete.ansb.global",
    "cte.discrete.bayes.global",
];

const TE_POSITIVE_MESSAGE: &str =
    "src_hist_len, dest_hist_len, and step_size must be positive integers.";
const CTE_POSITIVE_MESSAGE: &str =
    "src_hist_len, dest_hist_len, cond_hist_len, and step_size must be positive integers.";
const TE_HISTORY_MESSAGE: &str = "The history demanded by the source and destination data \
is greater than the length of the data and results in empty arrays.";
const CTE_HISTORY_MESSAGE: &str = "The history demanded by the source, destination, and \
condition data is greater than the length of the data and results in empty arrays.";

fn positive(value: i64, message: &'static str) -> PyResult<usize> {
    if value <= 0 {
        return Err(PyValueError::new_err(message));
    }
    Ok(value as usize)
}

fn validate_te_window(
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<(usize, usize, usize)> {
    if src_hist_len <= 0 || dest_hist_len <= 0 || step_size <= 0 {
        return Err(PyValueError::new_err(TE_POSITIVE_MESSAGE));
    }
    let src_hist = positive(src_hist_len, TE_POSITIVE_MESSAGE)?;
    let dest_hist = positive(dest_hist_len, TE_POSITIVE_MESSAGE)?;
    let step = positive(step_size, TE_POSITIVE_MESSAGE)?;
    let max_delay = src_hist.max(dest_hist).checked_mul(step);
    if max_delay.is_none_or(|delay| delay >= n) {
        return Err(PyValueError::new_err(TE_HISTORY_MESSAGE));
    }
    Ok((src_hist, dest_hist, step))
}

fn validate_cte_window(
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<(usize, usize, usize, usize)> {
    if src_hist_len <= 0 || dest_hist_len <= 0 || cond_hist_len <= 0 || step_size <= 0 {
        return Err(PyValueError::new_err(CTE_POSITIVE_MESSAGE));
    }
    let src_hist = positive(src_hist_len, CTE_POSITIVE_MESSAGE)?;
    let dest_hist = positive(dest_hist_len, CTE_POSITIVE_MESSAGE)?;
    let cond_hist = positive(cond_hist_len, CTE_POSITIVE_MESSAGE)?;
    let step = positive(step_size, CTE_POSITIVE_MESSAGE)?;
    let max_delay = src_hist.max(dest_hist).max(cond_hist).checked_mul(step);
    if max_delay.is_none_or(|delay| delay >= n) {
        return Err(PyValueError::new_err(CTE_HISTORY_MESSAGE));
    }
    Ok((src_hist, dest_hist, cond_hist, step))
}

fn te_local_len(n: usize, src_hist: usize, dest_hist: usize, step: usize) -> usize {
    let max_delay = src_hist.max(dest_hist) * step;
    (n - max_delay).div_ceil(step)
}

fn cte_local_len(
    n: usize,
    src_hist: usize,
    dest_hist: usize,
    cond_hist: usize,
    step: usize,
) -> usize {
    let max_delay = src_hist.max(dest_hist).max(cond_hist) * step;
    (n - max_delay).div_ceil(step)
}

fn normalize_inputs(groups: &[RawGroup]) -> PyResult<(Vec<NormalizedCodes<'static>>, usize)> {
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

fn prepare_te_normalized(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
) -> PyResult<(Vec<NormalizedCodes<'static>>, usize)> {
    let groups = [
        parse_variable_group(source)?,
        parse_variable_group(destination)?,
    ];
    normalize_inputs(&groups)
}

fn prepare_cte_normalized(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
) -> PyResult<(Vec<NormalizedCodes<'static>>, usize)> {
    let groups = [
        parse_variable_group(source)?,
        parse_variable_group(destination)?,
        parse_variable_group(condition)?,
    ];
    normalize_inputs(&groups)
}

fn into_owned_codes(normalized: Vec<NormalizedCodes<'static>>) -> Vec<Array1<i32>> {
    normalized
        .into_iter()
        .map(|item| Array1::from(item.codes.into_owned()))
        .collect()
}

fn prepare_te_owned(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Array1<i32>>, usize)> {
    let (normalized, rows) = prepare_te_normalized(source, destination)?;
    Ok((into_owned_codes(normalized), rows))
}

fn prepare_cte_owned(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Array1<i32>>, usize)> {
    let (normalized, rows) = prepare_cte_normalized(source, destination, condition)?;
    Ok((into_owned_codes(normalized), rows))
}

fn stats_tuples(stats: &[SpaceStats]) -> Vec<SpaceStatsTuple> {
    stats.iter().map(|space| space.tuple()).collect()
}

/// Compact statistics for the four legacy TE entropy spaces, in Python's
/// legacy warning order:
/// 1. `(dest history, dest future)`
/// 2. `(src history, dest history)`
/// 3. `(src history, dest history, dest future)`
/// 4. `dest history`
fn te_space_stats(
    source: &Array1<i32>,
    destination: &Array1<i32>,
    src_hist: usize,
    dest_hist: usize,
    step: usize,
) -> Vec<SpaceStats> {
    let (dest_future, dest_history, src_history) =
        te_slices(source, destination, src_hist, dest_hist, step);
    let future_column = dest_future.column(0);
    let dest_columns: Vec<ArrayView1<'_, i32>> = dest_history.columns().into_iter().collect();
    let src_columns: Vec<ArrayView1<'_, i32>> = src_history.columns().into_iter().collect();

    let mut marginal_2 = dest_columns.clone();
    marginal_2.push(future_column);
    let mut marginal_1 = src_columns.clone();
    marginal_1.extend(dest_columns.iter().copied());
    let mut joint = src_columns;
    joint.extend(dest_columns.iter().copied());
    joint.push(future_column);

    vec![
        space_stats_views(&marginal_2),
        space_stats_views(&marginal_1),
        space_stats_views(&joint),
        space_stats_views(&dest_columns),
    ]
}

/// Compact statistics for the four legacy CTE entropy spaces, in Python's
/// legacy warning order:
/// 1. `(dest history, dest future, condition history)`
/// 2. `(src history, dest history, condition history)`
/// 3. `(src history, dest history, dest future, condition history)`
/// 4. `(dest history, condition history)`
fn cte_space_stats(
    source: &Array1<i32>,
    destination: &Array1<i32>,
    condition: &Array1<i32>,
    src_hist: usize,
    dest_hist: usize,
    cond_hist: usize,
    step: usize,
) -> Vec<SpaceStats> {
    let (dest_future, dest_history, src_history, cond_history) = cte_slices(
        source,
        destination,
        condition,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    );
    let future_column = dest_future.column(0);
    let dest_columns: Vec<ArrayView1<'_, i32>> = dest_history.columns().into_iter().collect();
    let src_columns: Vec<ArrayView1<'_, i32>> = src_history.columns().into_iter().collect();
    let cond_columns: Vec<ArrayView1<'_, i32>> = cond_history.columns().into_iter().collect();

    let mut marginal_2 = dest_columns.clone();
    marginal_2.push(future_column);
    marginal_2.extend(cond_columns.iter().copied());
    let mut marginal_1 = src_columns.clone();
    marginal_1.extend(dest_columns.iter().copied());
    marginal_1.extend(cond_columns.iter().copied());
    let mut joint = src_columns;
    joint.extend(dest_columns.iter().copied());
    joint.push(future_column);
    joint.extend(cond_columns.iter().copied());
    let mut dest_past_cond = dest_columns;
    dest_past_cond.extend(cond_columns.iter().copied());

    vec![
        space_stats_views(&marginal_2),
        space_stats_views(&marginal_1),
        space_stats_views(&joint),
        space_stats_views(&dest_past_cond),
    ]
}

// --- Maximum-likelihood TE/CTE (borrowed dense builders) --------------------

#[pyfunction]
fn te_discrete_mle_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<f64> {
    let (normalized, rows) = prepare_te_normalized(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let source_slice = normalized[0].as_slice();
    let destination_slice = normalized[1].as_slice();
    Ok(
        TransferEntropy::te_discrete_mle(
            source_slice,
            destination_slice,
            src_hist,
            dest_hist,
            step,
        )
        .global_only()
        .global_value(),
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn te_discrete_mle_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (normalized, rows) = prepare_te_normalized(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let source_slice = normalized[0].as_slice();
    let destination_slice = normalized[1].as_slice();
    let estimator = TransferEntropy::te_discrete_mle(
        source_slice,
        destination_slice,
        src_hist,
        dest_hist,
        step,
    )
    .build();
    let capacity = te_local_len(rows, src_hist, dest_hist, step);
    let (_, global) = write_scaled_locals(&estimator, local_ptr, capacity, scale, Some(capacity))?;
    Ok(global)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_mle_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<f64> {
    let (normalized, rows) = prepare_cte_normalized(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let source_slice = normalized[0].as_slice();
    let destination_slice = normalized[1].as_slice();
    let condition_slice = normalized[2].as_slice();
    Ok(TransferEntropy::cte_discrete_mle(
        source_slice,
        destination_slice,
        condition_slice,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    )
    .global_only()
    .global_value())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_mle_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (normalized, rows) = prepare_cte_normalized(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let source_slice = normalized[0].as_slice();
    let destination_slice = normalized[1].as_slice();
    let condition_slice = normalized[2].as_slice();
    let estimator = TransferEntropy::cte_discrete_mle(
        source_slice,
        destination_slice,
        condition_slice,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    )
    .build();
    let capacity = cte_local_len(rows, src_hist, dest_hist, cond_hist, step);
    let (_, global) = write_scaled_locals(&estimator, local_ptr, capacity, scale, Some(capacity))?;
    Ok(global)
}

// --- Non-MLE TE/CTE constructors -------------------------------------------

macro_rules! te_non_mle_local {
    ($global:ident, $local:ident, $builder:ident) => {
        #[pyfunction]
        fn $global(
            source: &Bound<'_, PyAny>,
            destination: &Bound<'_, PyAny>,
            src_hist_len: i64,
            dest_hist_len: i64,
            step_size: i64,
        ) -> PyResult<f64> {
            let (owned, rows) = prepare_te_owned(source, destination)?;
            let (src_hist, dest_hist, step) =
                validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
            Ok(
                TransferEntropy::$builder(&owned[0], &owned[1], src_hist, dest_hist, step)
                    .global_value(),
            )
        }

        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $local(
            source: &Bound<'_, PyAny>,
            destination: &Bound<'_, PyAny>,
            src_hist_len: i64,
            dest_hist_len: i64,
            step_size: i64,
            local_ptr: usize,
            scale: f64,
        ) -> PyResult<f64> {
            let (owned, rows) = prepare_te_owned(source, destination)?;
            let (src_hist, dest_hist, step) =
                validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
            let estimator =
                TransferEntropy::$builder(&owned[0], &owned[1], src_hist, dest_hist, step);
            let capacity = te_local_len(rows, src_hist, dest_hist, step);
            let (_, global) =
                write_scaled_locals(&estimator, local_ptr, capacity, scale, Some(capacity))?;
            Ok(global)
        }
    };
}

macro_rules! te_non_mle_global {
    ($global:ident, $builder:ident) => {
        #[pyfunction]
        fn $global(
            source: &Bound<'_, PyAny>,
            destination: &Bound<'_, PyAny>,
            src_hist_len: i64,
            dest_hist_len: i64,
            step_size: i64,
        ) -> PyResult<f64> {
            let (owned, rows) = prepare_te_owned(source, destination)?;
            let (src_hist, dest_hist, step) =
                validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
            Ok(
                TransferEntropy::$builder(&owned[0], &owned[1], src_hist, dest_hist, step)
                    .global_value(),
            )
        }
    };
}

macro_rules! cte_non_mle_local {
    ($global:ident, $local:ident, $builder:ident) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $global(
            source: &Bound<'_, PyAny>,
            destination: &Bound<'_, PyAny>,
            condition: &Bound<'_, PyAny>,
            src_hist_len: i64,
            dest_hist_len: i64,
            cond_hist_len: i64,
            step_size: i64,
        ) -> PyResult<f64> {
            let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
            let (src_hist, dest_hist, cond_hist, step) =
                validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
            Ok(TransferEntropy::$builder(
                &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
            )
            .global_value())
        }

        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $local(
            source: &Bound<'_, PyAny>,
            destination: &Bound<'_, PyAny>,
            condition: &Bound<'_, PyAny>,
            src_hist_len: i64,
            dest_hist_len: i64,
            cond_hist_len: i64,
            step_size: i64,
            local_ptr: usize,
            scale: f64,
        ) -> PyResult<f64> {
            let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
            let (src_hist, dest_hist, cond_hist, step) =
                validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
            let estimator = TransferEntropy::$builder(
                &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
            );
            let capacity = cte_local_len(rows, src_hist, dest_hist, cond_hist, step);
            let (_, global) =
                write_scaled_locals(&estimator, local_ptr, capacity, scale, Some(capacity))?;
            Ok(global)
        }
    };
}

macro_rules! cte_non_mle_global {
    ($global:ident, $builder:ident) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $global(
            source: &Bound<'_, PyAny>,
            destination: &Bound<'_, PyAny>,
            condition: &Bound<'_, PyAny>,
            src_hist_len: i64,
            dest_hist_len: i64,
            cond_hist_len: i64,
            step_size: i64,
        ) -> PyResult<f64> {
            let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
            let (src_hist, dest_hist, cond_hist, step) =
                validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
            Ok(TransferEntropy::$builder(
                &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
            )
            .global_value())
        }
    };
}

te_non_mle_local!(
    te_discrete_miller_madow_global,
    te_discrete_miller_madow_local,
    new_discrete_miller_madow
);
te_non_mle_local!(
    te_discrete_grassberger_global,
    te_discrete_grassberger_local,
    new_discrete_grassberger
);
te_non_mle_local!(
    te_discrete_zhang_global,
    te_discrete_zhang_local,
    new_discrete_zhang
);
te_non_mle_global!(te_discrete_chao_shen_global, new_discrete_chao_shen);
te_non_mle_global!(te_discrete_bonachela_global, new_discrete_bonachela);

cte_non_mle_local!(
    cte_discrete_miller_madow_global,
    cte_discrete_miller_madow_local,
    new_cte_discrete_miller_madow
);
cte_non_mle_local!(
    cte_discrete_grassberger_global,
    cte_discrete_grassberger_local,
    new_cte_discrete_grassberger
);
cte_non_mle_local!(
    cte_discrete_zhang_global,
    cte_discrete_zhang_local,
    new_cte_discrete_zhang
);
cte_non_mle_global!(cte_discrete_chao_shen_global, new_cte_discrete_chao_shen);
cte_non_mle_global!(cte_discrete_bonachela_global, new_cte_discrete_bonachela);

// --- Shrink global parity (mean of core local entropy combination) ----------

#[pyfunction]
fn te_discrete_shrink_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<f64> {
    let (owned, rows) = prepare_te_owned(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let estimator =
        TransferEntropy::new_discrete_shrink(&owned[0], &owned[1], src_hist, dest_hist, step);
    mean_local_values(&estimator)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn te_discrete_shrink_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (owned, rows) = prepare_te_owned(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let estimator =
        TransferEntropy::new_discrete_shrink(&owned[0], &owned[1], src_hist, dest_hist, step);
    let capacity = te_local_len(rows, src_hist, dest_hist, step);
    let (_, global) = write_scaled_locals(&estimator, local_ptr, capacity, scale, Some(capacity))?;
    Ok(global)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_shrink_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<f64> {
    let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let estimator = TransferEntropy::new_cte_discrete_shrink(
        &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
    );
    mean_local_values(&estimator)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_shrink_local(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let estimator = TransferEntropy::new_cte_discrete_shrink(
        &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
    );
    let capacity = cte_local_len(rows, src_hist, dest_hist, cond_hist, step);
    let (_, global) = write_scaled_locals(&estimator, local_ptr, capacity, scale, Some(capacity))?;
    Ok(global)
}

// --- ANSB / Chao-Wang-Jost with warning metadata ----------------------------

#[pyfunction]
fn te_discrete_ansb_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<GlobalWithSpaceStats> {
    let (owned, rows) = prepare_te_owned(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let stats = te_space_stats(&owned[0], &owned[1], src_hist, dest_hist, step);
    let tuples = stats_tuples(&stats);
    if stats.iter().any(|space| space.n <= space.k) {
        // Python returns NaN for any space without coincidences. Skip the core
        // call so its process-wide stderr warning latch stays untouched.
        return Ok((f64::NAN, tuples));
    }
    let estimator =
        DiscreteTransferEntropy::new(&owned[0], &owned[1], src_hist, dest_hist, step, |data| {
            AnsbEntropy::new(data, None, f64::INFINITY)
        });
    Ok((estimator.global_value(), tuples))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_ansb_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<GlobalWithSpaceStats> {
    let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let stats = cte_space_stats(
        &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
    );
    let tuples = stats_tuples(&stats);
    if stats.iter().any(|space| space.n <= space.k) {
        return Ok((f64::NAN, tuples));
    }
    let estimator = DiscreteConditionalTransferEntropy::new(
        &owned[0],
        &owned[1],
        &owned[2],
        src_hist,
        dest_hist,
        cond_hist,
        step,
        |data| AnsbEntropy::new(data, None, f64::INFINITY),
    );
    Ok((estimator.global_value(), tuples))
}

#[pyfunction]
fn te_discrete_chao_wang_jost_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<GlobalWithSpaceStats> {
    let (owned, rows) = prepare_te_owned(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let stats = te_space_stats(&owned[0], &owned[1], src_hist, dest_hist, step);
    let tuples = stats_tuples(&stats);
    let estimator = TransferEntropy::new_discrete_chao_wang_jost(
        &owned[0], &owned[1], src_hist, dest_hist, step,
    );
    Ok((estimator.global_value(), tuples))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_chao_wang_jost_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<GlobalWithSpaceStats> {
    let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let stats = cte_space_stats(
        &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
    );
    let tuples = stats_tuples(&stats);
    let estimator = TransferEntropy::new_cte_discrete_chao_wang_jost(
        &owned[0], &owned[1], &owned[2], src_hist, dest_hist, cond_hist, step,
    );
    Ok((estimator.global_value(), tuples))
}

// --- Bayes TE/CTE (parameterized generic constructors) ----------------------

fn parse_bayes_alpha(alpha_kind: &str, alpha_value: f64) -> PyResult<AlphaParam> {
    parse_alpha(alpha_kind, alpha_value)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn te_discrete_bayes_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = parse_bayes_alpha(alpha_kind, alpha_value)?;
    let (owned, rows) = prepare_te_owned(source, destination)?;
    let (src_hist, dest_hist, step) =
        validate_te_window(rows, src_hist_len, dest_hist_len, step_size)?;
    let estimator = DiscreteTransferEntropy::new(
        &owned[0],
        &owned[1],
        src_hist,
        dest_hist,
        step,
        move |data| BayesEntropy::new(data, alpha.clone(), k_override),
    );
    Ok(estimator.global_value())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cte_discrete_bayes_global(
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
    condition: &Bound<'_, PyAny>,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = parse_bayes_alpha(alpha_kind, alpha_value)?;
    let (owned, rows) = prepare_cte_owned(source, destination, condition)?;
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(rows, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let estimator = DiscreteConditionalTransferEntropy::new(
        &owned[0],
        &owned[1],
        &owned[2],
        src_hist,
        dest_hist,
        cond_hist,
        step,
        move |data| BayesEntropy::new(data, alpha.clone(), k_override),
    );
    Ok(estimator.global_value())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(te_discrete_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_mle_local, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_miller_madow_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_miller_madow_local, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_shrink_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_shrink_local, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_grassberger_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_grassberger_local, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_zhang_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_zhang_local, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_chao_shen_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_bonachela_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_chao_wang_jost_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_ansb_global, module)?)?;
    module.add_function(wrap_pyfunction!(te_discrete_bayes_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_mle_local, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_miller_madow_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_miller_madow_local, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_shrink_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_shrink_local, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_grassberger_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_grassberger_local, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_zhang_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_zhang_local, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_chao_shen_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_bonachela_global, module)?)?;
    module.add_function(wrap_pyfunction!(
        cte_discrete_chao_wang_jost_global,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_ansb_global, module)?)?;
    module.add_function(wrap_pyfunction!(cte_discrete_bayes_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_lengths_match_ceil_of_effective_rows() {
        assert_eq!(te_local_len(72, 1, 1, 1), 71);
        assert_eq!(te_local_len(72, 2, 1, 1), 70);
        assert_eq!(te_local_len(72, 2, 3, 2), 33);
        assert_eq!(te_local_len(72, 3, 1, 3), 21);
        assert_eq!(cte_local_len(72, 2, 2, 2, 2), 34);
        assert_eq!(cte_local_len(72, 3, 2, 1, 3), 21);
    }
}
